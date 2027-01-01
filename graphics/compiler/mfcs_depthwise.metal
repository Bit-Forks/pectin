#include <metal_stdlib>
using namespace metal;
// MetalPerformanceShaders' depthwise convolution (depthwiseConv_3x3, depthwiseConv3d_cFirst and
// cFirst4: MPSGraph, Core ML) in the shape V3D runs well. Apple's 3x3 kernel shares pixels through
// threadgroup memory, which is ordinary memory behind the TMU on V3D. Here the 16 threads of a
// SIMD-group are 16 neighbours in memory, pixels of a row or channels of a pixel, so that each read
// is one request for a whole SIMD-group, and every thread computes ROWS rows from the same reads.
//
// Apple's own linked functions still read the source and weights and write the result, as in
// mfcs_conv2d.metal. mfcs.c (depthwise_dispatch) decides when this can stand in.
// AIR: tests/graphics/mfcs/mip_air_gen.m -> mfcs_depthwise_air.h.
constant int ROWS = 4, KERNEL = 5, SPAN = 11;       // SPAN: most source rows the ROWS results can need
// Fixed for each variant: mfcs.c puts the values into the code.
struct Variant {
    uint buffers;           // Apple's device buffers: source, weights, ..., result
    uint axis;              // the arrays' dimension that holds the channels
    uint channels;          // threads are channels, not pixels
    int width, height;      // kernel
    int strideX, strideY, dilationX, dilationY;
};

struct MPSNDArrayKernelParameters { uint4 offset, sizes, strides; ulong4 strides64; };
struct MPSNDDWConvParameters {          // the start of it; x, y, z, channel
    int4 source, destination;
    int3 offsets;
    uint3 kernelSizes, strides, dilations;
};
struct _MPSKernelInOut {
    array_ref<device void *> buffers;
    array_ref<texture2d<float>> textures;
    array_ref<texture2d_array<float>> arrays;
    texture2d<float> texture;
};
typedef thread const _MPSKernelInOut &InOut;
typedef constant MPSNDArrayKernelParameters *Arrays;
[[visible]] float prefixPrimary_f(InOut io, Arrays arrays, uint4 position, uint buffers);
[[visible]] float prefixSecondary_f(InOut io, Arrays arrays, uint4 position, uint buffers);
[[visible]] void postfixPrimary_f(InOut io, Arrays arrays, uint4 position, uint buffers, float value);

// x, y, z, channel -> the arrays' order
static uint4 order(uint axis, uint4 p) {
    return axis == 0 ? p.wxyz : axis == 1 ? p.xwyz : axis == 2 ? p.xywz : p;
}

// x: 16 pixels / 16 channels, y: ROWS rows, z: channel / pixel, then image
kernel void pectin_depthwise(device void *b0 [[buffer(0)]], device void *b1 [[buffer(1)]], device void *b2 [[buffer(2)]],
                             device void *b3 [[buffer(3)]], device void *b4 [[buffer(4)]], device void *b5 [[buffer(5)]],
                             device void *b6 [[buffer(6)]], device void *b7 [[buffer(7)]],
                             constant Variant &is [[buffer(21)]], Arrays arrays [[buffer(23)]],
                             constant MPSNDDWConvParameters &c [[buffer(29)]],
                             uint3 group_ [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint3 group = simd_broadcast_first(group_);
    const array<device void *, 8> buffers = { b0, b1, b2, b3, b4, b5, b6, b7 };
    _MPSKernelInOut io;
    io.buffers = buffers;
    const int4 size = c.destination;
    const int across = group.x * 16 + lane, down = group.y * ROWS, count = is.channels ? size.x : size.w;
    const int z = int(group.z) / count, other = int(group.z) - z * count;
    const int x = is.channels ? other : across, channel = is.channels ? across : other;
    if (x >= size.x || channel >= size.w) return;

    float w[KERNEL][KERNEL];
#pragma unroll
    for (int j = 0; j < KERNEL; ++j)
#pragma unroll
        for (int i = 0; i < KERNEL; ++i)
            w[j][i] = j < is.height && i < is.width
                ? prefixSecondary_f(io, arrays, order(is.axis, uint4(i, j, 0, channel)), is.buffers) : 0.0f;

    const int2 corner = int2(x * is.strideX, down * is.strideY) + c.offsets.xy -
                        int2((is.width - 1) * is.dilationX + 1, (is.height - 1) * is.dilationY + 1) / 2;
    float sum[ROWS] = { 0, 0, 0, 0 };
#pragma unroll
    for (int j = 0; j < SPAN; ++j) {
        bool4 uses = false;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int from = j - r * is.strideY;
            uses[r] = from >= 0 && from % is.dilationY == 0 && from / is.dilationY < is.height;
        }
        if (!any(uses)) continue;
        const int py = corner.y + j;
        const bool insideY = py >= 0 && py < c.source.y;
#pragma unroll
        for (int i = 0; i < KERNEL; ++i) {
            if (i >= is.width) continue;
            const int px = corner.x + i * is.dilationX;
            const uint4 at = uint4(clamp(px, 0, c.source.x - 1), clamp(py, 0, c.source.y - 1), z, channel);
            const float read = prefixPrimary_f(io, arrays, order(is.axis, at), is.buffers);
            const float v = insideY && px >= 0 && px < c.source.x ? read : 0.0f;        // zeros around the image
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int k = 0; k < KERNEL; ++k)
                    if (j == r * is.strideY + k * is.dilationY && k < is.height) sum[r] += v * w[k][i];
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
        if (down + r < size.y)
            postfixPrimary_f(io, arrays, order(is.axis, uint4(x, down + r, z, channel)), is.buffers, sum[r]);
}

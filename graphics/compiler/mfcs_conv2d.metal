#include <metal_stdlib>
using namespace metal;
// MetalPerformanceShaders' 2D convolution (ndArrayConvolution2D: MPSGraph, Core ML) in the shape V3D
// runs well. Apple's kernel shares pixels and weights through threadgroup memory, which is ordinary
// memory behind the TMU on V3D, and waits at two barriers per four input channels: about 5 GMAC/s.
// Here 16 threads (one SIMD-group) each compute OUT output channels of one pixel, and the weights come
// through the uniform stream, which wants one address for the whole SIMD-group and consecutive words.
// pectin_conv2d_weights puts them in that order first: block of OUT output channels, kernel row,
// column, input channel. Nothing is kept between dispatches.
//
// Apple's own linked functions still read the source and weights and write the result, so data types
// and operations MPSGraph has fused into them stay as they are. mfcs.c (conv2d_dispatch) decides when
// this can stand in. AIR: tests/graphics/mfcs/mip_air_gen.m -> mfcs_conv2d_air.h.
constant uint OUT = 16;
// Fixed for each variant: mfcs.c puts the values into the code.
struct Variant {
    uint buffers;       // Apple's device buffers: source, weights, ..., result
    uint halfWeights;   // the weights are 16-bit floats, and are packed as such
    uint read4;         // four input channels can be read at once
    uint write4;        // four output channels can be written at once
    uint axis;          // the images' dimension that holds the channels: 0, or 2: x, y, channel
};

struct MPSNDArrayKernelParameters { uint4 offset, sizes, strides; ulong4 strides64; };
struct MPSNDArrayConvolution2DParams {
    uint4 divide[8];        // (by values below; not needed here)
    uint inputChannels, outputChannels, kernelWidth, kernelHeight, groups, batchSize;
    uint2 source, destination, gradient;
    int2 offsets;
    uint2 strides, dilations;
};
struct _MPSKernelInOut {
    array_ref<device void *> buffers;
    array_ref<texture2d<float>> textures;
    array_ref<texture2d_array<float>> arrays;
    texture2d<float> texture;
};
typedef thread const _MPSKernelInOut &InOut;
typedef constant MPSNDArrayKernelParameters *Arrays;
// position: channel, x, y, image (or as Variant.axis says) / output channel, input channel, kernel x, kernel y
[[visible]] float prefixPrimary_f(InOut io, Arrays arrays, uint4 position, uint buffers);
[[visible]] float4 prefixPrimary_4xf(InOut io, Arrays arrays, uint4 position, uint buffers);
[[visible]] float prefixSecondary_f(InOut io, Arrays arrays, uint4 position, uint buffers);
[[visible]] void postfixPrimary_f(InOut io, Arrays arrays, uint4 position, uint buffers, float value);
[[visible]] void postfixPrimary_4xf(InOut io, Arrays arrays, uint4 position, uint buffers, float4 value);

// x: two input channels for each of 8 pairs of output channels, y: kernel position, z: block of output channels
kernel void pectin_conv2d_weights(device void *b0 [[buffer(0)]], device void *b1 [[buffer(1)]],
                                  constant Variant &is [[buffer(21)]],
                                  device uint *packed [[buffer(22)]], Arrays arrays [[buffer(23)]],
                                  constant MPSNDArrayConvolution2DParams &c [[buffer(29)]],
                                  uint3 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_threadgroup]]) {
    const array<device void *, 2> buffers = { b0, b1 };
    _MPSKernelInOut io;
    io.buffers = buffers;
    const uint in = group.x * 2 + lane / 8, out = lane % 8 * 2, first = group.z * OUT + out;
    if (in >= c.inputChannels) return;
    const uint2 k = uint2(group.y % c.kernelWidth, group.y / c.kernelWidth);
    float2 w = 0;
    if (first < c.outputChannels) w.x = prefixSecondary_f(io, arrays, uint4(first, in, k), is.buffers);
    if (first + 1 < c.outputChannels) w.y = prefixSecondary_f(io, arrays, uint4(first + 1, in, k), is.buffers);
    const uint at = ((group.z * c.kernelWidth * c.kernelHeight + group.y) * c.inputChannels + in) * OUT + out;
    if (is.halfWeights) {
        packed[at / 2] = as_type<uint>(half2(w));
    } else {
        packed[at] = as_type<uint>(w.x);
        packed[at + 1] = as_type<uint>(w.y);
    }
}

static uint4 order(constant Variant &is, uint4 at) { return is.axis == 0 ? at : at.yzxw; }
struct Sums { float4 a, b, c, d; };
// one input channel: w points at its OUT weights
static void add(constant Variant &is, thread Sums &s, float v, constant uint4 *w) {
    if (is.halfWeights) {
        const half4 p = as_type<half4>(w[0].xy), q = as_type<half4>(w[0].zw), r = as_type<half4>(w[1].xy), t = as_type<half4>(w[1].zw);
        s.a += v * float4(p);
        s.b += v * float4(q);
        s.c += v * float4(r);
        s.d += v * float4(t);
    } else {
        s.a += v * as_type<float4>(w[0]);
        s.b += v * as_type<float4>(w[1]);
        s.c += v * as_type<float4>(w[2]);
        s.d += v * as_type<float4>(w[3]);
    }
}
static float4 source4(constant Variant &is, InOut io, Arrays arrays, uint4 at) {
    if (is.read4) return prefixPrimary_4xf(io, arrays, at, is.buffers);
    float4 v;
    for (uint i = 0; i < 4; ++i) v[i] = prefixPrimary_f(io, arrays, order(is, at + uint4(i, 0, 0, 0)), is.buffers);
    return v;
}
static void result4(constant Variant &is, InOut io, Arrays arrays, uint4 at, uint channels, float4 v) {
    if (is.write4) {
        if (at.x < channels) postfixPrimary_4xf(io, arrays, at, is.buffers, v);
    } else {
        for (uint i = 0; i < 4; ++i)
            if (at.x + i < channels) postfixPrimary_f(io, arrays, order(is, at + uint4(i, 0, 0, 0)), is.buffers, v[i]);
    }
}

// x: 16 pixels, y: block of output channels, z: image
kernel void pectin_conv2d(device void *b0 [[buffer(0)]], device void *b1 [[buffer(1)]], device void *b2 [[buffer(2)]],
                          device void *b3 [[buffer(3)]], device void *b4 [[buffer(4)]], device void *b5 [[buffer(5)]],
                          device void *b6 [[buffer(6)]], device void *b7 [[buffer(7)]],
                          constant Variant &is [[buffer(21)]],
                          constant uint4 *packed [[buffer(22)]], Arrays arrays [[buffer(23)]],
                          constant MPSNDArrayConvolution2DParams &c [[buffer(29)]],
                          uint3 group_ [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint3 group = simd_broadcast_first(group_);
    const array<device void *, 8> buffers = { b0, b1, b2, b3, b4, b5, b6, b7 };
    _MPSKernelInOut io;
    io.buffers = buffers;
    const uint row = is.halfWeights ? OUT / 8 : OUT / 4;      // an input channel's weights in 16-byte units
    const uint pixel = group.x * 16 + lane, y = pixel / c.destination.x, x = pixel - y * c.destination.x;
    const uint channels = c.inputChannels;
    const int2 corner = int2(x, y) * int2(c.strides) + c.offsets;
    constant uint4 *w = packed + group.y * c.kernelWidth * c.kernelHeight * channels * row;
    Sums s = { 0, 0, 0, 0 };
    for (uint ky = 0; ky < c.kernelHeight; ++ky)
        for (uint kx = 0; kx < c.kernelWidth; ++kx) {
            const int2 p = corner + int2(kx, ky) * int2(c.dilations);
            const bool inside = all(p >= 0) && all(p < int2(c.source));         // zeros around the image
            uint4 at = uint4(0, uint2(clamp(p, int2(0), int2(c.source) - 1)), group.z);
            for (; at.x + 8 <= channels; at.x += 8, w += 8 * row) {
                const float4 u = select(0.0f, source4(is, io, arrays, at), inside);
                const float4 v = select(0.0f, source4(is, io, arrays, at + uint4(4, 0, 0, 0)), inside);
                for (uint i = 0; i < 4; ++i) add(is, s, u[i], w + i * row);
                for (uint i = 0; i < 4; ++i) add(is, s, v[i], w + (4 + i) * row);
            }
            for (; at.x < channels; ++at.x, w += row)
                add(is, s, select(0.0f, prefixPrimary_f(io, arrays, order(is, at), is.buffers), inside), w);
        }
    if (y >= c.destination.y) return;
    const uint4 at = uint4(group.y * OUT, x, y, group.z);
    result4(is, io, arrays, at, c.outputChannels, s.a);
    result4(is, io, arrays, at + uint4(4, 0, 0, 0), c.outputChannels, s.b);
    result4(is, io, arrays, at + uint4(8, 0, 0, 0), c.outputChannels, s.c);
    result4(is, io, arrays, at + uint4(12, 0, 0, 0), c.outputChannels, s.d);
}

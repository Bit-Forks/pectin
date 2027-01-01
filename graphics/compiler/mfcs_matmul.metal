#include <metal_stdlib>
using namespace metal;
// MetalPerformanceShaders' matrix product (MatrixMultiplyNN and f16MatrixMultiplyNN: dense layers and
// 1 x 1 convolutions of MPSGraph and Core ML), D = alpha * B * A + beta * C, in the shape V3D runs well: see
// mfcs_conv2d.metal. Each of 16 threads computes OUT elements of one row of D. A comes through the
// uniform stream, put in order by pectin_matmul_pack first: block of OUT columns, row.
// mfcs.c (matmul_dispatch) decides when this can stand in for Apple's kernel.
constant uint OUT = 16;
struct MPSMatrixMulParameters {
    uint columns, rows, sum;                        // of D; rows of A = columns of B
    uint strideA, strideB, strideC, strideD;        // bytes per row
    float alpha, beta;
};

// Four elements of a row at once. Halves have to start at a multiple of 8 bytes: matmul_dispatch checks it.
static float4 read4(device const float *p) { return float4(*(device const packed_float4 *)p); }
static float4 read4(device const half *p) { return float4(*(device const half4 *)p); }
static void write4(device float *p, float4 v) { *(device packed_float4 *)p = packed_float4(v); }
static void write4(device half *p, float4 v) { *(device half4 *)p = half4(v); }

// x: four rows of A, y: block of columns
template <typename T>
kernel void matmul_pack(device const T *a [[buffer(0)]], constant MPSMatrixMulParameters &p [[buffer(4)]],
                        device float4 *packed [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_threadgroup]]) {
    const uint row = group.x * 4 + lane / 4, part = lane % 4, first = group.y * OUT + part * 4;
    if (row >= p.sum) return;
    device const T *from = a + row * (p.strideA / sizeof(T)) + first;
    float4 v = 0;
    if (first + 4 <= p.columns) v = read4(from);
    else for (uint i = 0; first + i < p.columns; ++i) v[i] = from[i];
    packed[(group.y * p.sum + row) * 4 + part] = v;
}

// x: 16 rows of D, y: block of columns
template <typename T>
kernel void matmul(device const T *b [[buffer(1)]], device const T *c [[buffer(2)]], device T *d [[buffer(3)]],
                   constant MPSMatrixMulParameters &p [[buffer(4)]], constant float4 *packed [[buffer(5)]],
                   uint2 group_ [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint2 group = simd_broadcast_first(group_);
    const uint row = min(group.x * 16 + lane, p.rows - 1), first = group.y * OUT;
    device const T *from = b + row * (p.strideB / sizeof(T));
    constant float4 *a = packed + group.y * p.sum * 4;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint k = 0;
    for (; k + 8 <= p.sum; k += 8, from += 8, a += 32) {
        const float4 u = read4(from), v = read4(from + 4);
        for (uint i = 0; i < 4; ++i) { s0 += u[i] * a[4 * i]; s1 += u[i] * a[4 * i + 1]; s2 += u[i] * a[4 * i + 2]; s3 += u[i] * a[4 * i + 3]; }
        for (uint i = 4; i < 8; ++i) { s0 += v[i - 4] * a[4 * i]; s1 += v[i - 4] * a[4 * i + 1]; s2 += v[i - 4] * a[4 * i + 2]; s3 += v[i - 4] * a[4 * i + 3]; }
    }
    for (; k < p.sum; ++k, ++from, a += 4) {
        const float u = *from;
        s0 += u * a[0]; s1 += u * a[1]; s2 += u * a[2]; s3 += u * a[3];
    }
    if (group.x * 16 + lane >= p.rows) return;
    const float4 s[4] = { s0, s1, s2, s3 };
    for (uint i = 0; i < 4; ++i) {
        const uint at = first + 4 * i;
        device T *to = d + row * (p.strideD / sizeof(T)) + at;
        device const T *add = c + row * (p.strideC / sizeof(T)) + at;
        if (at + 4 <= p.columns) {
            float4 v = s[i] * p.alpha;
            if (p.beta != 0) v += read4(add) * p.beta;
            write4(to, v);
        } else {
            for (uint j = 0; at + j < p.columns; ++j) to[j] = T(s[i][j] * p.alpha + (p.beta != 0 ? float(add[j]) * p.beta : 0.0f));
        }
    }
}

#define KERNELS(name, T)                                                                                               \
    template [[host_name("pectin_matmul_pack" name)]] kernel void matmul_pack<T>(device const T *, constant MPSMatrixMulParameters &, \
                                                                                 device float4 *, uint2, uint);        \
    template [[host_name("pectin_matmul" name)]] kernel void matmul<T>(device const T *, device const T *, device T *, \
                                                                       constant MPSMatrixMulParameters &, constant float4 *, uint2, uint);
KERNELS("", float)
KERNELS("_half", half)

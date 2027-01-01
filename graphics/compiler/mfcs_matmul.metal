#include <metal_stdlib>
using namespace metal;
// MetalPerformanceShaders' matrix product of 32-bit floats (MatrixMultiplyNN: dense layers and 1 x 1
// convolutions of MPSGraph and Core ML), D = alpha * B * A + beta * C, in the shape V3D runs well: see
// mfcs_conv2d.metal. Each of 16 threads computes OUT elements of one row of D. A comes through the
// uniform stream, put in order by pectin_matmul_pack first: block of OUT columns, row.
// mfcs.c (matmul_dispatch) decides when this can stand in for Apple's kernel.
constant uint OUT = 16;
struct MPSMatrixMulParameters {
    uint columns, rows, sum;                        // of D; rows of A = columns of B
    uint strideA, strideB, strideC, strideD;        // bytes per row
    float alpha, beta;
};

// x: four rows of A, y: block of columns
kernel void pectin_matmul_pack(device const float *a [[buffer(0)]], constant MPSMatrixMulParameters &p [[buffer(4)]],
                               device float4 *packed [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]]) {
    const uint row = group.x * 4 + lane / 4, part = lane % 4, first = group.y * OUT + part * 4;
    if (row >= p.sum) return;
    device const float *from = a + row * (p.strideA / 4) + first;
    float4 v = 0;
    if (first + 4 <= p.columns) v = float4(*(device const packed_float4 *)from);
    else for (uint i = 0; first + i < p.columns; ++i) v[i] = from[i];
    packed[(group.y * p.sum + row) * 4 + part] = v;
}

// x: 16 rows of D, y: block of columns
kernel void pectin_matmul(device const float *b [[buffer(1)]], device const float *c [[buffer(2)]], device float *d [[buffer(3)]],
                          constant MPSMatrixMulParameters &p [[buffer(4)]], constant float4 *packed [[buffer(5)]],
                          uint2 group_ [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint2 group = simd_broadcast_first(group_);
    const uint row = min(group.x * 16 + lane, p.rows - 1), first = group.y * OUT;
    device const float *from = b + row * (p.strideB / 4);
    constant float4 *a = packed + group.y * p.sum * 4;
    float4 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint k = 0;
    for (; k + 8 <= p.sum; k += 8, from += 8, a += 32) {
        const float4 u = float4(*(device const packed_float4 *)from), v = float4(*(device const packed_float4 *)(from + 4));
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
        device float *to = d + row * (p.strideD / 4) + at;
        device const float *add = c + row * (p.strideC / 4) + at;
        if (at + 4 <= p.columns) {
            float4 v = s[i] * p.alpha;
            if (p.beta != 0) v += float4(*(device const packed_float4 *)add) * p.beta;
            *(device packed_float4 *)to = packed_float4(v);
        } else {
            for (uint j = 0; at + j < p.columns; ++j) to[j] = s[i][j] * p.alpha + (p.beta != 0 ? add[j] * p.beta : 0.0f);
        }
    }
}

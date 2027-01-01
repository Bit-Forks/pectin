// Compute kernels against the same code on the CPU, where Pectin's compiler takes short cuts on V3D: dispatchThreads
// with grids that cut the last groups (whole groups run without a test against the grid), comparisons joined by && and
// || (one flag for all of them), loops that end with a break (one jump instead of two), and loops that only some of 16
// threads run, but all of them in the same way. Some of these start after the last thread left the loop around them.
// Passes on an Apple GPU. No screen required.
// clang -O2 -fobjc-arc -framework Metal -framework Foundation compute_shapes.m -o compute_shapes
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
typedef uint32_t uint;

enum { THREADS = 65536, GUARD = 4096 };                   // GUARD: words behind the grid that must stay 0

// Both bodies run on the GPU and here. i and u are four integers, signed and unsigned, f four floats, limit 8 numbers
// that are the same for all threads. The result is in r and s.
#define COMPARISONS \
    if (i[0] < i[1] && i[2] >= i[3]) r |= 1; \
    if (u[0] < u[1] || u[2] > u[3]) r |= 2; \
    if (f[0] < f[1] && f[2] >= f[3]) r |= 4; \
    if (f[0] == f[1] || f[2] != f[3]) r |= 8; \
    if (f[1] <= f[2] || i[0] == i[3] || u[1] <= u[2]) r |= 16; \
    if (f[3] != f[0] && i[1] != i[2] && u[3] >= u[0]) r |= 32; \
    if (i[0] <= i[1] && u[1] < u[2] && f[2] > f[3] && f[0] != f[3]) r |= 64; \
    if (i[3] > i[1] || u[0] == u[2] || f[2] < f[0] || f[1] >= f[3]) r |= 128; \
    if ((f[0] < f[2] && i[1] >= i[0]) || u[3] != u[1]) r |= 256; \
    if ((u[2] >= u[3] || f[1] > f[0]) && i[2] < i[0]) r |= 512; \
    s += i[0] >= 0 && i[1] >= 0 && i[0] < limit[6] && i[1] < limit[7] ? 3 : 5; \
    s += f[0] > f[1] || f[1] > f[2] || f[2] > f[3] ? 16 : 32; \
    s += !(f[0] >= f[1] && f[2] <= f[3]) ? 64 : 128;

#define LOOPS \
    for (int y = -limit[0]; y <= limit[0]; ++y) \
        for (int x = -limit[1]; x <= limit[1]; ++x) { r += u[0] * x + y * u[1]; s ^= r * 31; } \
    for (int k = 0; k < limit[2]; ++k) { r = r * 3 + k; if (k == limit[3]) break; s += r; } \
    { int k = 0; uint t = u[0]; do { t = t * 5 + k; k += 2; } while (k < limit[4]); r ^= t; } \
    { uint a = 1, b = 2; for (int k = 0; k < limit[5]; ++k) { uint t = a; a = b + k; b = t; } s += a * 7 + b; } \
    for (int k = 0; k < (i[1] & 7); ++k) { \
        for (int j = 0; j < limit[1]; ++j) r = (r ^ (r >> 3)) + j * k + u[2]; \
        if ((r & 15) == 3) break; \
    } \
    for (int k = 0; k < limit[2]; ++k) { \
        if (k == limit[3] - 1) continue; \
        s = s * 9 + k; \
        for (int j = k; j < limit[2]; ++j) { s ^= j; if (j == limit[1]) break; } \
    }

#define EARLY_RETURN \
    if (i[2] > 0) { \
        if (i[3] != 1) { \
            LOOPS \
            for (int k = 0; k < (i[1] & 7) + 1; ++k) { \
                if (limit[3] == 3) { \
                    r += k; \
                    for (int j = 0; j < limit[2]; ++j) { \
                        s = s * 3 + j; \
                        if (j == limit[1]) break; \
                        if (limit[0] == 1) continue; \
                        s ^= 7; \
                    } \
                } else r ^= 5 * k; \
                if (limit[4] > 4) { if (k == 2) continue; r = r * 7 + 1; } \
                if (limit[5] == 5) { s += k; if (k > limit[0]) break; } \
                if (limit[0] == 2) break; \
                r += s; \
            } \
            for (int k = 0; k < limit[2]; ++k) { \
                if ((i[0] & 1) == (k & 1)) s = s * 5 + k; \
                if (k == limit[3]) break; \
                if ((r & 7) < 4) for (int j = 0; j < limit[1]; ++j) r = r * 3 + j; \
            } \
            for (int k = 0; k < 9; ++k) { \
                for (int j = 0; j < limit[1]; ++j) r = r * 3 + j; \
                if (k == (i[1] & 7)) break; \
                for (int j = 0; j < limit[2]; ++j) { s = s * 5 + r; if (j == limit[3]) { r += s; break; } } \
            } \
        } else s = 9; \
        r += 3; \
    } else { \
        for (int k = 0; k < limit[2]; ++k) { r = r * 3 + u[0] + k; if (k == limit[1]) break; } \
        if (limit[0] == 1) s = r * 3; else s = r + 1; \
    }

#define TEXT2(...) #__VA_ARGS__
#define TEXT(...) TEXT2(__VA_ARGS__)
static NSString *const kSource =
    @"#include <metal_stdlib>\nusing namespace metal;\n"
     "#define BODY(name, ...) kernel void name(device uint2 *out [[buffer(0)]], constant int *limit [[buffer(1)]],\\\n"
     " device const int4 *ints [[buffer(2)]], device const float4 *floats [[buffer(3)]],\\\n"
     " uint at [[thread_position_in_grid]]) {\\\n"
     " const int4 i = ints[at]; const uint4 u = uint4(i); const float4 f = floats[at]; uint r = 0, s = 0;\\\n"
     " __VA_ARGS__ out[at] = uint2(r, s); }\n"
     "BODY(comparisons, " TEXT(COMPARISONS) ")\nBODY(loops, " TEXT(LOOPS) ")\nBODY(early_return, " TEXT(EARLY_RETURN) ")\n"
     // adds 1 to the thread's own word, and more if its positions don't agree
     "kernel void grid(device atomic_uint *out [[buffer(0)]], constant uint3 *sizes [[buffer(1)]],"
     " uint3 at [[thread_position_in_grid]], uint3 group [[threadgroup_position_in_grid]],"
     " uint3 inside [[thread_position_in_threadgroup]]) {"
     " const uint3 n = sizes[0], size = sizes[1];"
     " const uint v = 1 + (any(at != group * size + inside) ? 1000 : 0) + (any(at >= n) ? 100000 : 0);"
     " atomic_fetch_add_explicit(out + (at.z * n.y + at.y) * n.x + at.x, v, memory_order_relaxed); }\n";

static id<MTLCommandQueue> gQueue;
static id<MTLLibrary> gLibrary;

static bool dispatch(NSString *name, NSArray<id<MTLBuffer>> *buffers, const void *bytes, MTLSize grid, MTLSize group) {
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline =
        [gQueue.device newComputePipelineStateWithFunction:[gLibrary newFunctionWithName:name] error:&error];
    id<MTLCommandBuffer> commands = [gQueue commandBuffer];
    if (pipeline) {
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBytes:bytes length:32 atIndex:1];
        for (NSUInteger i = 0; i < buffers.count; i++)
            [encoder setBuffer:buffers[i] offset:0 atIndex:i ? i + 1 : 0];
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        error = commands.error;
    }
    if (error)
        printf("%s: %s\n", name.UTF8String, error.description.UTF8String);
    return !error;
}

static int grids(void) {
    static const uint kGrids[][3] = {{1, 1, 1}, {17, 5, 1}, {64, 64, 1}, {100, 100, 1}, {129, 65, 1}, {1000, 777, 1},
                                     {257, 3, 9}, {4097, 1, 1}, {65, 65, 65}, {1, 5000, 1}, {300, 1, 40}};
    static const uint kGroups[][3] = {{16, 16, 1}, {8, 8, 1}, {64, 4, 1}, {32, 1, 1}, {1, 1, 1}, {5, 7, 3}, {256, 1, 1}, {4, 4, 4}};
    int failed = 0;
    for (unsigned t = 0; t < sizeof(kGrids) / sizeof(kGrids[0]) * 8; t++)
        @autoreleasepool {
            const uint *g = kGrids[t / 8], *s = kGroups[t % 8], sizes[8] = {g[0], g[1], g[2], 0, s[0], s[1], s[2], 0};
            const size_t n = (size_t)g[0] * g[1] * g[2];
            id<MTLBuffer> out = [gQueue.device newBufferWithLength:(n + GUARD) * 4 options:0];
            size_t wrong = !dispatch(@"grid", @[ out ], sizes, MTLSizeMake(g[0], g[1], g[2]), MTLSizeMake(s[0], s[1], s[2]));
            for (size_t i = 0; i < n + GUARD; i++)
                wrong += ((const uint *)out.contents)[i] != (i < n);
            if (wrong)
                printf("FAIL grid %ux%ux%u in groups of %ux%ux%u: %zu wrong\n", g[0], g[1], g[2], s[0], s[1], s[2], wrong);
            failed += wrong != 0;
        }
    return failed;
}

static void on_cpu(int body, const int *i, const float *f, const int *limit, uint *out) {
    const uint u[4] = {i[0], i[1], i[2], i[3]};
    uint r = 0, s = 0;
    if (body == 0) {
        COMPARISONS
    } else if (body == 1) {
        LOOPS
    } else {
        EARLY_RETURN
    }
    out[0] = r, out[1] = s;
}

static int bodies(void) {
    static NSString *const kNames[] = {@"comparisons", @"loops", @"early_return"};
    static const int kLimits[][8] = {{1, 2, 7, 3, 9, 5, 1, 2}, {0}, {2, 1, 1, 0, 1, 1, 2, 2}, {3, 3, 12, 20, 16, 8, 2, 1},
                                     {0, 4, 5, 4, 3, 2, 1, 1}, {1, 0, 2, 1, 40, 3, 0, 2}};
    id<MTLBuffer> ints = [gQueue.device newBufferWithLength:THREADS * 16 options:0];
    id<MTLBuffer> floats = [gQueue.device newBufferWithLength:THREADS * 16 options:0];
    int *i = ints.contents, failed = 0;
    float *f = floats.contents;
    for (int n = 0; n < THREADS * 4; n++) {               // small numbers, so that many are equal, and the special ones
        i[n] = rand() % 50 ? rand() % 5 - 2 : rand() % 2 ? INT32_MAX : INT32_MIN;
        f[n] = rand() % 40 ? rand() % 5 - 2 : rand() % 2 ? NAN : -0.f;
    }
    for (int t = 0; t < 18; t++)
        @autoreleasepool {
            const int *limit = kLimits[t / 3];
            id<MTLBuffer> out = [gQueue.device newBufferWithLength:THREADS * 8 options:0];
            int wrong = !dispatch(kNames[t % 3], @[ out, ints, floats ], limit,
                                  MTLSizeMake(THREADS, 1, 1), MTLSizeMake(64, 1, 1));
            for (int n = 0; n < THREADS; n++) {
                uint want[2];
                on_cpu(t % 3, i + 4 * n, f + 4 * n, limit, want);
                wrong += memcmp(want, (const uint *)out.contents + 2 * n, sizeof(want)) != 0;
            }
            if (wrong)
                printf("FAIL %s %d: %d of %d wrong\n", kNames[t % 3].UTF8String, t / 3, wrong, THREADS);
            failed += wrong != 0;
        }
    return failed;
}

int main(void) {
    @autoreleasepool {
        NSError *error = nil;
        gQueue = [MTLCreateSystemDefaultDevice() newCommandQueue];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;               // comparisons with NaN as in C
        gLibrary = [gQueue.device newLibraryWithSource:kSource options:options error:&error];
        if (!gLibrary) {
            printf("%s\n", error.description.UTF8String);
            return 1;
        }
        const int failed = grids() + bodies();
        printf("%s: %d of 106 cases wrong\n", failed ? "FAIL" : "PASS", failed);
        return failed != 0;
    }
}

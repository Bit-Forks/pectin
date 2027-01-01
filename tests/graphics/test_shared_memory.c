// A kernel with shared memory keeps four threads, whatever the driver adds to clear that memory.
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "broadcom/compiler/v3d_compiler.h"
#include "nir_options.h"
#include "mfv3d.h"
#include "mfv3d_offline.h"

static bool check(struct mf_device *d, unsigned x, unsigned y, unsigned bytes)
{
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &pectin_v3d71_options, "shared_memory");
    b.shader->info.workgroup_size[0] = x;
    b.shader->info.workgroup_size[1] = y;
    b.shader->info.workgroup_size[2] = 1;
    b.shader->info.shared_size = bytes;
    b.shader->info.shared_memory_explicit_layout = true;
    nir_def *at = nir_ishl_imm(&b, nir_load_local_invocation_index(&b), 2);
    nir_store_shared(&b, nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, 0), at, .align_mul = 4), at, .write_mask = 1, .align_mul = 4);
    nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP, NIR_MEMORY_ACQ_REL, nir_var_mem_shared);
    nir_def *other = nir_ixor(&b, at, nir_imm_int(&b, 4));
    nir_store_ssbo(&b, nir_load_shared(&b, 1, 32, other, .align_mul = 4), nir_imm_int(&b, 1), at,
                   .write_mask = 1, .align_mul = 4);
    struct mf_compute_pipeline pipeline;
    if (!mf_compute_compile(d, b.shader, 0, &pipeline, stderr)) return false;
    const unsigned threads = pipeline.cs.prog_data->threads, size = pipeline.shared_size;
    mf_compute_destroy(d, &pipeline);
    if (threads == 4 && size >= bytes && size % 16 == 0) return true;
    fprintf(stderr, "%ux%u with %u bytes: %u threads, %u bytes\n", x, y, bytes, threads, size);
    return false;
}

int main(void)
{
    struct mf_offline gpu;
    struct mf_device d;
    glsl_type_singleton_init_or_ref();
    mf_offline_init(&gpu);
    if (!mf_device_init(&d, &mf_offline_ops, &gpu)) return 1;
    // The clearing is a loop, one store behind a condition, and one that every thread makes.
    const bool ok = check(&d, 32, 4, 8192) & check(&d, 1, 256, 1664) & check(&d, 1, 256, 1028) & check(&d, 16, 1, 128);
    mf_device_finish(&d);
    glsl_type_singleton_decref();
    if (!ok) return 1;
    puts("PASS kernels with shared memory keep four threads");
    return 0;
}

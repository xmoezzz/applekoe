#ifndef APPLEKOE_AMX_SHIM_H
#define APPLEKOE_AMX_SHIM_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void applekoe_amx_f32_gemm_prepacked_a(
    const float* a_packed,
    const float* b_row_major,
    float* c_row_major,
    size_t m,
    size_t n,
    size_t k,
    size_t b_row_stride,
    size_t c_row_stride
);

#ifdef __cplusplus
}
#endif

#endif

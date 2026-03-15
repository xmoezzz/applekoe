#include "amx_shim.h"

#if defined(__aarch64__) && defined(__APPLE__)

#include "amx_aarch64.h"

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__clang__)
#define APPLE_DSP_ALIGN64 __attribute__((aligned(64)))
#else
#define APPLE_DSP_ALIGN64
#endif

#define APPLE_DSP_AMX_PTR_MASK ((1ULL << 56) - 1ULL)
#define APPLE_DSP_AMX_MATFP_LANE_F32 (4ULL << 42)

#define APPLE_DSP_TILE_M 16u
#define APPLE_DSP_TILE_N 16u
#define APPLE_DSP_ROW_TILE_COUNT 2u
#define APPLE_DSP_COL_TILE_COUNT 2u
#define APPLE_DSP_KPAIR_UNROLL 2u
#define APPLE_DSP_TILE_COUNT (APPLE_DSP_ROW_TILE_COUNT * APPLE_DSP_COL_TILE_COUNT)

static inline uint64_t apple_dsp_amx_xy_mem_operand(const void* ptr, unsigned reg_index) {
    return (((uint64_t)reg_index) << 56) | (((uint64_t)(uintptr_t)ptr) & APPLE_DSP_AMX_PTR_MASK);
}

static inline uint64_t apple_dsp_amx_z_mem_operand(const void* ptr, unsigned z_row) {
    return (((uint64_t)z_row) << 56) | (((uint64_t)(uintptr_t)ptr) & APPLE_DSP_AMX_PTR_MASK);
}

static inline uint64_t apple_dsp_amx_matfp_operand(unsigned z_tile, unsigned x_reg, unsigned y_reg) {
    return APPLE_DSP_AMX_MATFP_LANE_F32
        | (((uint64_t)z_tile) << 20)
        | (((uint64_t)(x_reg * 64u)) << 10)
        | ((uint64_t)(y_reg * 64u));
}

static inline void apple_dsp_amx_zero_tile_rows(const float* zero_row, unsigned tile_base) {
    for (unsigned row = 0; row < APPLE_DSP_TILE_M; ++row) {
        APPLE_DSP_AMX_LDZ(apple_dsp_amx_z_mem_operand(zero_row, tile_base + row * 4u));
    }
}

static inline void apple_dsp_amx_store_tile_rows(float* dst, size_t dst_stride, unsigned tile_base, size_t rows, size_t cols) {
    APPLE_DSP_ALIGN64 float tmp_tile[APPLE_DSP_TILE_M * APPLE_DSP_TILE_N];
    for (unsigned row = 0; row < APPLE_DSP_TILE_M; ++row) {
        APPLE_DSP_AMX_STZ(apple_dsp_amx_z_mem_operand(tmp_tile + row * APPLE_DSP_TILE_N, tile_base + row * 4u));
    }
    for (size_t row = 0; row < rows; ++row) {
        memcpy(dst + row * dst_stride, tmp_tile + row * APPLE_DSP_TILE_N, cols * sizeof(float));
    }
}

static inline void apple_dsp_amx_load_x_reg(
    const float* ptr,
    size_t cols,
    unsigned x_reg,
    float tail_storage[APPLE_DSP_TILE_N]
) {
    if (cols == APPLE_DSP_TILE_N) {
        APPLE_DSP_AMX_LDX(apple_dsp_amx_xy_mem_operand(ptr, x_reg));
    } else {
        memset(tail_storage, 0, APPLE_DSP_TILE_N * sizeof(float));
        if (cols > 0) {
            memcpy(tail_storage, ptr, cols * sizeof(float));
        }
        APPLE_DSP_AMX_LDX(apple_dsp_amx_xy_mem_operand(tail_storage, x_reg));
    }
}

static inline void apple_dsp_amx_load_y_reg(const float* ptr, unsigned y_reg) {
    APPLE_DSP_AMX_LDY(apple_dsp_amx_xy_mem_operand(ptr, y_reg));
}

typedef struct apple_dsp_kpair_desc {
    unsigned x_base;
    unsigned y_base;
    size_t valid_slices;
} apple_dsp_kpair_desc;

static inline apple_dsp_kpair_desc apple_dsp_amx_preload_kpair(
    unsigned bank_index,
    size_t kk,
    size_t k,
    const float* a_tile0,
    const float* a_tile1,
    const float* b_row_major,
    size_t b_row_stride,
    size_t col_base0,
    size_t cols0,
    size_t col_base1,
    size_t cols1,
    const float* zero_row,
    float x_tail[2][4][APPLE_DSP_TILE_N]
) {
    apple_dsp_kpair_desc desc;
    desc.x_base = bank_index == 0u ? 0u : 4u;
    desc.y_base = bank_index == 0u ? 0u : 4u;
    desc.valid_slices = 0u;

    if (kk >= k) {
        return desc;
    }

    const size_t kk0 = kk;
    const size_t kk1 = kk + 1u;

    apple_dsp_amx_load_y_reg(a_tile0 + kk0 * APPLE_DSP_TILE_M, desc.y_base + 0u);
    apple_dsp_amx_load_y_reg(a_tile1 != NULL ? (a_tile1 + kk0 * APPLE_DSP_TILE_M) : zero_row, desc.y_base + 1u);
    apple_dsp_amx_load_x_reg(
        b_row_major + kk0 * b_row_stride + col_base0,
        cols0,
        desc.x_base + 0u,
        x_tail[bank_index][0]
    );
    apple_dsp_amx_load_x_reg(
        b_row_major + kk0 * b_row_stride + col_base1,
        cols1,
        desc.x_base + 1u,
        x_tail[bank_index][1]
    );
    desc.valid_slices = 1u;

    if (kk1 < k) {
        apple_dsp_amx_load_y_reg(a_tile0 + kk1 * APPLE_DSP_TILE_M, desc.y_base + 2u);
        apple_dsp_amx_load_y_reg(a_tile1 != NULL ? (a_tile1 + kk1 * APPLE_DSP_TILE_M) : zero_row, desc.y_base + 3u);
        apple_dsp_amx_load_x_reg(
            b_row_major + kk1 * b_row_stride + col_base0,
            cols0,
            desc.x_base + 2u,
            x_tail[bank_index][2]
        );
        apple_dsp_amx_load_x_reg(
            b_row_major + kk1 * b_row_stride + col_base1,
            cols1,
            desc.x_base + 3u,
            x_tail[bank_index][3]
        );
        desc.valid_slices = 2u;
    }

    return desc;
}

static inline void apple_dsp_amx_compute_kpair(
    apple_dsp_kpair_desc desc,
    int has_second_row_tile,
    int has_second_col_tile
) {
    if (desc.valid_slices >= 1u) {
        APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(0u, desc.x_base + 0u, desc.y_base + 0u));
        if (has_second_col_tile) {
            APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(1u, desc.x_base + 1u, desc.y_base + 0u));
        }
        if (has_second_row_tile) {
            APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(2u, desc.x_base + 0u, desc.y_base + 1u));
            if (has_second_col_tile) {
                APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(3u, desc.x_base + 1u, desc.y_base + 1u));
            }
        }
    }

    if (desc.valid_slices >= 2u) {
        APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(0u, desc.x_base + 2u, desc.y_base + 2u));
        if (has_second_col_tile) {
            APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(1u, desc.x_base + 3u, desc.y_base + 2u));
        }
        if (has_second_row_tile) {
            APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(2u, desc.x_base + 2u, desc.y_base + 3u));
            if (has_second_col_tile) {
                APPLE_DSP_AMX_MATFP(apple_dsp_amx_matfp_operand(3u, desc.x_base + 3u, desc.y_base + 3u));
            }
        }
    }
}

void applekoe_amx_f32_gemm_prepacked_a(
    const float* a_packed,
    const float* b_row_major,
    float* c_row_major,
    size_t m,
    size_t n,
    size_t k,
    size_t b_row_stride,
    size_t c_row_stride
) {
    assert(a_packed != NULL);
    assert(b_row_major != NULL);
    assert(c_row_major != NULL);
    assert(m > 0);
    assert(n > 0);
    assert(k > 0);
    assert(b_row_stride >= n);
    assert(c_row_stride >= n);

    APPLE_DSP_ALIGN64 float zero_row[APPLE_DSP_TILE_N] = {0};
    APPLE_DSP_ALIGN64 float x_tail[2][4][APPLE_DSP_TILE_N];

    const size_t m_tiles = (m + APPLE_DSP_TILE_M - 1u) / APPLE_DSP_TILE_M;
    const size_t n_tiles = (n + APPLE_DSP_TILE_N - 1u) / APPLE_DSP_TILE_N;

    APPLE_DSP_AMX_SET();

    for (size_t mt = 0; mt < m_tiles; mt += APPLE_DSP_ROW_TILE_COUNT) {
        const size_t row_base0 = mt * APPLE_DSP_TILE_M;
        const size_t row_base1 = (mt + 1u) * APPLE_DSP_TILE_M;
        const size_t rows0 = (m - row_base0) < APPLE_DSP_TILE_M ? (m - row_base0) : APPLE_DSP_TILE_M;
        const size_t rows1 = (mt + 1u) < m_tiles ? ((m - row_base1) < APPLE_DSP_TILE_M ? (m - row_base1) : APPLE_DSP_TILE_M) : 0u;
        const int has_second_row_tile = rows1 > 0u;
        const float* a_tile0 = a_packed + mt * k * APPLE_DSP_TILE_M;
        const float* a_tile1 = has_second_row_tile ? (a_packed + (mt + 1u) * k * APPLE_DSP_TILE_M) : NULL;

        for (size_t nt = 0; nt < n_tiles; nt += APPLE_DSP_COL_TILE_COUNT) {
            const size_t col_base0 = nt * APPLE_DSP_TILE_N;
            const size_t col_base1 = (nt + 1u) * APPLE_DSP_TILE_N;
            const size_t cols0 = (n - col_base0) < APPLE_DSP_TILE_N ? (n - col_base0) : APPLE_DSP_TILE_N;
            const size_t cols1 = (nt + 1u) < n_tiles ? ((n - col_base1) < APPLE_DSP_TILE_N ? (n - col_base1) : APPLE_DSP_TILE_N) : 0u;
            const int has_second_col_tile = cols1 > 0u;

            for (unsigned tile = 0; tile < APPLE_DSP_TILE_COUNT; ++tile) {
                apple_dsp_amx_zero_tile_rows(zero_row, tile);
            }

            size_t kk = 0u;
            apple_dsp_kpair_desc bank0 = apple_dsp_amx_preload_kpair(
                0u,
                kk,
                k,
                a_tile0,
                a_tile1,
                b_row_major,
                b_row_stride,
                col_base0,
                cols0,
                col_base1,
                cols1,
                zero_row,
                x_tail
            );
            kk += APPLE_DSP_KPAIR_UNROLL;

            while (bank0.valid_slices != 0u) {
                apple_dsp_kpair_desc bank1 = apple_dsp_amx_preload_kpair(
                    1u,
                    kk,
                    k,
                    a_tile0,
                    a_tile1,
                    b_row_major,
                    b_row_stride,
                    col_base0,
                    cols0,
                    col_base1,
                    cols1,
                    zero_row,
                    x_tail
                );
                kk += APPLE_DSP_KPAIR_UNROLL;

                apple_dsp_amx_compute_kpair(bank0, has_second_row_tile, has_second_col_tile);
                if (bank1.valid_slices == 0u) {
                    break;
                }

                bank0 = apple_dsp_amx_preload_kpair(
                    0u,
                    kk,
                    k,
                    a_tile0,
                    a_tile1,
                    b_row_major,
                    b_row_stride,
                    col_base0,
                    cols0,
                    col_base1,
                    cols1,
                    zero_row,
                    x_tail
                );
                kk += APPLE_DSP_KPAIR_UNROLL;

                apple_dsp_amx_compute_kpair(bank1, has_second_row_tile, has_second_col_tile);
            }

            apple_dsp_amx_store_tile_rows(
                c_row_major + row_base0 * c_row_stride + col_base0,
                c_row_stride,
                0u,
                rows0,
                cols0
            );
            if (has_second_col_tile) {
                apple_dsp_amx_store_tile_rows(
                    c_row_major + row_base0 * c_row_stride + col_base1,
                    c_row_stride,
                    1u,
                    rows0,
                    cols1
                );
            }
            if (has_second_row_tile) {
                apple_dsp_amx_store_tile_rows(
                    c_row_major + row_base1 * c_row_stride + col_base0,
                    c_row_stride,
                    2u,
                    rows1,
                    cols0
                );
                if (has_second_col_tile) {
                    apple_dsp_amx_store_tile_rows(
                        c_row_major + row_base1 * c_row_stride + col_base1,
                        c_row_stride,
                        3u,
                        rows1,
                        cols1
                    );
                }
            }
        }
    }

    APPLE_DSP_AMX_CLR();
}

#else

void applekoe_amx_f32_gemm_prepacked_a(
    const float* a_packed,
    const float* b_row_major,
    float* c_row_major,
    size_t m,
    size_t n,
    size_t k,
    size_t b_row_stride,
    size_t c_row_stride
) {
    (void)a_packed;
    (void)b_row_major;
    (void)c_row_major;
    (void)m;
    (void)n;
    (void)k;
    (void)b_row_stride;
    (void)c_row_stride;
    __builtin_trap();
}

#endif

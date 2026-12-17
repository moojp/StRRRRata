// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_mmvq.cu - RDNA3/RDNA3.5 (gfx1100..gfx1151) Wave32 multi-column decode GEMV & T=8..16 WMMA verify:
//   - rdna_q6k_kernel<NC>: Q6_K x q8_1 decode GEMV (one Wave32 per row, DPP reduction, NC=1..8, sliced for 9..16)
//   - rdna_kq_kernel<FMT, NC>: Q4_K (12), Q5_K (13), IQ4_XS (23), IQ3_S (21) using strata-quant-common.h iq3s_grid
//   - rdna_q80_wmma_t8_kernel: T=8..16 Q8_0 x q8_1 direct Wave32 INT8 WMMA (__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32)
// Enabled via STRATA_RDNA_Q6K=1 or STRATA_HIP_FAST_DEC=1 on gfx1100..gfx1151 (zero rocWMMA dependency).
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4.hpp"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"
#include "strata/quant/dequant.hpp"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#include "strata/kernels/hip_unsloth_dp4a.hpp"
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2, float* y2, int n_out2);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2, float* y2, int n_out2);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q6k_f32_mmv(const void* w, const float* x_f32, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_bc4_supported();
bool rdna_bc4_pack_enabled();
int  rdna_bc4_min_n();
bool rdna_bc4_pack_from_gguf(int ggml_type, const void* dev_weights, const void* host_gguf_data,
                             int n_in, int n_out, const char* name);
void rdna_bc4_unpack(const void* dev_weights);
void rdna_bc4_unpack_all();
bool rdna_bc4_q81_mmvq(const void* dev_weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream);
bool rdna_bc4_f32_mmv(const void* bc4_w, const float* row_scales, const float* x_f32, float* y,
                      int n_in, int n_out, int ncols, void* stream);
bool rdna_bc4_f16_mmv(const void* bc4_w, const float* row_scales, const void* x_f16, float* y,
                      int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

struct Q81 {
    half2 ds;
    int8_t qs[32];
};
struct Q80 {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36 && sizeof(Q80) == 34);

constexpr int QK = 256;
constexpr int BB_Q6K = 210;

__device__ __forceinline__ float wsum32(float v) {
#define STRATA_DPP6(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, false))
    v += STRATA_DPP6(v, 0x161);
    v += STRATA_DPP6(v, 0x162);
    v += STRATA_DPP6(v, 0x164);
    v += STRATA_DPP6(v, 0x168);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
#undef STRATA_DPP6
    return v;
}

__device__ __forceinline__ uint32_t ld32u(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ int dot4_s8(int w, int a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    return __builtin_amdgcn_sdot4(w, a, acc, false);
#endif
}

__device__ __forceinline__ int dot2(int w0, int w1, const int* q, int acc) {
    acc = dot4_s8(w0, q[0], acc);
    return dot4_s8(w1, q[1], acc);
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) rdna_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const int w0 = (int) ((((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int w1 = (int) ((((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const float ds = d * (float) sc;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + xb;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
            int s = dot4_s8(w0, q[0], 0);
            s = dot4_s8(w1, q[1], s);
            acc[c] = fmaf(ds * __low2float(xb8->ds), (float) s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int NC, int UNR = (NC <= 2 ? 5 : NC <= 4 ? 3 : 2)>
__global__ void __launch_bounds__(256) rdna_q6k_f32_kernel(const uint8_t* __restrict__ w, const float* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nsb = n_in / QK;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_Q6K;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_Q6K;
        const uint32_t l0 = ld32u(b + ql_off), l1 = ld32u(b + ql_off + 4);
        const uint32_t h0 = ld32u(b + qh_off), h1 = ld32u(b + qh_off + 4);
        const int sc = (int) (int8_t) b[sc_off];
        const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const uint32_t w0 = (((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        const uint32_t w1 = (((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        const float ds = d * (float) sc;
        const float fw0 = (float) (int8_t) (w0 & 0xFFu);
        const float fw1 = (float) (int8_t) ((w0 >> 8) & 0xFFu);
        const float fw2 = (float) (int8_t) ((w0 >> 16) & 0xFFu);
        const float fw3 = (float) (int8_t) ((w0 >> 24) & 0xFFu);
        const float fw4 = (float) (int8_t) (w1 & 0xFFu);
        const float fw5 = (float) (int8_t) ((w1 >> 8) & 0xFFu);
        const float fw6 = (float) (int8_t) ((w1 >> 16) & 0xFFu);
        const float fw7 = (float) (int8_t) ((w1 >> 24) & 0xFFu);
        const int xoff = sb * 256 + xb * 32 + l;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float* xp = x + (size_t) c * n_in + xoff;
            const float4 v0 = *reinterpret_cast<const float4*>(xp);
            const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
            float s = fmaf(fw0, v0.x, fmaf(fw1, v0.y, fmaf(fw2, v0.z, fw3 * v0.w)));
            s = fmaf(fw4, v1.x, fmaf(fw5, v1.y, fmaf(fw6, v1.z, fmaf(fw7, v1.w, s))));
            acc[c] = fmaf(ds, s, acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

__device__ __forceinline__ uint32_t iq4_lut4(uint32_t idx) {
    const uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(t1, t0, sel), hi = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t msk = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (lo & ~msk) | (hi & msk);
}

__device__ __forceinline__ int neg_by_signbits4(uint32_t g, uint32_t mask4) {
    // mask4 bits 0..3 negate bytes 0..3 of g (each byte in g is small positive magnitude 1..15)
    const uint32_t m0 = (mask4 & 1u) ? 0x000000FFu : 0u;
    const uint32_t m1 = (mask4 & 2u) ? 0x0000FF00u : 0u;
    const uint32_t m2 = (mask4 & 4u) ? 0x00FF0000u : 0u;
    const uint32_t m3 = (mask4 & 8u) ? 0xFF000000u : 0u;
    const uint32_t sg = m0 | m1 | m2 | m3;
    // two's complement per byte without cross-byte borrow (no byte is 0x80)
    const uint32_t a = g ^ sg;
    const uint32_t b = (sg & 0x01010101u);
    return (int) (a + b);
}

template <int FMT> struct KFmt;
template <> struct KFmt<12> { static constexpr int B = 144; };
template <> struct KFmt<13> { static constexpr int B = 176; };
template <> struct KFmt<23> { static constexpr int B = 136; };
template <> struct KFmt<21> { static constexpr int B = 110; };

template <int FMT, int NC, int UNR = (FMT == 21 ? 2 : (NC <= 2 ? 5 : NC <= 4 ? 3 : 2))>
__global__ void __launch_bounds__(256) rdna_kq_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                                                      float* __restrict__ y, int n_in, int n_out,
                                                      const uint8_t* __restrict__ w2, float* __restrict__ y2, int n_out2) {
    constexpr int BB_ = KFmt<FMT>::B;
    const int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    __shared__ uint32_t s_grid[FMT == 21 ? 512 : 1];
    if constexpr (FMT == 21) {
        for (int i = threadIdx.x; i < 512; i += blockDim.x) s_grid[i] = iq3s_grid[i];
        __syncthreads();
    }
    if (w2 != nullptr && row >= n_out) {
        row -= n_out;
        w = w2;
        y = y2;
        n_out = n_out2;
    }
    if (row >= n_out) return;
    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + (size_t) row * nsb * BB_;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + (size_t) sb * BB_;
        int w0, w1;
        float f1, f2 = 0.0f;
        if constexpr (FMT == 21) {
            const int l = lane & 3;
            const uint8_t* qs = b + 2 + 8 * j + 2 * l;
            const int qh = b[66 + j];
            const uint32_t sg = b[74 + 4 * j + l];
            const uint32_t g1 = s_grid[qs[0] | ((qh << (8 - 2 * l)) & 0x100)];
            const uint32_t g2 = s_grid[qs[1] | ((qh << (7 - 2 * l)) & 0x100)];
            w0 = neg_by_signbits4(g1, sg & 0x0Fu);
            w1 = neg_by_signbits4(g2, (sg >> 4) & 0x0Fu);
            const int sc = (b[106 + j / 2] >> (4 * (j & 1))) & 0x0f;
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (1 + 2 * sc);
        } else if constexpr (FMT == 23) {
            const int hl = l0 >= 16 ? 4 : 0;
            const uint32_t q0 = ld32u(b + 8 + 16 * j + (l0 & 15)), q1 = ld32u(b + 8 + 16 * j + (l0 & 15) + 4);
            w0 = (int) iq4_lut4((q0 >> hl) & 0x0f0f0f0fu);
            w1 = (int) iq4_lut4((q1 >> hl) & 0x0f0f0f0fu);
            const uint16_t sh = *reinterpret_cast<const uint16_t*>(b + 2);
            const int ls = ((b[4 + j / 2] >> (4 * (j & 1))) & 0xf) | (((sh >> (2 * j)) & 3) << 4);
            f1 = __half2float(*reinterpret_cast<const __half*>(b)) * (float) (ls - 32);
        } else {
            const int qo = (FMT == 12 ? 16 : 48) + (j >> 1) * 32 + l0, ns = 4 * (j & 1);
            uint32_t v0 = (ld32u(b + qo) >> ns) & 0x0f0f0f0fu, v1 = (ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
            if constexpr (FMT == 13) {
                v0 |= ((ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
                v1 |= ((ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
            }
            w0 = (int) v0;
            w1 = (int) v1;
            const uint32_t s0 = ld32u(b + 4), s1 = ld32u(b + 8), s2 = ld32u(b + 12);
            auto sb8 = [&](int k) -> int {
                const uint32_t wd = k < 4 ? s0 : (k < 8 ? s1 : s2);
                return (int) ((wd >> (8 * (k & 3))) & 0xffu);
            };
            int sc, m;
            if (j < 4) { sc = sb8(j) & 63; m = sb8(j + 4) & 63; }
            else { sc = (sb8(j + 4) & 0xF) | ((sb8(j - 4) >> 6) << 4); m = (sb8(j + 4) >> 4) | ((sb8(j) >> 6) << 4); }
            const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
            f1 = dm.x * (float) sc;
            f2 = dm.y * (float) m;
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + (size_t) c * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot2(w0, w1, q, 0);
            if constexpr (FMT == 23 || FMT == 21) {
                acc[c] = fmaf(d8 * f1, (float) s1, acc[c]);
            } else {
                const int s2 = dot2(0x01010101, 0x01010101, q, 0);
                acc[c] = fmaf(d8, f1 * (float) s1 - f2 * (float) s2, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

template <int FMT>
void kq_launch_slice(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s,
                     const uint8_t* w2, float* y2, int n_out2) {
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    switch (ncols) {
        case 1: rdna_kq_kernel<FMT, 1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 2: rdna_kq_kernel<FMT, 2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 3: rdna_kq_kernel<FMT, 3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 4: rdna_kq_kernel<FMT, 4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 5: rdna_kq_kernel<FMT, 5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 6: rdna_kq_kernel<FMT, 6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        case 7: rdna_kq_kernel<FMT, 7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
        default: rdna_kq_kernel<FMT, 8><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out, w2, y2, n_out2); break;
    }
}

// ---- T=8..16 Wave32 INT8 WMMA target-verify GEMM for Q8_0 x Q8_1 (direct __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) ----
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_RDNA_WMMA_I8 1
#else
#define STRATA_RDNA_WMMA_I8 0
#endif

using v4i = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using v8i = __attribute__((__vector_size__(8 * sizeof(int)))) int;

// 1 block = 4 waves (128 threads), 64 output rows (16 per wave) x up to 16 token columns.
// Each K step processes one 32-element Q8_0/Q8_1 block via two 16x16x16 INT8 WMMA ops, scaling per-block in FP32.
__global__ void __launch_bounds__(128) rdna_q80_wmma_t8_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                               float* __restrict__ y, int n_in, int n_out, int ncols) {
#if STRATA_RDNA_WMMA_I8
    const int tid = threadIdx.x;
    const int wv = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row0 = (blockIdx.x * 4 + wv) * 16;
    const int nb = n_in / 32;

    __shared__ int s_x[16][8];      // [col 0..15][8 int32 = 32 int8]
    __shared__ float s_xd[16];      // [col 0..15] q8_1 scale

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int blk = 0; blk < nb; ++blk) {
        // Cooperatively stage ncols x 32 int8 activations + scales into LDS (128 threads = 16 cols x 8 int32)
        const int sc = tid >> 3;
        const int si = tid & 7;
        if (sc < ncols) {
            const Q81* xb = x + (size_t) sc * nb + blk;
            s_x[sc][si] = reinterpret_cast<const int*>(xb->qs)[si];
            if (si == 0) s_xd[sc] = __low2float(xb->ds);
        } else {
            s_x[sc][si] = 0;
            if (si == 0) s_xd[sc] = 0.0f;
        }
        __syncthreads();

        // Load 16 rows x 32 int8 weights for this wave: lane (half, r16) loads row (row0 + r16)
        const int row = row0 + r16;
        v4i a0 = {0, 0, 0, 0}, a1 = {0, 0, 0, 0};
        float wd = 0.0f;
        if (row < n_out) {
            const Q80* wb = w + (size_t) row * nb + blk;
            wd = __half2float(wb->d);
            const auto* q16 = reinterpret_cast<const uint16_t*>(wb->qs);
            auto ld32 = [&](int idx) -> int {
                return (int) q16[2 * idx] | ((int) q16[2 * idx + 1] << 16);
            };
            a0[0] = ld32(0); a0[1] = ld32(1); a0[2] = ld32(2); a0[3] = ld32(3);
            a1[0] = ld32(4); a1[1] = ld32(5); a1[2] = ld32(6); a1[3] = ld32(7);
        }
        v4i b0 = {s_x[r16][0], s_x[r16][1], s_x[r16][2], s_x[r16][3]};
        v4i b1 = {s_x[r16][4], s_x[r16][5], s_x[r16][6], s_x[r16][7]};
        v8i ci = {0, 0, 0, 0, 0, 0, 0, 0};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        // Output layout on Wave32 WMMA: lane (half, col=r16) holds rows (2*k + half) for k=0..7 at column r16!
        // Fetch wd for row (row0 + 2*k + half) via lane shuffle from lane (2*k + half)
        const float xd = s_xd[r16];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wdk = __shfl_sync(0xffffffffu, wd, 2 * k + half);
            acc[k] = fmaf(wdk * xd, (float) ci[k], acc[k]);
        }
        __syncthreads();
    }

    if (r16 < ncols) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int out_row = row0 + 2 * k + half;
            if (out_row < n_out) y[(size_t) r16 * n_out + out_row] = acc[k];
        }
    }
#else
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) ncols;
#endif
}

typedef uint32_t u32_a2_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint32_t ld32_a2(const void* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Wave32 DPP Q8_0 x Q8_1 decode GEMV (8 rows/CTA, 0 LDS, 0 extra VRAM).
// Replaces 248,320 separate 4-warp LDS CTAs on UD-Q8_K_XL lm_head with 31,040 single-wave-per-row CTAs.
template <int NC>
__global__ void __launch_bounds__(256) rdna_q80_dpp_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                           float* __restrict__ y, int n_in, int n_out) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const int nb = n_in / 32;
    const int b_lane = lane >> 2;      // 0..7 blocks processed in parallel per wave step
    const int q_off = (lane & 3) * 8;  // 8 int8s (2 int32 words) per lane within a 32-element block
    const Q80* wr = w + (size_t) row * nb;
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int blk = b0 + b_lane;
        if (blk < nb) {
            const Q80* wb = wr + blk;
            const float wd = __half2float(wb->d);
            const int w0 = (int) ld32_a2(wb->qs + q_off);
            const int w1 = (int) ld32_a2(wb->qs + q_off + 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + (size_t) c * nb + blk;
                const int* qp = reinterpret_cast<const int*>(xb->qs + q_off);
                int s = dot4_s8(w0, qp[0], 0);
                s = dot4_s8(w1, qp[1], s);
                acc[c] = fmaf(wd * __low2float(xb->ds), (float) s, acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[(size_t) c * n_out + row] = v;
    }
}

bool arch_is_rdna3_or_4() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                   (gfx_arch_is_gfx11_wmma(p.gcnArchName) || gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx11_wmma() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

bool arch_is_gfx12() {
    static int ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p{};
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx12(p.gcnArchName)) ? 2 : 1;
    }
    return ok[dev] == 2;
}

// ===========================================================================
// RDNA4 (gfx1200/gfx1201) tuned Wave32 + Split-K dense MMVQ kernels
//   - Q6_K (14): 1-subblock-per-lane Wave32 (UNR=2 avoids T=2 VGPR cliff) + SK=2/4 split-K
//   - Q5_K (13) & Q4_K (12): 16-lane/sb SK=2 (T=1..4 & small n_out) + 32-lane/sb UNR=2 (T=5..8 large n_out)
//   - IQ4_XS (23): 8-lane/sb v_perm_b32 LUT SK=2 (T=1..4) / SK=1 (T=5..8)
// Controlled by STRATA_RDNA4_DENSE_MMVQ=1 (only active on gfx12*).
// ===========================================================================
struct R4Q4KBlock { half2 dm; uint8_t scales[12]; uint8_t qs[128]; };
struct R4Q5KBlock { half2 dm; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct R4IQ4XSBlock { half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
static_assert(sizeof(R4Q4KBlock) == 144 && sizeof(R4Q5KBlock) == 176 && sizeof(R4IQ4XSBlock) == 136);

__device__ __forceinline__ uint32_t r4_ld32u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

template <int NC, int SK>
__global__ void __launch_bounds__(256)
r4_q6k_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
              float* __restrict__ y, int n_in, int n_out) {
    constexpr int RPB = 8 / SK;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int r_in_blk = wave / SK;
    const int sk_id = wave % SK;
    const int row = static_cast<int>(blockIdx.x) * RPB + r_in_blk;

    const int nsb = n_in / QK;
    const int xs = n_in / 32;
    const int n = lane >> 4, qd = (lane >> 2) & 3, l = (lane & 3) * 8;
    const int ql_off = n * 64 + (qd & 1) * 32 + l;
    const int qh_off = 128 + n * 32 + l;
    const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb = n * 4 + qd, xi = l >> 2;
    const int hs = 2 * qd, ns = (qd >= 2) ? 4 : 0;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if (row < n_out) {
        const uint8_t* wr = w + static_cast<size_t>(row) * nsb * BB_Q6K;
#pragma unroll 2
        for (int sb = sk_id; sb < nsb; sb += SK) {
            const uint8_t* b = wr + static_cast<size_t>(sb) * BB_Q6K;
            const uint32_t l0 = r4_ld32u(b + ql_off), l1 = r4_ld32u(b + ql_off + 4);
            const uint32_t h0 = r4_ld32u(b + qh_off), h1 = r4_ld32u(b + qh_off + 4);
            const int sc = static_cast<int>(static_cast<int8_t>(b[sc_off]));
            const float d = __half2float(*reinterpret_cast<const __half*>(b + 208));
            const uint32_t lo0 = (l0 >> ns) & 0x0f0f0f0fu, lo1 = (l1 >> ns) & 0x0f0f0f0fu;
            const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4, hi1 = ((h1 >> hs) & 0x03030303u) << 4;
            const int w0 = static_cast<int>(((lo0 | hi0) + 0x60606060u) ^ 0x80808080u);
            const int w1 = static_cast<int>(((lo1 | hi1) + 0x60606060u) ^ 0x80808080u);
            const float ds = d * static_cast<float>(sc);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb8 = x + static_cast<size_t>(c) * xs + sb * 8 + xb;
                const int* q = reinterpret_cast<const int*>(xb8->qs) + xi;
                const int s = dot4_s8(w1, q[1], dot4_s8(w0, q[0], 0));
                acc[c] = fmaf(ds * __low2float(xb8->ds), static_cast<float>(s), acc[c]);
            }
        }
    }

    if constexpr (SK == 1) {
        if (row < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = wsum32(acc[c]);
                if (lane == 0) y[static_cast<size_t>(c) * n_out + row] = v;
            }
        }
    } else {
        __shared__ float s_part[RPB][SK][NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[c]);
            if (lane == 0) s_part[r_in_blk][sk_id][c] = v;
        }
        __syncthreads();
        if (row < n_out && sk_id == 0 && lane < NC) {
            float sum = s_part[r_in_blk][0][lane];
#pragma unroll
            for (int s = 1; s < SK; ++s) sum += s_part[r_in_blk][s][lane];
            y[static_cast<size_t>(lane) * n_out + row] = sum;
        }
    }
}

template <int KIND, int NC>
__global__ void __launch_bounds__(256)
r4_q45k_32l_kernel(const uint8_t* __restrict__ w, const Q81* __restrict__ x,
                   float* __restrict__ y, int n_in, int n_out) {
    constexpr int BB = (KIND == 4 ? 144 : 176);
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row >= n_out) return;

    const int nsb = n_in / QK, xs = n_in / 32;
    const int j = lane >> 2, l0 = (lane & 3) * 8;
    const int qo = (KIND == 4 ? 16 : 48) + (j >> 1) * 32 + l0;
    const int ns = 4 * (j & 1);
    const int hi_j = (j >= 4) ? 1 : 0;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    const uint8_t* wr = w + static_cast<size_t>(row) * nsb * BB;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + static_cast<size_t>(sb) * BB;
        uint32_t v0 = (r4_ld32u(b + qo) >> ns) & 0x0f0f0f0fu;
        uint32_t v1 = (r4_ld32u(b + qo + 4) >> ns) & 0x0f0f0f0fu;
        if constexpr (KIND == 5) {
            v0 |= ((r4_ld32u(b + 16 + l0) >> j) & 0x01010101u) << 4;
            v1 |= ((r4_ld32u(b + 16 + l0 + 4) >> j) & 0x01010101u) << 4;
        }
        const int w0 = static_cast<int>(v0), w1 = static_cast<int>(v1);
        int sc, m;
        if (!hi_j) {
            sc = b[4 + j] & 63;
            m = b[8 + j] & 63;
        } else {
            const uint8_t s4 = b[8 + j];
            sc = (s4 & 0xF) | ((b[j] >> 6) << 4);
            m = (s4 >> 4) | ((b[4 + j] >> 6) << 4);
        }
        const float2 dm = __half22float2(*reinterpret_cast<const half2*>(b));
        const float f1 = dm.x * static_cast<float>(sc);
        const float f2 = dm.y * static_cast<float>(m);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb8 = x + static_cast<size_t>(c) * xs + sb * 8 + j;
            const int* q = reinterpret_cast<const int*>(xb8->qs) + (l0 >> 2);
            const float d8 = __low2float(xb8->ds);
            const int s1 = dot4_s8(w1, q[1], dot4_s8(w0, q[0], 0));
            const int s2 = dot4_s8(0x01010101, q[1], dot4_s8(0x01010101, q[0], 0));
            acc[c] = fmaf(d8, fmaf(f1, static_cast<float>(s1), -f2 * static_cast<float>(s2)), acc[c]);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) y[static_cast<size_t>(c) * n_out + row] = v;
    }
}

template <int KIND, int NC>
__global__ void __launch_bounds__(256)
r4_q45k_16l_sk2_kernel(const uint8_t* __restrict__ wraw, const Q81* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out) {
    using Blk = typename std::conditional<KIND == 4, R4Q4KBlock, R4Q5KBlock>::type;
    const Blk* __restrict__ w = reinterpret_cast<const Blk*>(wraw);
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int r_in_blk = wave >> 1;
    const int sk_id = wave & 1;
    const int row = static_cast<int>(blockIdx.x) * 4 + r_in_blk;

    const int nsb = n_in / QK, xs = n_in / 32;
    const int half = lane >> 4, iqs2 = lane & 15;
    const int bq8_off = 2 * (iqs2 / 4), qsub = iqs2 & 3;
    const int j_sc = bq8_off / 2, jm = j_sc & 1;
    const uint32_t hi_mask = static_cast<uint32_t>(-static_cast<int32_t>(j_sc >= 2));

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if (row < n_out) {
        const Blk* wr = w + static_cast<size_t>(row) * nsb;
        for (int kbx = sk_id * 2 + half; kbx < nsb; kbx += 4) {
            const Blk* wb = wr + kbx;
            const int* ql = reinterpret_cast<const int*>(wb->qs + 16 * bq8_off + 4 * qsub);
            const int vl0 = ql[0], vl1 = ql[4];
            int w0[2], w1[2];
            if constexpr (KIND == 4) {
                w0[0] = (vl0 >> 0) & 0x0F0F0F0F; w1[0] = (vl1 >> 0) & 0x0F0F0F0F;
                w0[1] = (vl0 >> 4) & 0x0F0F0F0F; w1[1] = (vl1 >> 4) & 0x0F0F0F0F;
            } else {
                const int* qh = reinterpret_cast<const int*>(wb->qh + 4 * qsub);
                const int vh0 = qh[0] >> bq8_off, vh1 = qh[4] >> bq8_off;
                w0[0] = ((vl0 >> 0) & 0x0F0F0F0F) | (((vh0 >> 0) << 4) & 0x10101010);
                w1[0] = ((vl1 >> 0) & 0x0F0F0F0F) | (((vh1 >> 0) << 4) & 0x10101010);
                w0[1] = ((vl0 >> 4) & 0x0F0F0F0F) | (((vh0 >> 1) << 4) & 0x10101010);
                w1[1] = ((vl1 >> 4) & 0x0F0F0F0F) | (((vh1 >> 1) << 4) & 0x10101010);
            }
            const uint16_t* scales = reinterpret_cast<const uint16_t*>(wb->scales);
            const uint32_t s0 = scales[jm], s2 = scales[jm + 2], s4 = scales[jm + 4];
            const uint16_t aux0 = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi_mask) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi_mask));
            const uint16_t aux1 = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi_mask) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi_mask));
            const float2 dm = __half22float2(wb->dm);
            const float f1_0 = dm.x * static_cast<float>(aux0 & 0xff), f1_1 = dm.x * static_cast<float>(aux0 >> 8);
            const float f2_0 = dm.y * static_cast<float>(aux1 & 0xff), f2_1 = dm.y * static_cast<float>(aux1 >> 8);
            const int kby = kbx * 8 + bq8_off;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + static_cast<size_t>(c) * xs + kby;
                const int* q0 = reinterpret_cast<const int*>(xb[0].qs) + qsub;
                const int* q1 = reinterpret_cast<const int*>(xb[1].qs) + qsub;
                const float d80 = __low2float(xb[0].ds), d81 = __low2float(xb[1].ds);
                const int dot10 = dot4_s8(w1[0], q0[4], dot4_s8(w0[0], q0[0], 0));
                const int dot20 = dot4_s8(0x01010101, q0[4], dot4_s8(0x01010101, q0[0], 0));
                const int dot11 = dot4_s8(w1[1], q1[4], dot4_s8(w0[1], q1[0], 0));
                const int dot21 = dot4_s8(0x01010101, q1[4], dot4_s8(0x01010101, q1[0], 0));
                acc[c] = fmaf(d80, fmaf(f1_0, static_cast<float>(dot10), -f2_0 * static_cast<float>(dot20)), acc[c]);
                acc[c] = fmaf(d81, fmaf(f1_1, static_cast<float>(dot11), -f2_1 * static_cast<float>(dot21)), acc[c]);
            }
        }
    }

    __shared__ float s_part[4][2][NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = wsum32(acc[c]);
        if (lane == 0) s_part[r_in_blk][sk_id][c] = v;
    }
    __syncthreads();
    if (row < n_out && sk_id == 0 && lane < NC) {
        y[static_cast<size_t>(lane) * n_out + row] = s_part[r_in_blk][0][lane] + s_part[r_in_blk][1][lane];
    }
}

template <int NC, int SK>
__global__ void __launch_bounds__(256)
r4_iq4xs_8l_kernel(const R4IQ4XSBlock* __restrict__ w, const Q81* __restrict__ x,
                   float* __restrict__ y, int n_in, int n_out) {
    constexpr int RPB = 8 / SK;
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int r_in_blk = wave / SK;
    const int sk_id = wave % SK;
    const int row = static_cast<int>(blockIdx.x) * RPB + r_in_blk;

    const int nsb = n_in / QK, xs = n_in / 32;
    const int grp = lane >> 3, sub = lane & 7, iqs = sub * 4;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    if (row < n_out) {
        const R4IQ4XSBlock* wr = w + static_cast<size_t>(row) * nsb;
        for (int kbx = sk_id * 4 + grp; kbx < nsb; kbx += 4 * SK) {
            const R4IQ4XSBlock* wb = wr + kbx;
            int2 v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = strata::kernels::hip_unsloth::hip_iq4_lut16(
                    static_cast<uint32_t>(reinterpret_cast<const int*>(wb->qs)[iqs + j]));
            }
            const int ls = ((wb->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                           (((wb->scales_h >> (iqs / 2)) & 0x03) << 4);
            const float dl = __half2float(wb->d) * static_cast<float>(ls - 32);
            const int kby = kbx * 8 + sub;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* xb = x + static_cast<size_t>(c) * xs + kby;
                const int* q8 = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = dot4_s8(v[j].x, q8[j], sumi);
                    sumi = dot4_s8(v[j].y, q8[j + 4], sumi);
                }
                acc[c] = fmaf(dl * __low2float(xb->ds), static_cast<float>(sumi), acc[c]);
            }
        }
    }

    if constexpr (SK == 1) {
        if (row < n_out) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float v = wsum32(acc[c]);
                if (lane == 0) y[static_cast<size_t>(c) * n_out + row] = v;
            }
        }
    } else {
        __shared__ float s_part[RPB][SK][NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = wsum32(acc[c]);
            if (lane == 0) s_part[r_in_blk][sk_id][c] = v;
        }
        __syncthreads();
        if (row < n_out && sk_id == 0 && lane < NC) {
            float sum = s_part[r_in_blk][0][lane];
#pragma unroll
            for (int s = 1; s < SK; ++s) sum += s_part[r_in_blk][s][lane];
            y[static_cast<size_t>(lane) * n_out + row] = sum;
        }
    }
}

template <typename Fn>
void r4_switch_nc(int nc, Fn&& fn) {
    switch (nc) {
        case 1: fn(std::integral_constant<int, 1>{}); break;
        case 2: fn(std::integral_constant<int, 2>{}); break;
        case 3: fn(std::integral_constant<int, 3>{}); break;
        case 4: fn(std::integral_constant<int, 4>{}); break;
        case 5: fn(std::integral_constant<int, 5>{}); break;
        case 6: fn(std::integral_constant<int, 6>{}); break;
        case 7: fn(std::integral_constant<int, 7>{}); break;
        default: fn(std::integral_constant<int, 8>{}); break;
    }
}

bool rdna4_dense_mmvq_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_RDNA4_DENSE_MMVQ");
        if (v == nullptr || v[0] == '\0') return 0;
        return v[0] == '1' ? 1 : 0;
    }();
    static bool logged = false;
    const bool on = (env == 1 && arch_is_gfx12());
    if (on && !logged) {
        logged = true;
        std::fprintf(stderr, "strata: STRATA_RDNA4_DENSE_MMVQ=1 active (gfx12 Wave32/split-K Q6_K/Q5_K/Q4_K/IQ4_XS)\n");
    }
    return on;
}

void r4_launch_q6k(const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + static_cast<size_t>(c0) * xs;
        float* yc = y + static_cast<size_t>(c0) * n_out;
        if (n_in >= 4096 && n_out <= 4096) {
            const unsigned blocks = static_cast<unsigned>((n_out + 1) / 2);
            r4_switch_nc(nc, [&](auto C) { r4_q6k_kernel<C.value, 4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); });
        } else if (nc <= 4 || n_out <= 2048) {
            const unsigned blocks = static_cast<unsigned>((n_out + 3) / 4);
            r4_switch_nc(nc, [&](auto C) { r4_q6k_kernel<C.value, 2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); });
        } else {
            const unsigned blocks = static_cast<unsigned>((n_out + 7) / 8);
            r4_switch_nc(nc, [&](auto C) { r4_q6k_kernel<C.value, 1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); });
        }
    }
}

bool r4_launch_kq(int type, const uint8_t* wb, const Q81* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (type != 12 && type != 13 && type != 23) return false;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + static_cast<size_t>(c0) * xs;
        float* yc = y + static_cast<size_t>(c0) * n_out;
        if (type == 12 || type == 13) {
            const bool use_sk2 = (nc <= 4 || n_out <= 4096);
            if (use_sk2) {
                const unsigned blocks = static_cast<unsigned>((n_out + 3) / 4);
                if (type == 12) {
                    r4_switch_nc(nc, [&](auto C) { r4_q45k_16l_sk2_kernel<4, C.value><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); });
                } else {
                    r4_switch_nc(nc, [&](auto C) { r4_q45k_16l_sk2_kernel<5, C.value><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); });
                }
            } else {
                const unsigned blocks = static_cast<unsigned>((n_out + 7) / 8);
                if (type == 12) {
                    r4_switch_nc(nc, [&](auto C) { r4_q45k_32l_kernel<4, C.value><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); });
                } else {
                    r4_switch_nc(nc, [&](auto C) { r4_q45k_32l_kernel<5, C.value><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); });
                }
            }
        } else {
            const auto* wi = reinterpret_cast<const R4IQ4XSBlock*>(wb);
            if (nc <= 4) {
                const unsigned blocks = static_cast<unsigned>((n_out + 3) / 4);
                r4_switch_nc(nc, [&](auto C) { r4_iq4xs_8l_kernel<C.value, 2><<<blocks, 256, 0, s>>>(wi, xc, yc, n_in, n_out); });
            } else {
                const unsigned blocks = static_cast<unsigned>((n_out + 7) / 8);
                r4_switch_nc(nc, [&](auto C) { r4_iq4xs_8l_kernel<C.value, 1><<<blocks, 256, 0, s>>>(wi, xc, yc, n_in, n_out); });
            }
        }
    }
    return true;
}

}  // namespace

bool rdna_q6k_enabled() {
    static const int env = [] {
        if (const char* v = std::getenv("STRATA_RDNA_Q6K"); v != nullptr && v[0] != '\0') return v[0] == '1' ? 1 : 0;
        if (const char* f = std::getenv("STRATA_HIP_FAST_DEC"); f != nullptr && f[0] != '\0') return f[0] == '1' ? 2 : 0;
        return -1;
    }();
    if (env == 0) return false;
    if (env == 1) return true;
    if (env == 2) return arch_is_rdna3_or_4();
    if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_RDNA_MMVQ", false)) return true;
    return strata::core::rdna23_active() && !strata::core::rdna23_exact();
}

bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_kq_mmvq2(type, w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_kq_mmvq2(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                   const void* w2v, float* y2, int n_out2) {
    if (w2v == nullptr && rdna4_dense_mmvq_enabled() && n_in % QK == 0 && ncols >= 1 && ncols <= 16) {
        if (r4_launch_kq(type, static_cast<const uint8_t*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols,
                         static_cast<cudaStream_t>(stream))) {
            return true;
        }
    }
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (type) {
            case 12:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;   // RDNA23 (not exact) or the Strix Halo fast form
                kq_launch_slice<12>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 13:
                if (ncols < 4 && std::getenv("STRATA_RDNA_KQ_ALL") == nullptr &&
                    !(strata::core::rdna23_active() && !strata::core::rdna23_exact()) && !strata::core::halo_q4_fast()) return false;
                kq_launch_slice<13>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 23:
                kq_launch_slice<23>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 21:
                kq_launch_slice<21>(wb, xc, yc, n_in, n_out, nc, s, w2, y2c, n_out2);
                break;
            case 8:
            case 18:
                if (w2 != nullptr) return false;
                if (!strata::kernels::hip_unsloth::hip_unsloth_dp4a_mmvq(type, wb, xc, yc, n_in, n_out, nc, 1.0f, s)) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }
    return true;
}

bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    return rdna_q6k_mmvq2(w, xq, y, n_in, n_out, ncols, stream, nullptr, nullptr, 0);
}

bool rdna_q6k_mmvq2(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream,
                    const void* w2v, float* y2, int n_out2) {
    if (w2v == nullptr && rdna4_dense_mmvq_enabled() && n_in % QK == 0 && ncols >= 1 && ncols <= 16) {
        r4_launch_q6k(static_cast<const uint8_t*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols,
                      static_cast<cudaStream_t>(stream));
        return true;
    }
    if (!rdna_q6k_enabled() || n_in % QK != 0 || ncols < 1 || ncols > 16) return false;
    if (w2v != nullptr && n_out % 8 != 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const auto* w2 = static_cast<const uint8_t*>(w2v);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8 + (w2 ? (n_out2 + 7) / 8 : 0));
    cudaStream_t s = (cudaStream_t) stream;
    const int xs = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const Q81* xc = x + (size_t) c0 * xs;
        float* yc = y + (size_t) c0 * n_out;
        float* y2c = y2 ? (y2 + (size_t) c0 * n_out2) : nullptr;
        switch (nc) {
            case 1: rdna_q6k_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 2: rdna_q6k_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 3: rdna_q6k_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 4: rdna_q6k_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 5: rdna_q6k_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 6: rdna_q6k_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            case 7: rdna_q6k_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
            default: rdna_q6k_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out, w2, y2c, n_out2); break;
        }
    }
    return true;
}

bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    static const int wmma_env = [] {
        const char* v = std::getenv("STRATA_RDNA_Q80_WMMA");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] != '0' ? 1 : 0;
    }();
    if (wmma_env == 0) return false;
    if (wmma_env < 0 && !rdna_q6k_enabled()) return false;
    if (ncols < 8 || ncols > 16 || (n_in % 32) != 0 || n_out < 64) return false;
    if (!arch_is_gfx11_wmma()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_q80_mmvq(w, xq, y, n_in, n_out, ncols, stream);
    }
    const unsigned blocks = (unsigned) ((n_out + 63) / 64);
    rdna_q80_wmma_t8_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        static_cast<const Q80*>(w), static_cast<const Q81*>(xq), y, n_in, n_out, ncols);
    return true;
}

bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_q6k_enabled() || ncols < 1 || ncols > 7 || (n_in % 32) != 0 || n_out <= 0) return false;
    const auto* wb = static_cast<const Q80*>(w);
    const auto* x = static_cast<const Q81*>(xq);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    switch (ncols) {
        case 1: rdna_q80_dpp_kernel<1><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 2: rdna_q80_dpp_kernel<2><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 3: rdna_q80_dpp_kernel<3><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 4: rdna_q80_dpp_kernel<4><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 5: rdna_q80_dpp_kernel<5><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        case 6: rdna_q80_dpp_kernel<6><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
        default: rdna_q80_dpp_kernel<7><<<blocks, 256, 0, s>>>(wb, x, y, n_in, n_out); break;
    }
    return true;
}

bool rdna_q6k_f32_mmv(const void* w, const float* x_f32, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in % QK != 0 || ncols < 1 || ncols > 16 || n_out <= 0) return false;
    const auto* wb = static_cast<const uint8_t*>(w);
    const unsigned blocks = (unsigned) ((n_out + 7) / 8);
    cudaStream_t s = (cudaStream_t) stream;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0) < 8 ? (ncols - c0) : 8;
        const float* xc = x_f32 + (size_t) c0 * n_in;
        float* yc = y + (size_t) c0 * n_out;
        switch (nc) {
            case 1: rdna_q6k_f32_kernel<1><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
            case 2: rdna_q6k_f32_kernel<2><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
            case 3: rdna_q6k_f32_kernel<3><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
            case 4: rdna_q6k_f32_kernel<4><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
            case 5: rdna_q6k_f32_kernel<5><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
            case 6: rdna_q6k_f32_kernel<6><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
            case 7: rdna_q6k_f32_kernel<7><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
            default: rdna_q6k_f32_kernel<8><<<blocks, 256, 0, s>>>(wb, xc, yc, n_in, n_out); break;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Experimental RDNA 4 (gfx1200/gfx1201) TMU Hardware BC4_SNORM (4.00 bpw) Kernels
// -----------------------------------------------------------------------------
namespace {

typedef uint32_t bc4_u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t bc4_u32x4 __attribute__((ext_vector_type(4)));
typedef float    bc4_f32x4 __attribute__((ext_vector_type(4)));
typedef float    bc4_fv8   __attribute__((ext_vector_type(8)));
typedef _Float16 bc4_hv8   __attribute__((ext_vector_type(8)));

struct Bc4Srd8  { uint32_t w[8]; };
struct Bc4Samp4 { uint32_t s[4]; };

static __host__ __device__ inline Bc4Srd8 make_bc4_srd(const void* ptr, uint32_t K, uint32_t N) {
    const uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    const uint32_t w0 = static_cast<uint32_t>((addr >> 8) & 0xFFFFFFFFu);
    const uint32_t addr_hi = static_cast<uint32_t>((addr >> 40) & 0xFFu);
    const uint32_t wm1 = K - 1u;
    const uint32_t hm1 = N - 1u;
    const uint32_t pm1 = K - 1u;
    const uint32_t w1 = addr_hi | (116u << 17) | ((wm1 & 0x3u) << 30); // GFX11_FORMAT_BC4_SNORM = 116
    const uint32_t w2 = ((wm1 >> 2) & 0x3FFFu) | ((hm1 & 0xFFFFu) << 14);
    const uint32_t w3 = (4u << 0) | (1u << 9) | (9u << 28); // DST_SEL=R001, SW_LINEAR=0, TYPE=2D(9)
    const uint32_t w4 = (pm1 & 0x3FFFu) | (((pm1 >> 14) & 0x3u) << 14);
    return Bc4Srd8{{w0, w1, w2, w3, w4, 0u, 0u, 0u}};
}

static __host__ __device__ inline Bc4Samp4 make_bc4_samp() {
    return Bc4Samp4{{(2u << 0) | (2u << 3) | (2u << 6) | (1u << 15), 0u, 0u, 0u}};
}

template <bool IS_F16, bool SPLIT_K>
__global__ void __launch_bounds__(128) rdna_bc4_gemv_m1_kernel(
    Bc4Srd8 srd_pod, Bc4Samp4 samp_pod, const float* __restrict__ row_scales,
    const void* __restrict__ x_in, float* __restrict__ y_out, int n_in, int n_out) {
#if (defined(__gfx1200__) || defined(__gfx1201__)) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31;
    const uint32_t y0      = (blockIdx.x * 4u + wave_id) * 4u;
    if ((int)y0 >= n_out) return;

    alignas(32) bc4_u32x8 srd = {srd_pod.w[0], srd_pod.w[1], srd_pod.w[2], srd_pod.w[3],
                                 srd_pod.w[4], srd_pod.w[5], srd_pod.w[6], srd_pod.w[7]};
    const bc4_u32x4 samp = {samp_pod.s[0], samp_pod.s[1], samp_pod.s[2], samp_pod.s[3]};
    const __amdgpu_texture_t tex = *reinterpret_cast<const __amdgpu_texture_t*>(&srd);

    const uint32_t k_vec4 = static_cast<uint32_t>(n_in) >> 2;
    uint32_t c_beg = 0, c_end = k_vec4;
    if constexpr (SPLIT_K) {
        const uint32_t chunk = (k_vec4 + gridDim.z - 1u) / gridDim.z;
        c_beg = blockIdx.z * chunk;
        c_end = min(k_vec4, c_beg + chunk);
    }
    const float v_top = static_cast<float>(y0) + 1.0f;
    const float v_bot = static_cast<float>(y0) + 3.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t c = c_beg + lane; c < c_end; c += 32) {
        const float u_l = static_cast<float>(c << 2) + 1.0f;
        const float u_r = static_cast<float>(c << 2) + 3.0f;
        const bc4_f32x4 tl = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_l, v_top, tex, samp, true, 0, 0);
        const bc4_f32x4 tr = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_r, v_top, tex, samp, true, 0, 0);
        const bc4_f32x4 bl = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_l, v_bot, tex, samp, true, 0, 0);
        const bc4_f32x4 br = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_r, v_bot, tex, samp, true, 0, 0);

        float4 xv;
        if constexpr (IS_F16) {
            const half2* p2 = reinterpret_cast<const half2*>(static_cast<const half*>(x_in) + (c << 2));
            const float2 lo = __half22float2(p2[0]);
            const float2 hi = __half22float2(p2[1]);
            xv = make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
            xv = reinterpret_cast<const float4*>(x_in)[c];
        }
        a0 += tl[3] * xv.x + tl[2] * xv.y + tr[3] * xv.z + tr[2] * xv.w;
        a1 += tl[0] * xv.x + tl[1] * xv.y + tr[0] * xv.z + tr[1] * xv.w;
        a2 += bl[3] * xv.x + bl[2] * xv.y + br[3] * xv.z + br[2] * xv.w;
        a3 += bl[0] * xv.x + bl[1] * xv.y + br[0] * xv.z + br[1] * xv.w;
    }
    a0 = wsum32(a0); a1 = wsum32(a1); a2 = wsum32(a2); a3 = wsum32(a3);
    if (lane == 0) {
        const float4 sc = *reinterpret_cast<const float4*>(row_scales + y0);
        if constexpr (SPLIT_K) {
            atomicAdd(&y_out[y0 + 0], a0 * sc.x);
            atomicAdd(&y_out[y0 + 1], a1 * sc.y);
            atomicAdd(&y_out[y0 + 2], a2 * sc.z);
            atomicAdd(&y_out[y0 + 3], a3 * sc.w);
        } else {
            y_out[y0 + 0] = a0 * sc.x;
            y_out[y0 + 1] = a1 * sc.y;
            y_out[y0 + 2] = a2 * sc.z;
            y_out[y0 + 3] = a3 * sc.w;
        }
    }
#else
    (void)srd_pod; (void)samp_pod; (void)row_scales; (void)x_in; (void)y_out; (void)n_in; (void)n_out;
#endif
}

template <bool IS_F16, bool SPLIT_K>
__global__ void __launch_bounds__(128) rdna_bc4_wmma_kernel(
    Bc4Srd8 srd_pod, Bc4Samp4 samp_pod, const float* __restrict__ row_scales,
    const void* __restrict__ x_in, float* __restrict__ y_out, int n_in, int n_out, int ncols) {
#if (defined(__gfx1200__) || defined(__gfx1201__)) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31;
    const uint32_t hi      = lane >> 4;
    const uint32_t l16     = lane & 15;
    const uint32_t n0      = (blockIdx.x * 4u + wave_id) * 16u;
    const uint32_t m0      = blockIdx.y * 16u;
    if ((int)n0 >= n_out || (int)m0 >= ncols) return;

    alignas(32) bc4_u32x8 srd = {srd_pod.w[0], srd_pod.w[1], srd_pod.w[2], srd_pod.w[3],
                                 srd_pod.w[4], srd_pod.w[5], srd_pod.w[6], srd_pod.w[7]};
    const bc4_u32x4 samp = {samp_pod.s[0], samp_pod.s[1], samp_pod.s[2], samp_pod.s[3]};
    const __amdgpu_texture_t tex = *reinterpret_cast<const __amdgpu_texture_t*>(&srd);

    __shared__ _Float16 sW[4][16][16];
    const uint32_t rpair = lane >> 2;
    const uint32_t cblk  = (lane & 3) << 2;
    const float v_coord  = static_cast<float>(n0 + rpair * 2u) + 1.0f;

    uint32_t k_beg = 0, k_end = static_cast<uint32_t>(n_in);
    if constexpr (SPLIT_K) {
        const uint32_t k_steps = static_cast<uint32_t>(n_in) >> 4;
        const uint32_t chunk = (k_steps + gridDim.z - 1u) / gridDim.z;
        k_beg = (blockIdx.z * chunk) << 4;
        k_end = min(static_cast<uint32_t>(n_in), (blockIdx.z * chunk + chunk) << 4);
    }

    bc4_fv8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t k0 = k_beg; k0 < k_end; k0 += 16) {
        const float u_l = static_cast<float>(k0 + cblk) + 1.0f;
        const float u_r = static_cast<float>(k0 + cblk) + 3.0f;
        const bc4_f32x4 gl = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_l, v_coord, tex, samp, true, 0, 0);
        const bc4_f32x4 gr = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_r, v_coord, tex, samp, true, 0, 0);

        const uint32_t rA = rpair * 2u;
        const uint32_t rB = rA + 1u;
        sW[wave_id][rA][cblk + 0] = (_Float16)gl[3];
        sW[wave_id][rA][cblk + 1] = (_Float16)gl[2];
        sW[wave_id][rA][cblk + 2] = (_Float16)gr[3];
        sW[wave_id][rA][cblk + 3] = (_Float16)gr[2];
        sW[wave_id][rB][cblk + 0] = (_Float16)gl[0];
        sW[wave_id][rB][cblk + 1] = (_Float16)gl[1];
        sW[wave_id][rB][cblk + 2] = (_Float16)gr[0];
        sW[wave_id][rB][cblk + 3] = (_Float16)gr[1];
        __builtin_amdgcn_wave_barrier();

        const uint4 b_raw = *reinterpret_cast<const uint4*>(&sW[wave_id][l16][hi * 8]);
        const bc4_hv8 b_frag = __builtin_bit_cast(bc4_hv8, b_raw);

        bc4_hv8 a_frag = {0, 0, 0, 0, 0, 0, 0, 0};
        if ((int)(m0 + l16) < ncols) {
            if constexpr (IS_F16) {
                const uint4 a_raw = *reinterpret_cast<const uint4*>(
                    static_cast<const half*>(x_in) + (size_t)(m0 + l16) * n_in + k0 + hi * 8);
                a_frag = __builtin_bit_cast(bc4_hv8, a_raw);
            } else {
                const float* xp = static_cast<const float*>(x_in) + (size_t)(m0 + l16) * n_in + k0 + hi * 8;
                #pragma unroll
                for (int i = 0; i < 8; ++i) a_frag[i] = (_Float16)xp[i];
            }
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
    }
    const float sc = row_scales[n0 + l16];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t m_idx = m0 + hi * 8u + (uint32_t)r;
        if ((int)m_idx < ncols) {
            if constexpr (SPLIT_K) {
                atomicAdd(&y_out[(size_t)m_idx * n_out + (n0 + l16)], acc[r] * sc);
            } else {
                y_out[(size_t)m_idx * n_out + (n0 + l16)] = acc[r] * sc;
            }
        }
    }
#else
    (void)srd_pod; (void)samp_pod; (void)row_scales; (void)x_in; (void)y_out; (void)n_in; (void)n_out; (void)ncols;
#endif
}

template <bool IS_F16>
bool rdna_bc4_dispatch(const void* bc4_w, const float* row_scales, const void* x_in, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_bc4_supported() || !bc4_w || !row_scales || !x_in || !y) return false;
    if (n_in <= 0 || (n_in % 128) != 0 || n_out <= 0 || (n_out % 64) != 0 || ncols < 1) return false;
    if ((reinterpret_cast<uintptr_t>(bc4_w) & 255u) != 0) return false;
    const Bc4Srd8 srd = make_bc4_srd(bc4_w, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out));
    const Bc4Samp4 samp = make_bc4_samp();
    cudaStream_t s = (cudaStream_t) stream;
    if (ncols == 1) {
        const unsigned gx = (unsigned)(n_out / 16);
        unsigned sk = 1;
        if (gx < 256 && n_in >= 4096) sk = (n_in >= 8192) ? 4u : 2u;
        if (sk > 1) {
            (void)cudaMemsetAsync(y, 0, (size_t)n_out * sizeof(float), s);
            rdna_bc4_gemv_m1_kernel<IS_F16, true><<<dim3(gx, 1, sk), 128, 0, s>>>(
                srd, samp, row_scales, x_in, y, n_in, n_out);
        } else {
            rdna_bc4_gemv_m1_kernel<IS_F16, false><<<gx, 128, 0, s>>>(
                srd, samp, row_scales, x_in, y, n_in, n_out);
        }
    } else {
        const unsigned gx = (unsigned)(n_out / 64);
        const unsigned gy = (unsigned)((ncols + 15) / 16);
        // Target >= 192 workgroups (~6 WG/CU on 32-CU R9700) to saturate TMU + WMMA!
        unsigned sk = 1;
        if (gx * gy < 192 && n_in >= 1024) {
            sk = (192u + gx * gy - 1u) / (gx * gy);
            if (sk > 8u) sk = 8u;
            while (sk > 1u && ((unsigned)(n_in >> 4) / sk) < 16u) sk >>= 1;
        }
        if (sk > 1) {
            (void)cudaMemsetAsync(y, 0, (size_t)ncols * n_out * sizeof(float), s);
            rdna_bc4_wmma_kernel<IS_F16, true><<<dim3(gx, gy, sk), 128, 0, s>>>(
                srd, samp, row_scales, x_in, y, n_in, n_out, ncols);
        } else {
            rdna_bc4_wmma_kernel<IS_F16, false><<<dim3(gx, gy), 128, 0, s>>>(
                srd, samp, row_scales, x_in, y, n_in, n_out, ncols);
        }
    }
    return true;
}

}  // namespace

bool rdna_bc4_supported() {
    static const bool ok = []() {
        int dev = 0;
        hipDeviceProp_t p{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&p, dev) != hipSuccess) return false;
        return p.gcnArchName[0] == 'g' && p.gcnArchName[1] == 'f' && p.gcnArchName[2] == 'x' &&
               p.gcnArchName[3] == '1' && p.gcnArchName[4] == '2' && p.gcnArchName[5] == '0';
    }();
    return ok;
}

bool rdna_bc4_f32_mmv(const void* bc4_w, const float* row_scales, const float* x_f32, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    return rdna_bc4_dispatch<false>(bc4_w, row_scales, x_f32, y, n_in, n_out, ncols, stream);
}

bool rdna_bc4_f16_mmv(const void* bc4_w, const float* row_scales, const void* x_f16, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    return rdna_bc4_dispatch<true>(bc4_w, row_scales, x_f16, y, n_in, n_out, ncols, stream);
}

// ---- Q8_1 Activation Kernels & Opt-In STRATA_BC4_PACK=1 Registry ----
namespace {

template <bool SPLIT_K>
__global__ void __launch_bounds__(128) rdna_bc4_q81_gemv_m1_kernel(
    Bc4Srd8 srd_pod, Bc4Samp4 samp_pod, const float* __restrict__ row_scales,
    const Q81* __restrict__ x_q81, float* __restrict__ y_out, int n_in, int n_out) {
#if (defined(__gfx1200__) || defined(__gfx1201__)) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31;
    const uint32_t y0      = (blockIdx.x * 4u + wave_id) * 4u;
    if ((int)y0 >= n_out) return;

    alignas(32) bc4_u32x8 srd = {srd_pod.w[0], srd_pod.w[1], srd_pod.w[2], srd_pod.w[3],
                                 srd_pod.w[4], srd_pod.w[5], srd_pod.w[6], srd_pod.w[7]};
    const bc4_u32x4 samp = {samp_pod.s[0], samp_pod.s[1], samp_pod.s[2], samp_pod.s[3]};
    const __amdgpu_texture_t tex = *reinterpret_cast<const __amdgpu_texture_t*>(&srd);

    const uint32_t k_vec4 = static_cast<uint32_t>(n_in) >> 2;
    uint32_t c_beg = 0, c_end = k_vec4;
    if constexpr (SPLIT_K) {
        const uint32_t chunk = (k_vec4 + gridDim.z - 1u) / gridDim.z;
        c_beg = blockIdx.z * chunk;
        c_end = min(k_vec4, c_beg + chunk);
    }
    const float v_top = static_cast<float>(y0) + 1.0f;
    const float v_bot = static_cast<float>(y0) + 3.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint32_t c = c_beg + lane; c < c_end; c += 32) {
        const float u_l = static_cast<float>(c << 2) + 1.0f;
        const float u_r = static_cast<float>(c << 2) + 3.0f;
        const bc4_f32x4 tl = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_l, v_top, tex, samp, true, 0, 0);
        const bc4_f32x4 tr = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_r, v_top, tex, samp, true, 0, 0);
        const bc4_f32x4 bl = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_l, v_bot, tex, samp, true, 0, 0);
        const bc4_f32x4 br = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_r, v_bot, tex, samp, true, 0, 0);

        const uint32_t b_idx = c >> 3;
        const uint32_t off   = (c & 7u) << 2;
        const Q81& xb = x_q81[b_idx];
        const float dx = __low2float(xb.ds);
        const float x0 = static_cast<float>(xb.qs[off + 0]) * dx;
        const float x1 = static_cast<float>(xb.qs[off + 1]) * dx;
        const float x2 = static_cast<float>(xb.qs[off + 2]) * dx;
        const float x3 = static_cast<float>(xb.qs[off + 3]) * dx;

        a0 += tl[3] * x0 + tl[2] * x1 + tr[3] * x2 + tr[2] * x3;
        a1 += tl[0] * x0 + tl[1] * x1 + tr[0] * x2 + tr[1] * x3;
        a2 += bl[3] * x0 + bl[2] * x1 + br[3] * x2 + br[2] * x3;
        a3 += bl[0] * x0 + bl[1] * x1 + br[0] * x2 + br[1] * x3;
    }
    a0 = wsum32(a0); a1 = wsum32(a1); a2 = wsum32(a2); a3 = wsum32(a3);
    if (lane == 0) {
        const float4 sc = *reinterpret_cast<const float4*>(row_scales + y0);
        if constexpr (SPLIT_K) {
            atomicAdd(&y_out[y0 + 0], a0 * sc.x);
            atomicAdd(&y_out[y0 + 1], a1 * sc.y);
            atomicAdd(&y_out[y0 + 2], a2 * sc.z);
            atomicAdd(&y_out[y0 + 3], a3 * sc.w);
        } else {
            y_out[y0 + 0] = a0 * sc.x;
            y_out[y0 + 1] = a1 * sc.y;
            y_out[y0 + 2] = a2 * sc.z;
            y_out[y0 + 3] = a3 * sc.w;
        }
    }
#else
    (void)srd_pod; (void)samp_pod; (void)row_scales; (void)x_q81; (void)y_out; (void)n_in; (void)n_out;
#endif
}

template <bool SPLIT_K>
__global__ void __launch_bounds__(128) rdna_bc4_q81_wmma_kernel(
    Bc4Srd8 srd_pod, Bc4Samp4 samp_pod, const float* __restrict__ row_scales,
    const Q81* __restrict__ x_q81, float* __restrict__ y_out, int n_in, int n_out, int ncols) {
#if (defined(__gfx1200__) || defined(__gfx1201__)) && defined(__HIP_DEVICE_COMPILE__)
    const uint32_t wave_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31;
    const uint32_t hi      = lane >> 4;
    const uint32_t l16     = lane & 15;
    const uint32_t n0      = (blockIdx.x * 4u + wave_id) * 16u;
    const uint32_t m0      = blockIdx.y * 16u;
    if ((int)n0 >= n_out || (int)m0 >= ncols) return;

    alignas(32) bc4_u32x8 srd = {srd_pod.w[0], srd_pod.w[1], srd_pod.w[2], srd_pod.w[3],
                                 srd_pod.w[4], srd_pod.w[5], srd_pod.w[6], srd_pod.w[7]};
    const bc4_u32x4 samp = {samp_pod.s[0], samp_pod.s[1], samp_pod.s[2], samp_pod.s[3]};
    const __amdgpu_texture_t tex = *reinterpret_cast<const __amdgpu_texture_t*>(&srd);

    __shared__ _Float16 sW[4][16][16];
    const uint32_t rpair = lane >> 2;
    const uint32_t cblk  = (lane & 3) << 2;
    const float v_coord  = static_cast<float>(n0 + rpair * 2u) + 1.0f;

    uint32_t k_beg = 0, k_end = static_cast<uint32_t>(n_in);
    if constexpr (SPLIT_K) {
        const uint32_t k_steps = static_cast<uint32_t>(n_in) >> 4;
        const uint32_t chunk = (k_steps + gridDim.z - 1u) / gridDim.z;
        k_beg = (blockIdx.z * chunk) << 4;
        k_end = min(static_cast<uint32_t>(n_in), (blockIdx.z * chunk + chunk) << 4);
    }

    const uint32_t nb_col = static_cast<uint32_t>(n_in) >> 5;
    bc4_fv8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (uint32_t k0 = k_beg; k0 < k_end; k0 += 16) {
        const float u_l = static_cast<float>(k0 + cblk) + 1.0f;
        const float u_r = static_cast<float>(k0 + cblk) + 3.0f;
        const bc4_f32x4 gl = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_l, v_coord, tex, samp, true, 0, 0);
        const bc4_f32x4 gr = __builtin_amdgcn_image_gather4_lz_2d_v4f32_f32(0x1, u_r, v_coord, tex, samp, true, 0, 0);

        const uint32_t rA = rpair * 2u;
        const uint32_t rB = rA + 1u;
        sW[wave_id][rA][cblk + 0] = (_Float16)gl[3];
        sW[wave_id][rA][cblk + 1] = (_Float16)gl[2];
        sW[wave_id][rA][cblk + 2] = (_Float16)gr[3];
        sW[wave_id][rA][cblk + 3] = (_Float16)gr[2];
        sW[wave_id][rB][cblk + 0] = (_Float16)gl[0];
        sW[wave_id][rB][cblk + 1] = (_Float16)gl[1];
        sW[wave_id][rB][cblk + 2] = (_Float16)gr[0];
        sW[wave_id][rB][cblk + 3] = (_Float16)gr[1];
        __builtin_amdgcn_wave_barrier();

        const uint4 b_raw = *reinterpret_cast<const uint4*>(&sW[wave_id][l16][hi * 8]);
        const bc4_hv8 b_frag = __builtin_bit_cast(bc4_hv8, b_raw);

        bc4_hv8 a_frag = {0, 0, 0, 0, 0, 0, 0, 0};
        if ((int)(m0 + l16) < ncols) {
            const Q81& xb = x_q81[(size_t)(m0 + l16) * nb_col + (k0 >> 5)];
            const float dx = __low2float(xb.ds);
            const uint32_t qoff = (k0 & 16u) + hi * 8u;
            #pragma unroll
            for (int i = 0; i < 8; ++i) a_frag[i] = (_Float16)(static_cast<float>(xb.qs[qoff + i]) * dx);
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a_frag, b_frag, acc);
    }
    const float sc = row_scales[n0 + l16];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const uint32_t m_idx = m0 + hi * 8u + (uint32_t)r;
        if ((int)m_idx < ncols) {
            if constexpr (SPLIT_K) {
                atomicAdd(&y_out[(size_t)m_idx * n_out + (n0 + l16)], acc[r] * sc);
            } else {
                y_out[(size_t)m_idx * n_out + (n0 + l16)] = acc[r] * sc;
            }
        }
    }
#else
    (void)srd_pod; (void)samp_pod; (void)row_scales; (void)x_q81; (void)y_out; (void)n_in; (void)n_out; (void)ncols;
#endif
}

struct Bc4RegEntry {
    void*  d_bc4    = nullptr;
    float* d_scales = nullptr;
    int    n_in     = 0;
    int    n_out    = 0;
};

std::mutex g_bc4_mu;
std::unordered_map<const void*, Bc4RegEntry> g_bc4_reg;

void bc4_rdna4_palette(int8_t e0, int8_t e1, float pal[8]) {
    const float f0 = (std::max)(-1.0f, static_cast<float>(e0) / 127.0f);
    const float f1 = (std::max)(-1.0f, static_cast<float>(e1) / 127.0f);
    pal[0] = f0; pal[1] = f1;
    if (e0 > e1) {
        pal[2] = (55.0f * f0 +  9.0f * f1) * (1.0f / 64.0f);
        pal[3] = (46.0f * f0 + 18.0f * f1) * (1.0f / 64.0f);
        pal[4] = (37.0f * f0 + 27.0f * f1) * (1.0f / 64.0f);
        pal[5] = (27.0f * f0 + 37.0f * f1) * (1.0f / 64.0f);
        pal[6] = (18.0f * f0 + 46.0f * f1) * (1.0f / 64.0f);
        pal[7] = ( 9.0f * f0 + 55.0f * f1) * (1.0f / 64.0f);
    } else {
        pal[2] = (4.0f * f0 + 1.0f * f1) / 5.0f;
        pal[3] = (3.0f * f0 + 2.0f * f1) / 5.0f;
        pal[4] = (2.0f * f0 + 3.0f * f1) / 5.0f;
        pal[5] = (1.0f * f0 + 4.0f * f1) / 5.0f;
        pal[6] = -1.0f;
        pal[7] =  1.0f;
    }
}

int bc4_min_t_env() {
    static const int v = []() {
        const char* e = std::getenv("STRATA_BC4_MIN_T");
        return (e && e[0]) ? std::atoi(e) : 7;
    }();
    return v;
}

bool bc4_m1_env() {
    static const bool v = []() {
        const char* e = std::getenv("STRATA_BC4_M1");
        return !(e && e[0] == '0');
    }();
    return v;
}

}  // namespace

bool rdna_bc4_pack_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("STRATA_BC4_PACK");
        if (!e || e[0] != '1') return false;
        if (!rdna_bc4_supported()) return false;
        std::fprintf(stderr, "strata: STRATA_BC4_PACK=1 active (gfx12 TMU BC4_SNORM 4.0bpw, min_n=%d, min_t=%d, m1=%d)\n",
                     rdna_bc4_min_n(), bc4_min_t_env(), bc4_m1_env() ? 1 : 0);
        return true;
    }();
    return on;
}

int rdna_bc4_min_n() {
    static const int v = []() {
        const char* e = std::getenv("STRATA_BC4_MIN_N");
        return (e && e[0]) ? std::atoi(e) : 6144;
    }();
    return v;
}

bool rdna_bc4_pack_from_gguf(int ggml_type, const void* dev_weights, const void* host_gguf_data,
                             int n_in, int n_out, const char* name) {
    if (!rdna_bc4_pack_enabled() || !dev_weights || !host_gguf_data) return false;
    if (n_in <= 0 || (n_in % 128) != 0 || n_out <= 0 || (n_out % 64) != 0) return false;
    const auto qtype = static_cast<strata::quant::Type>(ggml_type);
    if (!strata::quant::can_dequant(qtype)) return false;

    const size_t row_bytes = strata::quant::row_bytes(ggml_type, n_in);
    if (row_bytes == 0) return false;

    const size_t bc4_bytes = (size_t)n_out * (size_t)n_in / 2;
    std::vector<uint8_t> h_bc4(bc4_bytes, 0);
    std::vector<float> h_scales((size_t)n_out, 1.0f);
    std::vector<float> rows4((size_t)4 * (size_t)n_in);

    const uint8_t* src_base = static_cast<const uint8_t*>(host_gguf_data);
    const uint32_t kb = (uint32_t)n_in / 4u;

    for (int r0 = 0; r0 < n_out; r0 += 4) {
        for (int dr = 0; dr < 4; ++dr) {
            float* dst_row = rows4.data() + (size_t)dr * (size_t)n_in;
            if (!strata::quant::dequant_row(qtype, src_base + (size_t)(r0 + dr) * row_bytes, dst_row, n_in)) {
                return false;
            }
            float amax = 0.0f;
            for (int c = 0; c < n_in; ++c) amax = (std::max)(amax, std::fabs(dst_row[c]));
            const float sc = (amax > 0.0f) ? amax : 1.0f;
            h_scales[(size_t)(r0 + dr)] = sc;
            const float inv_sc = 1.0f / sc;
            for (int c = 0; c < n_in; ++c) dst_row[c] = (std::max)(-1.0f, (std::min)(1.0f, dst_row[c] * inv_sc));
        }

        for (uint32_t c0 = 0; c0 < (uint32_t)n_in; c0 += 4u) {
            float blk[16];
            float mn = 1e30f, mx = -1e30f;
            for (int dr = 0; dr < 4; ++dr) {
                const float* rp = rows4.data() + (size_t)dr * (size_t)n_in + c0;
                for (int dc = 0; dc < 4; ++dc) {
                    const float v = rp[dc];
                    blk[dr * 4 + dc] = v;
                    mn = (std::min)(mn, v);
                    mx = (std::max)(mx, v);
                }
            }
            int i0 = (std::max)(-127, (std::min)(127, (int)std::lrint(mx * 127.0f)));
            int i1 = (std::max)(-127, (std::min)(127, (int)std::lrint(mn * 127.0f)));
            if (i0 == i1) { if (i0 < 127) i0++; else i1--; }
            if (i0 < i1) std::swap(i0, i1);
            int8_t best_e0 = (int8_t)i0, best_e1 = (int8_t)i1;
            float pal0[8];
            bc4_rdna4_palette(best_e0, best_e1, pal0);
            uint64_t best_bits = 0;
            float best_err = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int best_k = 0;
                float best_d = std::fabs(blk[j] - pal0[0]);
                for (int k = 1; k < 8; ++k) {
                    const float d = std::fabs(blk[j] - pal0[k]);
                    if (d < best_d) { best_d = d; best_k = k; }
                }
                best_bits |= (uint64_t)best_k << (3 * j);
                best_err += best_d * best_d;
            }
            // Mode 1 outlier check
            float in_mn = 1e30f, in_mx = -1e30f;
            int n_in_blk = 0;
            for (int j = 0; j < 16; ++j) {
                if (std::fabs(blk[j]) < 0.85f) {
                    in_mn = (std::min)(in_mn, blk[j]);
                    in_mx = (std::max)(in_mx, blk[j]);
                    ++n_in_blk;
                }
            }
            if (n_in_blk >= 2 && n_in_blk < 16) {
                int m1_0 = (std::max)(-127, (std::min)(127, (int)std::lrint(in_mn * 127.0f)));
                int m1_1 = (std::max)(-127, (std::min)(127, (int)std::lrint(in_mx * 127.0f)));
                if (m1_0 > m1_1) std::swap(m1_0, m1_1);
                float pal1[8];
                bc4_rdna4_palette((int8_t)m1_0, (int8_t)m1_1, pal1);
                uint64_t bits1 = 0;
                float err1 = 0.0f;
                for (int j = 0; j < 16; ++j) {
                    int best_k = 0;
                    float best_d = std::fabs(blk[j] - pal1[0]);
                    for (int k = 1; k < 8; ++k) {
                        const float d = std::fabs(blk[j] - pal1[k]);
                        if (d < best_d) { best_d = d; best_k = k; }
                    }
                    bits1 |= (uint64_t)best_k << (3 * j);
                    err1 += best_d * best_d;
                }
                if (err1 < best_err) {
                    best_e0 = (int8_t)m1_0; best_e1 = (int8_t)m1_1; best_bits = bits1;
                }
            }
            uint8_t* dst = h_bc4.data() + ((size_t)(r0 / 4) * kb + (c0 / 4u)) * 8u;
            dst[0] = (uint8_t)best_e0;
            dst[1] = (uint8_t)best_e1;
            for (int b = 0; b < 6; ++b) dst[2 + b] = (uint8_t)((best_bits >> (8 * b)) & 0xFFu);
        }
    }

    void* d_bc4 = nullptr;
    float* d_scales = nullptr;
    if (cudaMalloc(&d_bc4, bc4_bytes) != cudaSuccess ||
        cudaMalloc(&d_scales, (size_t)n_out * sizeof(float)) != cudaSuccess) {
        if (d_bc4) (void)cudaFree(d_bc4);
        if (d_scales) (void)cudaFree(d_scales);
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(d_bc4) & 255u) != 0 ||
        cudaMemcpy(d_bc4, h_bc4.data(), bc4_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_scales, h_scales.data(), (size_t)n_out * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaFree(d_bc4);
        (void)cudaFree(d_scales);
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(g_bc4_mu);
        auto it = g_bc4_reg.find(dev_weights);
        if (it != g_bc4_reg.end()) {
            (void)cudaFree(it->second.d_bc4);
            (void)cudaFree(it->second.d_scales);
        }
        g_bc4_reg[dev_weights] = Bc4RegEntry{d_bc4, d_scales, n_in, n_out};
    }
    std::fprintf(stderr, "strata: BC4 packed %s (%dx%d, %.2f MiB)\n",
                 name ? name : "?", n_out, n_in, (double)bc4_bytes / (1024.0 * 1024.0));
    return true;
}

void rdna_bc4_unpack(const void* dev_weights) {
    std::lock_guard<std::mutex> lk(g_bc4_mu);
    auto it = g_bc4_reg.find(dev_weights);
    if (it != g_bc4_reg.end()) {
        (void)cudaFree(it->second.d_bc4);
        (void)cudaFree(it->second.d_scales);
        g_bc4_reg.erase(it);
    }
}

void rdna_bc4_unpack_all() {
    std::lock_guard<std::mutex> lk(g_bc4_mu);
    for (auto& kv : g_bc4_reg) {
        (void)cudaFree(kv.second.d_bc4);
        (void)cudaFree(kv.second.d_scales);
    }
    g_bc4_reg.clear();
}

bool rdna_bc4_q81_mmvq(const void* dev_weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (!rdna_bc4_pack_enabled() || !dev_weights || !x_q8_1 || !y || ncols < 1) return false;
    if (ncols == 1) {
        if (!bc4_m1_env() || n_out < 6144) return false;
    } else if (ncols < bc4_min_t_env()) {
        return false;
    }
    Bc4RegEntry ent{};
    {
        std::lock_guard<std::mutex> lk(g_bc4_mu);
        auto it = g_bc4_reg.find(dev_weights);
        if (it == g_bc4_reg.end() || it->second.n_in != n_in || it->second.n_out != n_out) return false;
        ent = it->second;
    }

    const Bc4Srd8 srd = make_bc4_srd(ent.d_bc4, static_cast<uint32_t>(n_in), static_cast<uint32_t>(n_out));
    const Bc4Samp4 samp = make_bc4_samp();
    cudaStream_t s = (cudaStream_t) stream;
    const auto* xq = static_cast<const Q81*>(x_q8_1);

    if (ncols == 1) {
        const unsigned gx = (unsigned)(n_out / 16);
        rdna_bc4_q81_gemv_m1_kernel<false><<<gx, 128, 0, s>>>(
            srd, samp, ent.d_scales, xq, y, n_in, n_out);
    } else {
        const unsigned gx = (unsigned)(n_out / 64);
        const unsigned gy = (unsigned)((ncols + 15) / 16);
        unsigned sk = 1;
        if (gx * gy < 192 && n_in >= 1024) {
            sk = (192u + gx * gy - 1u) / (gx * gy);
            if (sk > 8u) sk = 8u;
            while (sk > 1u && ((unsigned)(n_in >> 4) / sk) < 16u) sk >>= 1;
        }
        if (sk > 1) {
            (void)cudaMemsetAsync(y, 0, (size_t)ncols * n_out * sizeof(float), s);
            rdna_bc4_q81_wmma_kernel<true><<<dim3(gx, gy, sk), 128, 0, s>>>(
                srd, samp, ent.d_scales, xq, y, n_in, n_out, ncols);
        } else {
            rdna_bc4_q81_wmma_kernel<false><<<dim3(gx, gy), 128, 0, s>>>(
                srd, samp, ent.d_scales, xq, y, n_in, n_out, ncols);
        }
    }
    return true;
}

#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_f32_mmv(const void*, const float*, float*, int, int, int, void*) { return false; }
bool rdna_bc4_supported() { return false; }
bool rdna_bc4_pack_enabled() { return false; }
int  rdna_bc4_min_n() { return 6144; }
bool rdna_bc4_pack_from_gguf(int, const void*, const void*, int, int, const char*) { return false; }
void rdna_bc4_unpack(const void*) {}
void rdna_bc4_unpack_all() {}
bool rdna_bc4_q81_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_bc4_f32_mmv(const void*, const float*, const float*, float*, int, int, int, void*) { return false; }
bool rdna_bc4_f16_mmv(const void*, const float*, const void*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::kernels

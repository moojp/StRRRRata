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
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#elif defined(__gfx1010__) || defined(__gfx1011__) || defined(__gfx1012__)
    return __dp4a(w, a, acc);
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
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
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

#else

bool rdna_q6k_enabled() { return false; }
bool rdna_q6k_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_mmvq2(const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_kq_mmvq(int, const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_kq_mmvq2(int, const void*, const void*, float*, int, int, int, void*, const void*, float*, int) { return false; }
bool rdna_q80_wmma_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q80_dpp_mmvq(const void*, const void*, float*, int, int, int, void*) { return false; }
bool rdna_q6k_f32_mmv(const void*, const float*, float*, int, int, int, void*) { return false; }

#endif

}  // namespace strata::kernels

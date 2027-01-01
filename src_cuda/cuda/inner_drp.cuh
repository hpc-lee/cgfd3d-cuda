#pragma once

#include <stddef.h>

#include "constants.hpp"
#include "fd_const.cuh"
#include "fd_t.h"
#include "lowmem.cuh"

using cgfd3d::kCmpTxx;
using cgfd3d::kCmpTxy;
using cgfd3d::kCmpTxz;
using cgfd3d::kCmpTyy;
using cgfd3d::kCmpTyz;
using cgfd3d::kCmpTzz;
using cgfd3d::kCmpVx;
using cgfd3d::kCmpVy;
using cgfd3d::kCmpVz;
using cgfd3d::NCMP;

// ---------------------------------------------------------------------------
// Fused RK combination helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void rk_combine_aux_elem(
    const rk_combine_aux_t& c, size_t iptr, float rhs) {
  if (c.stage_kind < 0) return;
  if (c.stage_kind == 0) {
    const float pv = c.pre[iptr];
    c.tmp[iptr] = pv + c.coef_a * rhs;
    c.end[iptr] = pv + c.coef_b * rhs;
  } else if (c.stage_kind == 1 || c.stage_kind == 2) {
    c.end[iptr] = c.end[iptr] + c.coef_b * rhs;
    if (c.write_next && c.rhs != nullptr) {
      c.rhs[iptr] = c.pre[iptr] + c.coef_a * rhs;
    }
  }
}

__device__ __forceinline__ void rk_combine_aux_comp(
    const rk_combine_aux_t& c, size_t layer_offset, int comp,
    size_t aux_siz, size_t iptr, float rhs) {
  const size_t off = layer_offset + static_cast<size_t>(comp) * aux_siz
                   + iptr;
  rk_combine_aux_elem(c, off, rhs);
}

template <bool UseFP16>
__device__ __forceinline__ void rk_combine_comp(
    const rk_combine_t& c, const float* scales, int comp,
    size_t siz_icmp, size_t iptr, float rhs) {
  if (c.stage_kind < 0) return;
  auto pre = wave_cview<UseFP16>(c.pre, comp, siz_icmp, scales);
  auto tmp = wave_view<UseFP16>(c.tmp, comp, siz_icmp, scales);
  auto end = wave_view<UseFP16>(c.end, comp, siz_icmp, scales);
  if (c.stage_kind == 0) {
    const float pv = pre[iptr];
    tmp[iptr] = pv + c.coef_a * rhs;
    end[iptr] = pv + c.coef_b * rhs;
  } else if (c.stage_kind == 1 || c.stage_kind == 2) {
    end[iptr] = end[iptr] + c.coef_b * rhs;
    if (c.write_next && c.rhs != nullptr) {
      auto next = wave_view<UseFP16>(c.rhs, comp, siz_icmp, scales);
      if constexpr (UseFP16) {
        const float scale = scales[comp];
        const float inv_scale = 1.0f / scale;
        const float pv = __half2float(pre.base[iptr]) * scale;
        const float rv = __half2float(
            __float2half_rn(rhs * inv_scale)) * scale;
        next.base[iptr] = __float2half_rn(
            (pv + c.coef_a * rv) * inv_scale);
      } else {
        next[iptr] = pre[iptr] + c.coef_a * rhs;
      }
    }
  }
}

// Combine the base components at a point whose right-hand side is final
// (used by PML points, the source-footprint combine pass, and acoustic).
template <bool UseFP16>
__device__ __forceinline__ void rk_combine_base_from_rhs(
    const rk_combine_t& c, const float* scales,
    const float* w_rhs, size_t siz_icmp,
    size_t iptr, int nbase) {
  if (c.stage_kind < 0) return;
  for (int comp = 0; comp < nbase; ++comp) {
    auto rhs_arr = wave_cview<UseFP16>(w_rhs, comp, siz_icmp, scales);
    rk_combine_comp<UseFP16>(
        c, scales, comp, siz_icmp, iptr, rhs_arr[iptr]);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void rk_combine_nine_from_rhs(
    const rk_combine_t& c, const float* scales,
    const float* w_rhs, size_t siz_icmp,
    size_t iptr) {
  rk_combine_base_from_rhs<UseFP16>(
      c, scales, w_rhs, siz_icmp, iptr, NCMP);
}

// ---------------------------------------------------------------------------
// Fixed 5-point DRP derivatives (compile-time direction for inner kernels)
// ---------------------------------------------------------------------------

template <int DIR, typename Arr>
__device__ __forceinline__ float fd_drp_dx(
    const Arr& f, size_t iptr) {
  const float* __restrict__ c = c_drp_coef + DIR * 5;
  if constexpr (DIR == 0) {
    return c[0] * f[iptr - 3] + c[1] * f[iptr - 2]
         + c[2] * f[iptr - 1] + c[3] * f[iptr]
         + c[4] * f[iptr + 1];
  } else {
    return c[0] * f[iptr - 1] + c[1] * f[iptr]
         + c[2] * f[iptr + 1] + c[3] * f[iptr + 2]
         + c[4] * f[iptr + 3];
  }
}

template <int DIR, typename Arr>
__device__ __forceinline__ float fd_drp_dy(
    const Arr& f, size_t iptr, size_t siz_iy) {
  const float* __restrict__ c = c_drp_coef + DIR * 5;
  if constexpr (DIR == 0) {
    return c[0] * f[iptr - 3 * siz_iy] + c[1] * f[iptr - 2 * siz_iy]
         + c[2] * f[iptr - siz_iy] + c[3] * f[iptr]
         + c[4] * f[iptr + siz_iy];
  } else {
    return c[0] * f[iptr - siz_iy] + c[1] * f[iptr]
         + c[2] * f[iptr + siz_iy] + c[3] * f[iptr + 2 * siz_iy]
         + c[4] * f[iptr + 3 * siz_iy];
  }
}

template <int DIR, typename Arr>
__device__ __forceinline__ float fd_drp_dz(
    const Arr& f, size_t iptr, size_t siz_iz) {
  const float* __restrict__ c = c_drp_coef + DIR * 5;
  if constexpr (DIR == 0) {
    return c[0] * f[iptr - 3 * siz_iz] + c[1] * f[iptr - 2 * siz_iz]
         + c[2] * f[iptr - siz_iz] + c[3] * f[iptr]
         + c[4] * f[iptr + siz_iz];
  } else {
    return c[0] * f[iptr - siz_iz] + c[1] * f[iptr]
         + c[2] * f[iptr + siz_iz] + c[3] * f[iptr + 2 * siz_iz]
         + c[4] * f[iptr + 3 * siz_iz];
  }
}

// Runtime-direction variants used by boundary kernels.
template <typename Arr>
__device__ __forceinline__ float fd_drp_axis(
    const Arr& f, size_t iptr, int dir, int axis,
    size_t siz_iy, size_t siz_iz) {
  const float* __restrict__ c = c_drp_coef + dir * 5;
  const int* __restrict__ ix = c_drp_indx + dir * 5;
  const size_t stride = (axis == 0) ? 1 : (axis == 1 ? siz_iy : siz_iz);
  float acc = c[0] * f[iptr + static_cast<size_t>(ix[0]) * stride];
  #pragma unroll
  for (int n = 1; n < 5; ++n) {
    acc += c[n] * f[iptr + static_cast<size_t>(ix[n]) * stride];
  }
  return acc;
}

// Low-order z derivative for free-surface vlow layers 1 and 2.
template <typename Arr>
__device__ __forceinline__ float fd_low_dz(
    const Arr& f, size_t iptr, int layer, int dir,
    size_t siz_iz) {
  const int len = c_fdz_low_len[layer];
  const int* __restrict__ ix = c_fdz_low_indx[layer][dir];
  const float* __restrict__ c = c_fdz_low_coef[layer][dir];
  float acc = c[0] * f[iptr + static_cast<size_t>(ix[0]) * siz_iz];
  for (int n = 1; n < len; ++n) {
    acc += c[n] * f[iptr + static_cast<size_t>(ix[n]) * siz_iz];
  }
  return acc;
}

#ifndef INNER_BLOCK_X
#define INNER_BLOCK_X 32
#endif
#ifndef INNER_BLOCK_Y
#define INNER_BLOCK_Y 4
#endif
#ifndef INNER_BLOCK_Z
#define INNER_BLOCK_Z 2
#endif
#ifndef INNER_SET_MAX_L1_3D
#define INNER_SET_MAX_L1_3D(kernel) \
  do { \
    cudaFuncSetAttribute(kernel<0, 0, 0>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<0, 0, 1>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<0, 1, 0>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<0, 1, 1>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<1, 0, 0>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<1, 0, 1>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<1, 1, 0>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
    cudaFuncSetAttribute(kernel<1, 1, 1>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, \
        cudaSharedmemCarveoutMaxL1); \
  } while (0)
#endif

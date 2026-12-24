/*******************************************************************************
 * Viscoelastic isotropic 3D operators: GMB memory variables, free-surface
 * stress rotation, and Graves-Q attenuation.
 ******************************************************************************/

#include "sv_curv_col_vis_iso_gpu.h"

#include "constants.hpp"
#include "cuda_common.h"
#include "inner_drp.cuh"
#include "scaled_views.cuh"
#include "medium_view.hpp"

namespace {

using cgfd3d::MediumView;
using cgfd3d::NCMP;
using cgfd3d::atten_component;
using cgfd3d::kCmpTxx;
using cgfd3d::kCmpTxy;
using cgfd3d::kCmpTxz;
using cgfd3d::kCmpTyy;
using cgfd3d::kCmpTyz;
using cgfd3d::kCmpTzz;
using cgfd3d::kCmpVx;
using cgfd3d::kCmpVy;
using cgfd3d::kCmpVz;

__device__ __forceinline__ void matmul3(
    const float a[3][3], const float b[3][3], float c[3][3]) {
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      c[i][j] = 0.0f;
      for (int k = 0; k < 3; ++k) {
        c[i][j] += a[i][k] * b[k][j];
      }
    }
  }
}

template <bool UseFP16>
__device__ __forceinline__ void vis_iso_atten_body(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    MediumView mv, rk_combine_t comb, const float* scales) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int iz = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
  if (ix >= ni || iy >= nj || iz >= nk) return;

  const size_t iptr = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy
                    + static_cast<size_t>(iz + nk1) * siz_iz;
  const cgfd3d::BaseWave<UseFP16, true> cur(w_cur, siz_icmp, scales);
  cgfd3d::BaseWave<UseFP16, false> rhs(w_rhs, siz_icmp, scales);
  const cgfd3d::ScaledMediumView<UseFP16> cmv(mv, scales);


  auto hTxx = rhs.Txx;
  auto hTyy = rhs.Tyy;
  auto hTzz = rhs.Tzz;
  auto hTxy = rhs.Txy;
  auto hTxz = rhs.Txz;
  auto hTyz = rhs.Tyz;

  const float lam = cmv.lambda[iptr];
  const float mu = cmv.mu[iptr];

  const float hxx = hTxx[iptr];
  const float hyy = hTyy[iptr];
  const float hzz = hTzz[iptr];
  const float hxy = hTxy[iptr];
  const float hxz = hTxz[iptr];
  const float hyz = hTyz[iptr];

  const float sum_h = (hxx + hyy + hzz) / (3 * lam + 2 * mu);
  const float evxx = ((2.0f * hxx - hyy - hzz) / (2 * mu) + sum_h) / 3.0f;
  const float evyy = ((2.0f * hyy - hxx - hzz) / (2 * mu) + sum_h) / 3.0f;
  const float evzz = ((2.0f * hzz - hxx - hyy) / (2 * mu) + sum_h) / 3.0f;
  const float evxy = hxy / mu * 0.5f;
  const float evxz = hxz / mu * 0.5f;
  const float evyz = hyz / mu * 0.5f;

  float sum_jxyz = 0.0f;
  float sum_jxx = 0.0f, sum_jyy = 0.0f, sum_jzz = 0.0f;
  float sum_jxy = 0.0f, sum_jxz = 0.0f, sum_jyz = 0.0f;

  for (int m = 0; m < mv.nmaxwell; ++m) {
    const int b = atten_component(m, 0);
    auto Jxx = wave_cview<UseFP16>(w_cur, b + 0, siz_icmp, scales);
    auto Jyy = wave_cview<UseFP16>(w_cur, b + 1, siz_icmp, scales);
    auto Jzz = wave_cview<UseFP16>(w_cur, b + 2, siz_icmp, scales);
    auto Jxy = wave_cview<UseFP16>(w_cur, b + 3, siz_icmp, scales);
    auto Jxz = wave_cview<UseFP16>(w_cur, b + 4, siz_icmp, scales);
    auto Jyz = wave_cview<UseFP16>(w_cur, b + 5, siz_icmp, scales);
    auto hJxx = wave_view<UseFP16>(w_rhs, b + 0, siz_icmp, scales);
    auto hJyy = wave_view<UseFP16>(w_rhs, b + 1, siz_icmp, scales);
    auto hJzz = wave_view<UseFP16>(w_rhs, b + 2, siz_icmp, scales);
    auto hJxy = wave_view<UseFP16>(w_rhs, b + 3, siz_icmp, scales);
    auto hJxz = wave_view<UseFP16>(w_rhs, b + 4, siz_icmp, scales);
    auto hJyz = wave_view<UseFP16>(w_rhs, b + 5, siz_icmp, scales);

    const float wlm = cmv.wl[m];
    const float nxx = wlm * (evxx - Jxx[iptr]);
    const float nyy = wlm * (evyy - Jyy[iptr]);
    const float nzz = wlm * (evzz - Jzz[iptr]);
    const float nxy = wlm * (evxy - Jxy[iptr]);
    const float nxz = wlm * (evxz - Jxz[iptr]);
    const float nyz = wlm * (evyz - Jyz[iptr]);
    hJxx[iptr] = nxx;
    hJyy[iptr] = nyy;
    hJzz[iptr] = nzz;
    hJxy[iptr] = nxy;
    hJxz[iptr] = nxz;
    hJyz[iptr] = nyz;

    const float yl = cmv.Ylam[m][iptr];
    const float ym = cmv.Ymu[m][iptr];
    sum_jxyz += yl * (Jxx[iptr] + Jyy[iptr] + Jzz[iptr]);
    sum_jxx += ym * Jxx[iptr];
    sum_jyy += ym * Jyy[iptr];
    sum_jzz += ym * Jzz[iptr];
    sum_jxy += ym * Jxy[iptr];
    sum_jxz += ym * Jxz[iptr];
    sum_jyz += ym * Jyz[iptr];

    if (comb.stage_kind >= 0) {
      rk_combine_comp<UseFP16>(comb, scales, b + 0, siz_icmp, iptr, nxx);
      rk_combine_comp<UseFP16>(comb, scales, b + 1, siz_icmp, iptr, nyy);
      rk_combine_comp<UseFP16>(comb, scales, b + 2, siz_icmp, iptr, nzz);
      rk_combine_comp<UseFP16>(comb, scales, b + 3, siz_icmp, iptr, nxy);
      rk_combine_comp<UseFP16>(comb, scales, b + 4, siz_icmp, iptr, nxz);
      rk_combine_comp<UseFP16>(comb, scales, b + 5, siz_icmp, iptr, nyz);
    }
  }

  const float mem_txx = lam * sum_jxyz + 2.0f * mu * sum_jxx;
  const float mem_tyy = lam * sum_jxyz + 2.0f * mu * sum_jyy;
  const float mem_tzz = lam * sum_jxyz + 2.0f * mu * sum_jzz;
  const float mem_txy = 2.0f * mu * sum_jxy;
  const float mem_txz = 2.0f * mu * sum_jxz;
  const float mem_tyz = 2.0f * mu * sum_jyz;

  hTxx[iptr] = hxx - mem_txx;
  hTyy[iptr] = hyy - mem_tyy;
  hTzz[iptr] = hzz - mem_tzz;
  hTxy[iptr] = hxy - mem_txy;
  hTxz[iptr] = hxz - mem_txz;
  hTyz[iptr] = hyz - mem_tyz;

  // The T components have already been RK-combined unless this point is in a
  // source footprint (bit 0), whose combine pass runs after source injection.
  const bool source_point = (comb.source_mask != nullptr) &&
                            ((comb.source_mask[iptr] & 1) != 0);
  if (comb.stage_kind >= 0 && !source_point) {
    auto adjust = [&](int comp, float mem) {
      if (comb.stage_kind == 0) {
        if (comb.tmp != nullptr) {
          auto tmp_v = wave_view<UseFP16>(comb.tmp, comp, siz_icmp, scales);
          tmp_v[iptr] = static_cast<float>(tmp_v[iptr]) - comb.coef_a * mem;
        }
        if (comb.end != nullptr) {
          auto end_v = wave_view<UseFP16>(comb.end, comp, siz_icmp, scales);
          end_v[iptr] = static_cast<float>(end_v[iptr]) - comb.coef_b * mem;
        }
      } else if (comb.end != nullptr) {
        auto end_v = wave_view<UseFP16>(comb.end, comp, siz_icmp, scales);
        end_v[iptr] = static_cast<float>(end_v[iptr]) - comb.coef_b * mem;
      }
    };
    adjust(kCmpTxx, mem_txx);
    adjust(kCmpTyy, mem_tyy);
    adjust(kCmpTzz, mem_tzz);
    adjust(kCmpTxy, mem_txy);
    adjust(kCmpTxz, mem_txz);
    adjust(kCmpTyz, mem_tyz);
  }
}

__global__ void __launch_bounds__(256)
vis_iso_atten_kernel(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    MediumView mv, rk_combine_t comb,
    int quantized, const float* scales) {
  if (quantized) {
    vis_iso_atten_body<true>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, mv, comb, scales);
  } else {
    vis_iso_atten_body<false>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, mv, comb, scales);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void vis_iso_free_rotate_body(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ni, int nj, MediumView mv,
    const float* scales) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (ix >= ni || iy >= nj) return;
  const size_t iptr = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy
                    + static_cast<size_t>(nk2) * siz_iz;
  cgfd3d::BaseWave<UseFP16, false> end_v(w_end, siz_icmp, scales);

  const size_t ij = (static_cast<size_t>(ix + ni1)
                   + static_cast<size_t>(iy + nj1) * siz_iy) * 9;
  auto Txx = end_v.Txx;
  auto Tyy = end_v.Tyy;
  auto Tzz = end_v.Tzz;
  auto Txy = end_v.Txy;
  auto Txz = end_v.Txz;
  auto Tyz = end_v.Tyz;
  const float* Dflat = mv.matD + ij;
  float D[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) D[r][c] = Dflat[r * 3 + c];
  }
  const float d11 = D[0][0], d12 = D[0][1], d13 = D[0][2];
  const float d21 = D[1][0], d22 = D[1][1], d23 = D[1][2];
  const float d31 = D[2][0], d32 = D[2][1], d33 = D[2][2];
  const float txx = Txx[iptr], tyy = Tyy[iptr], tzz = Tzz[iptr];
  const float txy = Txy[iptr], txz = Txz[iptr], tyz = Tyz[iptr];

  float Tl[3][3] = {};
  Tl[0][0] = d11 * d11 * txx + d12 * d12 * tyy + d13 * d13 * tzz
           + 2 * (d11 * d12 * txy + d11 * d13 * txz + d12 * d13 * tyz);
  Tl[0][1] = d11 * d21 * txx + d12 * d22 * tyy + d13 * d23 * tzz
           + (d11 * d22 + d12 * d21) * txy
           + (d11 * d23 + d21 * d13) * txz
           + (d12 * d23 + d22 * d13) * tyz;
  Tl[1][1] = d21 * d21 * txx + d22 * d22 * tyy + d23 * d23 * tzz
           + 2 * (d21 * d22 * txy + d21 * d23 * txz + d22 * d23 * tyz);
  Tl[1][0] = Tl[0][1];

  float DT[3][3];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) DT[r][c] = D[c][r];
  }
  float DTl[3][3], Tg[3][3];
  matmul3(DT, Tl, DTl);
  matmul3(DTl, D, Tg);
  Txx[iptr] = Tg[0][0];
  Tyy[iptr] = Tg[1][1];
  Tzz[iptr] = Tg[2][2];
  Txy[iptr] = Tg[0][1];
  Txz[iptr] = Tg[0][2];
  Tyz[iptr] = Tg[1][2];
}

__global__ void __launch_bounds__(512)
vis_iso_free_rotate_kernel(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ni, int nj, MediumView mv,
    int quantized, const float* scales) {
  if (quantized) {
    vis_iso_free_rotate_body<true>(
        w_end, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk2, ni, nj, mv, scales);
  } else {
    vis_iso_free_rotate_body<false>(
        w_end, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk2, ni, nj, mv, scales);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void graves_atten_body(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ Qs, float coef, int ncmp,
    const float* scales) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int iz = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
  if (ix >= ni || iy >= nj || iz >= nk) return;
  const size_t iptr = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy
                    + static_cast<size_t>(iz + nk1) * siz_iz;
  auto Qs_a = make_cview<UseFP16>(Qs, scales_medium(scales, 26));

  const float qatt = expf(coef / Qs_a[iptr]);
  for (int comp = 0; comp < ncmp; ++comp) {
    auto arr = wave_view<UseFP16>(w_end, comp, siz_icmp, scales);
    arr[iptr] = static_cast<float>(arr[iptr]) * qatt;
  }
}

__global__ void __launch_bounds__(256)
graves_atten_kernel(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ Qs, float coef, int ncmp,
    int quantized, const float* scales) {
  if (quantized) {
    graves_atten_body<true>(
        w_end, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, Qs, coef, ncmp, scales);
  } else {
    graves_atten_body<false>(
        w_end, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, Qs, coef, ncmp, scales);
  }
}

} // namespace

void sv_curv_col_vis_iso_atten(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const cgfd3d::MediumView& mv, rk_combine_t comb, int quantized, const float* scales) {
  dim3 block(32, 4, 2);
  dim3 grid((ni + block.x - 1) / block.x,
            (nj + block.y - 1) / block.y,
            (nk + block.z - 1) / block.z);
  vis_iso_atten_kernel<<<grid, block>>>(
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
      ni1, nj1, nk1, ni, nj, nk, mv, comb, quantized, scales);
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_vis_iso_free_rotate(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ni, int nj,
    const cgfd3d::MediumView& mv, int quantized, const float* scales) {
  if (mv.matD == nullptr) return;
  dim3 block(32, 16);
  dim3 grid((ni + block.x - 1) / block.x,
            (nj + block.y - 1) / block.y);
  vis_iso_free_rotate_kernel<<<grid, block>>>(
      w_end, siz_icmp, siz_iy, siz_iz, ni1, nj1, nk2, ni, nj, mv,
      quantized, scales);
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_vis_iso_graves_atten(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const cgfd3d::MediumView& mv, int quantized, const float* scales) {
  if (mv.Qs == nullptr) return;
  constexpr double kPi = 3.1415926535897;
  const float coef = static_cast<float>(
      -kPi * static_cast<double>(mv.qs_freq) * static_cast<double>(mv.dt));
  dim3 block(8, 8, 4);
  dim3 grid((ni + block.x - 1) / block.x,
            (nj + block.y - 1) / block.y,
            (nk + block.z - 1) / block.z);
  graves_atten_kernel<<<grid, block>>>(
      w_end, siz_icmp, siz_iy, siz_iz,
      ni1, nj1, nk1, ni, nj, nk, mv.Qs, coef, mv.ncmp,
      quantized, scales);
  CUDACHECK(cudaGetLastError());
}

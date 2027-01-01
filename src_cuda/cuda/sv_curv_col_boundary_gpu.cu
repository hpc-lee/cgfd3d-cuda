/*
 * Shared 3D boundary kernels: free-surface traction image / vlow,
 * source injection, six-face CFS-PML correction, and ABLEXP damping.
 * All media kinds share these entry points; the constitutive update and
 * auxiliary-component count dispatch on the MediumView kind.
 */

#include "sv_curv_col_boundary_gpu.cuh"

#include "constants.hpp"
#include "cuda_common.h"
#include "inner_drp.cuh"
#include "scaled_views.cuh"
#include "medium_view.hpp"

namespace {

using cgfd3d::MediumView;
using cgfd3d::kCmpTxx;
using cgfd3d::kCmpTxy;
using cgfd3d::kCmpTxz;
using cgfd3d::kCmpTyy;
using cgfd3d::kCmpTyz;
using cgfd3d::kCmpTzz;
using cgfd3d::kCmpVx;
using cgfd3d::kCmpVy;
using cgfd3d::kCmpVz;

template <typename Arr>
__device__ __forceinline__ float drp_deriv(
    const Arr& f, size_t iptr, int dir, int axis,
    size_t siz_iy, size_t siz_iz) {
  return fd_drp_axis(f, iptr, dir, axis, siz_iy, siz_iz);
}

struct StressRate {
  float xx, yy, zz, xy, xz, yz;
};

template <bool UseFP16>
__device__ __forceinline__ StressRate stress_vti_dir(
    const cgfd3d::ScaledMediumView<UseFP16>& mv, size_t iptr,
    float m0, float m1, float m2,
    float dVx, float dVy, float dVz) {
  const float c11 = mv.c11[iptr];
  const float c13 = mv.c13[iptr];
  const float c33 = mv.c33[iptr];
  const float c55 = mv.c55[iptr];
  const float c66 = mv.c66[iptr];
  const float c12 = c11 - 2.0 * c66;
  StressRate s;
  s.xx = (c11 * m0) * dVx + (c12 * m1) * dVy + (c13 * m2) * dVz;
  s.yy = (c12 * m0) * dVx + (c11 * m1) * dVy + (c13 * m2) * dVz;
  s.zz = (c13 * m0) * dVx + (c13 * m1) * dVy + (c33 * m2) * dVz;
  s.yz = (c55 * m2) * dVy + (c55 * m1) * dVz;
  s.xz = (c55 * m2) * dVx + (c55 * m0) * dVz;
  s.xy = (c66 * m1) * dVx + (c66 * m0) * dVy;
  return s;
}

template <bool UseFP16>
__device__ __forceinline__ StressRate stress_aniso_dir(
    const cgfd3d::ScaledMediumView<UseFP16>& mv, size_t iptr,
    float m0, float m1, float m2,
    float dVx, float dVy, float dVz) {
  const float c11 = mv.c11[iptr], c12 = mv.c12[iptr],
              c13 = mv.c13[iptr], c14 = mv.c14[iptr],
              c15 = mv.c15[iptr], c16 = mv.c16[iptr];
  const float c22 = mv.c22[iptr], c23 = mv.c23[iptr],
              c24 = mv.c24[iptr], c25 = mv.c25[iptr],
              c26 = mv.c26[iptr];
  const float c33 = mv.c33[iptr], c34 = mv.c34[iptr],
              c35 = mv.c35[iptr], c36 = mv.c36[iptr];
  const float c44 = mv.c44[iptr], c45 = mv.c45[iptr],
              c46 = mv.c46[iptr];
  const float c55 = mv.c55[iptr], c56 = mv.c56[iptr];
  const float c66 = mv.c66[iptr];
  StressRate s;
  s.xx = (c11 * m0 + c16 * m1 + c15 * m2) * dVx
       + (c16 * m0 + c12 * m1 + c14 * m2) * dVy
       + (c15 * m0 + c14 * m1 + c13 * m2) * dVz;
  s.yy = (c12 * m0 + c26 * m1 + c25 * m2) * dVx
       + (c26 * m0 + c22 * m1 + c24 * m2) * dVy
       + (c25 * m0 + c24 * m1 + c23 * m2) * dVz;
  s.zz = (c13 * m0 + c36 * m1 + c35 * m2) * dVx
       + (c36 * m0 + c23 * m1 + c34 * m2) * dVy
       + (c35 * m0 + c34 * m1 + c33 * m2) * dVz;
  s.yz = (c14 * m0 + c46 * m1 + c45 * m2) * dVx
       + (c46 * m0 + c24 * m1 + c44 * m2) * dVy
       + (c45 * m0 + c44 * m1 + c34 * m2) * dVz;
  s.xz = (c15 * m0 + c56 * m1 + c55 * m2) * dVx
       + (c56 * m0 + c25 * m1 + c45 * m2) * dVy
       + (c55 * m0 + c45 * m1 + c35 * m2) * dVz;
  s.xy = (c16 * m0 + c66 * m1 + c56 * m2) * dVx
       + (c66 * m0 + c26 * m1 + c46 * m2) * dVy
       + (c56 * m0 + c46 * m1 + c36 * m2) * dVz;
  return s;
}

// ---------------------------------------------------------------------------
// Free-surface traction image (velocities, top face z2) -- shared elastic
// ---------------------------------------------------------------------------
template <bool UseFP16>
__device__ __forceinline__ void free_timg_column(
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int nk2, int ix, int iy,
    const cgfd3d::BaseWave<UseFP16, true>& cur,
    cgfd3d::BaseWave<UseFP16, false>& rhs,
    const cgfd3d::ScaledMetric<UseFP16>& met,
    const cgfd3d::ScaledMediumView<UseFP16>& smv,
    int dir_x, int dir_y, int dir_z, int fdz_last, rk_combine_t comb,
    const float* scales) {
  auto Txx = cur.Txx;
  auto Tyy = cur.Tyy;
  auto Tzz = cur.Tzz;
  auto Txy = cur.Txy;
  auto Txz = cur.Txz;
  auto Tyz = cur.Tyz;
  auto hVx = rhs.Vx;
  auto hVy = rhs.Vy;
  auto hVz = rhs.Vz;
  auto xi_x = met.xi_x;
  auto xi_y = met.xi_y;
  auto xi_z = met.xi_z;
  auto eta_x = met.eta_x;
  auto eta_y = met.eta_y;
  auto eta_z = met.eta_z;
  auto zeta_x = met.zeta_x;
  auto zeta_y = met.zeta_y;
  auto zeta_z = met.zeta_z;
  auto jac = met.jac;
  auto slw = smv.slw;

  const float* __restrict__ cx = c_drp_coef + dir_x * 5;
  const float* __restrict__ cy = c_drp_coef + dir_y * 5;
  const float* __restrict__ cz = c_drp_coef + dir_z * 5;
  const int* __restrict__ ixarr = c_drp_indx + dir_x * 5;
  const int* __restrict__ iyarr = c_drp_indx + dir_y * 5;
  const int* __restrict__ izarr = c_drp_indx + dir_z * 5;

  const int k_min = nk2 - fdz_last;
  const size_t base_ij = static_cast<size_t>(ix + ni1)
                       + static_cast<size_t>(iy + nj1) * siz_iy;

  for (int k = k_min; k <= nk2; ++k) {
    const size_t iptr = base_ij + static_cast<size_t>(k) * siz_iz;
    const float slwjac = slw[iptr] / jac[iptr];
    const int n_free = nk2 - k - izarr[0];

    float vecxi[5], vecet[5], veczt[5];
    float Dx, Dy, Dz;

    #pragma unroll
    for (int n = 0; n < 5; ++n) {
      size_t p = iptr + static_cast<size_t>(ixarr[n]);
      vecxi[n] = jac[p] * (xi_x[p] * Txx[p] + xi_y[p] * Txy[p]
                          + xi_z[p] * Txz[p]);
      p = iptr + static_cast<size_t>(iyarr[n]) * siz_iy;
      vecet[n] = jac[p] * (eta_x[p] * Txx[p] + eta_y[p] * Txy[p]
                          + eta_z[p] * Txz[p]);
      if (n < n_free) {
        p = iptr + static_cast<size_t>(izarr[n]) * siz_iz;
        veczt[n] = jac[p] * (zeta_x[p] * Txx[p] + zeta_y[p] * Txy[p]
                            + zeta_z[p] * Txz[p]);
      } else if (n == n_free) {
        veczt[n] = 0.0f;
      } else {
        const int n_img = izarr[n] - 2 * (n - n_free);
        p = iptr + static_cast<size_t>(n_img) * siz_iz;
        veczt[n] = -jac[p] * (zeta_x[p] * Txx[p] + zeta_y[p] * Txy[p]
                             + zeta_z[p] * Txz[p]);
      }
    }
    Dx = cx[0]*vecxi[0] + cx[1]*vecxi[1] + cx[2]*vecxi[2]
       + cx[3]*vecxi[3] + cx[4]*vecxi[4];
    Dy = cy[0]*vecet[0] + cy[1]*vecet[1] + cy[2]*vecet[2]
       + cy[3]*vecet[3] + cy[4]*vecet[4];
    Dz = cz[0]*veczt[0] + cz[1]*veczt[1] + cz[2]*veczt[2]
       + cz[3]*veczt[3] + cz[4]*veczt[4];
    const float outVx = (Dx + Dy + Dz) * slwjac;
    hVx[iptr] = outVx;

    #pragma unroll
    for (int n = 0; n < 5; ++n) {
      size_t p = iptr + static_cast<size_t>(ixarr[n]);
      vecxi[n] = jac[p] * (xi_x[p] * Txy[p] + xi_y[p] * Tyy[p]
                          + xi_z[p] * Tyz[p]);
      p = iptr + static_cast<size_t>(iyarr[n]) * siz_iy;
      vecet[n] = jac[p] * (eta_x[p] * Txy[p] + eta_y[p] * Tyy[p]
                          + eta_z[p] * Tyz[p]);
      if (n < n_free) {
        p = iptr + static_cast<size_t>(izarr[n]) * siz_iz;
        veczt[n] = jac[p] * (zeta_x[p] * Txy[p] + zeta_y[p] * Tyy[p]
                            + zeta_z[p] * Tyz[p]);
      } else if (n == n_free) {
        veczt[n] = 0.0f;
      } else {
        const int n_img = izarr[n] - 2 * (n - n_free);
        p = iptr + static_cast<size_t>(n_img) * siz_iz;
        veczt[n] = -jac[p] * (zeta_x[p] * Txy[p] + zeta_y[p] * Tyy[p]
                             + zeta_z[p] * Tyz[p]);
      }
    }
    Dx = cx[0]*vecxi[0] + cx[1]*vecxi[1] + cx[2]*vecxi[2]
       + cx[3]*vecxi[3] + cx[4]*vecxi[4];
    Dy = cy[0]*vecet[0] + cy[1]*vecet[1] + cy[2]*vecet[2]
       + cy[3]*vecet[3] + cy[4]*vecet[4];
    Dz = cz[0]*veczt[0] + cz[1]*veczt[1] + cz[2]*veczt[2]
       + cz[3]*veczt[3] + cz[4]*veczt[4];
    const float outVy = (Dx + Dy + Dz) * slwjac;
    hVy[iptr] = outVy;

    #pragma unroll
    for (int n = 0; n < 5; ++n) {
      size_t p = iptr + static_cast<size_t>(ixarr[n]);
      vecxi[n] = jac[p] * (xi_x[p] * Txz[p] + xi_y[p] * Tyz[p]
                          + xi_z[p] * Tzz[p]);
      p = iptr + static_cast<size_t>(iyarr[n]) * siz_iy;
      vecet[n] = jac[p] * (eta_x[p] * Txz[p] + eta_y[p] * Tyz[p]
                          + eta_z[p] * Tzz[p]);
      if (n < n_free) {
        p = iptr + static_cast<size_t>(izarr[n]) * siz_iz;
        veczt[n] = jac[p] * (zeta_x[p] * Txz[p] + zeta_y[p] * Tyz[p]
                            + zeta_z[p] * Tzz[p]);
      } else if (n == n_free) {
        veczt[n] = 0.0f;
      } else {
        const int n_img = izarr[n] - 2 * (n - n_free);
        p = iptr + static_cast<size_t>(n_img) * siz_iz;
        veczt[n] = -jac[p] * (zeta_x[p] * Txz[p] + zeta_y[p] * Tyz[p]
                             + zeta_z[p] * Tzz[p]);
      }
    }
    Dx = cx[0]*vecxi[0] + cx[1]*vecxi[1] + cx[2]*vecxi[2]
       + cx[3]*vecxi[3] + cx[4]*vecxi[4];
    Dy = cy[0]*vecet[0] + cy[1]*vecet[1] + cy[2]*vecet[2]
       + cy[3]*vecet[3] + cy[4]*vecet[4];
    Dz = cz[0]*veczt[0] + cz[1]*veczt[1] + cz[2]*veczt[2]
       + cz[3]*veczt[3] + cz[4]*veczt[4];
    const float outVz = (Dx + Dy + Dz) * slwjac;
    hVz[iptr] = outVz;

    if (comb.stage_kind >= 0 &&
        (comb.source_mask == nullptr ||
         (comb.source_mask[iptr] & 3) == 0)) {
      rk_combine_comp<UseFP16>(comb, scales, kCmpVx, siz_icmp, iptr, outVx);
      rk_combine_comp<UseFP16>(comb, scales, kCmpVy, siz_icmp, iptr, outVy);
      rk_combine_comp<UseFP16>(comb, scales, kCmpVz, siz_icmp, iptr, outVz);
    }
  }
}

// ---------------------------------------------------------------------------
// Free-surface vlow (stresses, top three layers) for elastic media
// ---------------------------------------------------------------------------
template <bool UseFP16>
__device__ __forceinline__ void free_vlow_column(
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ix, int iy,
    const cgfd3d::BaseWave<UseFP16, true>& cur,
    cgfd3d::BaseWave<UseFP16, false>& rhs,
    const cgfd3d::ScaledMetric<UseFP16>& met,
    const cgfd3d::ScaledMediumView<UseFP16>& mv,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    const float* scales) {
  auto Vx = cur.Vx;
  auto Vy = cur.Vy;
  auto Vz = cur.Vz;
  auto hTxx = rhs.Txx;
  auto hTyy = rhs.Tyy;
  auto hTzz = rhs.Tzz;
  auto hTxy = rhs.Txy;
  auto hTxz = rhs.Txz;
  auto hTyz = rhs.Tyz;
  auto xi_x = met.xi_x;
  auto xi_y = met.xi_y;
  auto xi_z = met.xi_z;
  auto eta_x = met.eta_x;
  auto eta_y = met.eta_y;
  auto eta_z = met.eta_z;
  auto zeta_x = met.zeta_x;
  auto zeta_y = met.zeta_y;
  auto zeta_z = met.zeta_z;

  const size_t base_ij = static_cast<size_t>(ix + ni1)
                       + static_cast<size_t>(iy + nj1) * siz_iy;
  for (int n = 0; n < 3; ++n) {
    const int k = nk2 - n;
    const size_t iptr = base_ij + static_cast<size_t>(k) * siz_iz;
    const float xix = xi_x[iptr], xiy = xi_y[iptr], xiz = xi_z[iptr];
    const float etx = eta_x[iptr], ety = eta_y[iptr], etz = eta_z[iptr];
    const float ztx = zeta_x[iptr], zty = zeta_y[iptr], ztz = zeta_z[iptr];

    const float DxVx = drp_deriv(Vx, iptr, dir_x, 0, siz_iy, siz_iz);
    const float DxVy = drp_deriv(Vy, iptr, dir_x, 0, siz_iy, siz_iz);
    const float DxVz = drp_deriv(Vz, iptr, dir_x, 0, siz_iy, siz_iz);
    const float DyVx = drp_deriv(Vx, iptr, dir_y, 1, siz_iy, siz_iz);
    const float DyVy = drp_deriv(Vy, iptr, dir_y, 1, siz_iy, siz_iz);
    const float DyVz = drp_deriv(Vz, iptr, dir_y, 1, siz_iy, siz_iz);
    float DzVx, DzVy, DzVz;
    if (n == 0) {
      const size_t ij = (static_cast<size_t>(ix + ni1)
                       + static_cast<size_t>(iy + nj1) * siz_iy) * 9;
      const float* __restrict__ mtx = mv.matVx2Vz;
      const float* __restrict__ mty = mv.matVy2Vz;
      DzVx = mtx[ij + 0] * DxVx + mtx[ij + 1] * DxVy + mtx[ij + 2] * DxVz
           + mty[ij + 0] * DyVx + mty[ij + 1] * DyVy + mty[ij + 2] * DyVz;
      DzVy = mtx[ij + 3] * DxVx + mtx[ij + 4] * DxVy + mtx[ij + 5] * DxVz
           + mty[ij + 3] * DyVx + mty[ij + 4] * DyVy + mty[ij + 5] * DyVz;
      DzVz = mtx[ij + 6] * DxVx + mtx[ij + 7] * DxVy + mtx[ij + 8] * DxVz
           + mty[ij + 6] * DyVx + mty[ij + 7] * DyVy + mty[ij + 8] * DyVz;
    } else {
      DzVx = fd_low_dz(Vx, iptr, n, dir_z, siz_iz);
      DzVy = fd_low_dz(Vy, iptr, n, dir_z, siz_iz);
      DzVz = fd_low_dz(Vz, iptr, n, dir_z, siz_iz);
    }

    float outTxx, outTyy, outTzz, outTxy, outTxz, outTyz;
    if (mv.kind == 3) {
      const StressRate sx = stress_vti_dir<UseFP16>(mv, iptr, xix, xiy, xiz,
                                           DxVx, DxVy, DxVz);
      const StressRate sy = stress_vti_dir<UseFP16>(mv, iptr, etx, ety, etz,
                                           DyVx, DyVy, DyVz);
      const StressRate sz = stress_vti_dir<UseFP16>(mv, iptr, ztx, zty, ztz,
                                           DzVx, DzVy, DzVz);
      outTxx = (sx.xx + sy.xx) + sz.xx;
      outTyy = (sx.yy + sy.yy) + sz.yy;
      outTzz = (sx.zz + sy.zz) + sz.zz;
      outTxy = (sx.xy + sy.xy) + sz.xy;
      outTxz = (sx.xz + sy.xz) + sz.xz;
      outTyz = (sx.yz + sy.yz) + sz.yz;
    } else if (mv.kind == 4) {
      const StressRate sx = stress_aniso_dir<UseFP16>(mv, iptr, xix, xiy, xiz,
                                             DxVx, DxVy, DxVz);
      const StressRate sy = stress_aniso_dir<UseFP16>(mv, iptr, etx, ety, etz,
                                             DyVx, DyVy, DyVz);
      const StressRate sz = stress_aniso_dir<UseFP16>(mv, iptr, ztx, zty, ztz,
                                             DzVx, DzVy, DzVz);
      outTxx = (sx.xx + sy.xx) + sz.xx;
      outTyy = (sx.yy + sy.yy) + sz.yy;
      outTzz = (sx.zz + sy.zz) + sz.zz;
      outTxy = (sx.xy + sy.xy) + sz.xy;
      outTxz = (sx.xz + sy.xz) + sz.xz;
      outTyz = (sx.yz + sy.yz) + sz.yz;
    } else {
      const float lam_l = mv.lambda[iptr];
      const float mu_l = mv.mu[iptr];
      const float lam2mu = lam_l + 2.0f * mu_l;
      outTxx = lam2mu * (xix * DxVx + etx * DyVx + ztx * DzVx)
             + lam_l * (xiy * DxVy + ety * DyVy + zty * DzVy
                      + xiz * DxVz + etz * DyVz + ztz * DzVz);
      outTyy = lam2mu * (xiy * DxVy + ety * DyVy + zty * DzVy)
             + lam_l * (xix * DxVx + etx * DyVx + ztx * DzVx
                      + xiz * DxVz + etz * DyVz + ztz * DzVz);
      outTzz = lam2mu * (xiz * DxVz + etz * DyVz + ztz * DzVz)
             + lam_l * (xix * DxVx + etx * DyVx + ztx * DzVx
                      + xiy * DxVy + ety * DyVy + zty * DzVy);
      outTxy = mu_l * (xiy * DxVx + xix * DxVy
                     + ety * DyVx + etx * DyVy
                     + zty * DzVx + ztx * DzVy);
      outTxz = mu_l * (xiz * DxVx + xix * DxVz
                     + etz * DyVx + etx * DyVz
                     + ztz * DzVx + ztx * DzVz);
      outTyz = mu_l * (xiz * DxVy + xiy * DxVz
                     + etz * DyVy + ety * DyVz
                     + ztz * DzVy + zty * DzVz);
    }

    hTxx[iptr] = outTxx;
    hTyy[iptr] = outTyy;
    hTzz[iptr] = outTzz;
    hTxy[iptr] = outTxy;
    hTxz[iptr] = outTxz;
    hTyz[iptr] = outTyz;
    if (comb.stage_kind >= 0 &&
        (comb.source_mask == nullptr ||
         (comb.source_mask[iptr] & 3) == 0)) {
      rk_combine_comp<UseFP16>(comb, scales, kCmpTxx, siz_icmp, iptr, outTxx);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTyy, siz_icmp, iptr, outTyy);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTzz, siz_icmp, iptr, outTzz);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTxy, siz_icmp, iptr, outTxy);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTxz, siz_icmp, iptr, outTxz);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTyz, siz_icmp, iptr, outTyz);
    }
  }
}

// ---------------------------------------------------------------------------
// Source injection (force + moment)
// ---------------------------------------------------------------------------
template <bool UseFP16>
__device__ __forceinline__ void inject_source(
    size_t siz_icmp, int src_total_number, int src_max_nt,
    int src_max_stage, int src_max_ext, int src_it, int src_istage,
    int src_windowed, int src_window_start,
    int src_force_actived, int src_moment_actived, int is_acoustic,
    const int* __restrict__ src_it_begin, const int* __restrict__ src_it_end,
    const int* __restrict__ src_ext_num, const int* __restrict__ src_ext_indx,
    const float* __restrict__ src_ext_coef,
    const float* __restrict__ src_Fx, const float* __restrict__ src_Fy,
    const float* __restrict__ src_Fz,
    const float* __restrict__ src_Mxx, const float* __restrict__ src_Myy,
    const float* __restrict__ src_Mzz, const float* __restrict__ src_Mxy,
    const float* __restrict__ src_Mxz, const float* __restrict__ src_Myz,
    const float* __restrict__ jac, const float* __restrict__ slw,
    float* __restrict__ w_rhs, int src_idx, const float* scales) {
  if (src_idx >= src_total_number) return;
  const int it_start = src_it_begin[src_idx];
  const int it_end = src_it_end[src_idx];
  if (src_it < it_start || src_it > it_end) return;
  const int* __restrict__ pindx = src_ext_indx + src_idx * src_max_ext;
  const float* __restrict__ pcoef = src_ext_coef + src_idx * src_max_ext;
  const int base_it = src_windowed ? src_window_start : it_start;
  const int it_to_start = src_it - base_it;
  if (it_to_start < 0 || it_to_start >= src_max_nt) return;
  const size_t base = static_cast<size_t>(src_idx) * src_max_nt * src_max_stage
                    + static_cast<size_t>(it_to_start) * src_max_stage
                    + src_istage;
  float fx = 0.0f, fy = 0.0f, fz = 0.0f;
  float Mxx = 0.0f, Myy = 0.0f, Mzz = 0.0f;
  float Mxy = 0.0f, Mxz = 0.0f, Myz = 0.0f;
  if (src_force_actived == 1) {
    fx = src_Fx[base]; fy = src_Fy[base]; fz = src_Fz[base];
  }
  if (src_moment_actived == 1) {
    Mxx = src_Mxx[base];
    if (!is_acoustic) {
      Myy = src_Myy[base]; Mzz = src_Mzz[base];
      Mxy = src_Mxy[base]; Mxz = src_Mxz[base]; Myz = src_Myz[base];
    }
  }
  const cgfd3d::BaseWave<UseFP16, false> rhs(w_rhs, siz_icmp, scales);
  auto hVx = rhs.Vx;
  auto hVy = rhs.Vy;
  auto hVz = rhs.Vz;
  auto hP = rhs.Txx;
  auto hTxx = rhs.Txx;
  auto hTyy = rhs.Tyy;
  auto hTzz = rhs.Tzz;
  auto hTxy = rhs.Txy;
  auto hTxz = rhs.Txz;
  auto hTyz = rhs.Tyz;
  auto jac_a = make_cview<UseFP16>(jac, scales_metric(scales, 0));
  auto slw_a = make_cview<UseFP16>(slw, scales_medium(scales, 0));
  for (int ie = 0; ie < src_ext_num[src_idx]; ++ie) {
    const int iptr = pindx[ie];
    const float coef = pcoef[ie];
    if (src_force_actived == 1) {
      const float V = coef * slw_a[iptr] / jac_a[iptr];
      scaled_atomic_add<UseFP16>(hVx, iptr, fx * V);
      scaled_atomic_add<UseFP16>(hVy, iptr, fy * V);
      scaled_atomic_add<UseFP16>(hVz, iptr, fz * V);
    }
    if (src_moment_actived == 1) {
      const float rjac = coef / jac_a[iptr];
      if (is_acoustic) {
        scaled_atomic_add<UseFP16>(hP, iptr, -Mxx * rjac);
      } else {
        scaled_atomic_add<UseFP16>(hTxx, iptr, -Mxx * rjac);
        scaled_atomic_add<UseFP16>(hTyy, iptr, -Myy * rjac);
        scaled_atomic_add<UseFP16>(hTzz, iptr, -Mzz * rjac);
        scaled_atomic_add<UseFP16>(hTxy, iptr, -Mxy * rjac);
        scaled_atomic_add<UseFP16>(hTxz, iptr, -Mxz * rjac);
        scaled_atomic_add<UseFP16>(hTyz, iptr, -Myz * rjac);
      }
    }
  }
}

template <bool WithFree, bool UseFP16>
__global__ void __launch_bounds__(256) boundary_free_kernel(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk, int nk2,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    MediumView mv, int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    int fdz_last_indx, int fb_grid_x, const float* scales) {
  if constexpr (!WithFree) return;
  const int bid = static_cast<int>(blockIdx.x);
  const int bx = bid % fb_grid_x;
  const int by = bid / fb_grid_x;
  const int ix = bx * blockDim.x + threadIdx.x;
  const int iy = by * blockDim.y + threadIdx.y;
  if (ix >= ni || iy >= nj) return;
  const cgfd3d::BaseWave<UseFP16, true> cur(w_cur, siz_icmp, scales);
  cgfd3d::BaseWave<UseFP16, false> rhs(w_rhs, siz_icmp, scales);
  const cgfd3d::ScaledMetric<UseFP16> met(
      mv.jac, xi_x, xi_y, xi_z, eta_x, eta_y, eta_z,
      zeta_x, zeta_y, zeta_z, scales);
  const cgfd3d::ScaledMediumView<UseFP16> smv(mv, scales);
  auto Txx = cur.Txx;
  auto Tyy = cur.Tyy;
  auto Tzz = cur.Tzz;
  auto Txy = cur.Txy;
  auto Txz = cur.Txz;
  auto Tyz = cur.Tyz;
  auto Vx = cur.Vx;
  auto Vy = cur.Vy;
  auto Vz = cur.Vz;
  auto hVx = rhs.Vx;
  auto hVy = rhs.Vy;
  auto hVz = rhs.Vz;
  auto hTxx = rhs.Txx;
  auto hTyy = rhs.Tyy;
  auto hTzz = rhs.Tzz;
  auto hTxy = rhs.Txy;
  auto hTxz = rhs.Txz;
  auto hTyz = rhs.Tyz;
  (void)nk;
  free_timg_column<UseFP16>(
      siz_icmp, siz_iy, siz_iz, ni1, nj1, nk1, nk2,
      ix, iy, cur, rhs, met, smv,
      dir_x, dir_y, dir_z, fdz_last_indx, comb, scales);
  free_vlow_column<UseFP16>(
      siz_icmp, siz_iy, siz_iz, ni1, nj1, nk2, ix, iy,
      cur, rhs, met, smv,
      dir_x, dir_y, dir_z, comb, scales);
}

__global__ void __launch_bounds__(256) source_inject_kernel(
    float* w_rhs, size_t siz_icmp,
    const float* jac, const float* slw,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_windowed, int src_window_start,
    int src_force_actived, int src_moment_actived, int is_acoustic,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fy, const float* src_Fz,
    const float* src_Mxx, const float* src_Myy, const float* src_Mzz,
    const float* src_Mxy, const float* src_Mxz, const float* src_Myz,
    int quantized, const float* scales) {
  const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (quantized) {
    inject_source<true>(
        siz_icmp, src_total_number, src_max_nt, src_max_stage,
        src_max_ext, src_it, src_istage,
        src_windowed, src_window_start,
        src_force_actived, src_moment_actived, is_acoustic,
        src_it_begin, src_it_end, src_ext_num, src_ext_indx,
        src_ext_coef, src_Fx, src_Fy, src_Fz,
        src_Mxx, src_Myy, src_Mzz, src_Mxy, src_Mxz, src_Myz,
        jac, slw, w_rhs, tid, scales);
  } else {
    inject_source<false>(
        siz_icmp, src_total_number, src_max_nt, src_max_stage,
        src_max_ext, src_it, src_istage,
        src_windowed, src_window_start,
        src_force_actived, src_moment_actived, is_acoustic,
        src_it_begin, src_it_end, src_ext_num, src_ext_indx,
        src_ext_coef, src_Fx, src_Fy, src_Fz,
        src_Mxx, src_Myy, src_Mzz, src_Mxy, src_Mxz, src_Myz,
        jac, slw, w_rhs, tid, scales);
  }
}

// ---------------------------------------------------------------------------
// CFS-PML
// ---------------------------------------------------------------------------
// Full RHS accumulated across all PML faces containing one grid point.
// Keeping it in registers avoids per-face global read-modify-writes.
struct PmlWaveRhs {
  float vx, vy, vz;
  float txx, tyy, tzz, txy, txz, tyz;
};

template <bool UseFP16>
__device__ __forceinline__ float pml_load_scaled(
    const float* ptr, float scale, size_t iptr) {
  return make_cview<UseFP16>(ptr, scale)[iptr];
}

template <bool UseFP16>
__device__ __forceinline__ float pml_load_wave_rhs(
    const float* w_rhs, int comp, size_t siz_icmp, size_t iptr,
    const float* scales) {
  auto arr = wave_cview<UseFP16>(w_rhs, comp, siz_icmp, scales);
  return arr[iptr];
}

template <bool UseFP16>
__device__ __forceinline__ void pml_store_wave_rhs(
    float* w_rhs, int comp, size_t siz_icmp, size_t iptr, float value,
    const float* scales) {
  auto arr = wave_view<UseFP16>(w_rhs, comp, siz_icmp, scales);
  arr[iptr] = value;
}

template <int KIND, bool UseFP16>
__device__ __forceinline__ PmlWaveRhs load_pml_wave_rhs(
    const float* w_rhs, size_t siz_icmp, size_t iptr,
    const float* scales) {
  PmlWaveRhs r{};
  r.vx = pml_load_wave_rhs<UseFP16>(
      w_rhs, kCmpVx, siz_icmp, iptr, scales);
  r.vy = pml_load_wave_rhs<UseFP16>(
      w_rhs, kCmpVy, siz_icmp, iptr, scales);
  r.vz = pml_load_wave_rhs<UseFP16>(
      w_rhs, kCmpVz, siz_icmp, iptr, scales);
  r.txx = pml_load_wave_rhs<UseFP16>(
      w_rhs, kCmpTxx, siz_icmp, iptr, scales);
  if constexpr (KIND != 1) {
    r.tyy = pml_load_wave_rhs<UseFP16>(
        w_rhs, kCmpTyy, siz_icmp, iptr, scales);
    r.tzz = pml_load_wave_rhs<UseFP16>(
        w_rhs, kCmpTzz, siz_icmp, iptr, scales);
    r.txy = pml_load_wave_rhs<UseFP16>(
        w_rhs, kCmpTxy, siz_icmp, iptr, scales);
    r.txz = pml_load_wave_rhs<UseFP16>(
        w_rhs, kCmpTxz, siz_icmp, iptr, scales);
    r.tyz = pml_load_wave_rhs<UseFP16>(
        w_rhs, kCmpTyz, siz_icmp, iptr, scales);
  }
  return r;
}

// Normal PML points combine directly from registers.  Only external-combine
// (GMB) and source-footprint points still need the final RHS in w_rhs.
template <int KIND, bool UseFP16>
__device__ __forceinline__ void finish_pml_wave_rhs(
    const rk_combine_t& comb, float* w_rhs,
    size_t siz_icmp, size_t iptr, const PmlWaveRhs& r,
    const float* scales) {
  const bool source_pt = (comb.source_mask != nullptr) &&
                         ((comb.source_mask[iptr] & 1) != 0);
  if (comb.stage_kind < 0 || source_pt) {
    pml_store_wave_rhs<UseFP16>(
        w_rhs, kCmpVx, siz_icmp, iptr, r.vx, scales);
    pml_store_wave_rhs<UseFP16>(
        w_rhs, kCmpVy, siz_icmp, iptr, r.vy, scales);
    pml_store_wave_rhs<UseFP16>(
        w_rhs, kCmpVz, siz_icmp, iptr, r.vz, scales);
    pml_store_wave_rhs<UseFP16>(
        w_rhs, kCmpTxx, siz_icmp, iptr, r.txx, scales);
    if constexpr (KIND != 1) {
      pml_store_wave_rhs<UseFP16>(
          w_rhs, kCmpTyy, siz_icmp, iptr, r.tyy, scales);
      pml_store_wave_rhs<UseFP16>(
          w_rhs, kCmpTzz, siz_icmp, iptr, r.tzz, scales);
      pml_store_wave_rhs<UseFP16>(
          w_rhs, kCmpTxy, siz_icmp, iptr, r.txy, scales);
      pml_store_wave_rhs<UseFP16>(
          w_rhs, kCmpTxz, siz_icmp, iptr, r.txz, scales);
      pml_store_wave_rhs<UseFP16>(
          w_rhs, kCmpTyz, siz_icmp, iptr, r.tyz, scales);
    }
    return;
  }
  if (comb.stage_kind >= 0) {
    rk_combine_comp<UseFP16>(comb, scales, kCmpVx, siz_icmp, iptr, r.vx);
    rk_combine_comp<UseFP16>(comb, scales, kCmpVy, siz_icmp, iptr, r.vy);
    rk_combine_comp<UseFP16>(comb, scales, kCmpVz, siz_icmp, iptr, r.vz);
    rk_combine_comp<UseFP16>(comb, scales, kCmpTxx, siz_icmp, iptr, r.txx);
    if constexpr (KIND != 1) {
      rk_combine_comp<UseFP16>(
          comb, scales, kCmpTyy, siz_icmp, iptr, r.tyy);
      rk_combine_comp<UseFP16>(
          comb, scales, kCmpTzz, siz_icmp, iptr, r.tzz);
      rk_combine_comp<UseFP16>(
          comb, scales, kCmpTxy, siz_icmp, iptr, r.txy);
      rk_combine_comp<UseFP16>(
          comb, scales, kCmpTxz, siz_icmp, iptr, r.txz);
      rk_combine_comp<UseFP16>(
          comb, scales, kCmpTyz, siz_icmp, iptr, r.tyz);
    }
  }
}

// PML auxiliary variables are always FP32 and are combined in registers too;
// the raw auxiliary RHS is stored only for the GMB full-combine fallback.
__device__ __forceinline__ void pml_combine_or_store_aux(
    const PmlFaceDesc& fd, const rk_combine_aux_t& aux_comb,
    int comp, size_t aux_siz, size_t iptr_a, float rhs) {
  if (aux_comb.stage_kind >= 0) {
    rk_combine_aux_comp(aux_comb, fd.layer_offset, comp, aux_siz, iptr_a,
                        rhs);
  } else {
    fd.aux_rhs[static_cast<size_t>(comp) * aux_siz + iptr_a] = rhs;
  }
}

template <int KIND, bool UseFP16>
__device__ __forceinline__ StressRate pml_stress_dir(
    const cgfd3d::MediumView& mv, size_t iptr,
    float m0, float m1, float m2,
    float dVx, float dVy, float dVz, const float* scales) {
  StressRate s;
  if constexpr (KIND == 3) {
    const float c11 = pml_load_scaled<UseFP16>(
        mv.c11, scales_medium(scales, 4), iptr);
    const float c13 = pml_load_scaled<UseFP16>(
        mv.c13, scales_medium(scales, 6), iptr);
    const float c33 = pml_load_scaled<UseFP16>(
        mv.c33, scales_medium(scales, 15), iptr);
    const float c55 = pml_load_scaled<UseFP16>(
        mv.c55, scales_medium(scales, 22), iptr);
    const float c66 = pml_load_scaled<UseFP16>(
        mv.c66, scales_medium(scales, 24), iptr);
    const float c12 = c11 - 2.0f * c66;
    s.xx = (c11 * m0) * dVx + (c12 * m1) * dVy + (c13 * m2) * dVz;
    s.yy = (c12 * m0) * dVx + (c11 * m1) * dVy + (c13 * m2) * dVz;
    s.zz = (c13 * m0) * dVx + (c13 * m1) * dVy + (c33 * m2) * dVz;
    s.yz = (c55 * m2) * dVy + (c55 * m1) * dVz;
    s.xz = (c55 * m2) * dVx + (c55 * m0) * dVz;
    s.xy = (c66 * m1) * dVx + (c66 * m0) * dVy;
  } else if constexpr (KIND == 4) {
    const float c11 = pml_load_scaled<UseFP16>(mv.c11, scales_medium(scales, 4), iptr);
    const float c12 = pml_load_scaled<UseFP16>(mv.c12, scales_medium(scales, 5), iptr);
    const float c13 = pml_load_scaled<UseFP16>(mv.c13, scales_medium(scales, 6), iptr);
    const float c14 = pml_load_scaled<UseFP16>(mv.c14, scales_medium(scales, 7), iptr);
    const float c15 = pml_load_scaled<UseFP16>(mv.c15, scales_medium(scales, 8), iptr);
    const float c16 = pml_load_scaled<UseFP16>(mv.c16, scales_medium(scales, 9), iptr);
    const float c22 = pml_load_scaled<UseFP16>(mv.c22, scales_medium(scales, 10), iptr);
    const float c23 = pml_load_scaled<UseFP16>(mv.c23, scales_medium(scales, 11), iptr);
    const float c24 = pml_load_scaled<UseFP16>(mv.c24, scales_medium(scales, 12), iptr);
    const float c25 = pml_load_scaled<UseFP16>(mv.c25, scales_medium(scales, 13), iptr);
    const float c26 = pml_load_scaled<UseFP16>(mv.c26, scales_medium(scales, 14), iptr);
    const float c33 = pml_load_scaled<UseFP16>(mv.c33, scales_medium(scales, 15), iptr);
    const float c34 = pml_load_scaled<UseFP16>(mv.c34, scales_medium(scales, 16), iptr);
    const float c35 = pml_load_scaled<UseFP16>(mv.c35, scales_medium(scales, 17), iptr);
    const float c36 = pml_load_scaled<UseFP16>(mv.c36, scales_medium(scales, 18), iptr);
    const float c44 = pml_load_scaled<UseFP16>(mv.c44, scales_medium(scales, 19), iptr);
    const float c45 = pml_load_scaled<UseFP16>(mv.c45, scales_medium(scales, 20), iptr);
    const float c46 = pml_load_scaled<UseFP16>(mv.c46, scales_medium(scales, 21), iptr);
    const float c55 = pml_load_scaled<UseFP16>(mv.c55, scales_medium(scales, 22), iptr);
    const float c56 = pml_load_scaled<UseFP16>(mv.c56, scales_medium(scales, 23), iptr);
    const float c66 = pml_load_scaled<UseFP16>(mv.c66, scales_medium(scales, 24), iptr);
    s.xx = (c11 * m0 + c16 * m1 + c15 * m2) * dVx
         + (c16 * m0 + c12 * m1 + c14 * m2) * dVy
         + (c15 * m0 + c14 * m1 + c13 * m2) * dVz;
    s.yy = (c12 * m0 + c26 * m1 + c25 * m2) * dVx
         + (c26 * m0 + c22 * m1 + c24 * m2) * dVy
         + (c25 * m0 + c24 * m1 + c23 * m2) * dVz;
    s.zz = (c13 * m0 + c36 * m1 + c35 * m2) * dVx
         + (c36 * m0 + c23 * m1 + c34 * m2) * dVy
         + (c35 * m0 + c34 * m1 + c33 * m2) * dVz;
    s.yz = (c14 * m0 + c46 * m1 + c45 * m2) * dVx
         + (c46 * m0 + c24 * m1 + c44 * m2) * dVy
         + (c45 * m0 + c44 * m1 + c34 * m2) * dVz;
    s.xz = (c15 * m0 + c56 * m1 + c55 * m2) * dVx
         + (c56 * m0 + c25 * m1 + c45 * m2) * dVy
         + (c55 * m0 + c45 * m1 + c35 * m2) * dVz;
    s.xy = (c16 * m0 + c66 * m1 + c56 * m2) * dVx
         + (c66 * m0 + c26 * m1 + c46 * m2) * dVy
         + (c56 * m0 + c46 * m1 + c36 * m2) * dVz;
  } else {
    const float lam = pml_load_scaled<UseFP16>(
        mv.lambda, scales_medium(scales, 2), iptr);
    const float mu = pml_load_scaled<UseFP16>(
        mv.mu, scales_medium(scales, 3), iptr);
    const float lam2mu = lam + 2.0f * mu;
    s.xx = lam2mu * m0 * dVx + lam * m1 * dVy + lam * m2 * dVz;
    s.yy = lam * m0 * dVx + lam2mu * m1 * dVy + lam * m2 * dVz;
    s.zz = lam * m0 * dVx + lam * m1 * dVy + lam2mu * m2 * dVz;
    s.xy = mu * (m1 * dVx + m0 * dVy);
    s.xz = mu * (m2 * dVx + m0 * dVz);
    s.yz = mu * (m2 * dVy + m1 * dVz);
  }
  return s;
}

template <int KIND, bool UseFP16>
__device__ __forceinline__ void apply_pml_face_point(
    const PmlFaceDesc& fd, size_t lx, size_t ly, size_t lz,
    const cgfd3d::BaseWave<UseFP16, true>& cur,
    PmlWaveRhs& wave_rhs,
    size_t siz_iy, size_t siz_iz,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const cgfd3d::MediumView& mv,
    int dir_x, int dir_y, int dir_z,
    const rk_combine_aux_t& aux_comb,
    int top_free, int nk2, const float* scales) {
  const size_t iptr = static_cast<size_t>(lx + fd.abs_ni1)
                    + static_cast<size_t>(ly + fd.abs_nj1) * siz_iy
                    + static_cast<size_t>(lz + fd.abs_nk1) * siz_iz;
  const size_t iptr_a = (lz * static_cast<size_t>(fd.abs_nj) + ly)
                      * static_cast<size_t>(fd.abs_ni) + lx;
  const size_t aux_siz = fd.aux_siz;
  const int idxc = (fd.idim == 0) ? static_cast<int>(lx)
                 : (fd.idim == 1 ? static_cast<int>(ly)
                                 : static_cast<int>(lz));
  const float coef_D = fd.D[idxc];
  const float coef_A = fd.A[idxc];
  const float coef_B = fd.B[idxc];
  const float coef_B_minus_1 = coef_B - 1.0f;
  const int dir_ax = (fd.idim == 0) ? dir_x
                   : (fd.idim == 1 ? dir_y : dir_z);
  float m0, m1, m2;
  if (fd.idim == 0) {
    m0 = pml_load_scaled<UseFP16>(xi_x, scales_metric(scales, 1), iptr);
    m1 = pml_load_scaled<UseFP16>(xi_y, scales_metric(scales, 2), iptr);
    m2 = pml_load_scaled<UseFP16>(xi_z, scales_metric(scales, 3), iptr);
  } else if (fd.idim == 1) {
    m0 = pml_load_scaled<UseFP16>(eta_x, scales_metric(scales, 4), iptr);
    m1 = pml_load_scaled<UseFP16>(eta_y, scales_metric(scales, 5), iptr);
    m2 = pml_load_scaled<UseFP16>(eta_z, scales_metric(scales, 6), iptr);
  } else {
    m0 = pml_load_scaled<UseFP16>(zeta_x, scales_metric(scales, 7), iptr);
    m1 = pml_load_scaled<UseFP16>(zeta_y, scales_metric(scales, 8), iptr);
    m2 = pml_load_scaled<UseFP16>(zeta_z, scales_metric(scales, 9), iptr);
  }

  const float slw_l = pml_load_scaled<UseFP16>(
      mv.slw, scales_medium(scales, 0), iptr);

  if constexpr (KIND == 1) {
    {
      const float D1P = drp_deriv(
          cur.Txx, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
      const float hVx_rhs = -slw_l * (m0 * D1P);
      const float hVy_rhs = -slw_l * (m1 * D1P);
      const float hVz_rhs = -slw_l * (m2 * D1P);
      const float* pml_Vx = fd.aux_cur + kCmpVx * aux_siz;
      const float* pml_Vy = fd.aux_cur + kCmpVy * aux_siz;
      const float* pml_Vz = fd.aux_cur + kCmpVz * aux_siz;
      const float psi_vx = pml_Vx[iptr_a];
      const float psi_vy = pml_Vy[iptr_a];
      const float psi_vz = pml_Vz[iptr_a];
      const float aux_vx = coef_D * hVx_rhs - coef_A * psi_vx;
      const float aux_vy = coef_D * hVy_rhs - coef_A * psi_vy;
      const float aux_vz = coef_D * hVz_rhs - coef_A * psi_vz;
      wave_rhs.vx += coef_B_minus_1 * hVx_rhs - coef_B * psi_vx;
      wave_rhs.vy += coef_B_minus_1 * hVy_rhs - coef_B * psi_vy;
      wave_rhs.vz += coef_B_minus_1 * hVz_rhs - coef_B * psi_vz;
      pml_combine_or_store_aux(
          fd, aux_comb, kCmpVx, aux_siz, iptr_a, aux_vx);
      pml_combine_or_store_aux(
          fd, aux_comb, kCmpVy, aux_siz, iptr_a, aux_vy);
      pml_combine_or_store_aux(
          fd, aux_comb, kCmpVz, aux_siz, iptr_a, aux_vz);
    }
    {
      const float kap = pml_load_scaled<UseFP16>(
          mv.kappa, scales_medium(scales, 1), iptr);
      const float D1Vx = drp_deriv(
          cur.Vx, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
      const float D1Vy = drp_deriv(
          cur.Vy, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
      const float D1Vz = drp_deriv(
          cur.Vz, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
      const float hP_rhs = -kap * (m0 * D1Vx + m1 * D1Vy + m2 * D1Vz);
      const float* pml_P = fd.aux_cur + kCmpTxx * aux_siz;
      const float psi_p = pml_P[iptr_a];
      const float aux_p = coef_D * hP_rhs - coef_A * psi_p;
      wave_rhs.txx += coef_B_minus_1 * hP_rhs - coef_B * psi_p;
      pml_combine_or_store_aux(
          fd, aux_comb, kCmpTxx, aux_siz, iptr_a, aux_p);
    }
    return;
  }

  {
    const float D1Txx = drp_deriv(
        cur.Txx, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float D1Tyy = drp_deriv(
        cur.Tyy, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float D1Tzz = drp_deriv(
        cur.Tzz, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float D1Txy = drp_deriv(
        cur.Txy, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float D1Txz = drp_deriv(
        cur.Txz, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float D1Tyz = drp_deriv(
        cur.Tyz, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float hVx_rhs = slw_l * (m0 * D1Txx + m1 * D1Txy + m2 * D1Txz);
    const float hVy_rhs = slw_l * (m0 * D1Txy + m1 * D1Tyy + m2 * D1Tyz);
    const float hVz_rhs = slw_l * (m0 * D1Txz + m1 * D1Tyz + m2 * D1Tzz);
    const float* pml_Vx = fd.aux_cur + kCmpVx * aux_siz;
    const float* pml_Vy = fd.aux_cur + kCmpVy * aux_siz;
    const float* pml_Vz = fd.aux_cur + kCmpVz * aux_siz;
    const float psi_vx = pml_Vx[iptr_a];
    const float psi_vy = pml_Vy[iptr_a];
    const float psi_vz = pml_Vz[iptr_a];
    const float aux_vx = coef_D * hVx_rhs - coef_A * psi_vx;
    const float aux_vy = coef_D * hVy_rhs - coef_A * psi_vy;
    const float aux_vz = coef_D * hVz_rhs - coef_A * psi_vz;
    wave_rhs.vx += coef_B_minus_1 * hVx_rhs - coef_B * psi_vx;
    wave_rhs.vy += coef_B_minus_1 * hVy_rhs - coef_B * psi_vy;
    wave_rhs.vz += coef_B_minus_1 * hVz_rhs - coef_B * psi_vz;
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpVx, aux_siz, iptr_a, aux_vx);
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpVy, aux_siz, iptr_a, aux_vy);
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpVz, aux_siz, iptr_a, aux_vz);
  }

  {
    const float D1Vx = drp_deriv(
        cur.Vx, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float D1Vy = drp_deriv(
        cur.Vy, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const float D1Vz = drp_deriv(
        cur.Vz, iptr, dir_ax, fd.idim, siz_iy, siz_iz);
    const StressRate st = pml_stress_dir<KIND, UseFP16>(
        mv, iptr, m0, m1, m2, D1Vx, D1Vy, D1Vz, scales);
    const float* pml_Txx = fd.aux_cur + kCmpTxx * aux_siz;
    const float* pml_Tyy = fd.aux_cur + kCmpTyy * aux_siz;
    const float* pml_Tzz = fd.aux_cur + kCmpTzz * aux_siz;
    const float* pml_Txy = fd.aux_cur + kCmpTxy * aux_siz;
    const float* pml_Txz = fd.aux_cur + kCmpTxz * aux_siz;
    const float* pml_Tyz = fd.aux_cur + kCmpTyz * aux_siz;
    const float psi_txx = pml_Txx[iptr_a];
    const float psi_tyy = pml_Tyy[iptr_a];
    const float psi_tzz = pml_Tzz[iptr_a];
    const float psi_txy = pml_Txy[iptr_a];
    const float psi_txz = pml_Txz[iptr_a];
    const float psi_tyz = pml_Tyz[iptr_a];
    float aux_txx = coef_D * st.xx - coef_A * psi_txx;
    float aux_tyy = coef_D * st.yy - coef_A * psi_tyy;
    float aux_tzz = coef_D * st.zz - coef_A * psi_tzz;
    float aux_txy = coef_D * st.xy - coef_A * psi_txy;
    float aux_txz = coef_D * st.xz - coef_A * psi_txz;
    float aux_tyz = coef_D * st.yz - coef_A * psi_tyz;
    wave_rhs.txx += coef_B_minus_1 * st.xx - coef_B * psi_txx;
    wave_rhs.tyy += coef_B_minus_1 * st.yy - coef_B * psi_tyy;
    wave_rhs.tzz += coef_B_minus_1 * st.zz - coef_B * psi_tzz;
    wave_rhs.txy += coef_B_minus_1 * st.xy - coef_B * psi_txy;
    wave_rhs.txz += coef_B_minus_1 * st.xz - coef_B * psi_txz;
    wave_rhs.tyz += coef_B_minus_1 * st.yz - coef_B * psi_tyz;

    // Free-surface overlap correction (x/y PML faces at the top node).
    if (top_free == 1 && (fd.idim == 0 || fd.idim == 1) &&
        static_cast<int>(lz + fd.abs_nk1) == nk2) {
      const float* mtx = (fd.idim == 0) ? mv.matVx2Vz : mv.matVy2Vz;
      if (mtx != nullptr) {
        const size_t ij = (static_cast<size_t>(lx + fd.abs_ni1)
                         + static_cast<size_t>(ly + fd.abs_nj1) * siz_iy) * 9;
        const float dzVx = mtx[ij + 0] * D1Vx + mtx[ij + 1] * D1Vy
                         + mtx[ij + 2] * D1Vz;
        const float dzVy = mtx[ij + 3] * D1Vx + mtx[ij + 4] * D1Vy
                         + mtx[ij + 5] * D1Vz;
        const float dzVz = mtx[ij + 6] * D1Vx + mtx[ij + 7] * D1Vy
                         + mtx[ij + 8] * D1Vz;
        const float ztx = pml_load_scaled<UseFP16>(
            zeta_x, scales_metric(scales, 7), iptr);
        const float zty = pml_load_scaled<UseFP16>(
            zeta_y, scales_metric(scales, 8), iptr);
        const float ztz = pml_load_scaled<UseFP16>(
            zeta_z, scales_metric(scales, 9), iptr);
        const StressRate fs = pml_stress_dir<KIND, UseFP16>(
            mv, iptr, ztx, zty, ztz, dzVx, dzVy, dzVz, scales);
        wave_rhs.txx += coef_B_minus_1 * fs.xx;
        wave_rhs.tyy += coef_B_minus_1 * fs.yy;
        wave_rhs.tzz += coef_B_minus_1 * fs.zz;
        wave_rhs.txy += coef_B_minus_1 * fs.xy;
        wave_rhs.txz += coef_B_minus_1 * fs.xz;
        wave_rhs.tyz += coef_B_minus_1 * fs.yz;
        aux_txx += coef_D * fs.xx;
        aux_tyy += coef_D * fs.yy;
        aux_tzz += coef_D * fs.zz;
        aux_txy += coef_D * fs.xy;
        aux_txz += coef_D * fs.xz;
        aux_tyz += coef_D * fs.yz;
      }
    }

    pml_combine_or_store_aux(
        fd, aux_comb, kCmpTxx, aux_siz, iptr_a, aux_txx);
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpTyy, aux_siz, iptr_a, aux_tyy);
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpTzz, aux_siz, iptr_a, aux_tzz);
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpTxy, aux_siz, iptr_a, aux_txy);
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpTxz, aux_siz, iptr_a, aux_txz);
    pml_combine_or_store_aux(
        fd, aux_comb, kCmpTyz, aux_siz, iptr_a, aux_tyz);
  }
}

template <int KIND, bool UseFP16>
__device__ __forceinline__ void boundary_pml_body(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const cgfd3d::MediumView& mv,
    int dir_x, int dir_y, int dir_z, const rk_combine_t& comb,
    const rk_combine_aux_t& aux_comb,
    const PmlLaunchDesc& pml, int top_free, int nk2,
    const float* scales) {
  const cgfd3d::BaseWave<UseFP16, true> cur(w_cur, siz_icmp, scales);

  const int bid = static_cast<int>(blockIdx.x);
  int f = 0;
  while (f < pml.nfaces) {
    const PmlFaceDesc& fd = pml.faces[f];
    const int blocks = fd.grid_x * fd.grid_y * fd.grid_z;
    if (bid < fd.block_start + blocks) break;
    ++f;
  }
  if (f >= pml.nfaces) return;
  const PmlFaceDesc& owner = pml.faces[f];
  const int local = bid - owner.block_start;
  const int bx = local % owner.grid_x;
  const int by = (local / owner.grid_x) % owner.grid_y;
  const int bz = local / (owner.grid_x * owner.grid_y);
  const size_t lx = static_cast<size_t>(bx * blockDim.x + threadIdx.x);
  const size_t ly = static_cast<size_t>(by * blockDim.y + threadIdx.y);
  const size_t lz = static_cast<size_t>(bz * blockDim.z + threadIdx.z);
  if (lx >= static_cast<size_t>(owner.abs_ni) ||
      ly >= static_cast<size_t>(owner.abs_nj) ||
      lz >= static_cast<size_t>(owner.abs_nk)) {
    return;
  }
  const int ai = static_cast<int>(lx) + owner.abs_ni1;
  const int aj = static_cast<int>(ly) + owner.abs_nj1;
  const int ak = static_cast<int>(lz) + owner.abs_nk1;
  for (int g = 0; g < f; ++g) {
    const PmlFaceDesc& e = pml.faces[g];
    if (ai >= e.abs_ni1 && ai <= e.abs_ni2 &&
        aj >= e.abs_nj1 && aj <= e.abs_nj2 &&
        ak >= e.abs_nk1 && ak <= e.abs_nk2) {
      return;
    }
  }
  const size_t iptr = static_cast<size_t>(ai)
                    + static_cast<size_t>(aj) * siz_iy
                    + static_cast<size_t>(ak) * siz_iz;
  PmlWaveRhs wave_rhs = load_pml_wave_rhs<KIND, UseFP16>(
      w_rhs, siz_icmp, iptr, scales);
  for (int g = 0; g < pml.nfaces; ++g) {
    const PmlFaceDesc& e = pml.faces[g];
    if (ai >= e.abs_ni1 && ai <= e.abs_ni2 &&
        aj >= e.abs_nj1 && aj <= e.abs_nj2 &&
        ak >= e.abs_nk1 && ak <= e.abs_nk2) {
      const size_t gx = static_cast<size_t>(ai - e.abs_ni1);
      const size_t gy = static_cast<size_t>(aj - e.abs_nj1);
      const size_t gz = static_cast<size_t>(ak - e.abs_nk1);
      apply_pml_face_point<KIND, UseFP16>(
          e, gx, gy, gz, cur, wave_rhs, siz_iy, siz_iz,
          xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
          mv, dir_x, dir_y, dir_z, aux_comb, top_free, nk2, scales);
    }
  }
  finish_pml_wave_rhs<KIND, UseFP16>(
      comb, w_rhs, siz_icmp, iptr, wave_rhs, scales);
}

// KIND specializes medium dispatch: 1 acoustic, 2 elastic/viscoelastic
// isotropic, 3 VTI, 4 anisotropic.  Acoustics and isotropic elastic kernels
// use 3 blocks/SM (80 registers max) for higher occupancy.
template <int KIND>
__global__ void __launch_bounds__(256, (KIND == 1 || KIND == 2) ? 3 : 2) boundary_pml_kernel(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    MediumView mv,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    rk_combine_aux_t aux_comb,
    PmlLaunchDesc pml, int top_free, int nk2,
    int quantized, const float* scales) {
  if (quantized) {
    boundary_pml_body<KIND, true>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
        mv, dir_x, dir_y, dir_z, comb, aux_comb,
        pml, top_free, nk2, scales);
  } else {
    boundary_pml_body<KIND, false>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
        mv, dir_x, dir_y, dir_z, comb, aux_comb,
        pml, top_free, nk2, scales);
  }
}

__global__ void __launch_bounds__(256) source_combine_kernel(
    float* w_rhs, size_t siz_icmp, int nbase, int count,
    const int* index, rk_combine_t comb,
    int quantized, const float* scales) {
  const int tid = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= count) return;
  const size_t iptr = static_cast<size_t>(index[tid]);
  if (quantized) {
    rk_combine_base_from_rhs<true>(comb, scales, w_rhs, siz_icmp, iptr, nbase);
  } else {
    rk_combine_base_from_rhs<false>(comb, scales, w_rhs, siz_icmp, iptr, nbase);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void ablexp_apply_body(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* Ex, const float* Ey, const float* Ez, int nbase,
    const float* scales) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int iz = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
  if (ix >= ni || iy >= nj || iz >= nk) return;
  const int ai = ix + ni1;
  const int aj = iy + nj1;
  const int ak = iz + nk1;
  float mask = Ex[ai] < Ey[aj] ? Ex[ai] : Ey[aj];
  if (mask > Ez[ak]) mask = Ez[ak];
  const size_t iptr = static_cast<size_t>(ai)
                    + static_cast<size_t>(aj) * siz_iy
                    + static_cast<size_t>(ak) * siz_iz;
  for (int comp = 0; comp < nbase; ++comp) {
    auto arr = wave_view<UseFP16>(w_end, comp, siz_icmp, scales);
    arr[iptr] = static_cast<float>(arr[iptr]) * mask;
  }
}

__global__ void __launch_bounds__(256) ablexp_apply_kernel(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* Ex, const float* Ey, const float* Ez, int nbase,
    int quantized, const float* scales) {
  if (quantized) {
    ablexp_apply_body<true>(
        w_end, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, Ex, Ey, Ez, nbase, scales);
  } else {
    ablexp_apply_body<false>(
        w_end, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, Ex, Ey, Ez, nbase, scales);
  }
}

} // namespace

void sv_curv_col_boundary_free_elastic(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk, int nk2,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const cgfd3d::MediumView& mv,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    int top_free, int fdz_last_indx, int quantized, const float* scales) {
  if (!top_free) return;
  constexpr int kBlockX = 32;
  constexpr int kBlockY = 8;
  const int fb_grid_x = (ni + kBlockX - 1) / kBlockX;
  const int fb_grid_y = (nj + kBlockY - 1) / kBlockY;
  const int free_blocks = fb_grid_x * fb_grid_y;
  if (free_blocks <= 0) return;
  dim3 block(kBlockX, kBlockY);
  dim3 grid(static_cast<unsigned>(free_blocks));
  if (quantized) {
    boundary_free_kernel<true, true><<<grid, block>>>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, nk2,
        xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
        mv, dir_x, dir_y, dir_z, comb, fdz_last_indx, fb_grid_x, scales);
  } else {
    boundary_free_kernel<true, false><<<grid, block>>>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk, nk2,
        xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
        mv, dir_x, dir_y, dir_z, comb, fdz_last_indx, fb_grid_x, scales);
  }
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_boundary_source(
    float* w_rhs, size_t siz_icmp,
    const float* jac, const float* slw,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_windowed, int src_window_start,
    int src_force_actived, int src_moment_actived, int is_acoustic,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fy, const float* src_Fz,
    const float* src_Mxx, const float* src_Myy, const float* src_Mzz,
    const float* src_Mxy, const float* src_Mxz, const float* src_Myz,
    int quantized, const float* scales) {
  if (src_total_number <= 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((src_total_number + 255) / 256));
  source_inject_kernel<<<grid, block>>>(
      w_rhs, siz_icmp, jac, slw,
      src_total_number, src_max_nt, src_max_stage, src_max_ext,
      src_it, src_istage, src_windowed, src_window_start,
      src_force_actived, src_moment_actived,
      is_acoustic, src_it_begin, src_it_end, src_ext_num, src_ext_indx,
      src_ext_coef, src_Fx, src_Fy, src_Fz,
      src_Mxx, src_Myy, src_Mzz, src_Mxy, src_Mxz, src_Myz,
      quantized, scales);
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_boundary_pml(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const cgfd3d::MediumView& mv, int nbase,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    rk_combine_aux_t aux_comb,
    PmlLaunchDesc pml, int top_free, int nk2,
    int quantized, const float* scales) {
  if (pml.total_blocks <= 0) return;
  (void)nbase;
  dim3 block(32, 4, 2);
  dim3 grid(static_cast<unsigned>(pml.total_blocks));
#define CG3D_PML_LAUNCH(KIND) \
  boundary_pml_kernel<KIND><<<grid, block>>>( \
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz, \
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z, \
      mv, dir_x, dir_y, dir_z, comb, \
      aux_comb, pml, top_free, nk2, \
      quantized, scales)
  if (mv.kind == 1) {
    CG3D_PML_LAUNCH(1);
  } else if (mv.kind == 3) {
    CG3D_PML_LAUNCH(3);
  } else if (mv.kind == 4) {
    CG3D_PML_LAUNCH(4);
  } else {
    CG3D_PML_LAUNCH(2);
  }
#undef CG3D_PML_LAUNCH
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_boundary_source_combine(
    float* w_rhs, size_t siz_icmp, int nbase, int count,
    const int* index, rk_combine_t comb,
    int quantized, const float* scales) {
  if (comb.stage_kind < 0 || count <= 0 || index == nullptr) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((count + 255) / 256));
  source_combine_kernel<<<grid, block>>>(
      w_rhs, siz_icmp, nbase, count, index, comb, quantized, scales);
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_ablexp_apply(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* Ex, const float* Ey, const float* Ez,
    int nbase, int enabled, int quantized, const float* scales) {
  if (!enabled || Ex == nullptr || Ey == nullptr || Ez == nullptr) return;
  dim3 block(32, 4, 2);
  dim3 grid((ni + block.x - 1) / block.x,
            (nj + block.y - 1) / block.y,
            (nk + block.z - 1) / block.z);
  ablexp_apply_kernel<<<grid, block>>>(
      w_end, siz_icmp, siz_iy, siz_iz,
      ni1, nj1, nk1, ni, nj, nk, Ex, Ey, Ez, nbase,
      quantized, scales);
  CUDACHECK(cudaGetLastError());
}

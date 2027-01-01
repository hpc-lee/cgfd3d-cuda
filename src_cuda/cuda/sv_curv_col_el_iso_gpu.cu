/*******************************************************************************
 * Isotropic elastic 3D curvilinear velocity-stress inner operator (9 comps)
 * with fused 4-stage RK combination at the kernel tail.
 ******************************************************************************/

#include "sv_curv_col_el_iso_gpu.h"

#include <stdexcept>

#include "cuda_common.h"
#include "inner_drp.cuh"
#include "scaled_views.cuh"

namespace {

template <int DX, int DY, int DZ, bool UseFP16>
__device__ __forceinline__ void el_iso_inner_body(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ xi_x, const float* __restrict__ xi_y,
    const float* __restrict__ xi_z,
    const float* __restrict__ eta_x, const float* __restrict__ eta_y,
    const float* __restrict__ eta_z,
    const float* __restrict__ zeta_x, const float* __restrict__ zeta_y,
    const float* __restrict__ zeta_z,
    const float* __restrict__ lam, const float* __restrict__ mu,
    const float* __restrict__ slw,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min, const float* scales) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int iz = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
  if (ix >= ni || iy >= nj || iz >= nk) return;

  const size_t iptr = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy
                    + static_cast<size_t>(iz + nk1) * siz_iz;

  const cgfd3d::BaseWave<UseFP16, true> cur(w_cur, siz_icmp, scales);
  cgfd3d::BaseWave<UseFP16, false> rhs(w_rhs, siz_icmp, scales);
  auto Vx = cur.Vx;
  auto Vy = cur.Vy;
  auto Vz = cur.Vz;
  auto Txx = cur.Txx;
  auto Tyy = cur.Tyy;
  auto Tzz = cur.Tzz;
  auto Txy = cur.Txy;
  auto Txz = cur.Txz;
  auto Tyz = cur.Tyz;
  auto hVx = rhs.Vx;
  auto hVy = rhs.Vy;
  auto hVz = rhs.Vz;
  auto hTxx = rhs.Txx;
  auto hTyy = rhs.Tyy;
  auto hTzz = rhs.Tzz;
  auto hTxy = rhs.Txy;
  auto hTxz = rhs.Txz;
  auto hTyz = rhs.Tyz;

  const bool masked = (comb.source_mask != nullptr) &&
                      ((comb.source_mask[iptr] & 3) != 0);
  const int k_abs = iz + nk1;
  const bool skip_vel = masked || (top_free && k_abs >= vel_fs_min);
  const bool skip_stress = masked || (top_free && k_abs >= stress_fs_min);

  auto xi_x_a = make_cview<UseFP16>(xi_x, scales_metric(scales, 1));
  auto xi_y_a = make_cview<UseFP16>(xi_y, scales_metric(scales, 2));
  auto xi_z_a = make_cview<UseFP16>(xi_z, scales_metric(scales, 3));
  auto eta_x_a = make_cview<UseFP16>(eta_x, scales_metric(scales, 4));
  auto eta_y_a = make_cview<UseFP16>(eta_y, scales_metric(scales, 5));
  auto eta_z_a = make_cview<UseFP16>(eta_z, scales_metric(scales, 6));
  auto zeta_x_a = make_cview<UseFP16>(zeta_x, scales_metric(scales, 7));
  auto zeta_y_a = make_cview<UseFP16>(zeta_y, scales_metric(scales, 8));
  auto zeta_z_a = make_cview<UseFP16>(zeta_z, scales_metric(scales, 9));
  auto slw_a = make_cview<UseFP16>(slw, scales_medium(scales, 0));

  const float xix = xi_x_a[iptr];
  const float xiy = xi_y_a[iptr];
  const float xiz = xi_z_a[iptr];
  const float etx = eta_x_a[iptr];
  const float ety = eta_y_a[iptr];
  const float etz = eta_z_a[iptr];
  const float ztx = zeta_x_a[iptr];
  const float zty = zeta_y_a[iptr];
  const float ztz = zeta_z_a[iptr];
  const float slw_l = slw_a[iptr];

  // Velocity update uses only stress derivatives; emit it before loading
  // velocity derivatives/elastic moduli to shorten live ranges.
  {
    const float DxTxx = fd_drp_dx<DX>(Txx, iptr);
    const float DyTxx = fd_drp_dy<DY>(Txx, iptr, siz_iy);
    const float DzTxx = fd_drp_dz<DZ>(Txx, iptr, siz_iz);
    const float DxTyy = fd_drp_dx<DX>(Tyy, iptr);
    const float DyTyy = fd_drp_dy<DY>(Tyy, iptr, siz_iy);
    const float DzTyy = fd_drp_dz<DZ>(Tyy, iptr, siz_iz);
    const float DxTzz = fd_drp_dx<DX>(Tzz, iptr);
    const float DyTzz = fd_drp_dy<DY>(Tzz, iptr, siz_iy);
    const float DzTzz = fd_drp_dz<DZ>(Tzz, iptr, siz_iz);
    const float DxTxy = fd_drp_dx<DX>(Txy, iptr);
    const float DyTxy = fd_drp_dy<DY>(Txy, iptr, siz_iy);
    const float DzTxy = fd_drp_dz<DZ>(Txy, iptr, siz_iz);
    const float DxTxz = fd_drp_dx<DX>(Txz, iptr);
    const float DyTxz = fd_drp_dy<DY>(Txz, iptr, siz_iy);
    const float DzTxz = fd_drp_dz<DZ>(Txz, iptr, siz_iz);
    const float DxTyz = fd_drp_dx<DX>(Tyz, iptr);
    const float DyTyz = fd_drp_dy<DY>(Tyz, iptr, siz_iy);
    const float DzTyz = fd_drp_dz<DZ>(Tyz, iptr, siz_iz);

    const float outVx = slw_l * ( xix * DxTxx + xiy * DxTxy + xiz * DxTxz
                              + etx * DyTxx + ety * DyTxy + etz * DyTxz
                              + ztx * DzTxx + zty * DzTxy + ztz * DzTxz );
    const float outVy = slw_l * ( xix * DxTxy + xiy * DxTyy + xiz * DxTyz
                              + etx * DyTxy + ety * DyTyy + etz * DyTyz
                              + ztx * DzTxy + zty * DzTyy + ztz * DzTyz );
    const float outVz = slw_l * ( xix * DxTxz + xiy * DxTyz + xiz * DxTzz
                              + etx * DyTxz + ety * DyTyz + etz * DyTzz
                              + ztx * DzTxz + zty * DzTyz + ztz * DzTzz );

    if (comb.stage_kind < 0 || skip_vel) {
      hVx[iptr] = outVx;
      hVy[iptr] = outVy;
      hVz[iptr] = outVz;
    }
    if (comb.stage_kind >= 0 && !skip_vel) {
      rk_combine_comp<UseFP16>(comb, scales, kCmpVx, siz_icmp, iptr, outVx);
      rk_combine_comp<UseFP16>(comb, scales, kCmpVy, siz_icmp, iptr, outVy);
      rk_combine_comp<UseFP16>(comb, scales, kCmpVz, siz_icmp, iptr, outVz);
    }
  }

  auto lam_a = make_cview<UseFP16>(lam, scales_medium(scales, 2));
  auto mu_a = make_cview<UseFP16>(mu, scales_medium(scales, 3));
  const float lam_l = lam_a[iptr];
  const float mu_l = mu_a[iptr];
  const float lam2mu = lam_l + 2.0f * mu_l;

  {
    const float DxVx = fd_drp_dx<DX>(Vx, iptr);
    const float DyVx = fd_drp_dy<DY>(Vx, iptr, siz_iy);
    const float DzVx = fd_drp_dz<DZ>(Vx, iptr, siz_iz);
    const float DxVy = fd_drp_dx<DX>(Vy, iptr);
    const float DyVy = fd_drp_dy<DY>(Vy, iptr, siz_iy);
    const float DzVy = fd_drp_dz<DZ>(Vy, iptr, siz_iz);
    const float DxVz = fd_drp_dx<DX>(Vz, iptr);
    const float DyVz = fd_drp_dy<DY>(Vz, iptr, siz_iy);
    const float DzVz = fd_drp_dz<DZ>(Vz, iptr, siz_iz);

    const float outTxx = lam2mu * ( xix * DxVx + etx * DyVx + ztx * DzVx )
                       + lam_l  * ( xiy * DxVy + ety * DyVy + zty * DzVy
                                  + xiz * DxVz + etz * DyVz + ztz * DzVz );
    const float outTyy = lam2mu * ( xiy * DxVy + ety * DyVy + zty * DzVy )
                       + lam_l  * ( xix * DxVx + etx * DyVx + ztx * DzVx
                                  + xiz * DxVz + etz * DyVz + ztz * DzVz );
    const float outTzz = lam2mu * ( xiz * DxVz + etz * DyVz + ztz * DzVz )
                       + lam_l  * ( xix * DxVx + etx * DyVx + ztx * DzVx
                                  + xiy * DxVy + ety * DyVy + zty * DzVy );
    const float outTxy = mu_l * ( xiy * DxVx + xix * DxVy
                                + ety * DyVx + etx * DyVy
                                + zty * DzVx + ztx * DzVy );
    const float outTxz = mu_l * ( xiz * DxVx + xix * DxVz
                                + etz * DyVx + etx * DyVz
                                + ztz * DzVx + ztx * DzVz );
    const float outTyz = mu_l * ( xiz * DxVy + xiy * DxVz
                                + etz * DyVy + ety * DyVz
                                + ztz * DzVy + zty * DzVz );

    if (comb.stage_kind < 0 || skip_stress) {
      hTxx[iptr] = outTxx;
      hTyy[iptr] = outTyy;
      hTzz[iptr] = outTzz;
      hTxy[iptr] = outTxy;
      hTxz[iptr] = outTxz;
      hTyz[iptr] = outTyz;
    }
    if (comb.stage_kind >= 0 && !skip_stress) {
      rk_combine_comp<UseFP16>(comb, scales, kCmpTxx, siz_icmp, iptr, outTxx);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTyy, siz_icmp, iptr, outTyy);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTzz, siz_icmp, iptr, outTzz);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTxy, siz_icmp, iptr, outTxy);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTxz, siz_icmp, iptr, outTxz);
      rk_combine_comp<UseFP16>(comb, scales, kCmpTyz, siz_icmp, iptr, outTyz);
    }
  }
}
template <int DX, int DY, int DZ>
__global__ void __launch_bounds__(256)
sv_curv_col_el_iso_rhs_inner_kernel(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ xi_x, const float* __restrict__ xi_y,
    const float* __restrict__ xi_z,
    const float* __restrict__ eta_x, const float* __restrict__ eta_y,
    const float* __restrict__ eta_z,
    const float* __restrict__ zeta_x, const float* __restrict__ zeta_y,
    const float* __restrict__ zeta_z,
    const float* __restrict__ lam, const float* __restrict__ mu,
    const float* __restrict__ slw,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min, int quantized, const float* scales) {
  if (quantized) {
    el_iso_inner_body<DX, DY, DZ, true>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk,
        xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
        lam, mu, slw, comb, top_free, vel_fs_min, stress_fs_min, scales);
  } else {
    el_iso_inner_body<DX, DY, DZ, false>(
        w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
        ni1, nj1, nk1, ni, nj, nk,
        xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
        lam, mu, slw, comb, top_free, vel_fs_min, stress_fs_min, scales);
  }
}

} // namespace

void sv_curv_col_el_iso_rhs_inner(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* lam, const float* mu, const float* slw,
    int dir_x, int dir_y, int dir_z,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min, int quantized, const float* scales) {
  dim3 block(INNER_BLOCK_X, INNER_BLOCK_Y, INNER_BLOCK_Z);
  static bool carveout_set = false;
  if (!carveout_set) {
    INNER_SET_MAX_L1_3D(sv_curv_col_el_iso_rhs_inner_kernel);
    carveout_set = true;
  }
  dim3 grid;
  grid.x = (ni + block.x - 1) / block.x;
  grid.y = (nj + block.y - 1) / block.y;
  grid.z = (nk + block.z - 1) / block.z;
  const int code = ((dir_x & 1) << 2) | ((dir_y & 1) << 1) | (dir_z & 1);
#define CG3D_EL_ISO_LAUNCH(DX, DY, DZ) \
  sv_curv_col_el_iso_rhs_inner_kernel<DX, DY, DZ><<<grid, block>>>( \
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz, \
      ni1, nj1, nk1, ni, nj, nk, \
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z, \
      lam, mu, slw, comb, top_free, vel_fs_min, stress_fs_min, \
      quantized, scales)
  switch (code) {
    case 0: CG3D_EL_ISO_LAUNCH(0, 0, 0); break;
    case 1: CG3D_EL_ISO_LAUNCH(0, 0, 1); break;
    case 2: CG3D_EL_ISO_LAUNCH(0, 1, 0); break;
    case 3: CG3D_EL_ISO_LAUNCH(0, 1, 1); break;
    case 4: CG3D_EL_ISO_LAUNCH(1, 0, 0); break;
    case 5: CG3D_EL_ISO_LAUNCH(1, 0, 1); break;
    case 6: CG3D_EL_ISO_LAUNCH(1, 1, 0); break;
    default: CG3D_EL_ISO_LAUNCH(1, 1, 1); break;
  }
#undef CG3D_EL_ISO_LAUNCH
  CUDACHECK(cudaGetLastError());
}

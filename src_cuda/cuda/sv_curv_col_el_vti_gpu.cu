/*******************************************************************************
 * VTI elastic 3D curvilinear velocity-stress inner operator (9 components)
 * with fused 4-stage RK combination.
 ******************************************************************************/

#include "sv_curv_col_el_vti_gpu.h"

#include "cuda_common.h"
#include "inner_drp.cuh"

namespace {

using cgfd3d::kCmpTxx;
using cgfd3d::kCmpTxy;
using cgfd3d::kCmpTxz;
using cgfd3d::kCmpTyy;
using cgfd3d::kCmpTyz;
using cgfd3d::kCmpTzz;
using cgfd3d::kCmpVx;
using cgfd3d::kCmpVy;
using cgfd3d::kCmpVz;

template <int DX, int DY, int DZ>
__device__ __forceinline__ void vti_inner_body(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ xi_x, const float* __restrict__ xi_y,
    const float* __restrict__ xi_z,
    const float* __restrict__ eta_x, const float* __restrict__ eta_y,
    const float* __restrict__ eta_z,
    const float* __restrict__ zeta_x, const float* __restrict__ zeta_y,
    const float* __restrict__ zeta_z,
    const float* __restrict__ c11, const float* __restrict__ c13,
    const float* __restrict__ c33, const float* __restrict__ c55,
    const float* __restrict__ c66, const float* __restrict__ slw,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int iz = static_cast<int>(blockIdx.z) * blockDim.z + threadIdx.z;
  if (ix >= ni || iy >= nj || iz >= nk) return;

  const size_t iptr = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy
                    + static_cast<size_t>(iz + nk1) * siz_iz;

  const float* __restrict__ Vx = w_cur + kCmpVx * siz_icmp;
  const float* __restrict__ Vy = w_cur + kCmpVy * siz_icmp;
  const float* __restrict__ Vz = w_cur + kCmpVz * siz_icmp;
  const float* __restrict__ Txx = w_cur + kCmpTxx * siz_icmp;
  const float* __restrict__ Tyy = w_cur + kCmpTyy * siz_icmp;
  const float* __restrict__ Tzz = w_cur + kCmpTzz * siz_icmp;
  const float* __restrict__ Txy = w_cur + kCmpTxy * siz_icmp;
  const float* __restrict__ Txz = w_cur + kCmpTxz * siz_icmp;
  const float* __restrict__ Tyz = w_cur + kCmpTyz * siz_icmp;

  float* __restrict__ hVx = w_rhs + kCmpVx * siz_icmp;
  float* __restrict__ hVy = w_rhs + kCmpVy * siz_icmp;
  float* __restrict__ hVz = w_rhs + kCmpVz * siz_icmp;
  float* __restrict__ hTxx = w_rhs + kCmpTxx * siz_icmp;
  float* __restrict__ hTyy = w_rhs + kCmpTyy * siz_icmp;
  float* __restrict__ hTzz = w_rhs + kCmpTzz * siz_icmp;
  float* __restrict__ hTxy = w_rhs + kCmpTxy * siz_icmp;
  float* __restrict__ hTxz = w_rhs + kCmpTxz * siz_icmp;
  float* __restrict__ hTyz = w_rhs + kCmpTyz * siz_icmp;

  const float DxVx = fd_drp_dx<DX>(Vx, iptr);
  const float DyVx = fd_drp_dy<DY>(Vx, iptr, siz_iy);
  const float DzVx = fd_drp_dz<DZ>(Vx, iptr, siz_iz);
  const float DxVy = fd_drp_dx<DX>(Vy, iptr);
  const float DyVy = fd_drp_dy<DY>(Vy, iptr, siz_iy);
  const float DzVy = fd_drp_dz<DZ>(Vy, iptr, siz_iz);
  const float DxVz = fd_drp_dx<DX>(Vz, iptr);
  const float DyVz = fd_drp_dy<DY>(Vz, iptr, siz_iy);
  const float DzVz = fd_drp_dz<DZ>(Vz, iptr, siz_iz);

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

  const float xix = xi_x[iptr], xiy = xi_y[iptr], xiz = xi_z[iptr];
  const float etx = eta_x[iptr], ety = eta_y[iptr], etz = eta_z[iptr];
  const float ztx = zeta_x[iptr], zty = zeta_y[iptr], ztz = zeta_z[iptr];
  const float slw_l = slw[iptr];
  const float C11 = c11[iptr];
  const float C13 = c13[iptr];
  const float C33 = c33[iptr];
  const float C55 = c55[iptr];
  const float C66 = c66[iptr];
  const float C12 = C11 - 2.0 * C66;

  const float outVx = slw_l * (
      xix * DxTxx + xiy * DxTxy + xiz * DxTxz
    + etx * DyTxx + ety * DyTxy + etz * DyTxz
    + ztx * DzTxx + zty * DzTxy + ztz * DzTxz);
  const float outVy = slw_l * (
      xix * DxTxy + xiy * DxTyy + xiz * DxTyz
    + etx * DyTxy + ety * DyTyy + etz * DyTyz
    + ztx * DzTxy + zty * DzTyy + ztz * DzTyz);
  const float outVz = slw_l * (
      xix * DxTxz + xiy * DxTyz + xiz * DxTzz
    + etx * DyTxz + ety * DyTyz + etz * DyTzz
    + ztx * DzTxz + zty * DzTyz + ztz * DzTzz);

  const float outTxx =
      (C11 * xix) * DxVx + (C12 * xiy) * DxVy + (C13 * xiz) * DxVz
    + (C11 * etx) * DyVx + (C12 * ety) * DyVy + (C13 * etz) * DyVz
    + (C11 * ztx) * DzVx + (C12 * zty) * DzVy + (C13 * ztz) * DzVz;
  const float outTyy =
      (C12 * xix) * DxVx + (C11 * xiy) * DxVy + (C13 * xiz) * DxVz
    + (C12 * etx) * DyVx + (C11 * ety) * DyVy + (C13 * etz) * DyVz
    + (C12 * ztx) * DzVx + (C11 * zty) * DzVy + (C13 * ztz) * DzVz;
  const float outTzz =
      (C13 * xix) * DxVx + (C13 * xiy) * DxVy + (C33 * xiz) * DxVz
    + (C13 * etx) * DyVx + (C13 * ety) * DyVy + (C33 * etz) * DyVz
    + (C13 * ztx) * DzVx + (C13 * zty) * DzVy + (C33 * ztz) * DzVz;
  const float outTyz =
      (C55 * xiz) * DxVy + (C55 * xiy) * DxVz
    + (C55 * etz) * DyVy + (C55 * ety) * DyVz
    + (C55 * ztz) * DzVy + (C55 * zty) * DzVz;
  const float outTxz =
      (C55 * xiz) * DxVx + (C55 * xix) * DxVz
    + (C55 * etz) * DyVx + (C55 * etx) * DyVz
    + (C55 * ztz) * DzVx + (C55 * ztx) * DzVz;
  const float outTxy =
      (C66 * xiy) * DxVx + (C66 * xix) * DxVy
    + (C66 * ety) * DyVx + (C66 * etx) * DyVy
    + (C66 * zty) * DzVx + (C66 * ztx) * DzVy;

  hVx[iptr] = outVx;
  hVy[iptr] = outVy;
  hVz[iptr] = outVz;
  hTxx[iptr] = outTxx;
  hTyy[iptr] = outTyy;
  hTzz[iptr] = outTzz;
  hTxy[iptr] = outTxy;
  hTxz[iptr] = outTxz;
  hTyz[iptr] = outTyz;

  if (comb.stage_kind < 0) return;
  const bool masked = (comb.source_mask != nullptr) &&
                      ((comb.source_mask[iptr] & 3) != 0);
  const int k_abs = iz + nk1;
  const bool skip_vel = masked || (top_free && k_abs >= vel_fs_min);
  const bool skip_stress = masked || (top_free && k_abs >= stress_fs_min);
  if (!skip_vel) {
    rk_combine_comp(comb, kCmpVx, siz_icmp, iptr, outVx);
    rk_combine_comp(comb, kCmpVy, siz_icmp, iptr, outVy);
    rk_combine_comp(comb, kCmpVz, siz_icmp, iptr, outVz);
  }
  if (!skip_stress) {
    rk_combine_comp(comb, kCmpTxx, siz_icmp, iptr, outTxx);
    rk_combine_comp(comb, kCmpTyy, siz_icmp, iptr, outTyy);
    rk_combine_comp(comb, kCmpTzz, siz_icmp, iptr, outTzz);
    rk_combine_comp(comb, kCmpTxy, siz_icmp, iptr, outTxy);
    rk_combine_comp(comb, kCmpTxz, siz_icmp, iptr, outTxz);
    rk_combine_comp(comb, kCmpTyz, siz_icmp, iptr, outTyz);
  }
}

template <int DX, int DY, int DZ>
__global__ void __launch_bounds__(256)
vti_inner_kernel(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* c11, const float* c13, const float* c33,
    const float* c55, const float* c66, const float* slw,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min) {
  vti_inner_body<DX, DY, DZ>(
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
      ni1, nj1, nk1, ni, nj, nk,
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
      c11, c13, c33, c55, c66, slw, comb, top_free, vel_fs_min,
      stress_fs_min);
}

} // namespace

void sv_curv_col_el_vti_rhs_inner(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* c11, const float* c13, const float* c33,
    const float* c55, const float* c66, const float* slw,
    int dir_x, int dir_y, int dir_z,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min) {
  dim3 block(INNER_BLOCK_X, INNER_BLOCK_Y, INNER_BLOCK_Z);
  dim3 grid((ni + block.x - 1) / block.x,
            (nj + block.y - 1) / block.y,
            (nk + block.z - 1) / block.z);
  const int code = ((dir_x & 1) << 2) | ((dir_y & 1) << 1) | (dir_z & 1);
#define CG3D_VTI_LAUNCH(DX, DY, DZ) \
  vti_inner_kernel<DX, DY, DZ><<<grid, block>>>( \
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz, \
      ni1, nj1, nk1, ni, nj, nk, \
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z, \
      c11, c13, c33, c55, c66, slw, comb, top_free, vel_fs_min, \
      stress_fs_min)
  switch (code) {
    case 0: CG3D_VTI_LAUNCH(0, 0, 0); break;
    case 1: CG3D_VTI_LAUNCH(0, 0, 1); break;
    case 2: CG3D_VTI_LAUNCH(0, 1, 0); break;
    case 3: CG3D_VTI_LAUNCH(0, 1, 1); break;
    case 4: CG3D_VTI_LAUNCH(1, 0, 0); break;
    case 5: CG3D_VTI_LAUNCH(1, 0, 1); break;
    case 6: CG3D_VTI_LAUNCH(1, 1, 0); break;
    default: CG3D_VTI_LAUNCH(1, 1, 1); break;
  }
#undef CG3D_VTI_LAUNCH
  CUDACHECK(cudaGetLastError());
}

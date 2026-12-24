/*******************************************************************************
 * General anisotropic elastic 3D curvilinear velocity-stress inner operator
 * (9 components, full 21 stiffnesses) with fused 4-stage RK combination.
 ******************************************************************************/

#include "sv_curv_col_el_aniso_gpu.h"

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

struct AnisoC {
  float c11, c12, c13, c14, c15, c16;
  float c22, c23, c24, c25, c26;
  float c33, c34, c35, c36;
  float c44, c45, c46;
  float c55, c56;
  float c66;
};

template <int DX, int DY, int DZ>
__device__ __forceinline__ void aniso_inner_body(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ xi_x, const float* __restrict__ xi_y,
    const float* __restrict__ xi_z,
    const float* __restrict__ eta_x, const float* __restrict__ eta_y,
    const float* __restrict__ eta_z,
    const float* __restrict__ zeta_x, const float* __restrict__ zeta_y,
    const float* __restrict__ zeta_z,
    const float* __restrict__ c11, const float* __restrict__ c12,
    const float* __restrict__ c13, const float* __restrict__ c14,
    const float* __restrict__ c15, const float* __restrict__ c16,
    const float* __restrict__ c22, const float* __restrict__ c23,
    const float* __restrict__ c24, const float* __restrict__ c25,
    const float* __restrict__ c26, const float* __restrict__ c33,
    const float* __restrict__ c34, const float* __restrict__ c35,
    const float* __restrict__ c36, const float* __restrict__ c44,
    const float* __restrict__ c45, const float* __restrict__ c46,
    const float* __restrict__ c55, const float* __restrict__ c56,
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

  const AnisoC C{
      c11[iptr], c12[iptr], c13[iptr], c14[iptr], c15[iptr], c16[iptr],
      c22[iptr], c23[iptr], c24[iptr], c25[iptr], c26[iptr],
      c33[iptr], c34[iptr], c35[iptr], c36[iptr],
      c44[iptr], c45[iptr], c46[iptr],
      c55[iptr], c56[iptr], c66[iptr]};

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
      (C.c11 * xix + C.c16 * xiy + C.c15 * xiz) * DxVx
    + (C.c16 * xix + C.c12 * xiy + C.c14 * xiz) * DxVy
    + (C.c15 * xix + C.c14 * xiy + C.c13 * xiz) * DxVz
    + (C.c11 * etx + C.c16 * ety + C.c15 * etz) * DyVx
    + (C.c16 * etx + C.c12 * ety + C.c14 * etz) * DyVy
    + (C.c15 * etx + C.c14 * ety + C.c13 * etz) * DyVz
    + (C.c11 * ztx + C.c16 * zty + C.c15 * ztz) * DzVx
    + (C.c16 * ztx + C.c12 * zty + C.c14 * ztz) * DzVy
    + (C.c15 * ztx + C.c14 * zty + C.c13 * ztz) * DzVz;

  const float outTyy =
      (C.c12 * xix + C.c26 * xiy + C.c25 * xiz) * DxVx
    + (C.c26 * xix + C.c22 * xiy + C.c24 * xiz) * DxVy
    + (C.c25 * xix + C.c24 * xiy + C.c23 * xiz) * DxVz
    + (C.c12 * etx + C.c26 * ety + C.c25 * etz) * DyVx
    + (C.c26 * etx + C.c22 * ety + C.c24 * etz) * DyVy
    + (C.c25 * etx + C.c24 * ety + C.c23 * etz) * DyVz
    + (C.c12 * ztx + C.c26 * zty + C.c25 * ztz) * DzVx
    + (C.c26 * ztx + C.c22 * zty + C.c24 * ztz) * DzVy
    + (C.c25 * ztx + C.c24 * zty + C.c23 * ztz) * DzVz;

  const float outTzz =
      (C.c13 * xix + C.c36 * xiy + C.c35 * xiz) * DxVx
    + (C.c36 * xix + C.c23 * xiy + C.c34 * xiz) * DxVy
    + (C.c35 * xix + C.c34 * xiy + C.c33 * xiz) * DxVz
    + (C.c13 * etx + C.c36 * ety + C.c35 * etz) * DyVx
    + (C.c36 * etx + C.c23 * ety + C.c34 * etz) * DyVy
    + (C.c35 * etx + C.c34 * ety + C.c33 * etz) * DyVz
    + (C.c13 * ztx + C.c36 * zty + C.c35 * ztz) * DzVx
    + (C.c36 * ztx + C.c23 * zty + C.c34 * ztz) * DzVy
    + (C.c35 * ztx + C.c34 * zty + C.c33 * ztz) * DzVz;

  const float outTyz =
      (C.c14 * xix + C.c46 * xiy + C.c45 * xiz) * DxVx
    + (C.c46 * xix + C.c24 * xiy + C.c44 * xiz) * DxVy
    + (C.c45 * xix + C.c44 * xiy + C.c34 * xiz) * DxVz
    + (C.c14 * etx + C.c46 * ety + C.c45 * etz) * DyVx
    + (C.c46 * etx + C.c24 * ety + C.c44 * etz) * DyVy
    + (C.c45 * etx + C.c44 * ety + C.c34 * etz) * DyVz
    + (C.c14 * ztx + C.c46 * zty + C.c45 * ztz) * DzVx
    + (C.c46 * ztx + C.c24 * zty + C.c44 * ztz) * DzVy
    + (C.c45 * ztx + C.c44 * zty + C.c34 * ztz) * DzVz;

  const float outTxz =
      (C.c15 * xix + C.c56 * xiy + C.c55 * xiz) * DxVx
    + (C.c56 * xix + C.c25 * xiy + C.c45 * xiz) * DxVy
    + (C.c55 * xix + C.c45 * xiy + C.c35 * xiz) * DxVz
    + (C.c15 * etx + C.c56 * ety + C.c55 * etz) * DyVx
    + (C.c56 * etx + C.c25 * ety + C.c45 * etz) * DyVy
    + (C.c55 * etx + C.c45 * ety + C.c35 * etz) * DyVz
    + (C.c15 * ztx + C.c56 * zty + C.c55 * ztz) * DzVx
    + (C.c56 * ztx + C.c25 * zty + C.c45 * ztz) * DzVy
    + (C.c55 * ztx + C.c45 * zty + C.c35 * ztz) * DzVz;

  const float outTxy =
      (C.c16 * xix + C.c66 * xiy + C.c56 * xiz) * DxVx
    + (C.c66 * xix + C.c26 * xiy + C.c46 * xiz) * DxVy
    + (C.c56 * xix + C.c46 * xiy + C.c36 * xiz) * DxVz
    + (C.c16 * etx + C.c66 * ety + C.c56 * etz) * DyVx
    + (C.c66 * etx + C.c26 * ety + C.c46 * etz) * DyVy
    + (C.c56 * etx + C.c46 * ety + C.c36 * etz) * DyVz
    + (C.c16 * ztx + C.c66 * zty + C.c56 * ztz) * DzVx
    + (C.c66 * ztx + C.c26 * zty + C.c46 * ztz) * DzVy
    + (C.c56 * ztx + C.c46 * zty + C.c36 * ztz) * DzVz;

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
aniso_inner_kernel(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* c11, const float* c12, const float* c13,
    const float* c14, const float* c15, const float* c16,
    const float* c22, const float* c23, const float* c24,
    const float* c25, const float* c26, const float* c33,
    const float* c34, const float* c35, const float* c36,
    const float* c44, const float* c45, const float* c46,
    const float* c55, const float* c56, const float* c66,
    const float* slw,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min) {
  aniso_inner_body<DX, DY, DZ>(
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
      ni1, nj1, nk1, ni, nj, nk,
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
      c11, c12, c13, c14, c15, c16, c22, c23, c24, c25, c26,
      c33, c34, c35, c36, c44, c45, c46, c55, c56, c66, slw,
      comb, top_free, vel_fs_min, stress_fs_min);
}

} // namespace

void sv_curv_col_el_aniso_rhs_inner(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* c11, const float* c12, const float* c13,
    const float* c14, const float* c15, const float* c16,
    const float* c22, const float* c23, const float* c24,
    const float* c25, const float* c26, const float* c33,
    const float* c34, const float* c35, const float* c36,
    const float* c44, const float* c45, const float* c46,
    const float* c55, const float* c56, const float* c66,
    const float* slw,
    int dir_x, int dir_y, int dir_z,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min) {
  dim3 block(INNER_BLOCK_X, INNER_BLOCK_Y, INNER_BLOCK_Z);
  dim3 grid((ni + block.x - 1) / block.x,
            (nj + block.y - 1) / block.y,
            (nk + block.z - 1) / block.z);
  const int code = ((dir_x & 1) << 2) | ((dir_y & 1) << 1) | (dir_z & 1);
#define CG3D_ANISO_LAUNCH(DX, DY, DZ) \
  aniso_inner_kernel<DX, DY, DZ><<<grid, block>>>( \
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz, \
      ni1, nj1, nk1, ni, nj, nk, \
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z, \
      c11, c12, c13, c14, c15, c16, c22, c23, c24, c25, c26, \
      c33, c34, c35, c36, c44, c45, c46, c55, c56, c66, slw, \
      comb, top_free, vel_fs_min, stress_fs_min)
  switch (code) {
    case 0: CG3D_ANISO_LAUNCH(0, 0, 0); break;
    case 1: CG3D_ANISO_LAUNCH(0, 0, 1); break;
    case 2: CG3D_ANISO_LAUNCH(0, 1, 0); break;
    case 3: CG3D_ANISO_LAUNCH(0, 1, 1); break;
    case 4: CG3D_ANISO_LAUNCH(1, 0, 0); break;
    case 5: CG3D_ANISO_LAUNCH(1, 0, 1); break;
    case 6: CG3D_ANISO_LAUNCH(1, 1, 0); break;
    default: CG3D_ANISO_LAUNCH(1, 1, 1); break;
  }
#undef CG3D_ANISO_LAUNCH
  CUDACHECK(cudaGetLastError());
}

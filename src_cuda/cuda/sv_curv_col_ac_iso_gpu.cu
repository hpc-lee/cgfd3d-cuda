/*******************************************************************************
 * Acoustic isotropic 3D curvilinear velocity-pressure operator (4 components:
 * Vx, Vy, Vz, P) with fused 4-stage RK combination.
 ******************************************************************************/

#include "sv_curv_col_ac_iso_gpu.h"

#include <stdexcept>

#include "cuda_common.h"
#include "inner_drp.cuh"

namespace {

using cgfd3d::kCmpTxx;
using cgfd3d::kCmpVx;
using cgfd3d::kCmpVy;
using cgfd3d::kCmpVz;

template <int DX, int DY, int DZ>
__device__ __forceinline__ void ac_inner_body(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ xi_x, const float* __restrict__ xi_y,
    const float* __restrict__ xi_z,
    const float* __restrict__ eta_x, const float* __restrict__ eta_y,
    const float* __restrict__ eta_z,
    const float* __restrict__ zeta_x, const float* __restrict__ zeta_y,
    const float* __restrict__ zeta_z,
    const float* __restrict__ kappa, const float* __restrict__ slw,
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
  const float* __restrict__ P = w_cur + kCmpTxx * siz_icmp;

  float* __restrict__ hVx = w_rhs + kCmpVx * siz_icmp;
  float* __restrict__ hVy = w_rhs + kCmpVy * siz_icmp;
  float* __restrict__ hVz = w_rhs + kCmpVz * siz_icmp;
  float* __restrict__ hP = w_rhs + kCmpTxx * siz_icmp;

  const float DxVx = fd_drp_dx<DX>(Vx, iptr);
  const float DyVx = fd_drp_dy<DY>(Vx, iptr, siz_iy);
  const float DzVx = fd_drp_dz<DZ>(Vx, iptr, siz_iz);
  const float DxVy = fd_drp_dx<DX>(Vy, iptr);
  const float DyVy = fd_drp_dy<DY>(Vy, iptr, siz_iy);
  const float DzVy = fd_drp_dz<DZ>(Vy, iptr, siz_iz);
  const float DxVz = fd_drp_dx<DX>(Vz, iptr);
  const float DyVz = fd_drp_dy<DY>(Vz, iptr, siz_iy);
  const float DzVz = fd_drp_dz<DZ>(Vz, iptr, siz_iz);
  const float DxP = fd_drp_dx<DX>(P, iptr);
  const float DyP = fd_drp_dy<DY>(P, iptr, siz_iy);
  const float DzP = fd_drp_dz<DZ>(P, iptr, siz_iz);

  const float xix = xi_x[iptr];
  const float xiy = xi_y[iptr];
  const float xiz = xi_z[iptr];
  const float etx = eta_x[iptr];
  const float ety = eta_y[iptr];
  const float etz = eta_z[iptr];
  const float ztx = zeta_x[iptr];
  const float zty = zeta_y[iptr];
  const float ztz = zeta_z[iptr];
  const float kap = kappa[iptr];
  const float slw_l = slw[iptr];

  const float outVx = -slw_l * (xix * DxP + etx * DyP + ztx * DzP);
  const float outVy = -slw_l * (xiy * DxP + ety * DyP + zty * DzP);
  const float outVz = -slw_l * (xiz * DxP + etz * DyP + ztz * DzP);
  const float outP = -kap * (
      xix * DxVx + etx * DyVx + ztx * DzVx
    + xiy * DxVy + ety * DyVy + zty * DzVy
    + xiz * DxVz + etz * DyVz + ztz * DzVz);

  hVx[iptr] = outVx;
  hVy[iptr] = outVy;
  hVz[iptr] = outVz;
  hP[iptr] = outP;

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
    rk_combine_comp(comb, kCmpTxx, siz_icmp, iptr, outP);
  }
}

template <int DX, int DY, int DZ>
__global__ void __launch_bounds__(256)
ac_inner_kernel(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* __restrict__ xi_x, const float* __restrict__ xi_y,
    const float* __restrict__ xi_z,
    const float* __restrict__ eta_x, const float* __restrict__ eta_y,
    const float* __restrict__ eta_z,
    const float* __restrict__ zeta_x, const float* __restrict__ zeta_y,
    const float* __restrict__ zeta_z,
    const float* __restrict__ kappa, const float* __restrict__ slw,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min) {
  ac_inner_body<DX, DY, DZ>(
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz,
      ni1, nj1, nk1, ni, nj, nk,
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z,
      kappa, slw, comb, top_free, vel_fs_min, stress_fs_min);
}

__global__ void __launch_bounds__(256)
ac_timg_pre_kernel(
    float* w_cur, int ni, int nj, int ni1, int nj1, int nk2, int nz,
    size_t siz_iy, size_t siz_iz) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (ix >= ni || iy >= nj) return;
  float* P = w_cur + kCmpTxx * (siz_iz * static_cast<size_t>(nz));
  const size_t base = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy;
  P[base + static_cast<size_t>(nk2) * siz_iz] = 0.0f;
  for (int k = nk2 + 1; k < nz; ++k) {
    const int k_phy = 2 * nk2 - k;
    if (k_phy < 0) continue;
    P[base + static_cast<size_t>(k) * siz_iz] =
        -P[base + static_cast<size_t>(k_phy) * siz_iz];
  }
}

template <int DX, int DY, int DZ>
__global__ void __launch_bounds__(256)
ac_vlow_kernel(
    const float* __restrict__ w_cur, float* __restrict__ w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk2,
    const float* __restrict__ xi_x, const float* __restrict__ xi_y,
    const float* __restrict__ xi_z,
    const float* __restrict__ eta_x, const float* __restrict__ eta_y,
    const float* __restrict__ eta_z,
    const float* __restrict__ zeta_x, const float* __restrict__ zeta_y,
    const float* __restrict__ zeta_z,
    const float* __restrict__ kappa,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (ix >= ni || iy >= nj) return;
  (void)ni1;
  (void)nj1;
  (void)nk1;
  const float* __restrict__ Vx = w_cur + kCmpVx * siz_icmp;
  const float* __restrict__ Vy = w_cur + kCmpVy * siz_icmp;
  const float* __restrict__ Vz = w_cur + kCmpVz * siz_icmp;
  float* __restrict__ hP = w_rhs + kCmpTxx * siz_icmp;

  const size_t base_ij = static_cast<size_t>(ix + ni1)
                       + static_cast<size_t>(iy + nj1) * siz_iy;
  for (int n = 0; n < 3; ++n) {
    const int k = nk2 - n;
    const size_t iptr = base_ij + static_cast<size_t>(k) * siz_iz;
    const float xix = xi_x[iptr], xiy = xi_y[iptr], xiz = xi_z[iptr];
    const float etx = eta_x[iptr], ety = eta_y[iptr], etz = eta_z[iptr];
    const float ztx = zeta_x[iptr], zty = zeta_y[iptr], ztz = zeta_z[iptr];
    const float DxVx = fd_drp_axis(Vx, iptr, DX, 0, siz_iy, siz_iz);
    const float DxVy = fd_drp_axis(Vy, iptr, DX, 0, siz_iy, siz_iz);
    const float DxVz = fd_drp_axis(Vz, iptr, DX, 0, siz_iy, siz_iz);
    const float DyVx = fd_drp_axis(Vx, iptr, DY, 1, siz_iy, siz_iz);
    const float DyVy = fd_drp_axis(Vy, iptr, DY, 1, siz_iy, siz_iz);
    const float DyVz = fd_drp_axis(Vz, iptr, DY, 1, siz_iy, siz_iz);
    float outP;
    if (n == 0) {
      outP = 0.0f;
    } else {
      const float DzVx = fd_low_dz(Vx, iptr, n, DZ, siz_iz);
      const float DzVy = fd_low_dz(Vy, iptr, n, DZ, siz_iz);
      const float DzVz = fd_low_dz(Vz, iptr, n, DZ, siz_iz);
      outP = -kappa[iptr] * (
          xix * DxVx + etx * DyVx + ztx * DzVx
        + xiy * DxVy + ety * DyVy + zty * DzVy
        + xiz * DxVz + etz * DyVz + ztz * DzVz);
    }
    hP[iptr] = outP;
    if (comb.stage_kind >= 0 &&
        (comb.source_mask == nullptr ||
         (comb.source_mask[iptr] & 3) == 0)) {
      rk_combine_comp(comb, kCmpTxx, siz_icmp, iptr, outP);
    }
  }
}

} // namespace

void sv_curv_col_ac_iso_rhs_inner(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* kappa, const float* slw,
    int dir_x, int dir_y, int dir_z,
    rk_combine_t comb, int top_free, int vel_fs_min,
    int stress_fs_min) {
  dim3 block(INNER_BLOCK_X, INNER_BLOCK_Y, INNER_BLOCK_Z);
  dim3 grid((ni + block.x - 1) / block.x,
            (nj + block.y - 1) / block.y,
            (nk + block.z - 1) / block.z);
  const int code = ((dir_x & 1) << 2) | ((dir_y & 1) << 1) | (dir_z & 1);
#define CG3D_AC_INNER(DX, DY, DZ) \
  ac_inner_kernel<DX, DY, DZ><<<grid, block>>>( \
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz, \
      ni1, nj1, nk1, ni, nj, nk, \
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z, \
      kappa, slw, comb, top_free, vel_fs_min, stress_fs_min)
  switch (code) {
    case 0: CG3D_AC_INNER(0, 0, 0); break;
    case 1: CG3D_AC_INNER(0, 0, 1); break;
    case 2: CG3D_AC_INNER(0, 1, 0); break;
    case 3: CG3D_AC_INNER(0, 1, 1); break;
    case 4: CG3D_AC_INNER(1, 0, 0); break;
    case 5: CG3D_AC_INNER(1, 0, 1); break;
    case 6: CG3D_AC_INNER(1, 1, 0); break;
    default: CG3D_AC_INNER(1, 1, 1); break;
  }
#undef CG3D_AC_INNER
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_ac_iso_timg_pre(
    float* w_cur, int ni, int nj, int ni1, int nj1, int nk2, int nz,
    size_t siz_iy, size_t siz_iz) {
  dim3 block(32, 8);
  dim3 grid((ni + 31) / 32, (nj + 7) / 8);
  ac_timg_pre_kernel<<<grid, block>>>(
      w_cur, ni, nj, ni1, nj1, nk2, nz, siz_iy, siz_iz);
  CUDACHECK(cudaGetLastError());
}

void sv_curv_col_ac_iso_rhs_vlow(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk2,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* kappa,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb) {
  dim3 block(32, 8);
  dim3 grid((ni + 31) / 32, (nj + 7) / 8);
  const int code = ((dir_x & 1) << 2) | ((dir_y & 1) << 1) | (dir_z & 1);
#define CG3D_AC_VLOW(DX, DY, DZ) \
  ac_vlow_kernel<DX, DY, DZ><<<grid, block>>>( \
      w_cur, w_rhs, siz_icmp, siz_iy, siz_iz, \
      ni1, nj1, nk1, ni, nj, nk2, \
      xi_x, xi_y, xi_z, eta_x, eta_y, eta_z, zeta_x, zeta_y, zeta_z, \
      kappa, dir_x, dir_y, dir_z, comb)
  switch (code) {
    case 0: CG3D_AC_VLOW(0, 0, 0); break;
    case 1: CG3D_AC_VLOW(0, 0, 1); break;
    case 2: CG3D_AC_VLOW(0, 1, 0); break;
    case 3: CG3D_AC_VLOW(0, 1, 1); break;
    case 4: CG3D_AC_VLOW(1, 0, 0); break;
    case 5: CG3D_AC_VLOW(1, 0, 1); break;
    case 6: CG3D_AC_VLOW(1, 1, 0); break;
    default: CG3D_AC_VLOW(1, 1, 1); break;
  }
#undef CG3D_AC_VLOW
  CUDACHECK(cudaGetLastError());
}

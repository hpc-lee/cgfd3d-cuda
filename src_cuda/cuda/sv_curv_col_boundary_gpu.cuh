#pragma once

#include <stddef.h>

#include "fd_t.h"

struct PmlFaceDesc {
  int idim, iside;
  int abs_ni1, abs_ni2, abs_nj1, abs_nj2, abs_nk1, abs_nk2;
  int abs_ni, abs_nj, abs_nk;
  int grid_x, grid_y, grid_z;
  int block_start;
  float* A;
  float* B;
  float* D;
  float* aux_cur;
  float* aux_rhs;
  size_t layer_offset; // offset within the auxiliary layer row
  size_t aux_siz;      // elements in one component block of this face
};

struct PmlLaunchDesc {
  PmlFaceDesc faces[6];
  int nfaces;
  int total_blocks;
};

void sv_curv_col_boundary_free(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk, int nk2,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* jac, const float* lam, const float* mu,
    const float* slw,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    int top_free, int fdz_last_indx,
    float* matVx2Vz, float* matVy2Vz);

void sv_curv_col_boundary_source(
    float* w_rhs, size_t siz_icmp,
    const float* jac, const float* slw,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_force_actived, int src_moment_actived,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fy, const float* src_Fz,
    const float* src_Mxx, const float* src_Myy, const float* src_Mzz,
    const float* src_Mxy, const float* src_Mxz, const float* src_Myz);

void sv_curv_col_boundary_pml(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* lam, const float* mu, const float* slw,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    const float* aux_pre, float* aux_tmp, float* aux_end,
    PmlLaunchDesc pml, float* matVx2Vz, float* matVy2Vz,
    int top_free, int nk2);

void sv_curv_col_boundary_source_combine(
    float* w_rhs, size_t siz_icmp, int count, const int* index,
    rk_combine_t comb);

void sv_curv_col_ablexp_apply(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* Ex, const float* Ey, const float* Ez, int enabled);

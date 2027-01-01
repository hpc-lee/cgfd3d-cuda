#pragma once

#include <stddef.h>

#include "fd_t.h"
#include "medium_view.hpp"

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
  size_t layer_offset;
  size_t aux_siz;
};

struct PmlLaunchDesc {
  PmlFaceDesc faces[6];
  int nfaces;
  int total_blocks;
};

// Elastic/VTI/anisotropic/viscoelastic free-surface traction image + vlow.
void sv_curv_col_boundary_free_elastic(
    float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk, int nk2,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const cgfd3d::MediumView& mv,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    int top_free, int fdz_last_indx, int quantized, const float* scales);

void sv_curv_col_boundary_source(
    float* w_rhs, size_t siz_icmp,
    const float* jac, const float* slw,
    int src_total_number, int src_max_nt, int src_max_stage,
    int src_max_ext, int src_it, int src_istage,
    int src_windowed, int src_window_start,
    int src_force_actived, int src_moment_actived,
    int is_acoustic,
    const int* src_it_begin, const int* src_it_end,
    const int* src_ext_num, const int* src_ext_indx,
    const float* src_ext_coef,
    const float* src_Fx, const float* src_Fy, const float* src_Fz,
    const float* src_Mxx, const float* src_Myy, const float* src_Mzz,
    const float* src_Mxy, const float* src_Mxz, const float* src_Myz,
    int quantized, const float* scales);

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
    int quantized, const float* scales);

void sv_curv_col_boundary_source_combine(
    float* w_rhs, size_t siz_icmp, int nbase, int count,
    const int* index, rk_combine_t comb,
    int quantized, const float* scales);

void sv_curv_col_ablexp_apply(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const float* Ex, const float* Ey, const float* Ez,
    int nbase, int enabled, int quantized, const float* scales);

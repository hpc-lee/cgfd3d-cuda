#pragma once

#include <stddef.h>

#include "fd_t.h"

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
    int stress_fs_min, int quantized, const float* scales);

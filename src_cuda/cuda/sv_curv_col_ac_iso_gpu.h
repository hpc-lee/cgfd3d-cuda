#pragma once

#include <stddef.h>

#include "fd_t.h"

// Inner acoustic velocity-pressure operator with fused RK combination.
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
    int stress_fs_min,
    int quantized, const float* scales);

// Pressure free-surface image applied to the current state before the inner
// operator (sets P=0 at k=nk2 and mirrors pressure above the surface).
void sv_curv_col_ac_iso_timg_pre(
    float* w_cur, int ni, int nj, int ni1, int nj1, int nk2, int nz,
    size_t siz_iy, size_t siz_iz, int quantized, const float* scales);

// Low-order free-surface pressure update for the top three z layers.
void sv_curv_col_ac_iso_rhs_vlow(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk2,
    const float* xi_x, const float* xi_y, const float* xi_z,
    const float* eta_x, const float* eta_y, const float* eta_z,
    const float* zeta_x, const float* zeta_y, const float* zeta_z,
    const float* kappa,
    int dir_x, int dir_y, int dir_z, rk_combine_t comb,
    int quantized, const float* scales);

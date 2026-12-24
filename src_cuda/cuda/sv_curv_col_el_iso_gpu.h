#ifndef SV_CURV_COL_EL_ISO_H
#define SV_CURV_COL_EL_ISO_H

#include <stddef.h>

#include "fd_t.h"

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
    int stress_fs_min, int quantized, const float* scales);

#endif

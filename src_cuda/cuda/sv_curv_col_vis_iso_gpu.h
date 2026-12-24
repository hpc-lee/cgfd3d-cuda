#pragma once

#include <stddef.h>

#include "fd_t.h"
#include "medium_view.hpp"

// GMB memory-variable update and attenuation contribution.
void sv_curv_col_vis_iso_atten(
    const float* w_cur, float* w_rhs,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const cgfd3d::MediumView& mv, rk_combine_t comb, int quantized, const float* scales);

// GMB free-surface stress rotation at the end of the final RK stage.
void sv_curv_col_vis_iso_free_rotate(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ni, int nj,
    const cgfd3d::MediumView& mv, int quantized, const float* scales);

// Graves Q attenuation applied once per completed time step.
void sv_curv_col_vis_iso_graves_atten(
    float* w_end, size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk1, int ni, int nj, int nk,
    const cgfd3d::MediumView& mv, int quantized, const float* scales);

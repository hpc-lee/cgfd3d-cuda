#pragma once

#include <stddef.h>
#include <cuda_runtime.h>

// 3D ghost-layer halo pack/unpack kernels.  Each direction packs three ghost
// layers for all nine components on both sides in one launch.  The MPI
// transport that drives these kernels is completed in step 7; single-process
// runs leave it inactive.

void halo_pack_x_apply_device(
    const float* w, int ncmp, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int ni1, int ni2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream);
void halo_unpack_x_apply_device(
    float* w, int ncmp, int nx, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream);

void halo_pack_y_apply_device(
    const float* w, int ncmp, int nz, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nj1, int nj2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream);
void halo_unpack_y_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream);

void halo_pack_z_apply_device(
    const float* w, int ncmp, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nk1, int nk2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream);
void halo_unpack_z_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream);

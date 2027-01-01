#pragma once

#include <stddef.h>
#include <mpi.h>
#include <cuda_runtime.h>

// 3D ghost-layer halo pack/unpack kernels.  Each direction packs three ghost
// layers for all nine components on both sides in one launch.  The MPI
// transport drives these kernels on device buffers with CUDA-aware MPI in
// x, y, then z face order so corners are filled by the sequential face
// exchanges.

void halo_pack_x_apply_device(
    const float* w, int ncmp, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int ni1, int ni2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);
void halo_unpack_x_apply_device(
    float* w, int ncmp, int nx, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);

void halo_pack_y_apply_device(
    const float* w, int ncmp, int nz, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nj1, int nj2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);
void halo_unpack_y_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);

void halo_pack_z_apply_device(
    const float* w, int ncmp, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nk1, int nk2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);
void halo_unpack_z_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);

struct HaloMpiState {
  int active = 0;
  int ncmp = 0;
  int nx = 0, ny = 0, nz = 0;
  int ni1 = 0, ni2 = 0, nj1 = 0, nj2 = 0, nk1 = 0, nk2 = 0;
  int has[6] = {0, 0, 0, 0, 0, 0};
  size_t count[3] = {0, 0, 0};
  float* send[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  float* recv[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  int quantized = 0;
  const float* scales = nullptr;
  MPI_Request sreq[6] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL,
                         MPI_REQUEST_NULL, MPI_REQUEST_NULL,
                         MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  MPI_Request rreq[6] = {MPI_REQUEST_NULL, MPI_REQUEST_NULL,
                         MPI_REQUEST_NULL, MPI_REQUEST_NULL,
                         MPI_REQUEST_NULL, MPI_REQUEST_NULL};
  cudaStream_t stream = nullptr;
  cudaEvent_t compute_done = nullptr;
  cudaEvent_t pack_done = nullptr;
  cudaEvent_t unpack_done = nullptr;
  int unpack_pending = 0;
};

void halo_mpi_create(HaloMpiState* st, int ncmp,
                     int nx, int ny, int nz,
                     int ni1, int ni2, int nj1, int nj2,
                     int nk1, int nk2,
                     const int neighbors[6],
                     float* const send_buffers[6],
                     float* const recv_buffers[6],
                     int quantized, const float* scales);
void halo_mpi_destroy(HaloMpiState* st);
void halo_mpi_begin(HaloMpiState* st);
void halo_mpi_send(HaloMpiState* st, float* w);
void halo_mpi_finish(HaloMpiState* st, float* w);

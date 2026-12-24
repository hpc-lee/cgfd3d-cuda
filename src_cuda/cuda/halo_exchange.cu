/*
 * CUDA kernels for 3D ghost-layer halo exchange (six faces).
 * The CUDA-aware MPI transport is completed in step 7.
 */

#include "halo_exchange.cuh"

#include "cuda_common.h"

namespace {

__global__ void __launch_bounds__(256) halo_pack_x_gpu(
    const float* w, int ncmp, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int ni1, int ni2, float* low, float* high,
    int has_low, int has_high) {
  const size_t total = static_cast<size_t>(ncmp) * nz * ny * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx % 3);
  const size_t t = idx / 3;
  const int j = static_cast<int>(t % static_cast<size_t>(ny));
  const size_t t2 = t / static_cast<size_t>(ny);
  const int k = static_cast<int>(t2 % static_cast<size_t>(nz));
  const int ic = static_cast<int>(t2 / static_cast<size_t>(nz));
  const size_t base = static_cast<size_t>(ic) * siz_icmp
                    + static_cast<size_t>(k) * siz_iz
                    + static_cast<size_t>(j) * siz_iy;
  if (has_low) low[idx] = w[base + static_cast<size_t>(ni1 + r)];
  if (has_high) high[idx] = w[base + static_cast<size_t>(ni2 - 2 + r)];
}

__global__ void __launch_bounds__(256) halo_unpack_x_gpu(
    float* w, int ncmp, int nx, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high) {
  const size_t total = static_cast<size_t>(ncmp) * nz * ny * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx % 3);
  const size_t t = idx / 3;
  const int j = static_cast<int>(t % static_cast<size_t>(ny));
  const size_t t2 = t / static_cast<size_t>(ny);
  const int k = static_cast<int>(t2 % static_cast<size_t>(nz));
  const int ic = static_cast<int>(t2 / static_cast<size_t>(nz));
  const size_t base = static_cast<size_t>(ic) * siz_icmp
                    + static_cast<size_t>(k) * siz_iz
                    + static_cast<size_t>(j) * siz_iy;
  if (has_low) w[base + static_cast<size_t>(r)] = low[idx];
  if (has_high) w[base + static_cast<size_t>(nx - 3 + r)] = high[idx];
}

__global__ void __launch_bounds__(256) halo_pack_y_gpu(
    const float* w, int ncmp, int nz, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nj1, int nj2, float* low, float* high,
    int has_low, int has_high) {
  const size_t total = static_cast<size_t>(ncmp) * nz * nx * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx % 3);
  const size_t t = idx / 3;
  const int i = static_cast<int>(t % static_cast<size_t>(nx));
  const size_t t2 = t / static_cast<size_t>(nx);
  const int k = static_cast<int>(t2 % static_cast<size_t>(nz));
  const int ic = static_cast<int>(t2 / static_cast<size_t>(nz));
  const size_t base = static_cast<size_t>(ic) * siz_icmp
                    + static_cast<size_t>(k) * siz_iz
                    + static_cast<size_t>(i);
  if (has_low) {
    low[idx] = w[base + static_cast<size_t>(nj1 + r) * siz_iy];
  }
  if (has_high) {
    high[idx] = w[base + static_cast<size_t>(nj2 - 2 + r) * siz_iy];
  }
}

__global__ void __launch_bounds__(256) halo_unpack_y_gpu(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high) {
  const size_t total = static_cast<size_t>(ncmp) * nz * nx * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx % 3);
  const size_t t = idx / 3;
  const int i = static_cast<int>(t % static_cast<size_t>(nx));
  const size_t t2 = t / static_cast<size_t>(nx);
  const int k = static_cast<int>(t2 % static_cast<size_t>(nz));
  const int ic = static_cast<int>(t2 / static_cast<size_t>(nz));
  const size_t base = static_cast<size_t>(ic) * siz_icmp
                    + static_cast<size_t>(k) * siz_iz
                    + static_cast<size_t>(i);
  if (has_low) w[base + static_cast<size_t>(r) * siz_iy] = low[idx];
  if (has_high) w[base + static_cast<size_t>(ny - 3 + r) * siz_iy] = high[idx];
}

__global__ void __launch_bounds__(256) halo_pack_z_gpu(
    const float* w, int ncmp, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nk1, int nk2, float* low, float* high,
    int has_low, int has_high) {
  const size_t total = static_cast<size_t>(ncmp) * ny * nx * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx % 3);
  const size_t t = idx / 3;
  const int i = static_cast<int>(t % static_cast<size_t>(nx));
  const size_t t2 = t / static_cast<size_t>(nx);
  const int j = static_cast<int>(t2 % static_cast<size_t>(ny));
  const int ic = static_cast<int>(t2 / static_cast<size_t>(ny));
  const size_t base = static_cast<size_t>(ic) * siz_icmp
                    + static_cast<size_t>(j) * siz_iy
                    + static_cast<size_t>(i);
  if (has_low) low[idx] = w[base + static_cast<size_t>(nk1 + r) * siz_iz];
  if (has_high) high[idx] = w[base + static_cast<size_t>(nk2 - 2 + r) * siz_iz];
}

__global__ void __launch_bounds__(256) halo_unpack_z_gpu(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high) {
  const size_t total = static_cast<size_t>(ncmp) * ny * nx * 3;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx % 3);
  const size_t t = idx / 3;
  const int i = static_cast<int>(t % static_cast<size_t>(nx));
  const size_t t2 = t / static_cast<size_t>(nx);
  const int j = static_cast<int>(t2 % static_cast<size_t>(ny));
  const int ic = static_cast<int>(t2 / static_cast<size_t>(ny));
  const size_t base = static_cast<size_t>(ic) * siz_icmp
                    + static_cast<size_t>(j) * siz_iy
                    + static_cast<size_t>(i);
  if (has_low) w[base + static_cast<size_t>(r) * siz_iz] = low[idx];
  if (has_high) w[base + static_cast<size_t>(nz - 3 + r) * siz_iz] = high[idx];
}

} // namespace

void halo_pack_x_apply_device(
    const float* w, int ncmp, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int ni1, int ni2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(ncmp) * nz * ny * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_pack_x_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, ny, siz_iy, siz_iz, siz_icmp, ni1, ni2,
      low, high, has_low, has_high);
}

void halo_unpack_x_apply_device(
    float* w, int ncmp, int nx, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(ncmp) * nz * ny * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_unpack_x_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nx, nz, ny, siz_iy, siz_iz, siz_icmp,
      low, high, has_low, has_high);
}

void halo_pack_y_apply_device(
    const float* w, int ncmp, int nz, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nj1, int nj2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(ncmp) * nz * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_pack_y_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, nx, siz_iy, siz_iz, siz_icmp, nj1, nj2,
      low, high, has_low, has_high);
}

void halo_unpack_y_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(ncmp) * nz * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_unpack_y_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, ny, nx, siz_iy, siz_iz, siz_icmp,
      low, high, has_low, has_high);
}

void halo_pack_z_apply_device(
    const float* w, int ncmp, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nk1, int nk2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(ncmp) * ny * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_pack_z_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, ny, nx, siz_iy, siz_iz, siz_icmp, nk1, nk2,
      low, high, has_low, has_high);
}

void halo_unpack_z_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream) {
  const size_t total = static_cast<size_t>(ncmp) * ny * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_unpack_z_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, ny, nx, siz_iy, siz_iz, siz_icmp,
      low, high, has_low, has_high);
}

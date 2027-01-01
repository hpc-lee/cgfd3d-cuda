/*
 * CUDA kernels for 3D ghost-layer halo exchange (six faces).
 * The CUDA-aware MPI transport drives them on device buffers face by
 * face in x, y, then z order.
 */

#include "halo_exchange.cuh"

#include <cuda_fp16.h>
#include <stdexcept>
#include <string>

#include "cuda_common.h"

namespace {

__global__ void __launch_bounds__(256) halo_pack_x_gpu(
    const float* w, int ncmp, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int ni1, int ni2, float* low, float* high,
    int has_low, int has_high, int quantized, const float* scales) {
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
  if (quantized) {
    const __half* hw = reinterpret_cast<const __half*>(w);
    const float sc = scales[ic];
    if (has_low) {
      low[idx] = __half2float(hw[base + static_cast<size_t>(ni1 + r)]) * sc;
    }
    if (has_high) {
      high[idx] = __half2float(hw[base + static_cast<size_t>(ni2 - 2 + r)]) * sc;
    }
  } else {
    if (has_low) low[idx] = w[base + static_cast<size_t>(ni1 + r)];
    if (has_high) high[idx] = w[base + static_cast<size_t>(ni2 - 2 + r)];
  }
}

__global__ void __launch_bounds__(256) halo_unpack_x_gpu(
    float* w, int ncmp, int nx, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, int quantized, const float* scales) {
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
  if (quantized) {
    __half* hw = reinterpret_cast<__half*>(w);
    const float inv_sc = 1.0f / scales[ic];
    if (has_low) {
      hw[base + static_cast<size_t>(r)] =
          __float2half_rn(low[idx] * inv_sc);
    }
    if (has_high) {
      hw[base + static_cast<size_t>(nx - 3 + r)] =
          __float2half_rn(high[idx] * inv_sc);
    }
  } else {
    if (has_low) w[base + static_cast<size_t>(r)] = low[idx];
    if (has_high) w[base + static_cast<size_t>(nx - 3 + r)] = high[idx];
  }
}

__global__ void __launch_bounds__(256) halo_pack_y_gpu(
    const float* w, int ncmp, int nz, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nj1, int nj2, float* low, float* high,
    int has_low, int has_high, int quantized, const float* scales) {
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
  if (quantized) {
    const __half* hw = reinterpret_cast<const __half*>(w);
    const float sc = scales[ic];
    if (has_low) {
      low[idx] = __half2float(
          hw[base + static_cast<size_t>(nj1 + r) * siz_iy]) * sc;
    }
    if (has_high) {
      high[idx] = __half2float(
          hw[base + static_cast<size_t>(nj2 - 2 + r) * siz_iy]) * sc;
    }
  } else {
    if (has_low) {
      low[idx] = w[base + static_cast<size_t>(nj1 + r) * siz_iy];
    }
    if (has_high) {
      high[idx] = w[base + static_cast<size_t>(nj2 - 2 + r) * siz_iy];
    }
  }
}

__global__ void __launch_bounds__(256) halo_unpack_y_gpu(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, int quantized, const float* scales) {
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
  if (quantized) {
    __half* hw = reinterpret_cast<__half*>(w);
    const float inv_sc = 1.0f / scales[ic];
    if (has_low) {
      hw[base + static_cast<size_t>(r) * siz_iy] =
          __float2half_rn(low[idx] * inv_sc);
    }
    if (has_high) {
      hw[base + static_cast<size_t>(ny - 3 + r) * siz_iy] =
          __float2half_rn(high[idx] * inv_sc);
    }
  } else {
    if (has_low) w[base + static_cast<size_t>(r) * siz_iy] = low[idx];
    if (has_high) w[base + static_cast<size_t>(ny - 3 + r) * siz_iy] = high[idx];
  }
}

__global__ void __launch_bounds__(256) halo_pack_z_gpu(
    const float* w, int ncmp, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nk1, int nk2, float* low, float* high,
    int has_low, int has_high, int quantized, const float* scales) {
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
  if (quantized) {
    const __half* hw = reinterpret_cast<const __half*>(w);
    const float sc = scales[ic];
    if (has_low) {
      low[idx] = __half2float(
          hw[base + static_cast<size_t>(nk1 + r) * siz_iz]) * sc;
    }
    if (has_high) {
      high[idx] = __half2float(
          hw[base + static_cast<size_t>(nk2 - 2 + r) * siz_iz]) * sc;
    }
  } else {
    if (has_low) low[idx] = w[base + static_cast<size_t>(nk1 + r) * siz_iz];
    if (has_high) high[idx] = w[base + static_cast<size_t>(nk2 - 2 + r) * siz_iz];
  }
}

__global__ void __launch_bounds__(256) halo_unpack_z_gpu(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, int quantized, const float* scales) {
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
  if (quantized) {
    __half* hw = reinterpret_cast<__half*>(w);
    const float inv_sc = 1.0f / scales[ic];
    if (has_low) {
      hw[base + static_cast<size_t>(r) * siz_iz] =
          __float2half_rn(low[idx] * inv_sc);
    }
    if (has_high) {
      hw[base + static_cast<size_t>(nz - 3 + r) * siz_iz] =
          __float2half_rn(high[idx] * inv_sc);
    }
  } else {
    if (has_low) w[base + static_cast<size_t>(r) * siz_iz] = low[idx];
    if (has_high) w[base + static_cast<size_t>(nz - 3 + r) * siz_iz] = high[idx];
  }
}

} // namespace

void halo_pack_x_apply_device(
    const float* w, int ncmp, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int ni1, int ni2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream,
    int quantized, const float* scales) {
  const size_t total = static_cast<size_t>(ncmp) * nz * ny * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_pack_x_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, ny, siz_iy, siz_iz, siz_icmp, ni1, ni2,
      low, high, has_low, has_high, quantized, scales);
}

void halo_unpack_x_apply_device(
    float* w, int ncmp, int nx, int nz, int ny, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream,
    int quantized, const float* scales) {
  const size_t total = static_cast<size_t>(ncmp) * nz * ny * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_unpack_x_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nx, nz, ny, siz_iy, siz_iz, siz_icmp,
      low, high, has_low, has_high, quantized, scales);
}

void halo_pack_y_apply_device(
    const float* w, int ncmp, int nz, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nj1, int nj2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream,
    int quantized, const float* scales) {
  const size_t total = static_cast<size_t>(ncmp) * nz * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_pack_y_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, nx, siz_iy, siz_iz, siz_icmp, nj1, nj2,
      low, high, has_low, has_high, quantized, scales);
}

void halo_unpack_y_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream,
    int quantized, const float* scales) {
  const size_t total = static_cast<size_t>(ncmp) * nz * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_unpack_y_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, ny, nx, siz_iy, siz_iz, siz_icmp,
      low, high, has_low, has_high, quantized, scales);
}

void halo_pack_z_apply_device(
    const float* w, int ncmp, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, int nk1, int nk2, float* low, float* high,
    int has_low, int has_high, cudaStream_t stream,
    int quantized, const float* scales) {
  const size_t total = static_cast<size_t>(ncmp) * ny * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_pack_z_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, ny, nx, siz_iy, siz_iz, siz_icmp, nk1, nk2,
      low, high, has_low, has_high, quantized, scales);
}

void halo_unpack_z_apply_device(
    float* w, int ncmp, int nz, int ny, int nx, size_t siz_iy, size_t siz_iz,
    size_t siz_icmp, const float* low, const float* high,
    int has_low, int has_high, cudaStream_t stream,
    int quantized, const float* scales) {
  const size_t total = static_cast<size_t>(ncmp) * ny * nx * 3;
  if (total == 0) return;
  dim3 block(256);
  dim3 grid(static_cast<unsigned>((total + 255) / 256));
  halo_unpack_z_gpu<<<grid, block, 0, stream>>>(
      w, ncmp, nz, ny, nx, siz_iy, siz_iz, siz_icmp,
      low, high, has_low, has_high, quantized, scales);
}

// ---------------------------------------------------------------------------
// CUDA-aware MPI halo transport (device buffers, non-blocking requests)
// ---------------------------------------------------------------------------

namespace {

void cuda_check(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(
        std::string("halo CUDA error in ") + what + ": " +
        cudaGetErrorString(err));
  }
}

void mpi_check(int err, const char* what) {
  if (err != MPI_SUCCESS) {
    char text[MPI_MAX_ERROR_STRING];
    int len = 0;
    MPI_Error_string(err, text, &len);
    throw std::runtime_error(
        std::string("halo MPI error in ") + what + ": " +
        std::string(text, static_cast<size_t>(len)));
  }
}

int face_tag(int axis, int which) {
  // 110/120 for x, 210/220 for y, 310/320 for z.
  return 100 * (axis + 1) + (which == 0 ? 10 : 20);
}

} // namespace

void halo_mpi_create(HaloMpiState* st, int ncmp,
                     int nx, int ny, int nz,
                     int ni1, int ni2, int nj1, int nj2,
                     int nk1, int nk2,
                     const int neighbors[6],
                     float* const send_buffers[6],
                     float* const recv_buffers[6],
                     int quantized, const float* scales) {
  st->active = 0;
  st->quantized = quantized;
  st->scales = scales;
  st->ncmp = ncmp;
  st->nx = nx;
  st->ny = ny;
  st->nz = nz;
  st->ni1 = ni1;
  st->ni2 = ni2;
  st->nj1 = nj1;
  st->nj2 = nj2;
  st->nk1 = nk1;
  st->nk2 = nk2;
  st->count[0] = static_cast<size_t>(ncmp) * nz * ny * 3;
  st->count[1] = static_cast<size_t>(ncmp) * nz * 3 * nx;
  st->count[2] = static_cast<size_t>(ncmp) * 3 * ny * nx;
  int any = 0;
  for (int f = 0; f < 6; ++f) {
    st->send[f] = send_buffers[f];
    st->recv[f] = recv_buffers[f];
    st->has[f] = (neighbors[f] >= 0) ? 1 : 0;
    if (st->has[f]) {
      if (st->send[f] == nullptr || st->recv[f] == nullptr) {
        throw std::runtime_error(
            "halo MPI buffer is null for an active neighbor");
      }
      any = 1;
    }
  }
  if (!any) return;
  int mpi_initialized = 0;
  mpi_check(MPI_Initialized(&mpi_initialized), "MPI_Initialized");
  if (!mpi_initialized) {
    int provided = 0;
    mpi_check(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED,
                              &provided),
              "MPI_Init_thread");
  }
  const int axis_face[3] = {0, 2, 4};
  for (int axis = 0; axis < 3; ++axis) {
    const int low = axis_face[axis];
    const int high = low + 1;
    const int count = static_cast<int>(st->count[axis]);
    if (st->has[low]) {
      const int neigh = neighbors[low];
      mpi_check(MPI_Recv_init(st->recv[low], count, MPI_FLOAT, neigh,
                              face_tag(axis, 1), MPI_COMM_WORLD,
                              &st->rreq[low]),
                "MPI_Recv_init low");
      mpi_check(MPI_Send_init(st->send[low], count, MPI_FLOAT, neigh,
                              face_tag(axis, 0), MPI_COMM_WORLD,
                              &st->sreq[low]),
                "MPI_Send_init low");
    }
    if (st->has[high]) {
      const int neigh = neighbors[high];
      mpi_check(MPI_Recv_init(st->recv[high], count, MPI_FLOAT, neigh,
                              face_tag(axis, 0), MPI_COMM_WORLD,
                              &st->rreq[high]),
                "MPI_Recv_init high");
      mpi_check(MPI_Send_init(st->send[high], count, MPI_FLOAT, neigh,
                              face_tag(axis, 1), MPI_COMM_WORLD,
                              &st->sreq[high]),
                "MPI_Send_init high");
    }
  }
  cuda_check(cudaStreamCreateWithFlags(&st->stream, cudaStreamNonBlocking),
             "cudaStreamCreateWithFlags");
  cuda_check(cudaEventCreateWithFlags(&st->compute_done,
                                      cudaEventDisableTiming),
             "cudaEventCreate compute");
  cuda_check(cudaEventCreateWithFlags(&st->pack_done,
                                      cudaEventDisableTiming),
             "cudaEventCreate pack");
  cuda_check(cudaEventCreateWithFlags(&st->unpack_done,
                                      cudaEventDisableTiming),
             "cudaEventCreate unpack");
  st->unpack_pending = 0;
  st->active = 1;
}

void halo_mpi_destroy(HaloMpiState* st) {
  if (!st->active) return;
  if (st->unpack_pending) {
    cuda_check(cudaEventSynchronize(st->unpack_done), "destroy sync");
    st->unpack_pending = 0;
  }
  for (int f = 0; f < 6; ++f) {
    if (st->has[f]) {
      if (st->rreq[f] != MPI_REQUEST_NULL) {
        MPI_Request_free(&st->rreq[f]);
      }
      if (st->sreq[f] != MPI_REQUEST_NULL) {
        MPI_Request_free(&st->sreq[f]);
      }
    }
  }
  if (st->stream != nullptr) cudaStreamDestroy(st->stream);
  if (st->compute_done != nullptr) cudaEventDestroy(st->compute_done);
  if (st->pack_done != nullptr) cudaEventDestroy(st->pack_done);
  if (st->unpack_done != nullptr) cudaEventDestroy(st->unpack_done);
  st->stream = nullptr;
  st->compute_done = nullptr;
  st->pack_done = nullptr;
  st->unpack_done = nullptr;
  st->active = 0;
}

void halo_mpi_begin(HaloMpiState* st) {
  if (!st->active) return;
  if (st->unpack_pending) {
    cuda_check(cudaEventSynchronize(st->unpack_done),
               "begin wait unpack");
    st->unpack_pending = 0;
  }
  for (int f = 0; f < 6; ++f) {
    if (st->has[f]) {
      mpi_check(MPI_Start(&st->rreq[f]), "MPI_Start recv");
    }
  }
}

void halo_mpi_send(HaloMpiState* st, float* w) {
  if (!st->active) return;
  const size_t siz_iy = static_cast<size_t>(st->nx);
  const size_t siz_iz = static_cast<size_t>(st->nx)
                      * static_cast<size_t>(st->ny);
  const size_t siz_icmp = siz_iz * static_cast<size_t>(st->nz);
  cuda_check(cudaEventRecord(st->compute_done, 0),
             "record compute_done");
  cuda_check(cudaStreamWaitEvent(st->stream, st->compute_done, 0),
             "wait compute_done");
  halo_pack_x_apply_device(
      w, st->ncmp, st->nz, st->ny, siz_iy, siz_iz, siz_icmp,
      st->ni1, st->ni2, st->send[0], st->send[1],
      st->has[0], st->has[1], st->stream, st->quantized, st->scales);
  cuda_check(cudaGetLastError(), "halo_pack_x");
  cuda_check(cudaEventRecord(st->pack_done, st->stream),
             "record pack_done x");
  cuda_check(cudaEventSynchronize(st->pack_done),
             "sync pack_done x");
  if (st->has[0]) mpi_check(MPI_Start(&st->sreq[0]), "MPI_Start x low");
  if (st->has[1]) mpi_check(MPI_Start(&st->sreq[1]), "MPI_Start x high");
}

void halo_mpi_finish(HaloMpiState* st, float* w) {
  if (!st->active) return;
  const size_t siz_iy = static_cast<size_t>(st->nx);
  const size_t siz_iz = static_cast<size_t>(st->nx)
                      * static_cast<size_t>(st->ny);
  const size_t siz_icmp = siz_iz * static_cast<size_t>(st->nz);

  // x: wait, unpack x, then pack y (y face includes fresh x ghosts).
  if (st->has[0]) {
    mpi_check(MPI_Wait(&st->rreq[0], MPI_STATUS_IGNORE), "wait x low recv");
    mpi_check(MPI_Wait(&st->sreq[0], MPI_STATUS_IGNORE), "wait x low send");
  }
  if (st->has[1]) {
    mpi_check(MPI_Wait(&st->rreq[1], MPI_STATUS_IGNORE),
              "wait x high recv");
    mpi_check(MPI_Wait(&st->sreq[1], MPI_STATUS_IGNORE),
              "wait x high send");
  }
  halo_unpack_x_apply_device(
      w, st->ncmp, st->nx, st->nz, st->ny, siz_iy, siz_iz, siz_icmp,
      st->recv[0], st->recv[1], st->has[0], st->has[1], st->stream,
      st->quantized, st->scales);
  cuda_check(cudaGetLastError(), "halo_unpack_x");
  halo_pack_y_apply_device(
      w, st->ncmp, st->nz, st->nx, siz_iy, siz_iz, siz_icmp,
      st->nj1, st->nj2, st->send[2], st->send[3],
      st->has[2], st->has[3], st->stream, st->quantized, st->scales);
  cuda_check(cudaGetLastError(), "halo_pack_y");
  cuda_check(cudaEventRecord(st->pack_done, st->stream),
             "record pack_done y");
  cuda_check(cudaEventSynchronize(st->pack_done),
             "sync pack_done y");
  if (st->has[2]) mpi_check(MPI_Start(&st->sreq[2]), "MPI_Start y low");
  if (st->has[3]) mpi_check(MPI_Start(&st->sreq[3]), "MPI_Start y high");

  // y: wait, unpack y, then pack z (z face includes fresh x/y ghosts).
  if (st->has[2]) {
    mpi_check(MPI_Wait(&st->rreq[2], MPI_STATUS_IGNORE), "wait y low recv");
    mpi_check(MPI_Wait(&st->sreq[2], MPI_STATUS_IGNORE), "wait y low send");
  }
  if (st->has[3]) {
    mpi_check(MPI_Wait(&st->rreq[3], MPI_STATUS_IGNORE),
              "wait y high recv");
    mpi_check(MPI_Wait(&st->sreq[3], MPI_STATUS_IGNORE),
              "wait y high send");
  }
  halo_unpack_y_apply_device(
      w, st->ncmp, st->nz, st->ny, st->nx, siz_iy, siz_iz, siz_icmp,
      st->recv[2], st->recv[3], st->has[2], st->has[3], st->stream,
      st->quantized, st->scales);
  cuda_check(cudaGetLastError(), "halo_unpack_y");
  halo_pack_z_apply_device(
      w, st->ncmp, st->ny, st->nx, siz_iy, siz_iz, siz_icmp,
      st->nk1, st->nk2, st->send[4], st->send[5],
      st->has[4], st->has[5], st->stream, st->quantized, st->scales);
  cuda_check(cudaGetLastError(), "halo_pack_z");
  cuda_check(cudaEventRecord(st->pack_done, st->stream),
             "record pack_done z");
  cuda_check(cudaEventSynchronize(st->pack_done),
             "sync pack_done z");
  if (st->has[4]) mpi_check(MPI_Start(&st->sreq[4]), "MPI_Start z low");
  if (st->has[5]) mpi_check(MPI_Start(&st->sreq[5]), "MPI_Start z high");

  // z: wait and unpack.
  if (st->has[4]) {
    mpi_check(MPI_Wait(&st->rreq[4], MPI_STATUS_IGNORE), "wait z low recv");
    mpi_check(MPI_Wait(&st->sreq[4], MPI_STATUS_IGNORE), "wait z low send");
  }
  if (st->has[5]) {
    mpi_check(MPI_Wait(&st->rreq[5], MPI_STATUS_IGNORE),
              "wait z high recv");
    mpi_check(MPI_Wait(&st->sreq[5], MPI_STATUS_IGNORE),
              "wait z high send");
  }
  halo_unpack_z_apply_device(
      w, st->ncmp, st->nz, st->ny, st->nx, siz_iy, siz_iz, siz_icmp,
      st->recv[4], st->recv[5], st->has[4], st->has[5], st->stream,
      st->quantized, st->scales);
  cuda_check(cudaGetLastError(), "halo_unpack_z");
  cuda_check(cudaEventRecord(st->unpack_done, st->stream),
             "record unpack_done");
  cuda_check(cudaStreamWaitEvent(0, st->unpack_done, 0),
             "default wait unpack_done");
  st->unpack_pending = 1;
}

/*
 * CUDA simulation object for cgfd3d: persistent device state plus
 * time-stepping operators, boundary dispatch, sampling and snapshots.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "simulation.hpp"

#include "constants.h"
#include "fd_t.h"
#include "cuda_common.h"

#include "sv_curv_col_el_iso_gpu.h"
#include "sv_curv_col_boundary_gpu.cuh"
#include "halo_exchange.cuh"
#include "sv_curv_col_ac_iso_gpu.h"
#include "sv_curv_col_el_vti_gpu.h"
#include "sv_curv_col_el_aniso_gpu.h"
#include "sv_curv_col_vis_iso_gpu.h"

namespace cgfd3d {

namespace {

enum BufferIndex : int {
  kBufWave = 0,
  kBufPmlAux,
  kBufMetricJac, kBufMetricXiX, kBufMetricXiY, kBufMetricXiZ,
  kBufMetricEtaX, kBufMetricEtaY, kBufMetricEtaZ,
  kBufMetricZetaX, kBufMetricZetaY, kBufMetricZetaZ,
  kBufMdRho, kBufMdKappa, kBufMdLambda, kBufMdMu,
  kBufMdC11, kBufMdC13, kBufMdC15, kBufMdC33, kBufMdC35, kBufMdC55,
  kBufMdC66,
  kBufSourceMask, kBufSourceCombine,
  kBufSrcItBegin, kBufSrcItEnd, kBufSrcExtNum, kBufSrcExtIndx,
  kBufSrcExtCoef,
  kBufSrcFx, kBufSrcFy, kBufSrcFz,
  kBufSrcMxx, kBufSrcMyy, kBufSrcMzz,
  kBufSrcMxy, kBufSrcMxz, kBufSrcMyz,
  kBufBoundaryMatVx2Vz, kBufBoundaryMatVy2Vz, kBufBoundaryMatD,
  kBufPmlA, // 6 faces * 3 = 18 entries
  kBufFdFdxIndx = kBufPmlA + 18,
  kBufFdFdxCoef, kBufFdFdxShift, kBufFdFdxLen,
  kBufFdFdyIndx, kBufFdFdyCoef, kBufFdFdyShift, kBufFdFdyLen,
  kBufFdFdzIndx, kBufFdFdzCoef, kBufFdFdzShift, kBufFdFdzLen,
  kBufHaloSendX, kBufHaloRecvX,
  kBufHaloSendY, kBufHaloRecvY,
  kBufHaloSendZ, kBufHaloRecvZ,
  kBufSampleIndex, kBufSampleWeights, kBufSampleAccum,
  kBufAblexpEx, kBufAblexpEy, kBufAblexpEz,
  kBufSnapshotBase,
};

const char* const kCmpNames[NCMP] = {
    "Vx", "Vy", "Vz", "Txx", "Tyy", "Tzz", "Txy", "Txz", "Tyz",
};

LocalSnapBlock compute_local_snap_block(const SnapshotInfo& snap,
                                        const Grid& gd) {
  LocalSnapBlock lb;
  if (snap.ni <= 0 || snap.nj <= 0 || snap.nk <= 0) return lb;
  int cfirst = -1, clast = -1;
  for (int c = 0; c < snap.ni; ++c) {
    const int gi = (snap.i1 - gd.fdx_nghosts) + c * snap.di;
    if (gi >= gd.gi0 && gi < gd.gi0 + gd.ni) {
      if (cfirst < 0) cfirst = c;
      clast = c;
    }
  }
  int jfirst = -1, jlast = -1;
  for (int c = 0; c < snap.nj; ++c) {
    const int gj = (snap.j1 - gd.fdy_nghosts) + c * snap.dj;
    if (gj >= gd.gj0 && gj < gd.gj0 + gd.nj) {
      if (jfirst < 0) jfirst = c;
      jlast = c;
    }
  }
  int kfirst = -1, klast = -1;
  for (int c = 0; c < snap.nk; ++c) {
    const int gk = (snap.k1 - gd.fdz_nghosts) + c * snap.dk;
    if (gk >= gd.gk0 && gk < gd.gk0 + gd.nk) {
      if (kfirst < 0) kfirst = c;
      klast = c;
    }
  }
  if (cfirst < 0 || jfirst < 0 || kfirst < 0) return lb;
  lb.active = 1;
  lb.lni = clast - cfirst + 1;
  lb.lnj = jlast - jfirst + 1;
  lb.lnk = klast - kfirst + 1;
  lb.out_i0 = cfirst;
  lb.out_j0 = jfirst;
  lb.out_k0 = kfirst;
  lb.i1 = snap.i1 + cfirst * snap.di - gd.gi0;
  lb.j1 = snap.j1 + jfirst * snap.dj - gd.gj0;
  lb.k1 = snap.k1 + kfirst * snap.dk - gd.gk0;
  lb.di = snap.di;
  lb.dj = snap.dj;
  lb.dk = snap.dk;
  return lb;
}

int compute_snap_max_frames(const SnapshotInfo& snap, int nt_total,
                            int chunk_steps) {
  if (snap.dit <= 0) return 0;
  int max_frames = 0;
  for (int cs = 0; cs < nt_total; cs += chunk_steps) {
    const int ce = std::min(nt_total, cs + chunk_steps);
    int cnt = 0;
    for (int it = cs; it < ce; ++it) {
      if (it < snap.it1) continue;
      const int mod = (it - snap.it1) % snap.dit;
      const int num = (it - snap.it1) / snap.dit;
      const int steps = (nt_total - snap.it1) / snap.dit;
      if (mod == 0 && num <= steps) ++cnt;
    }
    if (cnt > max_frames) max_frames = cnt;
  }
  return max_frames;
}

// ---------------------------------------------------------------------------
// Sampling kernel: trilinear station interpolation using the original
// reference expression (including its corner-5 duplicate), plus line nodes.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) sample_accum_kernel(
    const float* __restrict__ w_end,
    const int* __restrict__ raw_idx,
    const float* __restrict__ recv_w,
    float* __restrict__ accum,
    int recv_slots, int line_slots, int stride, int local,
    size_t siz_icmp) {
  const int slot = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (slot >= recv_slots + line_slots) return;
  float val;
  if (slot < recv_slots) {
    const int* __restrict__ p = raw_idx + slot * 8;
    const float* __restrict__ w = recv_w + slot * 6;
    const float b0 = w_end[p[0]];
    const float b1 = w_end[p[1]];
    const float b2 = w_end[p[2]];
    const float b3 = w_end[p[3]];
    const float b5 = w_end[p[5]];
    const float b6 = w_end[p[6]];
    const float b7 = w_end[p[7]];
    const float Lx1 = w[0], Lx2 = w[1];
    const float Ly1 = w[2], Ly2 = w[3];
    const float Lz1 = w[4], Lz2 = w[5];
    const float t0 = __fmul_rn(__fmul_rn(__fmul_rn(b0, Lx1), Ly1), Lz1);
    const float t1 = __fmul_rn(__fmul_rn(__fmul_rn(b1, Lx2), Ly1), Lz1);
    const float t2 = __fmul_rn(__fmul_rn(__fmul_rn(b2, Lx1), Ly2), Lz1);
    const float t3 = __fmul_rn(__fmul_rn(__fmul_rn(b3, Lx2), Ly2), Lz1);
    const float t5a = __fmul_rn(__fmul_rn(__fmul_rn(b5, Lx1), Ly1), Lz2);
    const float t5b = __fmul_rn(__fmul_rn(__fmul_rn(b5, Lx2), Ly1), Lz2);
    const float t6 = __fmul_rn(__fmul_rn(__fmul_rn(b6, Lx1), Ly2), Lz2);
    const float t7 = __fmul_rn(__fmul_rn(__fmul_rn(b7, Lx2), Ly2), Lz2);
    val = __fadd_rn(
        __fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(__fadd_rn(t0, t1),
                                                          t2), t3), t5a),
                           t5b), t6), t7);
  } else {
    const int ls = slot - recv_slots;
    const int idx = raw_idx[recv_slots * 8 + ls];
    (void)siz_icmp;
    val = w_end[static_cast<size_t>(idx)];
  }
  accum[static_cast<size_t>(local) * static_cast<size_t>(stride)
        + static_cast<size_t>(slot)] = val;
}

// ---------------------------------------------------------------------------
// Snapshot frame staging kernel
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) snapshot_frame_kernel(
    const float* __restrict__ w_end,
    const float* __restrict__ lam3d,
    const float* __restrict__ mu3d,
    float* __restrict__ out_buf,
    int frame_idx, int frame_elems, int lni, int lnj, int lnk,
    int i1, int j1, int k1, int di, int dj, int dk,
    size_t siz_iy, size_t siz_iz, size_t siz_icmp,
    int out_vel, int out_stress, int out_strain, int ncomp) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= frame_elems) return;
  const int plane = lni * lnj;
  const int n3 = idx / plane;
  const int rem = idx - n3 * plane;
  const int n2 = rem / lni;
  const int n1 = rem - n2 * lni;
  const int i = i1 + n1 * di;
  const int j = j1 + n2 * dj;
  const int k = k1 + n3 * dk;
  const size_t iptr = static_cast<size_t>(i)
                    + static_cast<size_t>(j) * siz_iy
                    + static_cast<size_t>(k) * siz_iz;
  const size_t fe = static_cast<size_t>(frame_elems);
  const size_t base = static_cast<size_t>(frame_idx)
                    * static_cast<size_t>(ncomp) * fe
                    + static_cast<size_t>(idx);
  const float* Vx = w_end + kCmpVx * siz_icmp;
  const float* Vy = w_end + kCmpVy * siz_icmp;
  const float* Vz = w_end + kCmpVz * siz_icmp;
  const float* Txx = w_end + kCmpTxx * siz_icmp;
  const float* Tyy = w_end + kCmpTyy * siz_icmp;
  const float* Tzz = w_end + kCmpTzz * siz_icmp;
  const float* Txy = w_end + kCmpTxy * siz_icmp;
  const float* Txz = w_end + kCmpTxz * siz_icmp;
  const float* Tyz = w_end + kCmpTyz * siz_icmp;
  int c = 0;
  if (out_vel) {
    out_buf[base + static_cast<size_t>(c++) * fe] = Vx[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Vy[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Vz[iptr];
  }
  if (out_stress) {
    out_buf[base + static_cast<size_t>(c++) * fe] = Txx[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Tyy[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Tzz[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Txy[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Txz[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = Tyz[iptr];
  }
  if (out_strain) {
    const float sxx = Txx[iptr];
    const float syy = Tyy[iptr];
    const float szz = Tzz[iptr];
    const float lam = lam3d[iptr];
    const float mu = mu3d[iptr];
    const float E1 = (lam + mu) / (mu * (3.0f * lam + 2.0f * mu));
    const float E2 = -lam / (2.0f * mu * (3.0f * lam + 2.0f * mu));
    const float E3 = 1.0f / mu;
    const float E0 = E2 * (sxx + syy + szz);
    const float diff = E2 - E1;
    out_buf[base + static_cast<size_t>(c++) * fe] = E0 - diff * sxx;
    out_buf[base + static_cast<size_t>(c++) * fe] = E0 - diff * syy;
    out_buf[base + static_cast<size_t>(c++) * fe] = E0 - diff * szz;
    out_buf[base + static_cast<size_t>(c++) * fe] = 0.5f * E3 * Txy[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = 0.5f * E3 * Txz[iptr];
    out_buf[base + static_cast<size_t>(c++) * fe] = 0.5f * E3 * Tyz[iptr];
  }
}

__global__ void __launch_bounds__(64) pg_update_kernel(
    const float* __restrict__ w_end,
    const float* __restrict__ w_pre,
    size_t siz_icmp, size_t siz_iy, size_t siz_iz,
    int ni1, int nj1, int nk2, int ni, int nj,
    float* __restrict__ PG, float* __restrict__ Dis_accu, float dt) {
  const int ix = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int iy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (ix >= ni || iy >= nj) return;
  const size_t iptr = static_cast<size_t>(ix + ni1)
                    + static_cast<size_t>(iy + nj1) * siz_iy
                    + static_cast<size_t>(nk2) * siz_iz;
  const size_t iptr1 = static_cast<size_t>(ix + ni1)
                     + static_cast<size_t>(iy + nj1) * siz_iy;
  const float* Vx1 = w_end + kCmpVx * siz_icmp;
  const float* Vy1 = w_end + kCmpVy * siz_icmp;
  const float* Vz1 = w_end + kCmpVz * siz_icmp;
  const float* Vx0 = w_pre + kCmpVx * siz_icmp;
  const float* Vy0 = w_pre + kCmpVy * siz_icmp;
  const float* Vz0 = w_pre + kCmpVz * siz_icmp;
  float* PGV = PG + 0 * siz_iz;
  float* PGVh = PG + 1 * siz_iz;
  float* PGVx = PG + 2 * siz_iz;
  float* PGVy = PG + 3 * siz_iz;
  float* PGVz = PG + 4 * siz_iz;
  float* PGA = PG + 5 * siz_iz;
  float* PGAh = PG + 6 * siz_iz;
  float* PGAx = PG + 7 * siz_iz;
  float* PGAy = PG + 8 * siz_iz;
  float* PGAz = PG + 9 * siz_iz;
  float* PGD = PG + 10 * siz_iz;
  float* PGDh = PG + 11 * siz_iz;
  float* PGDx = PG + 12 * siz_iz;
  float* PGDy = PG + 13 * siz_iz;
  float* PGDz = PG + 14 * siz_iz;
  float* D_x = Dis_accu + 0 * siz_iz;
  float* D_y = Dis_accu + 1 * siz_iz;
  float* D_z = Dis_accu + 2 * siz_iz;

  const float vx1 = Vx1[iptr], vy1 = Vy1[iptr], vz1 = Vz1[iptr];
  const float vx0 = Vx0[iptr], vy0 = Vy0[iptr], vz0 = Vz0[iptr];
  const float Ax = fabsf((vx1 - vx0) / dt);
  const float Ay = fabsf((vy1 - vy0) / dt);
  const float Az = fabsf((vz1 - vz0) / dt);
  D_x[iptr1] += 0.5f * (vx1 + vx0) * dt;
  D_y[iptr1] += 0.5f * (vy1 + vy0) * dt;
  D_z[iptr1] += 0.5f * (vz1 + vz0) * dt;
  const float V = sqrtf(vx1 * vx1 + vy1 * vy1 + vz1 * vz1);
  const float Vh = sqrtf(vx1 * vx1 + vy1 * vy1);
  const float A = sqrtf(Ax * Ax + Ay * Ay + Az * Az);
  const float Ah = sqrtf(Ax * Ax + Ay * Ay);
  const float D = sqrtf(D_x[iptr1] * D_x[iptr1]
                      + D_y[iptr1] * D_y[iptr1]
                      + D_z[iptr1] * D_z[iptr1]);
  const float Dh = sqrtf(D_x[iptr1] * D_x[iptr1]
                       + D_y[iptr1] * D_y[iptr1]);
  if (PGVx[iptr1] < fabsf(vx1)) PGVx[iptr1] = fabsf(vx1);
  if (PGVy[iptr1] < fabsf(vy1)) PGVy[iptr1] = fabsf(vy1);
  if (PGVz[iptr1] < fabsf(vz1)) PGVz[iptr1] = fabsf(vz1);
  if (PGAx[iptr1] < Ax) PGAx[iptr1] = Ax;
  if (PGAy[iptr1] < Ay) PGAy[iptr1] = Ay;
  if (PGAz[iptr1] < Az) PGAz[iptr1] = Az;
  if (PGDx[iptr1] < fabsf(D_x[iptr1])) PGDx[iptr1] = fabsf(D_x[iptr1]);
  if (PGDy[iptr1] < fabsf(D_y[iptr1])) PGDy[iptr1] = fabsf(D_y[iptr1]);
  if (PGDz[iptr1] < fabsf(D_z[iptr1])) PGDz[iptr1] = fabsf(D_z[iptr1]);
  if (PGV[iptr1] < V) PGV[iptr1] = V;
  if (PGVh[iptr1] < Vh) PGVh[iptr1] = Vh;
  if (PGA[iptr1] < A) PGA[iptr1] = A;
  if (PGAh[iptr1] < Ah) PGAh[iptr1] = Ah;
  if (PGD[iptr1] < D) PGD[iptr1] = D;
  if (PGDh[iptr1] < Dh) PGDh[iptr1] = Dh;
}

__global__ void __launch_bounds__(256) all_finite_kernel(
    const void* data, int64_t n, int is_half, int* flag) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  const float* fp = static_cast<const float*>(data);
  (void)is_half;
  for (; idx < n; idx += stride) {
    const float v = fp[idx];
    if (!(v <= 3.402823e38f && v >= -3.402823e38f)) {
      atomicExch(flag, 1);
      return;
    }
  }
}

} // namespace

struct Simulation::Impl {
  int ncmp = NCMP;
  int nt_total = 0;
  float dt = 0.0f;
  float t0 = 0.0f;
  bool is_acoustic = false;
  int chunk_steps = 10;
  int step_cursor = 0;
  bool chunk_open = false;
  int chunk_start = 0;
  int chunk_len = 0;
  int local_ni = 0, local_nj = 0, local_nk = 0;
  int gi0 = 0, gj0 = 0, gk0 = 0;
  Grid gd_copy;
  FdScheme fd;

  std::vector<std::string> cmp_names;
  std::vector<ReceiverInfo> receivers;
  std::vector<int> owned_receiver_indices;
  std::vector<LineInfo> lines;
  std::vector<std::vector<LocalLineSample>> local_line_samples;
  std::vector<SnapshotInfo> snapshots;
  std::vector<LocalSnapBlock> local_snap_blocks;
  std::vector<SnapshotChunk> local_snap_chunks;
  SimulationChunk chunk;

  struct SnapGpu {
    int max_frames = 0;
    int ncomp = 0;
    int frames_used = 0;
    size_t frame_elems = 0;
    float* buf = nullptr;
  };
  std::vector<SnapGpu> snap_gpu;

  std::vector<uintptr_t> ptrs_;
  int medium_kind_ = 0;
  int top_free_ = 0;
  int ablexp_enable_ = 0;
  float* matVx2Vz_d = nullptr;
  float* matVy2Vz_d = nullptr;
  PmlLaunchDesc pml_base{};
  int src_total_number = 0;
  int src_max_nt = 0;
  int src_max_stage = 0;
  int src_max_ext = 0;
  int src_force_actived = 0;
  int src_moment_actived = 0;
  int source_combine_count = 0;

  float* w_pre_d = nullptr;
  float* w_tmp_d = nullptr;
  float* w_rhs_d = nullptr;
  float* w_end_d = nullptr;
  float* w_pre_aux_d = nullptr;
  float* w_tmp_aux_d = nullptr;
  float* w_rhs_aux_d = nullptr;
  float* w_end_aux_d = nullptr;
  size_t core_layer_len_ = 0;
  size_t aux_layer_len_ = 0;
  int sample_accum_stride = 0;
  size_t sample_capacity = 0;
  std::vector<int> sample_raw_index;
  int* sample_index_d = nullptr;
  size_t recv_slots = 0;
  size_t line_slots = 0;
  size_t total_slots = 0;
  float* sample_weights_d = nullptr;
  float* sample_accum_d = nullptr;
  std::vector<float> sample_accum_host;
  std::vector<size_t> line_slot_offsets;

  bool halo_active_mpi = false;
  size_t halo_xcount = 0, halo_ycount = 0, halo_zcount = 0;
  float* pg_d = nullptr;
  float* dis_d = nullptr;
  size_t pg_numel = 0;

  template <typename T>
  T* ptr(int index) const {
    if (index < 0 || static_cast<size_t>(index) >= ptrs_.size()) {
      throw std::runtime_error("invalid device buffer index");
    }
    return reinterpret_cast<T*>(ptrs_[static_cast<size_t>(index)]);
  }

  Impl(std::vector<int64_t> vi, std::vector<double> vf,
       std::vector<uint64_t> ptrs, std::vector<std::string> names) {
    ptrs_.reserve(ptrs.size());
    for (uint64_t p : ptrs) ptrs_.push_back(static_cast<uintptr_t>(p));
    size_t ip = 0, fp = 0, np = 0;
    auto next_raw = [&]() -> int64_t {
      if (ip >= vi.size()) {
        throw std::runtime_error("truncated solver setup integers");
      }
      return vi[ip++];
    };
    auto next_i = [&]() -> int { return static_cast<int>(next_raw()); };
    auto next_f = [&]() -> float {
      if (fp >= vf.size()) {
        throw std::runtime_error("truncated solver setup floats");
      }
      return static_cast<float>(vf[fp++]);
    };
    auto next_name = [&]() -> std::string {
      if (np >= names.size()) {
        throw std::runtime_error("truncated solver setup names");
      }
      return names[np++];
    };

    Grid& gd = gd_copy;
    gd.ni = next_i();
    gd.nj = next_i();
    gd.nk = next_i();
    gd.nx = next_i();
    gd.ny = next_i();
    gd.nz = next_i();
    gd.ni1 = next_i();
    gd.ni2 = next_i();
    gd.nj1 = next_i();
    gd.nj2 = next_i();
    gd.nk1 = next_i();
    gd.nk2 = next_i();
    gd.fdx_nghosts = next_i();
    gd.fdy_nghosts = next_i();
    gd.fdz_nghosts = next_i();
    gd.global_ni = next_i();
    gd.global_nj = next_i();
    gd.global_nk = next_i();
    gd.gi0 = next_i();
    gd.gj0 = next_i();
    gd.gk0 = next_i();
    gd.mpi_rank = next_i();
    gd.mpi_size = next_i();
    gd.mpi_launched = next_i() != 0;
    gd.neigh_x_low = next_i();
    gd.neigh_x_high = next_i();
    gd.neigh_y_front = next_i();
    gd.neigh_y_back = next_i();
    gd.neigh_z_low = next_i();
    gd.neigh_z_high = next_i();
    gd.siz_iy = static_cast<size_t>(gd.nx);
    gd.siz_iz = static_cast<size_t>(gd.nx) * static_cast<size_t>(gd.ny);
    gd.siz_icmp = gd.siz_iz * static_cast<size_t>(gd.nz);

    const int medium_kind_in = next_i();
    nt_total = next_i();
    chunk_steps = next_i();
    src_total_number = next_i();
    src_max_nt = next_i();
    src_max_stage = next_i();
    src_max_ext = next_i();
    src_force_actived = next_i();
    src_moment_actived = next_i();
    source_combine_count = next_i();
    top_free_ = next_i();
    sample_capacity = static_cast<size_t>(next_i());
    sample_accum_stride = next_i();
    ablexp_enable_ = next_i();
    dt = next_f();
    t0 = next_f();

    if (medium_kind_in != CONST_MEDIUM_ELASTIC_ISO) {
      throw std::runtime_error(
          "cgfd3d CUDA solver: medium kind " +
          std::to_string(medium_kind_in) +
          " kernels are placeholders for step 6; only elastic_iso (2) is "
          "implemented in step 5");
    }
    if (chunk_steps < 1) {
      throw std::runtime_error("chunk_steps must be >= 1");
    }
    medium_kind_ = medium_kind_in;
    is_acoustic = false;
    cmp_names.assign(kCmpNames, kCmpNames + NCMP);
    local_ni = gd.ni;
    local_nj = gd.nj;
    local_nk = gd.nk;
    gi0 = gd.gi0;
    gj0 = gd.gj0;
    gk0 = gd.gk0;

    // Finite-difference metadata.
    const int num_pairs = next_i();
    const int num_stages = next_i();
    const int num_ops = next_i();
    const int kmax = next_i();
    if (num_pairs != NUM_RK_PAIRS || num_stages != NUM_RK_STAGES ||
        num_ops != NUM_FD_OP || kmax != kMaxStencil) {
      throw std::runtime_error("unexpected finite-difference table shape");
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          const int len = next_i();
          if (len < 0 || len > kmax) {
            throw std::runtime_error("invalid fdx stencil length");
          }
          fd.len[0][ipair][istage][ilay] = len;
        }
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        fd.dir[0][ipair][istage] = next_i();
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          const int len = next_i();
          if (len < 0 || len > kmax) {
            throw std::runtime_error("invalid fdy stencil length");
          }
          fd.len[1][ipair][istage][ilay] = len;
        }
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        fd.dir[1][ipair][istage] = next_i();
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          const int len = next_i();
          if (len < 0 || len > kmax) {
            throw std::runtime_error("invalid fdz stencil length");
          }
          fd.len[2][ipair][istage][ilay] = len;
        }
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        fd.dir[2][ipair][istage] = next_i();
      }
    }
    for (int ipair = 0; ipair < num_pairs; ++ipair) {
      for (int istage = 0; istage < num_stages; ++istage) {
        for (int ilay = 0; ilay < num_ops; ++ilay) {
          fd.last[2][ipair][istage][ilay] = next_i();
        }
      }
    }
    // Fill last offsets for x/y from the DRP directions (only used for QC).
    for (int axis = 0; axis < 2; ++axis) {
      for (int ipair = 0; ipair < num_pairs; ++ipair) {
        for (int istage = 0; istage < num_stages; ++istage) {
          const int last = (fd.dir[axis][ipair][istage] == 0) ? 1 : 3;
          for (int ilay = 0; ilay < num_ops; ++ilay) {
            fd.last[axis][ipair][istage][ilay] = last;
          }
        }
      }
    }

    // PML face geometry and auxiliary-layer offsets.
    const size_t pml_aux_layer_len =
        static_cast<size_t>(next_raw());
    pml_base = PmlLaunchDesc{};
    size_t aux_layer_off = 0;
    for (int idim = 0; idim < 3; ++idim) {
      for (int iside = 0; iside < 2; ++iside) {
        const int is_pml = next_i();
        (void)next_i(); // num_layers
        const int pni1 = next_i();
        const int pni2 = next_i();
        const int pnj1 = next_i();
        const int pnj2 = next_i();
        const int pnk1 = next_i();
        const int pnk2 = next_i();
        const size_t layer_offset = static_cast<size_t>(next_raw());
        if (is_pml != 1) continue;
        PmlFaceDesc& f = pml_base.faces[pml_base.nfaces++];
        f.idim = idim;
        f.iside = iside;
        f.abs_ni1 = pni1;
        f.abs_ni2 = pni2;
        f.abs_nj1 = pnj1;
        f.abs_nj2 = pnj2;
        f.abs_nk1 = pnk1;
        f.abs_nk2 = pnk2;
        f.abs_ni = f.abs_ni2 - f.abs_ni1 + 1;
        f.abs_nj = f.abs_nj2 - f.abs_nj1 + 1;
        f.abs_nk = f.abs_nk2 - f.abs_nk1 + 1;
        f.grid_x = (f.abs_ni + 7) / 8;
        f.grid_y = (f.abs_nj + 7) / 8;
        f.grid_z = (f.abs_nk + 3) / 4;
        f.block_start = pml_base.total_blocks;
        pml_base.total_blocks += f.grid_x * f.grid_y * f.grid_z;
        const int face_idx = idim * 2 + iside;
        f.A = ptr<float>(kBufPmlA + face_idx * 3 + 0);
        f.B = ptr<float>(kBufPmlA + face_idx * 3 + 1);
        f.D = ptr<float>(kBufPmlA + face_idx * 3 + 2);
        f.aux_cur = nullptr;
        f.aux_rhs = nullptr;
        f.layer_offset = layer_offset;
        f.aux_siz = static_cast<size_t>(f.abs_ni)
                  * static_cast<size_t>(f.abs_nj)
                  * static_cast<size_t>(f.abs_nk);
        aux_layer_off += static_cast<size_t>(ncmp) * f.aux_siz;
      }
    }
    if (aux_layer_off != pml_aux_layer_len) {
      throw std::runtime_error("PML auxiliary layer length mismatch");
    }
    aux_layer_len_ = pml_aux_layer_len;

    // Receiver setup.
    const size_t nsta = static_cast<size_t>(next_i());
    for (size_t gi_st = 0; gi_st < nsta; ++gi_st) {
      ReceiverInfo one;
      one.name = next_name();
      one.i = next_i();
      one.j = next_i();
      one.k = next_i();
      one.x = next_f();
      one.y = next_f();
      one.z = next_f();
      one.di = next_f();
      one.dj = next_f();
      one.dk = next_f();
      one.owned = false;
      const int gphy_i = one.i - gd.fdx_nghosts;
      const int gphy_j = one.j - gd.fdy_nghosts;
      const int gphy_k = one.k - gd.fdz_nghosts;
      const bool owned = (gphy_i >= gd.gi0 && gphy_i < gd.gi0 + gd.ni &&
                          gphy_j >= gd.gj0 && gphy_j < gd.gj0 + gd.nj &&
                          gphy_k >= gd.gk0 && gphy_k < gd.gk0 + gd.nk);
      if (owned) {
        const int li = one.i - gd.gi0;
        const int lj = one.j - gd.gj0;
        const int lk = one.k - gd.gk0;
        const int base = li + lj * static_cast<int>(gd.siz_iy)
                            + lk * static_cast<int>(gd.siz_iz);
        const int sy = static_cast<int>(gd.siz_iy);
        const int sz = static_cast<int>(gd.siz_iz);
        one.owned = true;
        one.indx1d[0] = base;
        one.indx1d[1] = base + 1;
        one.indx1d[2] = base + sy;
        one.indx1d[3] = base + 1 + sy;
        one.indx1d[4] = base + sz;
        one.indx1d[5] = base + 1 + sz;
        one.indx1d[6] = base + sy + sz;
        one.indx1d[7] = base + 1 + sy + sz;
        const float* md_lambda = ptr<float>(kBufMdLambda);
        const float* md_mu = ptr<float>(kBufMdMu);
        if (md_lambda == nullptr || md_mu == nullptr) {
          throw std::runtime_error(
              "missing device elastic medium component for receiver setup");
        }
        CUDACHECK(cudaMemcpy(&one.lam0, md_lambda + one.indx1d[0],
                             sizeof(float), cudaMemcpyDeviceToHost));
        CUDACHECK(cudaMemcpy(&one.mu0, md_mu + one.indx1d[0],
                             sizeof(float), cudaMemcpyDeviceToHost));
        owned_receiver_indices.push_back(static_cast<int>(gi_st));
      }
      receivers.push_back(std::move(one));
    }

    // Receiver lines setup.
    const size_t nlines = static_cast<size_t>(next_i());
    for (size_t n = 0; n < nlines; ++n) {
      const std::string line_name = next_name();
      const int start_i = next_i();
      const int start_j = next_i();
      const int start_k = next_i();
      const int inc_i = next_i();
      const int inc_j = next_i();
      const int inc_k = next_i();
      const int count = next_i();
      const int ncoords = next_i();
      std::vector<int> coord_slots(static_cast<size_t>(ncoords));
      std::vector<float> coord_x(static_cast<size_t>(ncoords));
      std::vector<float> coord_y(static_cast<size_t>(ncoords));
      std::vector<float> coord_z(static_cast<size_t>(ncoords));
      for (int ic = 0; ic < ncoords; ++ic) {
        coord_slots[static_cast<size_t>(ic)] = next_i();
        coord_x[static_cast<size_t>(ic)] = next_f();
        coord_y[static_cast<size_t>(ic)] = next_f();
        coord_z[static_cast<size_t>(ic)] = next_f();
      }
      std::vector<int> seqs, gi_list, gj_list, gk_list;
      for (int ipt = 0; ipt < count; ++ipt) {
        const int gi = start_i + ipt * inc_i;
        const int gj = start_j + ipt * inc_j;
        const int gk = start_k + ipt * inc_k;
        if (gi < 0 || gi >= gd.global_ni ||
            gj < 0 || gj >= gd.global_nj ||
            gk < 0 || gk >= gd.global_nk) {
          continue;
        }
        seqs.push_back(ipt);
        gi_list.push_back(gi);
        gj_list.push_back(gj);
        gk_list.push_back(gk);
      }
      const int nr = static_cast<int>(seqs.size());
      if (nr == 0) continue;
      LineInfo line;
      line.name = line_name;
      line.seq = static_cast<int>(n);
      line.nr = nr;
      line.recv_seq = seqs;
      line.recv_x.assign(nr, 0.0f);
      line.recv_y.assign(nr, 0.0f);
      line.recv_z.assign(nr, 0.0f);
      std::vector<char> has_coord(static_cast<size_t>(count), 0);
      std::vector<float> cx(static_cast<size_t>(count), 0.0f);
      std::vector<float> cy(static_cast<size_t>(count), 0.0f);
      std::vector<float> cz(static_cast<size_t>(count), 0.0f);
      for (int ic = 0; ic < ncoords; ++ic) {
        const int slot = coord_slots[static_cast<size_t>(ic)];
        if (slot >= 0 && slot < count) {
          has_coord[static_cast<size_t>(slot)] = 1;
          cx[static_cast<size_t>(slot)] = coord_x[static_cast<size_t>(ic)];
          cy[static_cast<size_t>(slot)] = coord_y[static_cast<size_t>(ic)];
          cz[static_cast<size_t>(slot)] = coord_z[static_cast<size_t>(ic)];
        }
      }
      std::vector<LocalLineSample> local;
      for (int s = 0; s < nr; ++s) {
        const int gi = gi_list[s];
        const int gj = gj_list[s];
        const int gk = gk_list[s];
        if (gi >= gd.gi0 && gi < gd.gi0 + gd.ni &&
            gj >= gd.gj0 && gj < gd.gj0 + gd.nj &&
            gk >= gd.gk0 && gk < gd.gk0 + gd.nk) {
          const int i = gi - gd.gi0 + gd.fdx_nghosts;
          const int j = gj - gd.gj0 + gd.fdy_nghosts;
          const int k = gk - gd.gk0 + gd.fdz_nghosts;
          const int iptr = i + j * static_cast<int>(gd.siz_iy)
                             + k * static_cast<int>(gd.siz_iz);
          const int slot = seqs[static_cast<size_t>(s)];
          if (slot >= 0 && slot < count && has_coord[slot]) {
            line.recv_x[s] = cx[slot];
            line.recv_y[s] = cy[slot];
            line.recv_z[s] = cz[slot];
          }
          local.push_back(LocalLineSample{s, iptr});
        }
      }
      lines.push_back(std::move(line));
      local_line_samples.push_back(std::move(local));
    }

    // Compact sample index list (station corners and line points).
    sample_raw_index.clear();
    for (size_t ir = 0; ir < owned_receiver_indices.size(); ++ir) {
      const ReceiverInfo& r =
          receivers[static_cast<size_t>(owned_receiver_indices[ir])];
      for (int icmp = 0; icmp < ncmp; ++icmp) {
        const size_t base = static_cast<size_t>(icmp) * gd.siz_icmp;
        for (int q = 0; q < 8; ++q) {
          sample_raw_index.push_back(
              static_cast<int>(base + static_cast<size_t>(r.indx1d[q])));
        }
      }
    }
    for (size_t ln = 0; ln < local_line_samples.size(); ++ln) {
      for (const auto& sample : local_line_samples[ln]) {
        for (int icmp = 0; icmp < ncmp; ++icmp) {
          sample_raw_index.push_back(static_cast<int>(
              static_cast<size_t>(icmp) * gd.siz_icmp
              + static_cast<size_t>(sample.iptr)));
        }
      }
    }
    if (sample_raw_index.size() > sample_capacity) {
      throw std::runtime_error(
          "device sample buffer capacity is smaller than the sample count");
    }
    sample_index_d = ptr<int>(kBufSampleIndex);
    if (!sample_raw_index.empty()) {
      if (sample_index_d == nullptr) {
        throw std::runtime_error("device sample buffer is missing");
      }
      CUDACHECK(cudaMemcpy(sample_index_d, sample_raw_index.data(),
                           sample_raw_index.size() * sizeof(int),
                           cudaMemcpyHostToDevice));
    }
    recv_slots = owned_receiver_indices.size() * static_cast<size_t>(ncmp);
    line_slots = 0;
    line_slot_offsets.resize(lines.size() + 1, 0);
    for (size_t ln = 0; ln < lines.size(); ++ln) {
      line_slot_offsets[ln] = line_slots;
      line_slots += local_line_samples[ln].size()
                    * static_cast<size_t>(ncmp);
    }
    line_slot_offsets[lines.size()] = line_slots;
    total_slots = recv_slots + line_slots;
    if (recv_slots > 0) {
      std::vector<float> weights(recv_slots * 6);
      for (size_t ir = 0; ir < owned_receiver_indices.size(); ++ir) {
        const ReceiverInfo& r =
            receivers[static_cast<size_t>(owned_receiver_indices[ir])];
        const float Lx2 = r.di, Lx1 = 1.0f - Lx2;
        const float Ly2 = r.dj, Ly1 = 1.0f - Ly2;
        const float Lz2 = r.dk, Lz1 = 1.0f - Lz2;
        for (int icmp = 0; icmp < ncmp; ++icmp) {
          const size_t slot = ir * static_cast<size_t>(ncmp)
                            + static_cast<size_t>(icmp);
          float* w = weights.data() + slot * 6;
          w[0] = Lx1; w[1] = Lx2;
          w[2] = Ly1; w[3] = Ly2;
          w[4] = Lz1; w[5] = Lz2;
        }
      }
      sample_weights_d = ptr<float>(kBufSampleWeights);
      if (sample_weights_d == nullptr) {
        throw std::runtime_error("missing sample weights buffer");
      }
      CUDACHECK(cudaMemcpy(sample_weights_d, weights.data(),
                           weights.size() * sizeof(float),
                           cudaMemcpyHostToDevice));
    }
    if (total_slots > 0) {
      sample_accum_d = ptr<float>(kBufSampleAccum);
      if (sample_accum_d == nullptr ||
          sample_accum_stride < static_cast<int>(total_slots)) {
        throw std::runtime_error(
            "sample accumulation buffer is missing or too small");
      }
    }

    // Snapshot setup.
    const size_t nsnap = static_cast<size_t>(next_i());
    std::vector<size_t> snap_numels;
    std::vector<int> snap_original_index;
    for (size_t n = 0; n < nsnap; ++n) {
      const std::string snap_name = next_name();
      const int start_i = next_i();
      const int start_j = next_i();
      const int start_k = next_i();
      const int count_i = next_i();
      const int count_j = next_i();
      const int count_k = next_i();
      const int inc_i = next_i();
      const int inc_j = next_i();
      const int inc_k = next_i();
      const int time_start = next_i();
      const int time_incre = next_i();
      const int save_velocity = next_i();
      const int save_stress = next_i();
      const int save_strain = next_i();
      const int64_t numel = next_raw();
      snap_numels.push_back(static_cast<size_t>(numel));
      int gk1 = -1, ngk = 0, k_in_nc = 0;
      for (int n3 = 0; n3 < count_k; ++n3) {
        const int gk = start_k + n3 * inc_k;
        if (gk >= 0 && gk < gd.global_nk) {
          if (gk1 == -1) {
            gk1 = gk;
            k_in_nc = n3;
          }
          ngk++;
        }
        if (gk > gd.global_nk - 1) break;
      }
      int gj1 = -1, ngj = 0, j_in_nc = 0;
      for (int n2 = 0; n2 < count_j; ++n2) {
        const int gj = start_j + n2 * inc_j;
        if (gj >= 0 && gj < gd.global_nj) {
          if (gj1 == -1) {
            gj1 = gj;
            j_in_nc = n2;
          }
          ngj++;
        }
        if (gj > gd.global_nj - 1) break;
      }
      int gi1 = -1, ngi = 0, i_in_nc = 0;
      for (int n1 = 0; n1 < count_i; ++n1) {
        const int gi = start_i + n1 * inc_i;
        if (gi >= 0 && gi < gd.global_ni) {
          if (gi1 == -1) {
            gi1 = gi;
            i_in_nc = n1;
          }
          ngi++;
        }
        if (gi > gd.global_ni - 1) break;
      }
      if (ngi > 0 && ngj > 0 && ngk > 0) {
        SnapshotInfo snap;
        snap.name = snap_name;
        snap.i1 = gi1 + gd.fdx_nghosts;
        snap.j1 = gj1 + gd.fdy_nghosts;
        snap.k1 = gk1 + gd.fdz_nghosts;
        snap.ni = ngi;
        snap.nj = ngj;
        snap.nk = ngk;
        snap.di = inc_i;
        snap.dj = inc_j;
        snap.dk = inc_k;
        snap.it1 = time_start;
        snap.dit = time_incre;
        snap.out_vel = save_velocity;
        snap.out_stress = save_stress;
        snap.out_strain = save_strain;
        snap.is_acoustic = 0;
        snap.i1_to_glob = i_in_nc;
        snap.j1_to_glob = j_in_nc;
        snap.k1_to_glob = k_in_nc;
        LocalSnapBlock lb = compute_local_snap_block(snap, gd);
        snapshots.push_back(std::move(snap));
        local_snap_blocks.push_back(lb);
        snap_original_index.push_back(static_cast<int>(n));
      }
    }
    if (ip != vi.size() || fp != vf.size() || np != names.size()) {
      throw std::runtime_error("solver setup metadata size mismatch");
    }
    local_snap_chunks.resize(snapshots.size());
    snap_gpu.resize(snapshots.size());
    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      const SnapshotInfo& snap = snapshots[sn];
      const LocalSnapBlock& lb = local_snap_blocks[sn];
      SnapGpu& sg = snap_gpu[sn];
      int ncomp = 0;
      if (snap.out_vel == 1) ncomp += 3;
      if (snap.out_stress == 1) ncomp += 6;
      if (snap.out_strain == 1) ncomp += 6;
      sg.ncomp = ncomp;
      sg.max_frames = compute_snap_max_frames(snap, nt_total, chunk_steps);
      sg.frame_elems = 0;
      sg.buf = nullptr;
      if (lb.active && lb.lni > 0 && lb.lnj > 0 && lb.lnk > 0 &&
          ncomp > 0 && sg.max_frames > 0) {
        sg.frame_elems = static_cast<size_t>(lb.lni)
                       * static_cast<size_t>(lb.lnj)
                       * static_cast<size_t>(lb.lnk);
        const size_t elems = sg.frame_elems * static_cast<size_t>(sg.ncomp)
                           * static_cast<size_t>(sg.max_frames);
        const int orig = snap_original_index[sn];
        float* frame_buf = ptr<float>(kBufSnapshotBase + orig);
        if (orig < static_cast<int>(snap_numels.size()) &&
            frame_buf != nullptr && snap_numels[orig] >= elems) {
          sg.buf = frame_buf;
        } else {
          throw std::runtime_error(
              "snapshot staging buffer is missing or too small");
        }
      }
    }

    // Raw parameter views into PyTorch-owned tensors.
    matVx2Vz_d = ptr<float>(kBufBoundaryMatVx2Vz);
    matVy2Vz_d = ptr<float>(kBufBoundaryMatVy2Vz);
    if (ptrs_.size() < static_cast<size_t>(kBufSnapshotBase) + nsnap) {
      throw std::runtime_error("device buffer address table is too short");
    }
    float* wave = ptr<float>(kBufWave);
    if (wave == nullptr) {
      throw std::runtime_error("missing wavefield device buffer");
    }
    core_layer_len_ = static_cast<size_t>(ncmp) * gd.siz_icmp;
    const size_t wave_layer_len = core_layer_len_;
    w_pre_d = wave + wave_layer_len * 0;
    w_tmp_d = wave + wave_layer_len * 1;
    w_rhs_d = wave + wave_layer_len * 2;
    w_end_d = wave + wave_layer_len * 3;
    if (aux_layer_len_ > 0) {
      float* aux = ptr<float>(kBufPmlAux);
      if (aux == nullptr) {
        throw std::runtime_error("missing PML auxiliary buffer");
      }
      w_pre_aux_d = aux + aux_layer_len_ * 0;
      w_tmp_aux_d = aux + aux_layer_len_ * 1;
      w_rhs_aux_d = aux + aux_layer_len_ * 2;
      w_end_aux_d = aux + aux_layer_len_ * 3;
    }

    halo_active_mpi = gd.mpi_size > 1;
    halo_xcount = static_cast<size_t>(ncmp) * gd.nz * gd.ny * 3;
    halo_ycount = static_cast<size_t>(ncmp) * gd.nz * 3 * gd.nx;
    halo_zcount = static_cast<size_t>(ncmp) * 3 * gd.ny * gd.nx;

    if (top_free_) {
      pg_numel = static_cast<size_t>(15) * gd.ny * gd.nx;
      const size_t dis_numel = static_cast<size_t>(3) * gd.ny * gd.nx;
      CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&pg_d),
                           pg_numel * sizeof(float)));
      CUDACHECK(cudaMalloc(reinterpret_cast<void**>(&dis_d),
                           dis_numel * sizeof(float)));
      CUDACHECK(cudaMemset(pg_d, 0, pg_numel * sizeof(float)));
      CUDACHECK(cudaMemset(dis_d, 0, dis_numel * sizeof(float)));
    }
    init_chunk_storage();
  }

  ~Impl() {
    if (pg_d != nullptr) cudaFree(pg_d);
    if (dis_d != nullptr) cudaFree(dis_d);
  }

  void init_chunk_storage() {
    chunk.times.reserve(static_cast<size_t>(chunk_steps));
    chunk.receivers.reserve(owned_receiver_indices.size() *
                            static_cast<size_t>(ncmp) *
                            static_cast<size_t>(chunk_steps));
    chunk.lines.resize(lines.size());
    chunk.line_nr.resize(lines.size(), 0);
    for (size_t l = 0; l < lines.size(); ++l) {
      const size_t local_nr = local_line_samples[l].size();
      chunk.line_nr[l] = static_cast<int>(local_nr);
      chunk.lines[l].reserve(local_nr * static_cast<size_t>(ncmp) *
                             static_cast<size_t>(chunk_steps));
    }
    chunk.snapshots.resize(snapshots.size());
    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      chunk.snapshots[sn].index = static_cast<int>(sn);
      chunk.snapshots[sn].ni = snapshots[sn].ni;
      chunk.snapshots[sn].nj = snapshots[sn].nj;
      chunk.snapshots[sn].nk = snapshots[sn].nk;
    }
  }

  void open_chunk(int start) {
    if (chunk_open) return;
    chunk_open = true;
    chunk_start = start;
    chunk_len = 0;
    const size_t cap = static_cast<size_t>(chunk_steps);
    chunk.start_step = start;
    chunk.nsteps = 0;
    chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());
    chunk.times.clear();
    chunk.times.reserve(cap);
    chunk.receivers.resize(owned_receiver_indices.size() *
                           static_cast<size_t>(ncmp) * cap);
    for (size_t l = 0; l < lines.size(); ++l) {
      const size_t local_nr = local_line_samples[l].size();
      chunk.line_nr[l] = static_cast<int>(local_nr);
      chunk.lines[l].resize(local_nr * static_cast<size_t>(ncmp) * cap);
    }
    auto clear_snapshot = [](SnapshotChunk& sc) {
      sc.times.clear();
      sc.Vx.clear(); sc.Vy.clear(); sc.Vz.clear();
      sc.Txx.clear(); sc.Tyy.clear(); sc.Tzz.clear();
      sc.Txy.clear(); sc.Txz.clear(); sc.Tyz.clear();
      sc.Exx.clear(); sc.Eyy.clear(); sc.Ezz.clear();
      sc.Exy.clear(); sc.Exz.clear(); sc.Eyz.clear();
    };
    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      SnapshotChunk& sc = local_snap_chunks[sn];
      sc.index = static_cast<int>(sn);
      sc.ni = local_snap_blocks[sn].lni;
      sc.nj = local_snap_blocks[sn].lnj;
      sc.nk = local_snap_blocks[sn].lnk;
      clear_snapshot(sc);
      clear_snapshot(chunk.snapshots[sn]);
    }
    for (auto& sg : snap_gpu) sg.frames_used = 0;
  }

  void sample_step(int it) {
    if (it < 0 || it >= nt_total) {
      throw std::runtime_error("sample_step step index out of range");
    }
    if (it != step_cursor) {
      throw std::runtime_error("sample_step called out of sequence");
    }
    if (!chunk_open) open_chunk(it);
    if (it != chunk_start + chunk_len) {
      throw std::runtime_error("sample_step chunk sequence mismatch");
    }
    if (chunk_len >= chunk_steps) {
      throw std::runtime_error("sample_step exceeds preallocated chunk_steps");
    }
    const int local = chunk_len;
    const float t_cur = it * dt + t0;
    const float t_end = t_cur + dt;
    chunk.times.push_back(t_end);

    if (total_slots > 0 && sample_accum_d != nullptr) {
      const int nslots = static_cast<int>(total_slots);
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((nslots + 255) / 256));
      sample_accum_kernel<<<grid, block>>>(
          w_end_d, sample_index_d, sample_weights_d, sample_accum_d,
          static_cast<int>(recv_slots), static_cast<int>(line_slots),
          sample_accum_stride, local, gd_copy.siz_icmp);
      CUDACHECK(cudaGetLastError());
    }

    if (pg_d != nullptr && dis_d != nullptr) {
      dim3 block(8, 8);
      dim3 grid((gd_copy.ni + 7) / 8, (gd_copy.nj + 7) / 8);
      pg_update_kernel<<<grid, block>>>(
          w_end_d, w_pre_d, gd_copy.siz_icmp,
          gd_copy.siz_iy, gd_copy.siz_iz,
          gd_copy.ni1, gd_copy.nj1, gd_copy.nk2,
          gd_copy.ni, gd_copy.nj, pg_d, dis_d, dt);
      CUDACHECK(cudaGetLastError());
    }

    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      const SnapshotInfo& snap = snapshots[sn];
      const LocalSnapBlock& lb = local_snap_blocks[sn];
      const int snap_it1 = snap.it1;
      const int snap_dit = snap.dit;
      if (it < snap_it1) continue;
      const int snap_it_mod = (it - snap_it1) % snap_dit;
      const int snap_it_num = (it - snap_it1) / snap_dit;
      const int snap_steps = (nt_total - snap_it1) / snap_dit;
      if (snap_it_num <= snap_steps && snap_it_mod == 0) {
        SnapshotChunk& sc = local_snap_chunks[sn];
        sc.times.push_back(t_end);
        if (!lb.active || lb.lni <= 0 || lb.lnj <= 0 || lb.lnk <= 0) {
          continue;
        }
        SnapGpu& sg = snap_gpu[sn];
        if (sg.buf == nullptr || sg.ncomp <= 0 || sg.max_frames <= 0) {
          continue;
        }
        if (sg.frames_used >= sg.max_frames) {
          throw std::runtime_error("snapshot GPU frame capacity exceeded");
        }
        const int frame_elems = static_cast<int>(sg.frame_elems);
        dim3 block(256);
        dim3 grid(static_cast<unsigned>((frame_elems + 255) / 256));
        snapshot_frame_kernel<<<grid, block>>>(
            w_end_d, ptr<float>(kBufMdLambda), ptr<float>(kBufMdMu), sg.buf,
            sg.frames_used, frame_elems, lb.lni, lb.lnj, lb.lnk,
            lb.i1, lb.j1, lb.k1, lb.di, lb.dj, lb.dk,
            gd_copy.siz_iy, gd_copy.siz_iz, gd_copy.siz_icmp,
            snap.out_vel, snap.out_stress, snap.out_strain, sg.ncomp);
        CUDACHECK(cudaGetLastError());
        sg.frames_used++;
      }
    }
    chunk_len++;
    step_cursor = it + 1;
  }

  const SimulationChunk& finish_chunk() {
    auto clear_snapshot = [](SnapshotChunk& sc) {
      sc.times.clear();
      sc.Vx.clear(); sc.Vy.clear(); sc.Vz.clear();
      sc.Txx.clear(); sc.Tyy.clear(); sc.Tzz.clear();
      sc.Txy.clear(); sc.Txz.clear(); sc.Tyz.clear();
      sc.Exx.clear(); sc.Eyy.clear(); sc.Ezz.clear();
      sc.Exy.clear(); sc.Exz.clear(); sc.Eyz.clear();
    };
    auto copy_local_snapshots = [&]() {
      for (size_t sn = 0; sn < snapshots.size(); ++sn) {
        SnapshotChunk& sc = local_snap_chunks[sn];
        sc.index = static_cast<int>(sn);
        sc.ni = local_snap_blocks[sn].lni;
        sc.nj = local_snap_blocks[sn].lnj;
        sc.nk = local_snap_blocks[sn].lnk;
        chunk.snapshots[sn] = sc;
        chunk.snapshots[sn].index = static_cast<int>(sn);
        chunk.snapshots[sn].ni = sc.ni;
        chunk.snapshots[sn].nj = sc.nj;
        chunk.snapshots[sn].nk = sc.nk;
      }
    };
    if (!chunk_open) {
      chunk.start_step = step_cursor;
      chunk.nsteps = 0;
      chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());
      chunk.times.clear();
      chunk.receivers.clear();
      for (size_t l = 0; l < lines.size(); ++l) {
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].clear();
      }
      for (size_t sn = 0; sn < snapshots.size(); ++sn) {
        clear_snapshot(local_snap_chunks[sn]);
        clear_snapshot(chunk.snapshots[sn]);
      }
      copy_local_snapshots();
      return chunk;
    }
    const int n = chunk_len;
    chunk.start_step = chunk_start;
    chunk.nsteps = n;
    chunk.receiver_count = static_cast<int>(owned_receiver_indices.size());

    if (n > 0 && total_slots > 0 && sample_accum_d != nullptr) {
      const size_t stride = static_cast<size_t>(sample_accum_stride);
      const size_t copy_elems = static_cast<size_t>(n) * stride;
      sample_accum_host.resize(copy_elems);
      CUDACHECK(cudaMemcpy(sample_accum_host.data(), sample_accum_d,
                           copy_elems * sizeof(float),
                           cudaMemcpyDeviceToHost));
      chunk.receivers.resize(recv_slots * static_cast<size_t>(n));
      for (size_t slot = 0; slot < recv_slots; ++slot) {
        for (int t = 0; t < n; ++t) {
          chunk.receivers[slot * static_cast<size_t>(n) + t] =
              sample_accum_host[static_cast<size_t>(t) * stride + slot];
        }
      }
      for (size_t l = 0; l < lines.size(); ++l) {
        const size_t lstart = recv_slots + line_slot_offsets[l];
        const size_t lslots = local_line_samples[l].size()
                            * static_cast<size_t>(ncmp);
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].resize(lslots * static_cast<size_t>(n));
        for (size_t slot = 0; slot < lslots; ++slot) {
          for (int t = 0; t < n; ++t) {
            chunk.lines[l][slot * static_cast<size_t>(n) + t] =
                sample_accum_host[static_cast<size_t>(t) * stride +
                                  lstart + slot];
          }
        }
      }
    } else {
      chunk.receivers.clear();
      for (size_t l = 0; l < lines.size(); ++l) {
        chunk.line_nr[l] = static_cast<int>(local_line_samples[l].size());
        chunk.lines[l].clear();
      }
    }

    for (size_t sn = 0; sn < snapshots.size(); ++sn) {
      SnapshotChunk& sc = local_snap_chunks[sn];
      SnapGpu& sg = snap_gpu[sn];
      if (sg.frames_used > 0 && sg.buf != nullptr) {
        const SnapshotInfo& snap = snapshots[sn];
        const size_t fe = sg.frame_elems;
        const size_t frames = static_cast<size_t>(sg.frames_used);
        const size_t used = frames * static_cast<size_t>(sg.ncomp) * fe;
        std::vector<float> host_buf(used);
        CUDACHECK(cudaMemcpy(host_buf.data(), sg.buf,
                             used * sizeof(float),
                             cudaMemcpyDeviceToHost));
        sc.Vx.clear(); sc.Vy.clear(); sc.Vz.clear();
        sc.Txx.clear(); sc.Tyy.clear(); sc.Tzz.clear();
        sc.Txy.clear(); sc.Txz.clear(); sc.Tyz.clear();
        sc.Exx.clear(); sc.Eyy.clear(); sc.Ezz.clear();
        sc.Exy.clear(); sc.Exz.clear(); sc.Eyz.clear();
        const size_t frame_total = frames * fe;
        if (snap.out_vel == 1) {
          sc.Vx.resize(frame_total);
          sc.Vy.resize(frame_total);
          sc.Vz.resize(frame_total);
        }
        if (snap.out_stress == 1) {
          sc.Txx.resize(frame_total);
          sc.Tyy.resize(frame_total);
          sc.Tzz.resize(frame_total);
          sc.Txy.resize(frame_total);
          sc.Txz.resize(frame_total);
          sc.Tyz.resize(frame_total);
        }
        if (snap.out_strain == 1) {
          sc.Exx.resize(frame_total);
          sc.Eyy.resize(frame_total);
          sc.Ezz.resize(frame_total);
          sc.Exy.resize(frame_total);
          sc.Exz.resize(frame_total);
          sc.Eyz.resize(frame_total);
        }
        for (size_t f = 0; f < frames; ++f) {
          const float* frame = host_buf.data()
                             + f * static_cast<size_t>(sg.ncomp) * fe;
          int c = 0;
          if (snap.out_vel == 1) {
            std::memcpy(sc.Vx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Vy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Vz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
          }
          if (snap.out_stress == 1) {
            std::memcpy(sc.Txx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Tyy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Tzz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Txy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Txz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Tyz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
          }
          if (snap.out_strain == 1) {
            std::memcpy(sc.Exx.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Eyy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Ezz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Exy.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Exz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
            std::memcpy(sc.Eyz.data() + f * fe,
                        frame + static_cast<size_t>(c++) * fe,
                        fe * sizeof(float));
          }
        }
      }
      sg.frames_used = 0;
    }
    copy_local_snapshots();
    chunk_open = false;
    chunk_len = 0;
    return chunk;
  }

  void onestage(int it, int istage, float coef_a, float coef_b,
                int stage_kind) {
    if (it < 0 || it >= nt_total) {
      throw std::runtime_error("onestage step index out of range");
    }
    if (istage < 0 || istage >= fd.num_rk_stages) {
      throw std::runtime_error("onestage RK stage index out of range");
    }
    float* w_cur_d = (istage == 0) ? w_pre_d : w_tmp_d;
    float* aux_cur_d = (istage == 0) ? w_pre_aux_d : w_tmp_aux_d;
    PmlLaunchDesc pml = pml_base;
    for (int fi = 0; fi < pml.nfaces; ++fi) {
      PmlFaceDesc& f = pml.faces[fi];
      f.aux_cur = aux_cur_d + f.layer_offset;
      f.aux_rhs = w_rhs_aux_d + f.layer_offset;
    }
    const int ipair = it % fd.num_of_pairs;
    const int dir_x = fd.dir[0][ipair][istage];
    const int dir_y = fd.dir[1][ipair][istage];
    const int dir_z = fd.dir[2][ipair][istage];
    const int fdz_last = fd.last[2][ipair][istage][fd.num_of_ops - 1];

    rk_combine_t comb{};
    comb.pre = w_pre_d;
    comb.tmp = w_tmp_d;
    comb.end = w_end_d;
    comb.source_mask = ptr<unsigned char>(kBufSourceMask);
    comb.coef_a = coef_a;
    comb.coef_b = coef_b;
    comb.stage_kind = stage_kind;
    comb.source_combine_index = ptr<int>(kBufSourceCombine);
    comb.source_combine_count = source_combine_count;

    const int top_free = top_free_;
    const int vel_fs_min = top_free ? (gd_copy.nk2 - fdz_last)
                                    : gd_copy.nk2 + 1;
    const int stress_fs_min = top_free
        ? (gd_copy.nk2 - (fd.num_of_ops - 2)) : gd_copy.nk2 + 1;

    sv_curv_col_el_iso_rhs_inner(
        w_cur_d, w_rhs_d, gd_copy.siz_icmp, gd_copy.siz_iy, gd_copy.siz_iz,
        gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
        gd_copy.ni, gd_copy.nj, gd_copy.nk,
        ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiY),
        ptr<float>(kBufMetricXiZ),
        ptr<float>(kBufMetricEtaX), ptr<float>(kBufMetricEtaY),
        ptr<float>(kBufMetricEtaZ),
        ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaY),
        ptr<float>(kBufMetricZetaZ),
        ptr<float>(kBufMdLambda), ptr<float>(kBufMdMu),
        ptr<float>(kBufMdRho),
        dir_x, dir_y, dir_z, comb, top_free, vel_fs_min, stress_fs_min);

    sv_curv_col_boundary_free(
        w_cur_d, w_rhs_d, gd_copy.siz_icmp, gd_copy.siz_iy, gd_copy.siz_iz,
        gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
        gd_copy.ni, gd_copy.nj, gd_copy.nk, gd_copy.nk2,
        ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiY),
        ptr<float>(kBufMetricXiZ),
        ptr<float>(kBufMetricEtaX), ptr<float>(kBufMetricEtaY),
        ptr<float>(kBufMetricEtaZ),
        ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaY),
        ptr<float>(kBufMetricZetaZ),
        ptr<float>(kBufMetricJac),
        ptr<float>(kBufMdLambda), ptr<float>(kBufMdMu),
        ptr<float>(kBufMdRho),
        dir_x, dir_y, dir_z, comb, top_free, fdz_last,
        top_free ? matVx2Vz_d : nullptr,
        top_free ? matVy2Vz_d : nullptr);

    sv_curv_col_boundary_pml(
        w_cur_d, w_rhs_d, gd_copy.siz_icmp, gd_copy.siz_iy, gd_copy.siz_iz,
        ptr<float>(kBufMetricXiX), ptr<float>(kBufMetricXiY),
        ptr<float>(kBufMetricXiZ),
        ptr<float>(kBufMetricEtaX), ptr<float>(kBufMetricEtaY),
        ptr<float>(kBufMetricEtaZ),
        ptr<float>(kBufMetricZetaX), ptr<float>(kBufMetricZetaY),
        ptr<float>(kBufMetricZetaZ),
        ptr<float>(kBufMdLambda), ptr<float>(kBufMdMu),
        ptr<float>(kBufMdRho),
        dir_x, dir_y, dir_z, comb,
        w_pre_aux_d, w_tmp_aux_d, w_end_aux_d,
        pml, top_free ? matVx2Vz_d : nullptr,
        top_free ? matVy2Vz_d : nullptr,
        top_free, gd_copy.nk2);

    sv_curv_col_boundary_source(
        w_rhs_d, gd_copy.siz_icmp,
        ptr<float>(kBufMetricJac), ptr<float>(kBufMdRho),
        src_total_number, src_max_nt, src_max_stage, src_max_ext,
        it, istage, src_force_actived, src_moment_actived,
        ptr<int>(kBufSrcItBegin), ptr<int>(kBufSrcItEnd),
        ptr<int>(kBufSrcExtNum), ptr<int>(kBufSrcExtIndx),
        ptr<float>(kBufSrcExtCoef),
        ptr<float>(kBufSrcFx), ptr<float>(kBufSrcFy),
        ptr<float>(kBufSrcFz),
        ptr<float>(kBufSrcMxx), ptr<float>(kBufSrcMyy),
        ptr<float>(kBufSrcMzz),
        ptr<float>(kBufSrcMxy), ptr<float>(kBufSrcMxz),
        ptr<float>(kBufSrcMyz));

    if (comb.stage_kind >= 0 && source_combine_count > 0 &&
        comb.source_combine_index != nullptr) {
      sv_curv_col_boundary_source_combine(
          w_rhs_d, gd_copy.siz_icmp, source_combine_count,
          comb.source_combine_index, comb);
    }
  }

  void apply_ablexp() {
    if (!ablexp_enable_) return;
    sv_curv_col_ablexp_apply(
        w_end_d, gd_copy.siz_icmp, gd_copy.siz_iy, gd_copy.siz_iz,
        gd_copy.ni1, gd_copy.nj1, gd_copy.nk1,
        gd_copy.ni, gd_copy.nj, gd_copy.nk,
        ptr<float>(kBufAblexpEx), ptr<float>(kBufAblexpEy),
        ptr<float>(kBufAblexpEz), ablexp_enable_);
  }
};

Simulation::Simulation(std::vector<int64_t> vi, std::vector<double> vf,
                       std::vector<uint64_t> ptrs,
                       std::vector<std::string> names)
    : impl_(new Impl(std::move(vi), std::move(vf), std::move(ptrs),
                     std::move(names))) {}

Simulation::~Simulation() = default;

void Simulation::onestage(int it, int istage, float coef_a, float coef_b,
                          int stage_kind) {
  impl_->onestage(it, istage, coef_a, coef_b, stage_kind);
}

void Simulation::set_levels(float* pre, float* tmp, float* rhs, float* end,
                            float* aux_pre, float* aux_tmp,
                            float* aux_rhs, float* aux_end) {
  impl_->w_pre_d = pre;
  impl_->w_tmp_d = tmp;
  impl_->w_rhs_d = rhs;
  impl_->w_end_d = end;
  if (aux_pre != nullptr || aux_tmp != nullptr ||
      aux_rhs != nullptr || aux_end != nullptr) {
    impl_->w_pre_aux_d = aux_pre;
    impl_->w_tmp_aux_d = aux_tmp;
    impl_->w_rhs_aux_d = aux_rhs;
    impl_->w_end_aux_d = aux_end;
  }
}

void Simulation::apply_ablexp() { impl_->apply_ablexp(); }

void Simulation::sample_step(int it) { impl_->sample_step(it); }

const SimulationChunk& Simulation::finish_chunk() {
  return impl_->finish_chunk();
}

std::vector<float> Simulation::pgvad() const {
  if (impl_->pg_d == nullptr || impl_->pg_numel == 0) {
    return {};
  }
  std::vector<float> out(impl_->pg_numel);
  CUDACHECK(cudaMemcpy(out.data(), impl_->pg_d,
                       impl_->pg_numel * sizeof(float),
                       cudaMemcpyDeviceToHost));
  return out;
}

int Simulation::steps() const { return impl_->nt_total; }
int Simulation::ncmp() const { return impl_->ncmp; }
int Simulation::medium_type() const { return impl_->medium_kind_; }
int Simulation::visco_type() const { return 0; }
bool Simulation::is_acoustic() const { return impl_->is_acoustic; }
const std::vector<std::string>& Simulation::cmp_names() const {
  return impl_->cmp_names;
}
const std::vector<ReceiverInfo>& Simulation::receivers() const {
  return impl_->receivers;
}
const std::vector<LineInfo>& Simulation::lines() const {
  return impl_->lines;
}
const std::vector<SnapshotInfo>& Simulation::snapshots() const {
  return impl_->snapshots;
}
const Grid& Simulation::grid() const { return impl_->gd_copy; }
bool Simulation::halo_active() const { return impl_->halo_active_mpi; }
void Simulation::halo_begin() {
  if (impl_->halo_active_mpi) {
    throw std::runtime_error(
        "3D MPI halo exchange is completed in step 7");
  }
}
void Simulation::halo_send(int stage_kind) {
  (void)stage_kind;
  if (impl_->halo_active_mpi) {
    throw std::runtime_error(
        "3D MPI halo exchange is completed in step 7");
  }
}
void Simulation::halo_finish(int stage_kind) {
  (void)stage_kind;
  if (impl_->halo_active_mpi) {
    throw std::runtime_error(
        "3D MPI halo exchange is completed in step 7");
  }
}
const std::vector<int>& Simulation::owned_receiver_indices() const {
  return impl_->owned_receiver_indices;
}
const std::vector<std::vector<LocalLineSample>>&
Simulation::local_line_samples() const {
  return impl_->local_line_samples;
}
const std::vector<LocalSnapBlock>& Simulation::local_snap_blocks() const {
  return impl_->local_snap_blocks;
}

bool device_all_finite(const void* data, int64_t numel, bool is_half) {
  if (numel <= 0) return true;
  static int* dflag = nullptr;
  if (dflag == nullptr) {
    const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&dflag),
                                       sizeof(int));
    if (err != cudaSuccess) {
      throw std::runtime_error(
          std::string("cudaMalloc failed in all_finite: ") +
          cudaGetErrorString(err));
    }
  }
  cudaMemsetAsync(dflag, 0, sizeof(int), 0);
  const int threads = 256;
  const int64_t need_blocks = (numel + threads - 1) / threads;
  const int blocks = static_cast<int>(std::min<int64_t>(need_blocks, 65535));
  all_finite_kernel<<<blocks, threads>>>(data, numel, is_half ? 1 : 0, dflag);
  int hflag = 0;
  cudaMemcpyAsync(&hflag, dflag, sizeof(int), cudaMemcpyDeviceToHost, 0);
  const cudaError_t err = cudaStreamSynchronize(0);
  if (err != cudaSuccess) {
    throw std::runtime_error(
        std::string("all_finite kernel failed: ") + cudaGetErrorString(err));
  }
  return hflag == 0;
}

} // namespace cgfd3d

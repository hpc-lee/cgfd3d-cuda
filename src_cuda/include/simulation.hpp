#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "fd_operators.hpp"
#include "grid.hpp"
#include "medium.hpp"

namespace cgfd3d {

constexpr int kSimulationAbiVersion = 2;

struct ReceiverInfo {
  std::string name;
  bool owned = false;
  float x = 0.0f, y = 0.0f, z = 0.0f;
  float di = 0.0f, dj = 0.0f, dk = 0.0f;
  int i = 0, j = 0, k = 0;
  std::array<int, 8> indx1d{};
  float lam0 = 0.0f;
  float mu0 = 0.0f;
};

struct LocalLineSample {
  int slot = 0;
  int iptr = 0;
};

struct LineInfo {
  std::string name;
  int seq = 0;
  int nr = 0;
  std::vector<int> recv_seq;
  std::vector<float> recv_x;
  std::vector<float> recv_y;
  std::vector<float> recv_z;
};

struct SnapshotInfo {
  std::string name;
  int i1 = 0, j1 = 0, k1 = 0;
  int ni = 0, nj = 0, nk = 0;
  int di = 1, dj = 1, dk = 1;
  int it1 = 0, dit = 1;
  int i1_to_glob = 0, j1_to_glob = 0, k1_to_glob = 0;
  int out_vel = 0, out_stress = 0, out_strain = 0;
  int is_acoustic = 0;
};

struct LocalSnapBlock {
  int active = 0;
  int lni = 0, lnj = 0, lnk = 0;
  int out_i0 = 0, out_j0 = 0, out_k0 = 0;
  int i1 = 0, j1 = 0, k1 = 0;
  int di = 1, dj = 1, dk = 1;
};

struct SnapshotChunk {
  int index = 0;
  int ni = 0, nj = 0, nk = 0;
  std::vector<float> times;
  std::vector<float> Vx, Vy, Vz;
  std::vector<float> Txx, Tyy, Tzz, Txy, Txz, Tyz;
  std::vector<float> Exx, Eyy, Ezz, Exy, Exz, Eyz;
};

struct SimulationChunk {
  int start_step = 0;
  int nsteps = 0;
  int receiver_count = 0;
  std::vector<int> line_nr;
  std::vector<float> times;
  std::vector<float> receivers;
  std::vector<std::vector<float>> lines;
  std::vector<SnapshotChunk> snapshots;
};

bool device_all_finite(const void* data, int64_t numel, bool is_half);

class Simulation {
 public:
  Simulation(std::vector<int64_t> vi, std::vector<double> vf,
             std::vector<uint64_t> ptrs, std::vector<std::string> names);
  ~Simulation();

  Simulation(const Simulation&) = delete;
  Simulation& operator=(const Simulation&) = delete;

  int steps() const;
  int ncmp() const;
  int medium_type() const;
  int visco_type() const;
  bool is_acoustic() const;
  const std::vector<std::string>& cmp_names() const;
  const std::vector<ReceiverInfo>& receivers() const;
  const std::vector<LineInfo>& lines() const;
  const std::vector<SnapshotInfo>& snapshots() const;
  const Grid& grid() const;
  const std::vector<int>& owned_receiver_indices() const;
  const std::vector<std::vector<LocalLineSample>>& local_line_samples() const;
  const std::vector<LocalSnapBlock>& local_snap_blocks() const;
  bool halo_active() const;

  void halo_begin();
  void halo_send(int stage_kind);
  void halo_finish(int stage_kind);
  void set_source_window(int window_start, bool windowed = true);
  void onestage(int it, int istage, float coef_a = 0.0f,
                float coef_b = 0.0f, int stage_kind = -1);
  void set_levels(float* pre, float* tmp, float* rhs, float* end,
                  float* aux_pre = nullptr, float* aux_tmp = nullptr,
                  float* aux_rhs = nullptr, float* aux_end = nullptr);
  void apply_ablexp();
  bool lowmem() const;
  void sample_step(int it);
  const SimulationChunk& finish_chunk();
  std::vector<float> pgvad() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace cgfd3d

#pragma once

#include <cstdint>

namespace cgfd3d {

// Parameters for physical-coordinate source localization on one local block.
// Grid arrays are stored as [nz, ny, nx] float32 device buffers and source
// coordinates as contiguous [nsrc] float32 device buffers.
struct SourceLocalizeSpec {
  int nsrc = 0;

  int nz = 0, ny = 0, nx = 0;  // local grid array dimensions (with ghosts)
  int ni1 = 0, ni2 = 0;        // local physical node bounds (incl. ghosts)
  int nj1 = 0, nj2 = 0;
  int nk1 = 0, nk2 = 0;

  int global_ni = 0, global_nj = 0, global_nk = 0;
  int gi0 = 0, gj0 = 0, gk0 = 0;

  float xmin = 0.0f, xmax = 0.0f;
  float ymin = 0.0f, ymax = 0.0f;
  float zmin = 0.0f, zmax = 0.0f;

  const float* x = nullptr;
  const float* y = nullptr;
  const float* z = nullptr;

  const float* sx = nullptr;
  const float* sy = nullptr;
  const float* sz = nullptr;

  int* inside = nullptr;  // 1 when this rank owns the source, otherwise 0
  int* si = nullptr;      // local nearest-node array indices (incl. ghosts)
  int* sj = nullptr;
  int* sk = nullptr;
  float* di = nullptr;    // fractional offsets relative to nearest node
  float* dj = nullptr;
  float* dk = nullptr;
  int* ci = nullptr;      // local canonical containing-cell lower-left indices
  int* cj = nullptr;
  int* ck = nullptr;
};

// Returns 0 on success (errors are reported via exceptions).
int64_t source_gpu_localize(const SourceLocalizeSpec& spec);

} // namespace cgfd3d

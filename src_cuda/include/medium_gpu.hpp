#pragma once

#include <cstddef>
#include <cstdint>

namespace cgfd3d {

// Parameters shared between the Python equivalent-medium entry points and the
// CUDA implementation.  Model fields are stored as a single contiguous
// [nfields, NI, NY, NX] device buffer.
struct MediumEvalSpec {
  int is_layer = 0;
  int kind = 0;    // 0 one-component, 1 acoustic, 2 elastic iso, 3 VTI, 4 aniso
  int method = 0;  // 0 loc, 1 har, 2 ari
  int mt = 0;      // MEDIA_TYPE_CODES value from cgfd3d/io/media.py

  int nz = 0, ny = 0, nx = 0;  // calculation grid shape
  int NI = 0, NY = 0, NX = 0;  // model field shape
  int NL = 0;                  // grid-model number of layers
  int nprops = 0;

  int n_layer_rows = 0;        // grid marker elevation row list
  int layer_rows[64] = {};
  int n_layer_indx = 0;        // grid layer boundary row indices
  int layer_indx[64] = {};

  int f_elev = 0;
  int prop_field[32] = {};
  int prop_grad[32] = {};
  int prop_pow[32] = {};

  size_t field_stride = 0;

  float minx = 0.0f, miny = 0.0f;
  float maxx = 0.0f, maxy = 0.0f;

  const float* fields = nullptr;
  const float* xvec = nullptr;
  const float* yvec = nullptr;
  const float* x = nullptr;
  const float* y = nullptr;
  const float* z = nullptr;

  int nout = 0;
  float* out[22] = {};
};

// Returns the number of mixed cells processed (0 for loc).
int64_t medium_gpu_evaluate(const MediumEvalSpec& spec);

} // namespace cgfd3d

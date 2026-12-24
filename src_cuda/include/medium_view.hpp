#pragma once

#include "constants.hpp"

namespace cgfd3d {

// Device-side view of the medium parameters used by the shared boundary,
// attenuation, and snapshot kernels.  All pointers refer to device memory.
struct MediumView {
  int kind = 0;
  int visco_kind = 0;
  int ncmp = 0;
  int nbase = 0;
  int nmaxwell = 0;

  const float* jac = nullptr;
  const float* slw = nullptr;       // 1 / rho (already converted by Python)
  const float* kappa = nullptr;
  const float* lambda = nullptr;
  const float* mu = nullptr;

  const float* c11 = nullptr;
  const float* c12 = nullptr;
  const float* c13 = nullptr;
  const float* c14 = nullptr;
  const float* c15 = nullptr;
  const float* c16 = nullptr;
  const float* c22 = nullptr;
  const float* c23 = nullptr;
  const float* c24 = nullptr;
  const float* c25 = nullptr;
  const float* c26 = nullptr;
  const float* c33 = nullptr;
  const float* c34 = nullptr;
  const float* c35 = nullptr;
  const float* c36 = nullptr;
  const float* c44 = nullptr;
  const float* c45 = nullptr;
  const float* c46 = nullptr;
  const float* c55 = nullptr;
  const float* c56 = nullptr;
  const float* c66 = nullptr;

  const float* Qs = nullptr;
  const float* Qp = nullptr;
  const float* wl = nullptr;
  const float* Ylam[kMaxMaxwell] = {};
  const float* Ymu[kMaxMaxwell] = {};
  float qs_freq = 0.0f;
  float dt = 0.0f;

  const float* matVx2Vz = nullptr;
  const float* matVy2Vz = nullptr;
  const float* matD = nullptr;
};

} // namespace cgfd3d

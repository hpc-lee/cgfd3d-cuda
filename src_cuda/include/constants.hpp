#pragma once

#include <cstddef>

namespace cgfd3d {

constexpr int NDIM = 3;
constexpr int NCMP = 9; // base elastic wavefield: Vx,Vy,Vz,Txx,Tyy,Tzz,Txy,Txz,Tyz
constexpr int kMaxMaxwell = 10;
constexpr int kCmpFirstAtten = NCMP; // GMB memory variables follow the base 9
constexpr int NUM_RK_STAGES = 4;
constexpr int NUM_RK_PAIRS = 8;
constexpr int NUM_FD_OP = 4;
constexpr int NGHOSTS = 3;

// Wavefield component order used throughout the CUDA extension.
enum Component : int {
  kCmpVx = 0,
  kCmpVy = 1,
  kCmpVz = 2,
  kCmpTxx = 3,
  kCmpTyy = 4,
  kCmpTzz = 5,
  kCmpTxy = 6,
  kCmpTxz = 7,
  kCmpTyz = 8,
};

#if defined(__CUDACC__)
#define CG3D_HD __host__ __device__
#else
#define CG3D_HD
#endif

// GMB memory variable layout: for each Maxwell mechanism m (0-based),
// Jxx, Jyy, Jzz, Jxy, Jxz, Jyz occupy six consecutive slots.
CG3D_HD inline int atten_component(int m, int which) {
  return kCmpFirstAtten + 6 * m + which;
}

inline int solver_ncmp_for(int medium_kind, int nmaxwell) {
  if (medium_kind == 1) return 4;
  if (medium_kind == 5 && nmaxwell > 0) return NCMP + 6 * nmaxwell;
  return NCMP;
}

} // namespace cgfd3d

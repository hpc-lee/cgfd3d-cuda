#pragma once

#include <cstddef>

namespace cgfd3d {

constexpr int NDIM = 3;
constexpr int NCMP = 9; // Vx, Vy, Vz, Txx, Tyy, Tzz, Txy, Txz, Tyz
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

} // namespace cgfd3d

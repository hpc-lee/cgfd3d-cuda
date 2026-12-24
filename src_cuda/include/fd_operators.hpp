#pragma once

#include "constants.hpp"

namespace cgfd3d {

constexpr int kMaxStencil = 5;

// One finite-difference operator layer.  The coefficients/offsets themselves
// live in the device tables passed from Python (or in constant memory for the
// DRP stencils); this structure carries the host-side metadata used to
// dispatch kernels and size auxiliary loops.
struct FdOpLayer {
  int total_len = 0;
  int last_indx = 0;
};

struct FdScheme {
  static constexpr int num_rk_stages = NUM_RK_STAGES;
  static constexpr int num_of_pairs = NUM_RK_PAIRS;
  static constexpr int num_of_ops = NUM_FD_OP;
  static constexpr int max_len = kMaxStencil;

  // [axis 0=x,1=y,2=z][pair][stage][layer]
  int dir[3][NUM_RK_PAIRS][NUM_RK_STAGES] = {};
  int len[3][NUM_RK_PAIRS][NUM_RK_STAGES][NUM_FD_OP] = {};
  int last[3][NUM_RK_PAIRS][NUM_RK_STAGES][NUM_FD_OP] = {};
};

} // namespace cgfd3d

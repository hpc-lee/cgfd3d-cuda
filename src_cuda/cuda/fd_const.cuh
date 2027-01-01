#pragma once

// Compile-time finite-difference coefficients (constant memory).
// Direction 0 uses indices [-3, -2, -1, 0, 1]; direction 1 uses
// [-1, 0, 1, 2, 3].  These match cgfd3d/fd.py (MacCormack DRP pairs),
// including the two low-order z operators used by the free-surface vlow
// treatment.

#include <cuda_runtime.h>

static __constant__ float c_drp_coef[10] = {
    // direction 0 (indices -3..1)
    -0.041686285f, 0.333411808f, -1.250117713f, 0.666745142f, 0.291647047f,
    // direction 1 (indices -1..3)
    -0.291647047f, -0.666745142f, 1.250117713f, -0.333411808f, 0.041686285f,
};

static __constant__ int c_drp_indx[10] = {
    -3, -2, -1, 0, 1,
    -1, 0, 1, 2, 3,
};

// Low-order z operators for free-surface vlow layers.  Layer 0 (two point)
// and layer 1 (two point) are identical; layer 2 is the three-point operator.
static __constant__ int c_fdz_low_indx[3][2][5] = {
    {{-1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}},
    {{-1, 0, 0, 0, 0}, {0, 1, 0, 0, 0}},
    {{-2, -1, 0, 0, 0}, {0, 1, 2, 0, 0}},
};

static __constant__ float c_fdz_low_coef[3][2][5] = {
    {{-1.0f, 1.0f, 0.0f, 0.0f, 0.0f},
     {-1.0f, 1.0f, 0.0f, 0.0f, 0.0f}},
    {{-1.0f, 1.0f, 0.0f, 0.0f, 0.0f},
     {-1.0f, 1.0f, 0.0f, 0.0f, 0.0f}},
    {{0.16666666666666666f, -1.3333333333333333f, 1.1666666666666667f,
      0.0f, 0.0f},
     {-1.1666666666666667f, 1.3333333333333333f, -0.16666666666666666f,
      0.0f, 0.0f}},
};

static __constant__ int c_fdz_low_len[3] = {2, 2, 3};

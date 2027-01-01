#ifndef FD_T_H
#define FD_T_H

#include <stddef.h>

/*******************************************************************************
 * macros for finite-difference stencil evaluation (hot paths use the
 * inline helpers in inner_drp.cuh)
 *******************************************************************************/

#define M_FD_SHIFT(deriv, var, iptr, fd_length, fd_shift, fd_coef, n) \
   deriv = fd_coef[0] * var[iptr + fd_shift[0]]; \
   for (n=1; n<fd_length; n++) { \
       deriv += fd_coef[n] * var[iptr + fd_shift[n]]; \
   }

#define M_FD_NOINDX(deriv, var, fd_length, fd_coef, n) \
   deriv = fd_coef[0] * var[0]; \
   for (n=1; n<fd_length; n++) { \
       deriv += fd_coef[n] * var[n]; \
   }

// Fused RK combination metadata for the wavefield.
struct rk_combine_t {
  const float* pre;
  float* tmp;
  float* end;
  float* rhs; // destination for next intermediate when write_next = 1
  const unsigned char* source_mask; // bit0 = source footprint, bit1 = PML
  float coef_a;
  float coef_b;
  int stage_kind; // -1 external/orchestrated, 0 first, 1 middle, 2 final
  int write_next;
  const int* source_combine_index;
  int source_combine_count;
  const float* scales;
};

// Fused RK combination metadata for the PML auxiliary variables (always FP32).
struct rk_combine_aux_t {
  const float* pre;
  float* tmp;
  float* end;
  float* rhs; // destination for next intermediate when write_next = 1
  float coef_a;
  float coef_b;
  int stage_kind;
  int write_next;
};

// Host-side per-stage operator description (directions and interior last
// stencil offset); coefficients/offsets themselves live in constant memory
// (DRP/low-order) or in the device tables passed through the ABI.
struct fd_stage_ops_t {
  int dir_x;
  int dir_y;
  int dir_z;
  int fdz_len[3];
  int fdz_last[3];
};

#endif

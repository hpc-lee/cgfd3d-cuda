#ifndef COMMON_H
#define COMMON_H

#include <cstdio>

#define CUDACHECK(call) {                                    \
  const cudaError_t error = call;                            \
  if (error != cudaSuccess) {                                \
      fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__); \
      fprintf(stderr, "code: %d, reason: %s\n",              \
          error, cudaGetErrorString(error));                 \
  }                                                          \
}

#endif

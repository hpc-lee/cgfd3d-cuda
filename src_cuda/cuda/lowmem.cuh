#pragma once

#include <cuda_fp16.h>
#include <stddef.h>
#include <type_traits>

// Scaled array view: the FP32 instantiation is a direct pointer alias so the
// default path compiles to plain loads/stores; the FP16 instantiation
// converts on load/store with a per-array power-of-two scale.  All arithmetic
// is performed in FP32 by the caller.
template <bool LOWMEM, bool CONST>
struct ScaledArray;

template <bool CONST>
struct ScaledArray<false, CONST> {
  using P = typename std::conditional<CONST, const float*, float*>::type;
  P base;
  __device__ __forceinline__ explicit ScaledArray(P b = nullptr) : base(b) {}
  __device__ __forceinline__ decltype(auto) operator[](size_t i) const {
    return base[i];
  }
};

template <bool CONST>
struct ScaledArray<true, CONST> {
  using T = __half;
  using P = typename std::conditional<CONST, const T*, T*>::type;
  struct Ref {
    P base;
    float scale;
    float inv_scale;
    __device__ __forceinline__ operator float() const {
      return __half2float(*base) * scale;
    }
    __device__ __forceinline__ Ref& operator=(float v) {
      *base = __float2half_rn(v * inv_scale);
      return *this;
    }
    __device__ __forceinline__ Ref& operator=(const Ref& other) {
      return operator=(static_cast<float>(other));
    }
    __device__ __forceinline__ Ref& operator+=(float v) {
      const float cur = static_cast<float>(*this);
      return operator=(cur + v);
    }
  };
  P base;
  float scale;
  float inv_scale;
  __device__ __forceinline__ ScaledArray(P b = nullptr, float s = 1.0f)
      : base(b), scale(s), inv_scale(1.0f / s) {}
  __device__ __forceinline__ Ref operator[](size_t i) const {
    return Ref{base + i, scale, inv_scale};
  }
};

template <bool UseFP16>
__device__ __forceinline__ ScaledArray<UseFP16, true> make_cview(
    const float* raw, float scale) {
  if constexpr (UseFP16) {
    return ScaledArray<UseFP16, true>(
        reinterpret_cast<const __half*>(raw), scale);
  } else {
    return ScaledArray<UseFP16, true>(raw);
  }
}

// Scale-vector layout shared with cgfd3d/solver/scaling.py: wave components
// first, then the ten metric arrays, then the medium arrays.
static constexpr int kLowmemMaxWaveCmp = 69;
static constexpr int kLowmemMetricBase = kLowmemMaxWaveCmp;
static constexpr int kLowmemMediumBase =
    kLowmemMetricBase + 10;
static constexpr int kLowmemScaleLen = kLowmemMediumBase + 27;

__device__ __forceinline__ float scales_metric(
    const float* scales, int idx) {
  return scales ? scales[kLowmemMetricBase + idx] : 1.0f;
}

__device__ __forceinline__ float scales_medium(
    const float* scales, int idx) {
  return scales ? scales[kLowmemMediumBase + idx] : 1.0f;
}


template <bool UseFP16, bool CONST>
__device__ __forceinline__ ScaledArray<UseFP16, CONST> wave_array(
    const float* layer_base, int comp, size_t siz_icmp,
    const float* scales) {
  if constexpr (UseFP16) {
    if constexpr (CONST) {
      const __half* p = reinterpret_cast<const __half*>(layer_base) +
                        static_cast<size_t>(comp) * siz_icmp;
      return ScaledArray<UseFP16, CONST>(p, scales[comp]);
    } else {
      __half* p = reinterpret_cast<__half*>(
          const_cast<float*>(layer_base)) +
          static_cast<size_t>(comp) * siz_icmp;
      return ScaledArray<UseFP16, CONST>(p, scales[comp]);
    }
  } else {
    if constexpr (CONST) {
      const float* p = layer_base +
                       static_cast<size_t>(comp) * siz_icmp;
      (void)scales;
      return ScaledArray<UseFP16, CONST>(p);
    } else {
      float* p = const_cast<float*>(layer_base) +
                 static_cast<size_t>(comp) * siz_icmp;
      (void)scales;
      return ScaledArray<UseFP16, CONST>(p);
    }
  }
}

template <bool UseFP16>
__device__ __forceinline__ ScaledArray<UseFP16, true> wave_cview(
    const float* layer_base, int comp, size_t siz_icmp,
    const float* scales) {
  if constexpr (UseFP16) {
    const __half* p = reinterpret_cast<const __half*>(layer_base) +
                      static_cast<size_t>(comp) * siz_icmp;
    return ScaledArray<UseFP16, true>(p, scales[comp]);
  } else {
    (void)scales;
    return ScaledArray<UseFP16, true>(layer_base +
        static_cast<size_t>(comp) * siz_icmp);
  }
}

template <bool UseFP16>
__device__ __forceinline__ ScaledArray<UseFP16, false> wave_view(
    float* layer_base, int comp, size_t siz_icmp,
    const float* scales) {
  if constexpr (UseFP16) {
    __half* p = reinterpret_cast<__half*>(layer_base) +
                static_cast<size_t>(comp) * siz_icmp;
    return ScaledArray<UseFP16, false>(p, scales[comp]);
  } else {
    (void)scales;
    return ScaledArray<UseFP16, false>(layer_base +
        static_cast<size_t>(comp) * siz_icmp);
  }
}

template <bool UseFP16>
__device__ __forceinline__ void scaled_atomic_add(
    ScaledArray<UseFP16, false> arr, size_t i, float v) {
  if constexpr (UseFP16) {
    atomicAdd(arr.base + i, __float2half_rn(v * arr.inv_scale));
  } else {
    atomicAdd(arr.base + i, v);
  }
}

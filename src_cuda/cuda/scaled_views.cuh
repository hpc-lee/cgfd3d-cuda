#pragma once

#include <stddef.h>

#include "constants.hpp"
#include "lowmem.cuh"
#include "medium_view.hpp"

namespace cgfd3d {

template <bool UseFP16, bool CONST>
struct BaseWave {
  ScaledArray<UseFP16, CONST> Vx, Vy, Vz;
  ScaledArray<UseFP16, CONST> Txx, Tyy, Tzz, Txy, Txz, Tyz;

  __device__ __forceinline__ static ScaledArray<UseFP16, CONST>
  make_view(
      const float* w, int comp, size_t siz_icmp, const float* scales) {
    if constexpr (CONST) {
      return wave_cview<UseFP16>(w, comp, siz_icmp, scales);
    } else {
      return wave_view<UseFP16>(
          const_cast<float*>(w), comp, siz_icmp, scales);
    }
  }

  __device__ __forceinline__ BaseWave(
      const float* w, size_t siz_icmp, const float* scales)
      : Vx(make_view(w, kCmpVx, siz_icmp, scales)),
        Vy(make_view(w, kCmpVy, siz_icmp, scales)),
        Vz(make_view(w, kCmpVz, siz_icmp, scales)),
        Txx(make_view(w, kCmpTxx, siz_icmp, scales)),
        Tyy(make_view(w, kCmpTyy, siz_icmp, scales)),
        Tzz(make_view(w, kCmpTzz, siz_icmp, scales)),
        Txy(make_view(w, kCmpTxy, siz_icmp, scales)),
        Txz(make_view(w, kCmpTxz, siz_icmp, scales)),
        Tyz(make_view(w, kCmpTyz, siz_icmp, scales)) {}
};

template <bool UseFP16>
struct ScaledMetric {
  ScaledArray<UseFP16, true> jac;
  ScaledArray<UseFP16, true> xi_x, xi_y, xi_z;
  ScaledArray<UseFP16, true> eta_x, eta_y, eta_z;
  ScaledArray<UseFP16, true> zeta_x, zeta_y, zeta_z;

  __device__ __forceinline__ ScaledMetric(
      const float* jac_raw,
      const float* xi_x_raw, const float* xi_y_raw, const float* xi_z_raw,
      const float* eta_x_raw, const float* eta_y_raw, const float* eta_z_raw,
      const float* zeta_x_raw, const float* zeta_y_raw,
      const float* zeta_z_raw,
      const float* scales)
      : jac(make_cview<UseFP16>(jac_raw, scales_metric(scales, 0))),
        xi_x(make_cview<UseFP16>(xi_x_raw, scales_metric(scales, 1))),
        xi_y(make_cview<UseFP16>(xi_y_raw, scales_metric(scales, 2))),
        xi_z(make_cview<UseFP16>(xi_z_raw, scales_metric(scales, 3))),
        eta_x(make_cview<UseFP16>(eta_x_raw, scales_metric(scales, 4))),
        eta_y(make_cview<UseFP16>(eta_y_raw, scales_metric(scales, 5))),
        eta_z(make_cview<UseFP16>(eta_z_raw, scales_metric(scales, 6))),
        zeta_x(make_cview<UseFP16>(zeta_x_raw, scales_metric(scales, 7))),
        zeta_y(make_cview<UseFP16>(zeta_y_raw, scales_metric(scales, 8))),
        zeta_z(make_cview<UseFP16>(zeta_z_raw, scales_metric(scales, 9))) {}
};

template <bool UseFP16>
struct ScaledMediumView {
  int kind = 0;
  int visco_kind = 0;
  int ncmp = 0;
  int nbase = 0;
  int nmaxwell = 0;

  ScaledArray<UseFP16, true> slw, kappa, lambda, mu;
  ScaledArray<UseFP16, true> c11, c12, c13, c14, c15, c16;
  ScaledArray<UseFP16, true> c22, c23, c24, c25, c26;
  ScaledArray<UseFP16, true> c33, c34, c35, c36;
  ScaledArray<UseFP16, true> c44, c45, c46;
  ScaledArray<UseFP16, true> c55, c56, c66;
  ScaledArray<UseFP16, true> Qp, Qs;
  const float* wl = nullptr;
  const float* Ylam[kMaxMaxwell] = {};
  const float* Ymu[kMaxMaxwell] = {};
  float qs_freq = 0.0f;
  float dt = 0.0f;
  const float* matVx2Vz = nullptr;
  const float* matVy2Vz = nullptr;
  const float* matD = nullptr;

  __device__ __forceinline__ ScaledMediumView(
      const MediumView& mv, const float* scales)
      : kind(mv.kind),
        visco_kind(mv.visco_kind),
        ncmp(mv.ncmp),
        nbase(mv.nbase),
        nmaxwell(mv.nmaxwell),
        slw(make_cview<UseFP16>(mv.slw, scales_medium(scales, 0))),
        kappa(make_cview<UseFP16>(mv.kappa, scales_medium(scales, 1))),
        lambda(make_cview<UseFP16>(mv.lambda, scales_medium(scales, 2))),
        mu(make_cview<UseFP16>(mv.mu, scales_medium(scales, 3))),
        c11(make_cview<UseFP16>(mv.c11, scales_medium(scales, 4))),
        c12(make_cview<UseFP16>(mv.c12, scales_medium(scales, 5))),
        c13(make_cview<UseFP16>(mv.c13, scales_medium(scales, 6))),
        c14(make_cview<UseFP16>(mv.c14, scales_medium(scales, 7))),
        c15(make_cview<UseFP16>(mv.c15, scales_medium(scales, 8))),
        c16(make_cview<UseFP16>(mv.c16, scales_medium(scales, 9))),
        c22(make_cview<UseFP16>(mv.c22, scales_medium(scales, 10))),
        c23(make_cview<UseFP16>(mv.c23, scales_medium(scales, 11))),
        c24(make_cview<UseFP16>(mv.c24, scales_medium(scales, 12))),
        c25(make_cview<UseFP16>(mv.c25, scales_medium(scales, 13))),
        c26(make_cview<UseFP16>(mv.c26, scales_medium(scales, 14))),
        c33(make_cview<UseFP16>(mv.c33, scales_medium(scales, 15))),
        c34(make_cview<UseFP16>(mv.c34, scales_medium(scales, 16))),
        c35(make_cview<UseFP16>(mv.c35, scales_medium(scales, 17))),
        c36(make_cview<UseFP16>(mv.c36, scales_medium(scales, 18))),
        c44(make_cview<UseFP16>(mv.c44, scales_medium(scales, 19))),
        c45(make_cview<UseFP16>(mv.c45, scales_medium(scales, 20))),
        c46(make_cview<UseFP16>(mv.c46, scales_medium(scales, 21))),
        c55(make_cview<UseFP16>(mv.c55, scales_medium(scales, 22))),
        c56(make_cview<UseFP16>(mv.c56, scales_medium(scales, 23))),
        c66(make_cview<UseFP16>(mv.c66, scales_medium(scales, 24))),
        Qp(make_cview<UseFP16>(mv.Qp, scales_medium(scales, 25))),
        Qs(make_cview<UseFP16>(mv.Qs, scales_medium(scales, 26))),
        wl(mv.wl),
        qs_freq(mv.qs_freq),
        dt(mv.dt),
        matVx2Vz(mv.matVx2Vz),
        matVy2Vz(mv.matVy2Vz),
        matD(mv.matD) {
    for (int m = 0; m < kMaxMaxwell; ++m) {
      Ylam[m] = mv.Ylam[m];
      Ymu[m] = mv.Ymu[m];
    }
  }
};

} // namespace cgfd3d

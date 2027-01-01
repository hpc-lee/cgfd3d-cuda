#include "medium_gpu.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cgfd3d {
namespace {

// media_type_code values mirrored from cgfd3d/io/media.py
constexpr int MT_ONE = 0;
constexpr int MT_ACOUSTIC = 10;
constexpr int MT_EL_ISO = 21;
constexpr int MT_VTI_PREM = 22;
constexpr int MT_VTI_THOMSEN = 23;
constexpr int MT_VTI_CIJ = 24;
constexpr int MT_TTI_THOMSEN = 25;
constexpr int MT_TTI_BOND = 26;
constexpr int MT_ANISO_CIJ = 27;
constexpr int NSG = 729;

struct LinMeta {
  int ixc, iyc, ix1, iy1;
  int valid, edge;
  float wxh, wxl, wyh, wyl, area;
};

__device__ __forceinline__ void record_error(int* err, int code) {
  if (err != nullptr) atomicMax(err, code);
}

__device__ __forceinline__ bool make_meta(
    const MediumEvalSpec& s, float xq, float yq, LinMeta& m, int* err) {
  const float x0 = s.xvec[0];
  const float y0 = s.yvec[0];
  const float dx0 = s.xvec[1] - x0;
  const float dy0 = s.yvec[1] - y0;
  const float fx = (xq - x0) / dx0;
  const float fy = (yq - y0) / dy0;
  const long long ix = static_cast<long long>(truncf(fx));
  const long long iy = static_cast<long long>(truncf(fy));
  if (ix >= s.NX || iy >= s.NY) {
    record_error(err, 1);
    return false;
  }
  m.valid = (ix >= 0 && iy >= 0) ? 1 : 0;
  long long ixc = ix;
  long long iyc = iy;
  if (ixc < 0) ixc = 0;
  if (ixc > s.NX - 1) ixc = s.NX - 1;
  if (iyc < 0) iyc = 0;
  if (iyc > s.NY - 1) iyc = s.NY - 1;
  long long ix1 = ixc + 1;
  long long iy1 = iyc + 1;
  if (ix1 > s.NX - 1) ix1 = s.NX - 1;
  if (iy1 > s.NY - 1) iy1 = s.NY - 1;
  m.ixc = static_cast<int>(ixc);
  m.iyc = static_cast<int>(iyc);
  m.ix1 = static_cast<int>(ix1);
  m.iy1 = static_cast<int>(iy1);
  m.edge = (ix == s.NX - 1 || iy == s.NY - 1) ? 1 : 0;
  const float x_lo = s.xvec[m.ixc];
  const float x_hi = s.xvec[m.ix1];
  const float y_lo = s.yvec[m.iyc];
  const float y_hi = s.yvec[m.iy1];
  m.wxh = x_hi - xq;
  m.wxl = xq - x_lo;
  m.wyh = y_hi - yq;
  m.wyl = yq - y_lo;
  m.area = (x_hi - x_lo) * (y_hi - y_lo);
  return true;
}

__device__ __forceinline__ float gather_field(
    const MediumEvalSpec& s, int fidx, int row, const LinMeta& m) {
  const float* field = s.fields +
                       static_cast<size_t>(fidx) * s.field_stride;
  const float* base = field +
                      static_cast<size_t>(row) * s.NY *
                      static_cast<size_t>(s.NX);
  const int r0 = m.iyc * s.NX;
  const int r1 = m.iy1 * s.NX;
  const float v00 = base[r0 + m.ixc];
  const float v10 = base[r0 + m.ix1];
  const float v01 = base[r1 + m.ixc];
  const float v11 = base[r1 + m.ix1];
  const float t0 = (v00 * m.wxh) * m.wyh;
  const float t1 = (v10 * m.wxl) * m.wyh;
  const float t2 = (v01 * m.wxh) * m.wyl;
  const float t3 = (v11 * m.wxl) * m.wyl;
  float res = ((((t0 + t1) + t2) + t3) / m.area);
  res = m.edge ? v00 : res;
  res = m.valid ? res : FLT_MAX;
  return res;
}

__device__ __forceinline__ int find_last_ge_impl(
    const MediumEvalSpec& s, const LinMeta& m,
    bool use_layer_rows, int nrows, float value, float* first_out) {
  const int first_row = use_layer_rows ? s.layer_rows[0] : 0;
  const float e0 = gather_field(s, s.f_elev, first_row, m);
  if (first_out != nullptr) *first_out = e0;
  int mi = -1;
  float dist = FLT_MAX;
  bool active = !(value > e0);
  for (int i = 0; i < nrows; ++i) {
    const int row = use_layer_rows ? s.layer_rows[i] : i;
    const float xi = gather_field(s, s.f_elev, row, m);
    const bool valid = active && (xi != -FLT_MAX);
    const float nd = xi - value;
    const bool brk = valid && (nd < 0.0f);
    const bool upd = valid && (!brk) && (nd <= dist);
    if (upd) {
      mi = i;
      dist = nd;
    }
    active = active && (!brk);
    if (!active) break;
  }
  return mi;
}

__device__ __forceinline__ int find_first_ge_all(
    const MediumEvalSpec& s, const LinMeta& m, float value) {
  int idx = -1;
  float dist = FLT_MAX;
  bool done = false;
  for (int i = 0; i < s.NI; ++i) {
    const float xi = gather_field(s, s.f_elev, i, m);
    const bool valid = (!done) && (xi != -FLT_MAX);
    const float nd = xi - value;
    const bool cond = valid && (nd >= 0.0f) && (nd <= dist);
    const bool exact = cond && (static_cast<double>(nd) <= 1e-6);
    if (exact) {
      idx = i;
      done = true;
    }
    const bool upd = cond && (!exact);
    if (upd) {
      dist = nd;
      idx = i;
    }
    if (done) break;
  }
  return idx;
}

__device__ __forceinline__ double pow_double_c(float base, float exponent) {
  if (exponent == 1.0f) return static_cast<double>(base);
  if (exponent == 0.0f) return 1.0;
  return pow(static_cast<double>(base), static_cast<double>(exponent));
}

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ bool eval_grid_raw(
    const MediumEvalSpec& s, float xq, float yq, float zq,
    float* raw, int& on_inter, int* err) {
  if (xq < s.minx || xq > s.maxx || yq < s.miny || yq > s.maxy) {
    record_error(err, 1);
    return false;
  }
  LinMeta m;
  if (!make_meta(s, xq, yq, m, err)) return false;
  float e0 = 0.0f;
  int mi = find_last_ge_impl(s, m, false, s.NI, zq, &e0);
  const bool above = (mi == -1);
  const bool last = (mi == s.NI - 1);
  const bool middle = (!above) && (!last);
  const int mi_c = clampi(mi, 0, s.NI - 1);
  const float e_m = gather_field(s, s.f_elev, mi_c, m);
  float dis_r = 0.5f;
  if (s.NI > 1) {
    const int mi_mid = clampi(mi, 0, s.NI - 2);
    const float e_mid = gather_field(s, s.f_elev, mi_mid, m);
    const float e_mid1 = gather_field(s, s.f_elev, mi_mid + 1, m);
    const float diff = e_mid1 - e_mid;
    const bool cond = middle && (fabs(static_cast<double>(diff)) > 1e-6);
    const float safe_diff = cond ? diff : 1.0f;
    const float ratio = (zq - e_mid) / safe_diff;
    dis_r = cond ? ratio : 0.5f;
  }
  bool member = false;
  for (int q = 0; q < s.n_layer_indx; ++q) {
    if (mi == s.layer_indx[q]) member = true;
  }
  const float e_m_z = e_m - zq;
  const float abs_close = e_m_z < 0.0f ? -e_m_z : e_m_z;
  const bool close_m = abs_close < FLT_EPSILON;
  const bool on_boundary = middle && (mi > 0) && member && close_m;
  const int work_mi = on_boundary ? (mi - 1) : mi;
  if (on_boundary) dis_r = 0.5f;
  int mi2 = 0;
  if (s.NI > 1) {
    mi2 = find_last_ge_impl(s, m, false, s.NI, e0, nullptr);
  }
  const int special = clampi(above ? mi2 : mi, 0, s.NI - 1);
  const int r0 = clampi(work_mi, 0, s.NI - 1);
  const int r1 = clampi(work_mi + 1, 0, s.NI - 1);
  for (int p = 0; p < s.nprops; ++p) {
    const int fi = s.prop_field[p];
    const float v0 = gather_field(s, fi, r0, m);
    const float v1 = gather_field(s, fi, r1, m);
    const float vm = v0 + (v1 - v0) * dis_r;
    const float vs = gather_field(s, fi, special, m);
    raw[p] = middle ? vm : vs;
  }
  on_inter = ((mi >= 0) && member && close_m) ? 1 : 0;
  if (s.mt == MT_EL_ISO) {
    if (middle &&
        (static_cast<double>(raw[1]) <=
         sqrt(2.0) * static_cast<double>(raw[2]))) {
      record_error(err, 2);
    }
  }
  return true;
}

__device__ __forceinline__ bool eval_layer_raw(
    const MediumEvalSpec& s, float xq, float yq, float zq,
    float* raw, int& on_inter, int* err) {
  if (xq < s.minx || xq > s.maxx || yq < s.miny || yq > s.maxy) {
    record_error(err, 1);
    return false;
  }
  LinMeta m;
  if (!make_meta(s, xq, yq, m, err)) return false;
  float e0 = 0.0f;
  const int mi = find_last_ge_impl(s, m, false, s.NI, zq, &e0);
  const bool above = (mi == -1);
  const bool below = !above;
  const int mi_c = clampi(mi, 0, s.NI - 1);
  const float e_m = gather_field(s, s.f_elev, mi_c, m);
  const float dz = e_m - zq;
  int mi2 = 0;
  if (s.NI > 1) {
    mi2 = find_last_ge_impl(s, m, false, s.NI, e0, nullptr);
  }
  const int mi2_c = clampi(mi2, 0, s.NI - 1);
  const float dz_safe = below ? dz : 0.0f;
  for (int p = 0; p < s.nprops; ++p) {
    const int fi = s.prop_field[p];
    const int fg = s.prop_grad[p];
    const int fp = s.prop_pow[p];
    const float base_b = gather_field(s, fi, mi_c, m);
    const float base_a = gather_field(s, fi, mi2_c, m);
    const float grad = gather_field(s, fg, mi_c, m);
    const float pwr = gather_field(s, fp, mi_c, m);
    const float pwr_safe = below ? pwr : 0.0f;
    const double pow_val = pow_double_c(dz_safe, pwr_safe);
    const float below_val = static_cast<float>(
        static_cast<double>(base_b) + pow_val * static_cast<double>(grad));
    raw[p] = above ? base_a : below_val;
  }
  if (s.mt == MT_EL_ISO) {
    if (below &&
        (static_cast<double>(raw[1]) <=
         static_cast<double>(raw[2]) * sqrt(2.0))) {
      record_error(err, 2);
    }
  }
  const float e_m_z = e_m - zq;
  const float close_abs = e_m_z < 0.0f ? -e_m_z : e_m_z;
  const bool close_m = close_abs < 1.0f;
  const float dz_abs = dz < 0.0f ? -dz : dz;
  const bool avg0 = below && (dz_abs < 1.0f);
  if (avg0) {
    const int first = find_first_ge_all(s, m, zq);
    const int new_mi = first - 1;
    const bool valid_new = avg0 && (new_mi >= 0);
    if (valid_new) {
      const int nm_c = clampi(new_mi, 0, s.NI - 1);
      const float e_new = gather_field(s, s.f_elev, nm_c, m);
      const float dz2 = e_new - zq;
      const float dz2_safe = valid_new ? dz2 : 0.0f;
      for (int p = 0; p < s.nprops; ++p) {
        const float base_n = gather_field(s, s.prop_field[p], nm_c, m);
        const float grad_n = gather_field(s, s.prop_grad[p], nm_c, m);
        const float pwr_n = gather_field(s, s.prop_pow[p], nm_c, m);
        const float pwr_safe = valid_new ? pwr_n : 0.0f;
        const double pow_val = pow_double_c(dz2_safe, pwr_safe);
        const float top = static_cast<float>(
            static_cast<double>(base_n) + pow_val * static_cast<double>(grad_n));
        const float cur = raw[p];
        const float sum = cur + top;
        const float avg_val =
            static_cast<float>(static_cast<double>(sum) / 2.0);
        raw[p] = valid_new ? avg_val : cur;
      }
    }
  }
  on_inter = (below && close_m) ? 1 : 0;
  return true;
}

// ---------------------------------------------------------------------------
// Raw property conversion
// ---------------------------------------------------------------------------

__device__ __forceinline__ void convert_to_avg(
    int avg_kind, int mt, const float* raw, float* vals, int& nvals) {
  if (avg_kind == 0) {
    vals[0] = raw[0];
    nvals = 1;
    return;
  }
  if (avg_kind == 1) {
    const float rho = raw[0];
    const float vp = raw[1];
    const float kappa = (vp * vp) * rho;
    vals[0] = rho;
    vals[1] = kappa;
    nvals = 2;
    return;
  }
  if (avg_kind == 2) {
    const float rho = raw[0];
    const float vp = raw[1];
    const float vs = raw[2];
    const float mu = (vs * vs) * rho;
    const float vp2rho = (vp * vp) * rho;
    const float lam = static_cast<float>(
        static_cast<double>(vp2rho) - 2.0 * static_cast<double>(mu));
    vals[0] = rho;
    vals[1] = lam;
    vals[2] = mu;
    nvals = 3;
    return;
  }
  if (avg_kind == 3) {
    float rho = 0.0f, c11 = 0.0f, c13 = 0.0f;
    float c33 = 0.0f, c55 = 0.0f, c66 = 0.0f;
    if (mt == MT_VTI_PREM) {
      rho = raw[0];
      const float vph = raw[1];
      const float vpv = raw[2];
      const float vsh = raw[3];
      const float vsv = raw[4];
      const float eta = raw[5];
      c11 = (vph * vph) * rho;
      c33 = (vpv * vpv) * rho;
      c66 = (vsh * vsh) * rho;
      c55 = (vsv * vsv) * rho;
      c13 = static_cast<float>(
          static_cast<double>(eta) *
          (static_cast<double>(c11) - 2.0 * static_cast<double>(c55)));
    } else if (mt == MT_VTI_THOMSEN) {
      rho = raw[0];
      const float vp0 = raw[1];
      const float vs0 = raw[2];
      const float epsil = raw[3];
      const float delta = raw[4];
      const float gamma = raw[5];
      c33 = (vp0 * vp0) * rho;
      c55 = (vs0 * vs0) * rho;
      c66 = static_cast<float>(
          2.0 * static_cast<double>(gamma) * static_cast<double>(c55) +
          static_cast<double>(c55));
      c11 = static_cast<float>(
          2.0 * static_cast<double>(epsil) * static_cast<double>(c33) +
          static_cast<double>(c33));
      const float diff = c33 - c55;
      double term1 = 2.0 * static_cast<double>(delta);
      term1 = term1 * static_cast<double>(c33);
      term1 = term1 * static_cast<double>(diff);
      const double term2 =
          static_cast<double>(diff * diff);
      const double sq = sqrt(term1 + term2);
      c13 = static_cast<float>(sq - static_cast<double>(c55));
    } else {  // MT_VTI_CIJ
      rho = raw[0];
      c11 = raw[1];
      c33 = raw[2];
      c55 = raw[3];
      c66 = raw[4];
      c13 = raw[5];
    }
    vals[0] = rho;
    vals[1] = c11;
    vals[2] = c13;
    vals[3] = c33;
    vals[4] = c55;
    vals[5] = c66;
    nvals = 6;
    return;
  }

  // avg_kind == 4: rho + 21 stiffness components in ANISO_COMPONENT_NAMES order
  if (mt == MT_ANISO_CIJ) {
    for (int i = 0; i < 22; ++i) vals[i] = raw[i];
    nvals = 22;
    return;
  }

  float rho = raw[0];
  float c11 = 0.0f, c33 = 0.0f, c44 = 0.0f, c55 = 0.0f, c66 = 0.0f;
  float c13 = 0.0f;
  if (mt == MT_TTI_THOMSEN) {
    const float vp0 = raw[1];
    const float vs0 = raw[2];
    const float epsil = raw[3];
    const float delta = raw[4];
    const float gamma = raw[5];
    c33 = (vp0 * vp0) * rho;
    c44 = (vs0 * vs0) * rho;
    c55 = c44;
    c66 = static_cast<float>(
        2.0 * static_cast<double>(gamma) * static_cast<double>(c44) +
        static_cast<double>(c44));
    c11 = static_cast<float>(
        2.0 * static_cast<double>(epsil) * static_cast<double>(c33) +
        static_cast<double>(c33));
    const float diff = c33 - c44;
    double term1 = 2.0 * static_cast<double>(delta);
    term1 = term1 * static_cast<double>(c33);
    term1 = term1 * static_cast<double>(diff);
    const double term2 = static_cast<double>(diff * diff);
    c13 = static_cast<float>(sqrt(term1 + term2) -
                             static_cast<double>(c44));
  } else if (mt == MT_TTI_BOND) {
    c11 = raw[1];
    c33 = raw[2];
    c55 = raw[3];
    c66 = raw[4];
    c13 = raw[5];
    c44 = c55;
  }
  const float two = 2.0f;
  const float c12 = c11 - (two * c66);
  float C[6][6];
  for (int r = 0; r < 6; ++r)
    for (int c = 0; c < 6; ++c) C[r][c] = 0.0f;
  C[0][0] = c11; C[0][1] = c12; C[0][2] = c13; C[0][3] = 0.0f;
  C[0][4] = 0.0f; C[0][5] = 0.0f;
  C[1][0] = c12; C[1][1] = c11; C[1][2] = c13; C[1][3] = 0.0f;
  C[1][4] = 0.0f; C[1][5] = 0.0f;
  C[2][0] = c13; C[2][1] = c13; C[2][2] = c33; C[2][3] = 0.0f;
  C[2][4] = 0.0f; C[2][5] = 0.0f;
  C[3][0] = 0.0f; C[3][1] = 0.0f; C[3][2] = 0.0f; C[3][3] = c44;
  C[3][4] = 0.0f; C[3][5] = 0.0f;
  C[4][0] = 0.0f; C[4][1] = 0.0f; C[4][2] = 0.0f; C[4][3] = 0.0f;
  C[4][4] = c55; C[4][5] = 0.0f;
  C[5][0] = 0.0f; C[5][1] = 0.0f; C[5][2] = 0.0f; C[5][3] = 0.0f;
  C[5][4] = 0.0f; C[5][5] = c66;

  const float azimuth = raw[6];
  const float dip = raw[7];
  const float theta_rad = static_cast<float>(
      static_cast<double>(dip) * (3.14159265358979323846 / 180.0));
  const float phi_rad = static_cast<float>(
      static_cast<double>(azimuth) * (3.14159265358979323846 / 180.0));
  const double ct_d = cos(static_cast<double>(theta_rad));
  const double st_d = sin(static_cast<double>(theta_rad));
  const double cp_d = cos(static_cast<double>(phi_rad));
  const double sp_d = sin(static_cast<double>(phi_rad));
  const float a11 = static_cast<float>(ct_d * sp_d);
  const float a12 = static_cast<float>(cp_d);
  const float a13 = static_cast<float>(st_d * sp_d);
  const float a21 = static_cast<float>(-ct_d * cp_d);
  const float a22 = static_cast<float>(sp_d);
  const float a23 = static_cast<float>(-st_d * cp_d);
  const float a31 = static_cast<float>(-st_d);
  const float a32 = 0.0f;
  const float a33 = static_cast<float>(ct_d);
  float R[6][6];
  R[0][0] = a11 * a11; R[0][1] = a12 * a12; R[0][2] = a13 * a13;
  R[0][3] = (two * a12) * a13;
  R[0][4] = (two * a13) * a11;
  R[0][5] = (two * a11) * a12;
  R[1][0] = a21 * a21; R[1][1] = a22 * a22; R[1][2] = a23 * a23;
  R[1][3] = (two * a22) * a23;
  R[1][4] = (two * a23) * a21;
  R[1][5] = (two * a21) * a22;
  R[2][0] = a31 * a31; R[2][1] = a32 * a32; R[2][2] = a33 * a33;
  R[2][3] = (two * a32) * a33;
  R[2][4] = (two * a33) * a31;
  R[2][5] = (two * a31) * a32;
  R[3][0] = a21 * a31; R[3][1] = a22 * a32; R[3][2] = a23 * a33;
  R[3][3] = a22 * a33 + a23 * a32;
  R[3][4] = a21 * a33 + a23 * a31;
  R[3][5] = a22 * a31 + a21 * a32;
  R[4][0] = a31 * a11; R[4][1] = a32 * a12; R[4][2] = a33 * a13;
  R[4][3] = a12 * a33 + a13 * a32;
  R[4][4] = a13 * a31 + a11 * a33;
  R[4][5] = a11 * a31 + a12 * a31;
  R[5][0] = a11 * a21; R[5][1] = a12 * a22; R[5][2] = a13 * a23;
  R[5][3] = a12 * a23 + a13 * a22;
  R[5][4] = a13 * a21 + a11 * a23;
  R[5][5] = a11 * a22 + a12 * a21;

  float RC[6][6];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      float acc = 0.0f;
      for (int k = 0; k < 6; ++k) {
        const float prod = R[r][k] * C[k][c];
        acc = acc + prod;
      }
      RC[r][c] = acc;
    }
  }
  float Ct[6][6];
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 6; ++c) {
      float acc = 0.0f;
      for (int k = 0; k < 6; ++k) {
        const float prod = RC[r][k] * R[c][k];  // R^T[k][c] = R[c][k]
        acc = acc + prod;
      }
      Ct[r][c] = acc;
    }
  }
  vals[0] = rho;
  vals[1] = Ct[0][0];
  vals[2] = Ct[0][1];
  vals[3] = Ct[0][2];
  vals[4] = Ct[0][3];
  vals[5] = Ct[0][4];
  vals[6] = Ct[0][5];
  vals[7] = Ct[1][1];
  vals[8] = Ct[1][2];
  vals[9] = Ct[1][3];
  vals[10] = Ct[1][4];
  vals[11] = Ct[1][5];
  vals[12] = Ct[2][2];
  vals[13] = Ct[2][3];
  vals[14] = Ct[2][4];
  vals[15] = Ct[2][5];
  vals[16] = Ct[3][3];
  vals[17] = Ct[3][4];
  vals[18] = Ct[3][5];
  vals[19] = Ct[4][4];
  vals[20] = Ct[4][5];
  vals[21] = Ct[5][5];
  nvals = 22;
}

__device__ __forceinline__ void write_post_aniso(
    const MediumEvalSpec& s, int post, const float* vals, size_t idx) {
  if (post == 1) {
    const float rho = vals[0];
    const float lam = vals[1];
    const float mu = vals[2];
    const float c11 = static_cast<float>(
        static_cast<double>(lam) + 2.0 * static_cast<double>(mu));
    s.out[0][idx] = rho;
    s.out[1][idx] = c11;
    s.out[2][idx] = lam;
    s.out[3][idx] = lam;
    s.out[4][idx] = 0.0f;
    s.out[5][idx] = 0.0f;
    s.out[6][idx] = 0.0f;
    s.out[7][idx] = c11;
    s.out[8][idx] = lam;
    s.out[9][idx] = 0.0f;
    s.out[10][idx] = 0.0f;
    s.out[11][idx] = 0.0f;
    s.out[12][idx] = c11;
    s.out[13][idx] = 0.0f;
    s.out[14][idx] = 0.0f;
    s.out[15][idx] = 0.0f;
    s.out[16][idx] = mu;
    s.out[17][idx] = 0.0f;
    s.out[18][idx] = 0.0f;
    s.out[19][idx] = mu;
    s.out[20][idx] = 0.0f;
    s.out[21][idx] = mu;
  } else {
    const float rho = vals[0];
    const float c11 = vals[1];
    const float c13 = vals[2];
    const float c33 = vals[3];
    const float c55 = vals[4];
    const float c66 = vals[5];
    const float c12 = static_cast<float>(
        static_cast<double>(c11) - 2.0 * static_cast<double>(c66));
    s.out[0][idx] = rho;
    s.out[1][idx] = c11;
    s.out[2][idx] = c12;
    s.out[3][idx] = c13;
    s.out[4][idx] = 0.0f;
    s.out[5][idx] = 0.0f;
    s.out[6][idx] = 0.0f;
    s.out[7][idx] = c11;
    s.out[8][idx] = c13;
    s.out[9][idx] = 0.0f;
    s.out[10][idx] = 0.0f;
    s.out[11][idx] = 0.0f;
    s.out[12][idx] = c33;
    s.out[13][idx] = 0.0f;
    s.out[14][idx] = 0.0f;
    s.out[15][idx] = 0.0f;
    s.out[16][idx] = c55;
    s.out[17][idx] = 0.0f;
    s.out[18][idx] = 0.0f;
    s.out[19][idx] = c55;
    s.out[20][idx] = 0.0f;
    s.out[21][idx] = c66;
  }
}

__device__ __forceinline__ void write_outputs_from_avg(
    const MediumEvalSpec& s, int avg_kind, int post, int method,
    int is_layer, const float* acc, int num_dis, size_t idx) {
  const double nd = static_cast<double>(num_dis);
  const float ndf = static_cast<float>(nd);
  const double two_thirds = 2.0 / 3.0;
  float fin[24];
  if (avg_kind == 0) {
    if (method == 2) {
      fin[0] = is_layer ? static_cast<float>(static_cast<double>(acc[0]) / nd)
                        : (acc[0] / ndf);
    } else {
      fin[0] = static_cast<float>(nd / static_cast<double>(acc[0]));
    }
    s.out[0][idx] = fin[0];
    return;
  }
  if (avg_kind == 1) {
    if (method == 2) {
      if (is_layer) {
        fin[0] = static_cast<float>(static_cast<double>(acc[0]) / nd);
        fin[1] = static_cast<float>(static_cast<double>(acc[1]) / nd);
      } else {
        fin[0] = acc[0] / ndf;
        fin[1] = acc[1] / ndf;
      }
    } else {
      if (is_layer) {
        fin[0] = static_cast<float>(static_cast<double>(acc[0]) / nd);
      } else {
        fin[0] = acc[0] / ndf;
      }
      fin[1] = static_cast<float>(nd / static_cast<double>(acc[1]));
    }
    s.out[0][idx] = fin[0];
    s.out[1][idx] = fin[1];
    return;
  }
  if (avg_kind == 2) {
    if (method == 2) {
      fin[0] = static_cast<float>(static_cast<double>(acc[0]) / nd);
      fin[1] = static_cast<float>(static_cast<double>(acc[1]) / nd);
      fin[2] = static_cast<float>(static_cast<double>(acc[2]) / nd);
    } else {
      const float har_mu = static_cast<float>(
          nd / static_cast<double>(acc[2]));
      const float har_k = static_cast<float>(
          nd / static_cast<double>(acc[1]));
      const float rho = is_layer
          ? static_cast<float>(static_cast<double>(acc[0]) / nd)
          : (acc[0] / ndf);
      const float lam_out = static_cast<float>(
          static_cast<double>(har_k) -
          two_thirds * static_cast<double>(har_mu));
      fin[0] = rho;
      fin[1] = lam_out;
      fin[2] = har_mu;
    }
    if (post == 1) {
      write_post_aniso(s, 1, fin, idx);
    } else {
      s.out[0][idx] = fin[0];
      s.out[1][idx] = fin[1];
      s.out[2][idx] = fin[2];
    }
    return;
  }
  if (avg_kind == 3) {
    if (method == 2) {
      for (int j = 0; j < 6; ++j) fin[j] = acc[j] / ndf;
    } else {
      fin[0] = acc[0] / ndf;
      for (int j = 1; j < 6; ++j) {
        fin[j] = static_cast<float>(nd / static_cast<double>(acc[j]));
      }
    }
    if (post == 2) {
      write_post_aniso(s, 2, fin, idx);
    } else {
      for (int j = 0; j < 6; ++j) s.out[j][idx] = fin[j];
    }
    return;
  }
  // avg_kind == 4
  if (method == 2) {
    for (int j = 0; j < 22; ++j) fin[j] = acc[j] / ndf;
  } else {
    fin[0] = acc[0] / ndf;
    for (int j = 1; j < 22; ++j) {
      fin[j] = static_cast<float>(nd / static_cast<double>(acc[j]));
    }
  }
  for (int j = 0; j < 22; ++j) s.out[j][idx] = fin[j];
}

__device__ __forceinline__ void determine_avg(
    const MediumEvalSpec& s, int& avg_kind, int& post) {
  avg_kind = s.kind;
  post = 0;
  if (s.kind == 4 && s.mt == MT_EL_ISO) {
    avg_kind = 2;
    post = 1;
  } else if (s.kind == 4 &&
             (s.mt == MT_VTI_PREM || s.mt == MT_VTI_THOMSEN ||
              s.mt == MT_VTI_CIJ)) {
    avg_kind = 3;
    post = 2;
  }
}

__device__ __forceinline__ void write_loc_outputs(
    const MediumEvalSpec& s, const float* raw, size_t idx) {
  int avg_kind = 0, post = 0;
  determine_avg(s, avg_kind, post);
  float vals[24];
  int nvals = 0;
  convert_to_avg(avg_kind, s.mt, raw, vals, nvals);
  if (post != 0) {
    write_post_aniso(s, post, vals, idx);
    return;
  }
  if (avg_kind == 0) {
    s.out[0][idx] = vals[0];
  } else if (avg_kind == 1) {
    for (int j = 0; j < 2; ++j) s.out[j][idx] = vals[j];
  } else if (avg_kind == 2) {
    for (int j = 0; j < 3; ++j) s.out[j][idx] = vals[j];
  } else if (avg_kind == 3) {
    for (int j = 0; j < 6; ++j) s.out[j][idx] = vals[j];
  } else {
    for (int j = 0; j < 22; ++j) s.out[j][idx] = vals[j];
  }
}

__device__ __forceinline__ float half_coord(
    const MediumEvalSpec& s, const float* arr, int k, int j, int i) {
  const size_t sy = static_cast<size_t>(s.nx);
  const size_t sz = sy * static_cast<size_t>(s.ny);
  const size_t idx = static_cast<size_t>(k) * sz +
                     static_cast<size_t>(j) * sy +
                     static_cast<size_t>(i);
  if (k < s.nz - 1 && j < s.ny - 1 && i < s.nx - 1) {
    float t = arr[idx] + arr[idx + 1];
    t = t + arr[idx + 1 + sy];
    t = t + arr[idx + sy];
    t = t + arr[idx + sz];
    t = t + arr[idx + 1 + sz];
    t = t + arr[idx + 1 + sy + sz];
    t = t + arr[idx + sy + sz];
    return static_cast<float>(static_cast<double>(t) / 8.0);
  }
  return arr[idx];
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void medium_loc_kernel(MediumEvalSpec s, int* d_err) {
  const size_t total = static_cast<size_t>(s.nz) * s.ny * s.nx;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < total; idx += stride) {
    float raw[24];
    int on_inter = 0;
    bool ok = s.is_layer
        ? eval_layer_raw(s, s.x[idx], s.y[idx], s.z[idx], raw, on_inter, d_err)
        : eval_grid_raw(s, s.x[idx], s.y[idx], s.z[idx], raw, on_inter, d_err);
    if (!ok) continue;
    write_loc_outputs(s, raw, idx);
  }
}

__global__ void medium_marker_kernel(
    MediumEvalSpec s, int32_t* marker, int* d_err) {
  const size_t total = static_cast<size_t>(s.nz) * s.ny * s.nx;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < total; idx += stride) {
    const int i = static_cast<int>(idx % s.nx);
    const size_t t = idx / s.nx;
    const int j = static_cast<int>(t % s.ny);
    const int k = static_cast<int>(t / s.ny);
    const float hx = half_coord(s, s.x, k, j, i);
    const float hy = half_coord(s, s.y, k, j, i);
    const float hz = half_coord(s, s.z, k, j, i);
    LinMeta m;
    if (!make_meta(s, hx, hy, m, d_err)) {
      marker[idx] = -1;
      continue;
    }
    float e0 = 0.0f;
    int mi;
    if (s.is_layer) {
      mi = find_last_ge_impl(s, m, false, s.NI, hz, &e0);
      if (mi == -1) {
        mi = find_last_ge_impl(s, m, false, s.NI, e0, nullptr);
      }
    } else {
      mi = find_last_ge_impl(s, m, true, s.n_layer_rows, hz, &e0);
      if (mi == -1) {
        mi = find_last_ge_impl(s, m, true, s.n_layer_rows, e0, nullptr);
      }
    }
    marker[idx] = mi;
  }
}

__device__ __forceinline__ bool is_mixed_center(
    const int32_t* marker, const MediumEvalSpec& s, int k, int j, int i) {
  const size_t sy = static_cast<size_t>(s.nx);
  const size_t sz = sy * static_cast<size_t>(s.ny);
  const size_t base = static_cast<size_t>(k) * sz +
                      static_cast<size_t>(j) * sy +
                      static_cast<size_t>(i);
  const size_t offs[8] = {
      base - 1 - sy - sz, base - sy - sz, base - sz, base - 1 - sz,
      base - 1 - sy, base - sy, base, base - 1};
  int v0 = marker[offs[0]];
  if (v0 == -1) return false;
  int mx = v0, mn = v0;
  for (int c = 1; c < 8; ++c) {
    const int v = marker[offs[c]];
    if (v == -1) return false;
    if (v > mx) mx = v;
    if (v < mn) mn = v;
  }
  return mn != mx;
}

__global__ void medium_count_mixed_kernel(
    MediumEvalSpec s, const int32_t* marker, int* d_count) {
  if (s.nz < 3 || s.ny < 3 || s.nx < 3) return;
  const size_t cx = static_cast<size_t>(s.nx - 2);
  const size_t cy = static_cast<size_t>(s.ny - 2);
  const size_t cz = static_cast<size_t>(s.nz - 2);
  const size_t total = cx * cy * cz;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < total; idx += stride) {
    const int i = static_cast<int>(idx % cx) + 1;
    const size_t t = idx / cx;
    const int j = static_cast<int>(t % cy) + 1;
    const int k = static_cast<int>(t / cy) + 1;
    if (is_mixed_center(marker, s, k, j, i)) atomicAdd(d_count, 1);
  }
}

__global__ void medium_fill_mixed_kernel(
    MediumEvalSpec s, const int32_t* marker, int32_t* cells, int* d_written) {
  if (s.nz < 3 || s.ny < 3 || s.nx < 3) return;
  const size_t cx = static_cast<size_t>(s.nx - 2);
  const size_t cy = static_cast<size_t>(s.ny - 2);
  const size_t cz = static_cast<size_t>(s.nz - 2);
  const size_t total = cx * cy * cz;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x +
                    threadIdx.x;
       idx < total; idx += stride) {
    const int i = static_cast<int>(idx % cx) + 1;
    const size_t t = idx / cx;
    const int j = static_cast<int>(t % cy) + 1;
    const int k = static_cast<int>(t / cy) + 1;
    if (is_mixed_center(marker, s, k, j, i)) {
      const int pos = atomicAdd(d_written, 1);
      cells[pos] = static_cast<int32_t>(
          static_cast<size_t>(i) +
          static_cast<size_t>(j) * s.nx +
          static_cast<size_t>(k) * s.nx * s.ny);
    }
  }
}

__device__ __forceinline__ float interp_subcoord(
    const float* v, float ii, float jj, float kk) {
  const float lx00 = v[0] + ((v[1] - v[0]) / 8.0f) * ii;
  const float lx10 = v[3] + ((v[2] - v[3]) / 8.0f) * ii;
  const float lx01 = v[4] + ((v[5] - v[4]) / 8.0f) * ii;
  const float lx11 = v[7] + ((v[6] - v[7]) / 8.0f) * ii;
  const float lxy0 = lx00 + ((lx10 - lx00) / 8.0f) * jj;
  const float lxy1 = lx01 + ((lx11 - lx01) / 8.0f) * jj;
  return lxy0 + ((lxy1 - lxy0) / 8.0f) * kk;
}

template <bool IsLayer>
__global__ void medium_mixed_kernel(
    MediumEvalSpec s, const int32_t* cells, int count, int* d_err) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const size_t base = static_cast<size_t>(cells[idx]);
  const int i = static_cast<int>(base % s.nx);
  const size_t t = base / s.nx;
  const int j = static_cast<int>(t % s.ny);
  const int k = static_cast<int>(t / s.ny);

  const int dk[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
  const int dj[8] = {-1, -1, 0, 0, -1, -1, 0, 0};
  const int di[8] = {-1, 0, 0, -1, -1, 0, 0, -1};
  float xv[8], yv[8], zv[8];
  for (int c = 0; c < 8; ++c) {
    const int ck = k + dk[c];
    const int cj = j + dj[c];
    const int ci = i + di[c];
    xv[c] = half_coord(s, s.x, ck, cj, ci);
    yv[c] = half_coord(s, s.y, ck, cj, ci);
    zv[c] = half_coord(s, s.z, ck, cj, ci);
  }

  int avg_kind = 0, post = 0;
  determine_avg(s, avg_kind, post);
  int nfields = 1;
  if (avg_kind == 1) nfields = 2;
  else if (avg_kind == 2) nfields = 3;
  else if (avg_kind == 3) nfields = 6;
  else if (avg_kind == 4) nfields = 22;

  float acc[24];
  for (int c = 0; c < 24; ++c) acc[c] = 0.0f;
  int num_dis = NSG;
  const double two_thirds = 2.0 / 3.0;

  for (int tt = 0; tt < NSG; ++tt) {
    const int si = tt % 9;
    const int sj = (tt / 9) % 9;
    const int sk = tt / 81;
    const float ii = static_cast<float>(si);
    const float jj = static_cast<float>(sj);
    const float kk = static_cast<float>(sk);
    const float xq = interp_subcoord(xv, ii, jj, kk);
    const float yq = interp_subcoord(yv, ii, jj, kk);
    const float zq = interp_subcoord(zv, ii, jj, kk);
    float raw[24];
    int on_inter = 0;
    bool ok = IsLayer
        ? eval_layer_raw(s, xq, yq, zq, raw, on_inter, d_err)
        : eval_grid_raw(s, xq, yq, zq, raw, on_inter, d_err);
    if (!ok) continue;
    const bool valid = IsLayer ? true : (on_inter == 0);
    if (!valid) {
      --num_dis;
      continue;
    }
    float vals[24];
    int nvals = 0;
    convert_to_avg(avg_kind, s.mt, raw, vals, nvals);
    if (s.method == 2) {
      for (int f = 0; f < nfields; ++f) {
        acc[f] = acc[f] + vals[f];
      }
    } else {
      if (avg_kind == 0) {
        const double term = 1.0 / static_cast<double>(vals[0]);
        acc[0] = static_cast<float>(static_cast<double>(acc[0]) + term);
      } else if (avg_kind == 2) {
        acc[0] = acc[0] + vals[0];
        const double term_k =
            1.0 / (static_cast<double>(vals[1]) +
                   two_thirds * static_cast<double>(vals[2]));
        acc[1] = static_cast<float>(static_cast<double>(acc[1]) + term_k);
        const double term_mu = 1.0 / static_cast<double>(vals[2]);
        acc[2] = static_cast<float>(static_cast<double>(acc[2]) + term_mu);
      } else {
        acc[0] = acc[0] + vals[0];
        for (int f = 1; f < nfields; ++f) {
          const double term = 1.0 / static_cast<double>(vals[f]);
          acc[f] = static_cast<float>(static_cast<double>(acc[f]) + term);
        }
      }
    }
  }
  write_outputs_from_avg(s, avg_kind, post, s.method, IsLayer ? 1 : 0,
                         acc, num_dis, base);
}

} // namespace

int64_t medium_gpu_evaluate(const MediumEvalSpec& spec) {
  const size_t total = static_cast<size_t>(spec.nz) * spec.ny * spec.nx;
  if (total == 0 || spec.nprops <= 0 || spec.nout <= 0) return 0;

  int* d_err = nullptr;
  int* d_count = nullptr;
  int* d_written = nullptr;
  int32_t* d_marker = nullptr;
  int32_t* d_cells = nullptr;
  int64_t mixed_count = 0;
  auto cleanup = [&]() {
    if (d_err) cudaFree(d_err);
    if (d_count) cudaFree(d_count);
    if (d_written) cudaFree(d_written);
    if (d_marker) cudaFree(d_marker);
    if (d_cells) cudaFree(d_cells);
  };
  auto check = [&](cudaError_t e) {
    if (e != cudaSuccess) {
      cleanup();
      throw std::runtime_error(
          std::string("cgfd3d CUDA medium error: ") +
          cudaGetErrorString(e));
    }
  };
  try {
    check(cudaMalloc(&d_err, sizeof(int)));
    check(cudaMemset(d_err, 0, sizeof(int)));

    const int threads = 256;
    const size_t blocks =
        (total + threads - 1) / threads > 2147483647ULL
            ? 2147483647ULL
            : (total + threads - 1) / threads;
    medium_loc_kernel<<<static_cast<unsigned>(blocks), threads>>>(spec, d_err);
    check(cudaGetLastError());

    if (spec.method != 0 && spec.nz >= 3 && spec.ny >= 3 && spec.nx >= 3) {
      check(cudaMalloc(&d_marker, total * sizeof(int32_t)));
      medium_marker_kernel<<<static_cast<unsigned>(blocks), threads>>>(
          spec, d_marker, d_err);
      check(cudaGetLastError());

      const size_t centers = static_cast<size_t>(spec.nz - 2) *
                             static_cast<size_t>(spec.ny - 2) *
                             static_cast<size_t>(spec.nx - 2);
      const size_t cblocks =
          (centers + threads - 1) / threads > 2147483647ULL
              ? 2147483647ULL
              : (centers + threads - 1) / threads;
      check(cudaMalloc(&d_count, sizeof(int)));
      check(cudaMemset(d_count, 0, sizeof(int)));
      medium_count_mixed_kernel<<<static_cast<unsigned>(cblocks), threads>>>(
          spec, d_marker, d_count);
      check(cudaGetLastError());

      int count_host = 0;
      check(cudaMemcpy(&count_host, d_count, sizeof(int),
                       cudaMemcpyDeviceToHost));
      mixed_count = count_host;
      if (count_host > 0) {
        check(cudaMalloc(&d_cells,
                         static_cast<size_t>(count_host) * sizeof(int32_t)));
        check(cudaMalloc(&d_written, sizeof(int)));
        check(cudaMemset(d_written, 0, sizeof(int)));
        medium_fill_mixed_kernel<<<static_cast<unsigned>(cblocks), threads>>>(
            spec, d_marker, d_cells, d_written);
        check(cudaGetLastError());
        const size_t mblocks =
            (static_cast<size_t>(count_host) + threads - 1) / threads;
        if (spec.is_layer) {
          medium_mixed_kernel<true>
              <<<static_cast<unsigned>(mblocks), threads>>>(
                  spec, d_cells, count_host, d_err);
        } else {
          medium_mixed_kernel<false>
              <<<static_cast<unsigned>(mblocks), threads>>>(
                  spec, d_cells, count_host, d_err);
        }
        check(cudaGetLastError());
      }
    }

    int err_host = 0;
    check(cudaMemcpy(&err_host, d_err, sizeof(int),
                     cudaMemcpyDeviceToHost));
    cleanup();
    d_err = d_count = d_written = nullptr;
    d_marker = d_cells = nullptr;
    if (err_host != 0) {
      if (err_host == 1) {
        throw std::runtime_error(
            "Error: Grid point is out of the INTERFACES MESH, "
            "please check the interfaces file!");
      }
      if (err_host == 2) {
        throw std::runtime_error(
            "Error: vp must larger than sqrt(2)*vs! "
            "please check the md3grd/md3lay file!");
      }
      throw std::runtime_error("cgfd3d CUDA medium evaluation failed");
    }
    return mixed_count;
  } catch (...) {
    cleanup();
    throw;
  }
}

} // namespace cgfd3d

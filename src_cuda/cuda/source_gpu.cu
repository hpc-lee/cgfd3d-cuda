#include "source_gpu.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace cgfd3d {
namespace {

constexpr int kTileCount = 4;
constexpr int kSamplePoints = 100;
constexpr float kHexBaryTol = -1.0e-6f;

struct SourceKernelArgs {
  SourceLocalizeSpec s;
  int i0[kTileCount] = {};
  int i1[kTileCount] = {};
  int j0[kTileCount] = {};
  int j1[kTileCount] = {};
  int k0[kTileCount] = {};
  int k1[kTileCount] = {};

  const float* cell_xmin = nullptr;
  const float* cell_xmax = nullptr;
  const float* cell_ymin = nullptr;
  const float* cell_ymax = nullptr;
  const float* cell_zmin = nullptr;
  const float* cell_zmax = nullptr;
  const float* tile_bounds = nullptr;  // [64][6]: minx,maxx,miny,maxy,minz,maxz
};

__device__ __forceinline__ float det3(
    float ax, float ay, float az,
    float bx, float by, float bz,
    float cx, float cy, float cz) {
  return ax * (by * cz - bz * cy)
       - ay * (bx * cz - bz * cx)
       + az * (bx * cy - by * cx);
}

// Ten-tetrahedron inclusive point-in-hexahedron test (CGFD3D decomposition).
__device__ __forceinline__ bool point_in_hexahedron_10tet(
    float px, float py, float pz,
    const float* vx, const float* vy, const float* vz) {
  static constexpr int tets[10][4] = {
      {0, 1, 2, 4}, {2, 4, 6, 7}, {1, 2, 3, 7}, {1, 4, 5, 7},
      {1, 2, 4, 7}, {0, 4, 5, 6}, {0, 2, 3, 6}, {3, 5, 6, 7},
      {0, 1, 3, 5}, {0, 3, 5, 6},
  };
  for (int t = 0; t < 10; ++t) {
    const int a = tets[t][0];
    const int b = tets[t][1];
    const int c = tets[t][2];
    const int d = tets[t][3];
    const float ax = vx[a], ay = vy[a], az = vz[a];
    const float e1x = vx[b] - ax, e1y = vy[b] - ay, e1z = vz[b] - az;
    const float e2x = vx[c] - ax, e2y = vy[c] - ay, e2z = vz[c] - az;
    const float e3x = vx[d] - ax, e3y = vy[d] - ay, e3z = vz[d] - az;
    const float det = det3(e1x, e1y, e1z, e2x, e2y, e2z,
                           e3x, e3y, e3z);
    if (fabsf(det) <= 1.0e-20f) continue;
    const float epx = px - ax, epy = py - ay, epz = pz - az;
    const float u = det3(epx, epy, epz, e2x, e2y, e2z,
                         e3x, e3y, e3z) / det;
    const float v = det3(e1x, e1y, e1z, epx, epy, epz,
                         e3x, e3y, e3z) / det;
    const float w = det3(e1x, e1y, e1z, e2x, e2y, e2z,
                         epx, epy, epz) / det;
    const float l0 = 1.0f - u - v - w;
    if (u >= kHexBaryTol && v >= kHexBaryTol
        && w >= kHexBaryTol && l0 >= kHexBaryTol) {
      return true;
    }
  }
  return false;
}

__device__ __forceinline__ double dot3_f64(
    double ax, double ay, double az,
    double bx, double by, double bz) {
  return ax * bx + ay * by + az * bz;
}

// Exact convex planar-faced hexahedron test in FP64.
// Returns 1 inside, 0 outside, -1 when the cell is not strictly planar and
// convex (caller falls back to the ten-tetrahedron test).
__device__ __forceinline__ int point_in_hexahedron_planar(
    double px, double py, double pz,
    const float* vx, const float* vy, const float* vz) {
  static constexpr int faces[6][4] = {
      {0, 1, 3, 2},  // k low
      {4, 5, 7, 6},  // k high
      {0, 1, 5, 4},  // j low
      {2, 3, 7, 6},  // j high
      {0, 2, 6, 4},  // i low
      {1, 3, 7, 5},  // i high
  };
  double verts[8][3];
  double xmin = 1.0e300, xmax = -1.0e300;
  double ymin = 1.0e300, ymax = -1.0e300;
  double zmin = 1.0e300, zmax = -1.0e300;
  double cx = 0.0, cy = 0.0, cz = 0.0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const double x = static_cast<double>(vx[i]);
    const double y = static_cast<double>(vy[i]);
    const double z = static_cast<double>(vz[i]);
    verts[i][0] = x;
    verts[i][1] = y;
    verts[i][2] = z;
    cx += x;
    cy += y;
    cz += z;
    xmin = x < xmin ? x : xmin;
    xmax = x > xmax ? x : xmax;
    ymin = y < ymin ? y : ymin;
    ymax = y > ymax ? y : ymax;
    zmin = z < zmin ? z : zmin;
    zmax = z > zmax ? z : zmax;
  }
  cx /= 8.0;
  cy /= 8.0;
  cz /= 8.0;
  const double dx = xmax - xmin;
  const double dy = ymax - ymin;
  const double dz = zmax - zmin;
  const double cell_scale = sqrt(dx * dx + dy * dy + dz * dz);
  if (cell_scale <= 1.0e-20) return -1;

  double plane_n[6][3];
  double plane_c[6][3];
#pragma unroll
  for (int f = 0; f < 6; ++f) {
    double fx = 0.0, fy = 0.0, fz = 0.0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int vi = faces[f][q];
      fx += verts[vi][0];
      fy += verts[vi][1];
      fz += verts[vi][2];
    }
    fx /= 4.0;
    fy /= 4.0;
    fz /= 4.0;
    double nx = 0.0, ny = 0.0, nz = 0.0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int ia = faces[f][q];
      const int ib = faces[f][(q + 1) & 3];
      const double ax = verts[ia][0] - fx;
      const double ay = verts[ia][1] - fy;
      const double az = verts[ia][2] - fz;
      const double bx = verts[ib][0] - fx;
      const double by = verts[ib][1] - fy;
      const double bz = verts[ib][2] - fz;
      nx += ay * bz - az * by;
      ny += az * bx - ax * bz;
      nz += ax * by - ay * bx;
    }
    const double nlen = sqrt(nx * nx + ny * ny + nz * nz);
    if (nlen <= 1.0e-20) return -1;
    nx /= nlen;
    ny /= nlen;
    nz /= nlen;

    double dev = 0.0;
    double edge_scale = 0.0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int ia = faces[f][q];
      const int ib = faces[f][(q + 1) & 3];
      const double qx = verts[ia][0] - fx;
      const double qy = verts[ia][1] - fy;
      const double qz = verts[ia][2] - fz;
      const double d = fabs(dot3_f64(nx, ny, nz, qx, qy, qz));
      dev = d > dev ? d : dev;
      const double ex = verts[ib][0] - verts[ia][0];
      const double ey = verts[ib][1] - verts[ia][1];
      const double ez = verts[ib][2] - verts[ia][2];
      const double elen = sqrt(ex * ex + ey * ey + ez * ez);
      edge_scale = elen > edge_scale ? elen : edge_scale;
    }
    if (edge_scale <= 1.0e-20) return -1;
    if (dev > 1.0e-5 * edge_scale) return -1;
    if (dot3_f64(nx, ny, nz, fx - cx, fy - cy, fz - cz) < 0.0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    plane_n[f][0] = nx;
    plane_n[f][1] = ny;
    plane_n[f][2] = nz;
    plane_c[f][0] = fx;
    plane_c[f][1] = fy;
    plane_c[f][2] = fz;
  }

  const double conv_tol = 1.0e-5 * cell_scale;
#pragma unroll
  for (int f = 0; f < 6; ++f) {
#pragma unroll
    for (int v = 0; v < 8; ++v) {
      const double d = dot3_f64(
          plane_n[f][0], plane_n[f][1], plane_n[f][2],
          verts[v][0] - plane_c[f][0],
          verts[v][1] - plane_c[f][1],
          verts[v][2] - plane_c[f][2]);
      if (d > conv_tol) return -1;
    }
  }

  const double pt_tol = 1.0e-6 * cell_scale;
#pragma unroll
  for (int f = 0; f < 6; ++f) {
    const double d = dot3_f64(
        plane_n[f][0], plane_n[f][1], plane_n[f][2],
        px - plane_c[f][0], py - plane_c[f][1], pz - plane_c[f][2]);
    if (d > pt_tol) return 0;
  }
  return 1;
}

__device__ __forceinline__ bool point_in_hexahedron(
    float px, float py, float pz,
    const float* vx, const float* vy, const float* vz) {
  const int planar = point_in_hexahedron_planar(
      static_cast<double>(px), static_cast<double>(py),
      static_cast<double>(pz), vx, vy, vz);
  if (planar >= 0) return planar == 1;
  return point_in_hexahedron_10tet(px, py, pz, vx, vy, vz);
}

__device__ __forceinline__ void load_cell_corners(
    const SourceLocalizeSpec& s, int ci, int cj, int ck,
    float* px, float* py, float* pz) {
  const int sy = s.nx;
  const int sz = s.nx * s.ny;
#pragma unroll
  for (int n3 = 0; n3 < 2; ++n3) {
#pragma unroll
    for (int n2 = 0; n2 < 2; ++n2) {
#pragma unroll
      for (int n1 = 0; n1 < 2; ++n1) {
        const int idx = n1 + n2 * 2 + n3 * 4;
        const int iptr = (ci + n1)
                       + (cj + n2) * sy
                       + (ck + n3) * sz;
        px[idx] = s.x[iptr];
        py[idx] = s.y[iptr];
        pz[idx] = s.z[iptr];
      }
    }
  }
}

__device__ __forceinline__ bool cell_global_valid(
    const SourceLocalizeSpec& s, int ci, int cj, int ck) {
  const int gi = s.gi0 + ci - s.ni1;
  const int gj = s.gj0 + cj - s.nj1;
  const int gk = s.gk0 + ck - s.nk1;
  return gi >= 0 && gi <= s.global_ni - 2
      && gj >= 0 && gj <= s.global_nj - 2
      && gk >= 0 && gk <= s.global_nk - 2;
}

__device__ __forceinline__ bool cell_owned_by_rank(
    const SourceLocalizeSpec& s, int ci, int cj, int ck) {
  return ci >= s.ni1 && ci <= s.ni2
      && cj >= s.nj1 && cj <= s.nj2
      && ck >= s.nk1 && ck <= s.nk2;
}

__device__ __forceinline__ bool cell_lex_greater(
    int ai, int aj, int ak, int bi, int bj, int bk) {
  if (ai != bi) return ai > bi;
  if (aj != bj) return aj > bj;
  return ak > bk;
}

// 101^3 trilinear reference sampling; matches _coord2shift_sample in Python.
__device__ __forceinline__ void sample_shift(
    float sx, float sy, float sz,
    const float* px, const float* py, const float* pz,
    float* si_shift, float* sj_shift, float* sk_shift) {
  float dx0 = sx - px[0];
  float dy0 = sy - py[0];
  float dz0 = sz - pz[0];
  float min_dist = sqrtf(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
  int min_n1 = 0, min_n2 = 0, min_n3 = 0;

  for (int n3 = 0; n3 <= kSamplePoints; ++n3) {
    const float Lz[2] = {
        1.0f - static_cast<float>(n3) / static_cast<float>(kSamplePoints),
        static_cast<float>(n3) / static_cast<float>(kSamplePoints),
    };
    for (int n2 = 0; n2 <= kSamplePoints; ++n2) {
      const float Ly[2] = {
          1.0f - static_cast<float>(n2) / static_cast<float>(kSamplePoints),
          static_cast<float>(n2) / static_cast<float>(kSamplePoints),
      };
      for (int n1 = 0; n1 <= kSamplePoints; ++n1) {
        const float Lx[2] = {
            1.0f - static_cast<float>(n1) / static_cast<float>(kSamplePoints),
            static_cast<float>(n1) / static_cast<float>(kSamplePoints),
        };
        float x_pt = 0.0f, y_pt = 0.0f, z_pt = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
              const int ic = ii + jj * 2 + kk * 4;
              const float weight = (Lx[ii] * Ly[jj]) * Lz[kk];
              x_pt = fmaf(weight, px[ic], x_pt);
              y_pt = fmaf(weight, py[ic], y_pt);
              z_pt = fmaf(weight, pz[ic], z_pt);
            }
          }
        }
        const float ddx = sx - x_pt;
        const float ddy = sy - y_pt;
        const float ddz = sz - z_pt;
        const float dist = sqrtf(ddx * ddx + ddy * ddy + ddz * ddz);
        if (min_dist > dist) {
          min_dist = dist;
          min_n1 = n1;
          min_n2 = n2;
          min_n3 = n3;
        }
      }
    }
  }
  const float denom = static_cast<float>(kSamplePoints);
  *si_shift = static_cast<float>(min_n1) / denom;
  *sj_shift = static_cast<float>(min_n2) / denom;
  *sk_shift = static_cast<float>(min_n3) / denom;
}

__global__ void build_cell_bounds_kernel(
    SourceLocalizeSpec s, int cni, int cnj, int cnk,
    float* cell_xmin, float* cell_xmax,
    float* cell_ymin, float* cell_ymax,
    float* cell_zmin, float* cell_zmax) {
  const int64_t total = static_cast<int64_t>(cni) * cnj * cnk;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x
                         + threadIdx.x;
       idx < total; idx += stride) {
    const int ii = static_cast<int>(idx % cni);
    int64_t rem = idx / cni;
    const int jj = static_cast<int>(rem % cnj);
    const int kk = static_cast<int>(rem / cnj);
    const int ci = s.ni1 + ii;
    const int cj = s.nj1 + jj;
    const int ck = s.nk1 + kk;

    float xmin = 1.0e26f, xmax = -1.0e26f;
    float ymin = 1.0e26f, ymax = -1.0e26f;
    float zmin = 1.0e26f, zmax = -1.0e26f;
    const int sy = s.nx;
    const int sz = s.nx * s.ny;
#pragma unroll
    for (int n3 = 0; n3 < 2; ++n3) {
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
#pragma unroll
        for (int n1 = 0; n1 < 2; ++n1) {
          const int iptr = (ci + n1) + (cj + n2) * sy + (ck + n3) * sz;
          const float xv = s.x[iptr];
          const float yv = s.y[iptr];
          const float zv = s.z[iptr];
          xmin = xmin < xv ? xmin : xv;
          xmax = xmax > xv ? xmax : xv;
          ymin = ymin < yv ? ymin : yv;
          ymax = ymax > yv ? ymax : yv;
          zmin = zmin < zv ? zmin : zv;
          zmax = zmax > zv ? zmax : zv;
        }
      }
    }
    cell_xmin[idx] = xmin;
    cell_xmax[idx] = xmax;
    cell_ymin[idx] = ymin;
    cell_ymax[idx] = ymax;
    cell_zmin[idx] = zmin;
    cell_zmax[idx] = zmax;
  }
}

__global__ void build_tile_bounds_kernel(const SourceKernelArgs args) {
  const int tid = blockIdx.x;  // 0..63
  const int it = tid % kTileCount;
  const int jt = (tid / kTileCount) % kTileCount;
  const int kt = tid / (kTileCount * kTileCount);
  const int i0 = args.i0[it], i1 = args.i1[it];
  const int j0 = args.j0[jt], j1 = args.j1[jt];
  const int k0 = args.k0[kt], k1 = args.k1[kt];

  float xmin = 1.0e26f, xmax = -1.0e26f;
  float ymin = 1.0e26f, ymax = -1.0e26f;
  float zmin = 1.0e26f, zmax = -1.0e26f;

  if (i0 <= i1 && j0 <= j1 && k0 <= k1) {
    const int cni = args.s.ni2 - args.s.ni1 + 1;
    const int cnj = args.s.nj2 - args.s.nj1 + 1;
    const int64_t ni_t = i1 - i0 + 1;
    const int64_t nj_t = j1 - j0 + 1;
    const int64_t nk_t = k1 - k0 + 1;
    const int64_t total = ni_t * nj_t * nk_t;
    for (int64_t t = threadIdx.x; t < total; t += blockDim.x) {
      const int ii = static_cast<int>(t % ni_t);
      int64_t rem = t / ni_t;
      const int jj = static_cast<int>(rem % nj_t);
      const int kk = static_cast<int>(rem / nj_t);
      const int ci = i0 + ii;
      const int cj = j0 + jj;
      const int ck = k0 + kk;
      const int64_t idx =
          static_cast<int64_t>(ci - args.s.ni1)
        + static_cast<int64_t>(cj - args.s.nj1) * cni
        + static_cast<int64_t>(ck - args.s.nk1) * cni * cnj;
      const float cxmin = args.cell_xmin[idx];
      const float cxmax = args.cell_xmax[idx];
      const float cymin = args.cell_ymin[idx];
      const float cymax = args.cell_ymax[idx];
      const float czmin = args.cell_zmin[idx];
      const float czmax = args.cell_zmax[idx];
      xmin = xmin < cxmin ? xmin : cxmin;
      xmax = xmax > cxmax ? xmax : cxmax;
      ymin = ymin < cymin ? ymin : cymin;
      ymax = ymax > cymax ? ymax : cymax;
      zmin = zmin < czmin ? zmin : czmin;
      zmax = zmax > czmax ? zmax : czmax;
    }
  }

  __shared__ float s[6][256];
  s[0][threadIdx.x] = xmin;
  s[1][threadIdx.x] = xmax;
  s[2][threadIdx.x] = ymin;
  s[3][threadIdx.x] = ymax;
  s[4][threadIdx.x] = zmin;
  s[5][threadIdx.x] = zmax;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (static_cast<int>(threadIdx.x) < stride) {
      s[0][threadIdx.x] = s[0][threadIdx.x] < s[0][threadIdx.x + stride]
                        ? s[0][threadIdx.x] : s[0][threadIdx.x + stride];
      s[1][threadIdx.x] = s[1][threadIdx.x] > s[1][threadIdx.x + stride]
                        ? s[1][threadIdx.x] : s[1][threadIdx.x + stride];
      s[2][threadIdx.x] = s[2][threadIdx.x] < s[2][threadIdx.x + stride]
                        ? s[2][threadIdx.x] : s[2][threadIdx.x + stride];
      s[3][threadIdx.x] = s[3][threadIdx.x] > s[3][threadIdx.x + stride]
                        ? s[3][threadIdx.x] : s[3][threadIdx.x + stride];
      s[4][threadIdx.x] = s[4][threadIdx.x] < s[4][threadIdx.x + stride]
                        ? s[4][threadIdx.x] : s[4][threadIdx.x + stride];
      s[5][threadIdx.x] = s[5][threadIdx.x] > s[5][threadIdx.x + stride]
                        ? s[5][threadIdx.x] : s[5][threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float* out = const_cast<float*>(args.tile_bounds) + tid * 6;
    out[0] = s[0][0];
    out[1] = s[1][0];
    out[2] = s[2][0];
    out[3] = s[3][0];
    out[4] = s[4][0];
    out[5] = s[5][0];
  }
}

__global__ void source_localize_kernel(const SourceKernelArgs args) {
  const SourceLocalizeSpec& s = args.s;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  const int cni = s.ni2 - s.ni1 + 1;
  const int cnj = s.nj2 - s.nj1 + 1;

  for (int64_t isrc = static_cast<int64_t>(blockIdx.x) * blockDim.x
                          + threadIdx.x;
       isrc < s.nsrc; isrc += stride) {
    const int src = static_cast<int>(isrc);
    s.inside[src] = 0;
    s.si[src] = -1000;
    s.sj[src] = -1000;
    s.sk[src] = -1000;
    s.di[src] = 0.0f;
    s.dj[src] = 0.0f;
    s.dk[src] = 0.0f;
    s.ci[src] = -1000;
    s.cj[src] = -1000;
    s.ck[src] = -1000;

    const float sx = s.sx[src];
    const float sy = s.sy[src];
    const float sz = s.sz[src];
    if (sx < s.xmin || sx > s.xmax
        || sy < s.ymin || sy > s.ymax
        || sz < s.zmin || sz > s.zmax) {
      continue;
    }

    bool found = false;
    int found_i = 0, found_j = 0, found_k = 0;

    for (int kt = 0; kt < kTileCount && !found; ++kt) {
      for (int jt = 0; jt < kTileCount && !found; ++jt) {
        for (int it = 0; it < kTileCount && !found; ++it) {
          const int tile_id = it + jt * kTileCount
                                + kt * kTileCount * kTileCount;
          const float* tb = args.tile_bounds + tile_id * 6;
          if (sx < tb[0] || sx > tb[1]
              || sy < tb[2] || sy > tb[3]
              || sz < tb[4] || sz > tb[5]) {
            continue;
          }
          const int i0 = args.i0[it], i1 = args.i1[it];
          const int j0 = args.j0[jt], j1 = args.j1[jt];
          const int k0 = args.k0[kt], k1 = args.k1[kt];
          if (i0 > i1 || j0 > j1 || k0 > k1) continue;
          for (int k = k0; k <= k1 && !found; ++k) {
            for (int j = j0; j <= j1 && !found; ++j) {
              for (int i = i0; i <= i1; ++i) {
                const int64_t cidx =
                    static_cast<int64_t>(i - s.ni1)
                  + static_cast<int64_t>(j - s.nj1) * cni
                  + static_cast<int64_t>(k - s.nk1) * cni * cnj;
                if (sx < args.cell_xmin[cidx]
                    || sx > args.cell_xmax[cidx]
                    || sy < args.cell_ymin[cidx]
                    || sy > args.cell_ymax[cidx]
                    || sz < args.cell_zmin[cidx]
                    || sz > args.cell_zmax[cidx]) {
                  continue;
                }
                float px[8], py[8], pz[8];
                load_cell_corners(s, i, j, k, px, py, pz);
                if (!point_in_hexahedron(sx, sy, sz, px, py, pz)) {
                  continue;
                }
                if (!cell_global_valid(s, i, j, k)) {
                  continue;
                }
                found = true;
                found_i = i;
                found_j = j;
                found_k = k;
                break;
              }
            }
          }
        }
      }
    }
    if (!found) continue;

    // Canonical owner: among the cells containing the point, choose the
    // lexicographically largest globally-valid lower-left cell index.
    int best_i = found_i, best_j = found_j, best_k = found_k;
    float bpx[8], bpy[8], bpz[8];
    load_cell_corners(s, best_i, best_j, best_k, bpx, bpy, bpz);
    for (int dk2 = 0; dk2 <= 1; ++dk2) {
      for (int dj2 = 0; dj2 <= 1; ++dj2) {
        for (int di2 = 0; di2 <= 1; ++di2) {
          if (dk2 == 0 && dj2 == 0 && di2 == 0) continue;
          const int ci2 = found_i + di2;
          const int cj2 = found_j + dj2;
          const int ck2 = found_k + dk2;
          if (ci2 < 0 || ci2 >= s.nx - 1
              || cj2 < 0 || cj2 >= s.ny - 1
              || ck2 < 0 || ck2 >= s.nz - 1) {
            continue;
          }
          if (!cell_global_valid(s, ci2, cj2, ck2)) continue;
          if (!cell_lex_greater(
                  ci2, cj2, ck2, best_i, best_j, best_k)) {
            continue;
          }
          float cpx[8], cpy[8], cpz[8];
          load_cell_corners(s, ci2, cj2, ck2, cpx, cpy, cpz);
          if (!point_in_hexahedron(sx, sy, sz, cpx, cpy, cpz)) {
            continue;
          }
          best_i = ci2;
          best_j = cj2;
          best_k = ck2;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            bpx[q] = cpx[q];
            bpy[q] = cpy[q];
            bpz[q] = cpz[q];
          }
        }
      }
    }
    if (!cell_owned_by_rank(s, best_i, best_j, best_k)) {
      continue;
    }

    float di = 0.0f, dj = 0.0f, dk = 0.0f;
    sample_shift(sx, sy, sz, bpx, bpy, bpz, &di, &dj, &dk);
    int si = best_i, sj = best_j, sk = best_k;
    if (di > 0.5f) {
      si += 1;
      di -= 1.0f;
    }
    if (dj > 0.5f) {
      sj += 1;
      dj -= 1.0f;
    }
    if (dk > 0.5f) {
      sk += 1;
      dk -= 1.0f;
    }
    s.inside[src] = 1;
    s.si[src] = si;
    s.sj[src] = sj;
    s.sk[src] = sk;
    s.di[src] = di;
    s.dj[src] = dj;
    s.dk[src] = dk;
    s.ci[src] = best_i;
    s.cj[src] = best_j;
    s.ck[src] = best_k;
  }
}

void fill_tile_ranges(int n_phys, int start_phys,
                      int* starts, int* ends) {
  const int avg = n_phys / kTileCount;
  const int left = n_phys % kTileCount;
  for (int tile = 0; tile < kTileCount; ++tile) {
    const int start = (tile == 0) ? start_phys : ends[tile - 1] + 1;
    const int end = start + avg - 1 + (tile < left ? 1 : 0);
    starts[tile] = start;
    ends[tile] = end;
  }
}

} // namespace

int64_t source_gpu_localize(const SourceLocalizeSpec& spec) {
  if (spec.nsrc <= 0) return 0;

  const int cni = spec.ni2 - spec.ni1 + 1;
  const int cnj = spec.nj2 - spec.nj1 + 1;
  const int cnk = spec.nk2 - spec.nk1 + 1;
  if (cni <= 0 || cnj <= 0 || cnk <= 0
      || spec.nx <= 0 || spec.ny <= 0 || spec.nz <= 0) {
    throw std::runtime_error("cgfd3d CUDA source localization: bad grid size");
  }
  const size_t cell_n = static_cast<size_t>(cni)
                      * static_cast<size_t>(cnj)
                      * static_cast<size_t>(cnk);

  float* cell_bounds = nullptr;
  float* tile_bounds = nullptr;
  auto cleanup = [&]() {
    if (cell_bounds) cudaFree(cell_bounds);
    if (tile_bounds) cudaFree(tile_bounds);
  };
  auto check = [&](cudaError_t e) {
    if (e != cudaSuccess) {
      cleanup();
      throw std::runtime_error(
          std::string("cgfd3d CUDA source localization error: ") +
          cudaGetErrorString(e));
    }
  };

  try {
    const size_t bounds_elems = cell_n * 6;
    check(cudaMalloc(&cell_bounds, bounds_elems * sizeof(float)));
    float* cb[6];
    for (int q = 0; q < 6; ++q) {
      cb[q] = cell_bounds + static_cast<size_t>(q) * cell_n;
    }
    check(cudaMalloc(&tile_bounds, 64 * 6 * sizeof(float)));

    SourceKernelArgs args{};
    args.s = spec;
    fill_tile_ranges(cni, spec.ni1, args.i0, args.i1);
    fill_tile_ranges(cnj, spec.nj1, args.j0, args.j1);
    fill_tile_ranges(cnk, spec.nk1, args.k0, args.k1);
    args.cell_xmin = cb[0];
    args.cell_xmax = cb[1];
    args.cell_ymin = cb[2];
    args.cell_ymax = cb[3];
    args.cell_zmin = cb[4];
    args.cell_zmax = cb[5];
    args.tile_bounds = tile_bounds;

    const int threads = 256;
    const int64_t want_blocks = (static_cast<int64_t>(cell_n) + threads - 1)
                              / threads;
    const unsigned cell_blocks = static_cast<unsigned>(
        want_blocks > 65535 ? 65535 : (want_blocks < 1 ? 1 : want_blocks));
    build_cell_bounds_kernel<<<cell_blocks, threads>>>(
        spec, cni, cnj, cnk,
        cb[0], cb[1], cb[2], cb[3], cb[4], cb[5]);
    check(cudaGetLastError());

    build_tile_bounds_kernel<<<64, threads>>>(args);
    check(cudaGetLastError());

    const int64_t src_blocks = (static_cast<int64_t>(spec.nsrc) + threads - 1)
                             / threads;
    const unsigned source_blocks = static_cast<unsigned>(
        src_blocks > 65535 ? 65535 : (src_blocks < 1 ? 1 : src_blocks));
    source_localize_kernel<<<source_blocks, threads>>>(args);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());

    cleanup();
    return 0;
  } catch (...) {
    cleanup();
    throw;
  }
}

} // namespace cgfd3d

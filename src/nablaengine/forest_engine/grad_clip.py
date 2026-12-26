"""The collision gradient clip of the forest engine's softened adjoint (forest_engine.soft_adjoint), as in the MuJoCo Warp
fork's collision reverse (mjwarp_st _src/collision_adjoint.py). collision_grad_clip_wrt_med: each geom's pose cotangent
from collision detection (its contacts' distances, points and frames) is scaled down to at most k times the median norm
of a substep's; the contact solver's own derivatives are not clipped.

The norm is that of the position's and the orientation quaternion's cotangents, |f|^2 + 4 |tau|^2 of a wrench (f, tau)
about the geom's centre: the quaternion's part tangent to the unit sphere (Warp's also has the normal part, which depends
on how the rotation matrix is written and moves nothing). The median (the lower one) is over the geoms of all worlds with
a nonzero, finite cotangent, the world's geoms included; a nonfinite cotangent is left as it is.

The median needs every world's cotangents, so a substep takes four launches, the last one first:
  k_adjoint       the substep without those cotangents, which it stores per contact (DEVICE's clip_store) with the poses
  k_clip_geoms    their sums per geom and the squared norms
  clip_sort       the sorted norms (UNIT)
  k_clip_apply    the clipped cotangents through the kinematics into the substep's qpos cotangent, where they are linear
"""
FIELD = "  float* clip;  // the world's CLIP_WORDS of stored contact cotangents (forest_engine.grad_clip; null: no clip)\n"

DEVICE = r"""
// a world's words: the contact count; per body its quaternion and origin; per geom its centre; per contact its pair (-1:
// none) and the wrenches on geom 1 and geom 2 about their centres
#define CLIP_BODY 1
#define CLIP_GEOM (CLIP_BODY + 7 * NB)
#define CLIP_CON (CLIP_GEOM + 3 * NGEOMC)
#define CLIP_WORDS (CLIP_CON + 13 * (MAXCON + SOFT_MAXPRE))

__device__ __forceinline__ void clip_begin(const Adj& s, int ncon, int lane) {
  if (lane == 0) s.clip[0] = (float)ncon;
  for (int b = lane; b < NB; b += 32) {
    for (int k = 0; k < 4; k++) s.clip[CLIP_BODY + 7 * b + k] = s.Q[b][k];
    for (int k = 0; k < 3; k++) s.clip[CLIP_BODY + 7 * b + 4 + k] = s.X[b][k];
  }
  for (int g = lane; g < NGEOMC; g += 32)
    for (int k = 0; k < 3; k++) s.clip[CLIP_GEOM + 3 * g + k] = s.gx[g][k];
}
// contact c of the tape against a geom of the world (its geom 1; the adjoint leaves out that wrench): its point's
// cotangent and its frame's as a moment, for clip_store
__device__ __forceinline__ void clip_world(const Adj& s, int c, const float* fr, const float* cot) {
  float *o = s.clip + CLIP_CON + 13 * c + 1, t[3];
  for (int k = 0; k < 3; k++) { o[k] = cot[1 + k]; o[3 + k] = 0.f; }
  for (int j = 0; j < 3; j++) {
    cross(fr + 3 * j, cot + 4 + 3 * j, t);
    for (int k = 0; k < 3; k++) o[3 + k] += t[k];
  }
}
// contact c's wrenches on the geoms, moved out of cw + 12: those on their bodies, that adj_contacts would add up. world:
// geom 1's comes from clip_world: the contact moves with its two geoms, so their wrenches add up to its own cotangents
__device__ __forceinline__ void clip_store(const Adj& s, int c, int pair, bool used, bool world, float* cw) {
  float *o = s.clip + CLIP_CON + 13 * c, *w = cw + 12, t[3], u[3];
  o[0] = used ? (float)pair : -1.f;
  if (!used) return;
  const int g[2] = {PG1(pair), PG2(pair)};
  if (world) {  // about the world's origin
    const float *p = cw + 9, *X = s.X[c_gbody[g[1]]];
    cross(p, o + 1, t);
    cross(X, w + 6, u);
    for (int k = 0; k < 3; k++) { w[k] = o[1 + k] - w[6 + k]; w[3 + k] = t[k] + o[4 + k] - u[k] - w[9 + k]; }
  }
  for (int j = 0; j < 2; j++, w += 6) {
    const float *x = s.gx[g[j]], *X = s.X[c_gbody[g[j]]], r[3] = {x[0] - X[0], x[1] - X[1], x[2] - X[2]};
    cross(r, w, t);
    for (int k = 0; k < 3; k++) { o[1 + 6 * j + k] = w[k]; o[4 + 6 * j + k] = w[3 + k] - t[k]; w[k] = w[3 + k] = 0.f; }
  }
}
"""

KERNELS = r"""
namespace {
// geoms: each geom's wrench (nw, NGEOMC, 6); keys: its squared norm, infinite for one the median leaves out
__global__ void __launch_bounds__(32) k_clip_geoms(int nw, const float* clip, float* geoms, float* keys) {
  const int w = blockIdx.x;
  if (w >= nw) return;
  const float* s = clip + (size_t)w * CLIP_WORDS;
  const int ncon = (int)s[0];
  for (int g = threadIdx.x; g < NGEOMC; g += 32) {
    float f[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < ncon; c++) {
      const float* o = s + CLIP_CON + 13 * c;
      const int pair = (int)o[0];
      if (pair < 0) continue;
      for (int side = 0; side < 2; side++)
        if ((side ? PG2(pair) : PG1(pair)) == g)
          for (int k = 0; k < 6; k++) f[k] += o[1 + 6 * side + k];
    }
    const size_t at = (size_t)w * NGEOMC + g;
    for (int k = 0; k < 6; k++) geoms[6 * at + k] = f[k];
    const float n2 = dot3(f, f) + 4.f * dot3(f + 3, f + 3);
    keys[at] = n2 > 0.f && n2 < INFINITY ? n2 : INFINITY;
  }
}
// qpos: the worlds' first records' (stride words apart); sorted: the keys in order; gq: the qpos cotangents, added to
__global__ void __launch_bounds__(32) k_clip_apply(int nw, const float* qpos, size_t stride, const float* clip,
                                                   const float* geoms, const float* keys, const float* sorted,
                                                   float coef, float* gq) {
  const int w = blockIdx.x;
  if (w >= nw) return;
  int count = 0;  // of the finite keys
  for (int hi = nw * NGEOMC; count < hi;) {
    const int mid = count + (hi - count) / 2;
    if (sorted[mid] < INFINITY) count = mid + 1; else hi = mid;
  }
  const float top = count ? coef * sqrtf(sorted[(count + 1) / 2 - 1]) : INFINITY;
  const float* s = clip + (size_t)w * CLIP_WORDS;
  qpos += w * stride;
  gq += (size_t)w * NQ;
  for (int b = threadIdx.x; b < NB; b += 32) {
    if (b == 0) continue;
    const float *Q = s + CLIP_BODY + 7 * b, *X = Q + 4;
    float F[3] = {0.f, 0.f, 0.f}, N[3] = {0.f, 0.f, 0.f};  // the wrench on b's subtree about its origin
    for (int g = 0; g < NGEOMC; g++) {
      if (!((c_ancmask[c_gbody[g]] >> b) & 1u)) continue;
      const size_t at = (size_t)w * NGEOMC + g;
      const float *f = geoms + 6 * at, *x = s + CLIP_GEOM + 3 * g, n = sqrtf(keys[at]);
      const float a = n > top && n < INFINITY ? top / n : 1.f, r[3] = {x[0] - X[0], x[1] - X[1], x[2] - X[2]};
      float t[3];
      cross(r, f, t);
      for (int k = 0; k < 3; k++) { F[k] += a * f[k]; N[k] += a * (f[3 + k] + t[k]); }
    }
    float* o = gq + c_qadr[b];  // (adj_tree_up's P_q, adj_compose's qpos cotangent)
    if (JT_OF(b) == JFREE) {
      float l[4] = {0.f, 0.f, 0.f, 0.f}, t[4];
      qrot_inv(Q, N, l + 1);
      qmul(qpos + c_qadr[b] + 3, l, t);
      for (int k = 0; k < 3; k++) o[k] -= F[k];
      for (int k = 0; k < 4; k++) o[3 + k] -= 2.f * t[k];
    } else {
      float z[3];
      qrot(Q, c_axis + 3 * b, z);
      *o -= dot3(z, JT_OF(b) == JSLIDE ? F : N);
    }
  }
}
}  // namespace
extern "C" void clip_sizes(long long* o) { o[0] = CLIP_WORDS; o[1] = NGEOMC; }
extern "C" int clip_geoms(cudaStream_t st, int nw, const float* clip, float* geoms, float* keys) {
  k_clip_geoms<<<nw, 32, 0, st>>>(nw, clip, geoms, keys);
  return (int)cudaGetLastError();
}
extern "C" int clip_apply(cudaStream_t st, int nw, int nsub, int k, const float* tape, const float* clip,
                          const float* geoms, const float* keys, const float* sorted, float coef, float* gq) {
  k_clip_apply<<<nw, 32, 0, st>>>(nw, tape + (size_t)k * REC_WORDS + OFF_QPOS, (size_t)nsub * REC_WORDS, clip, geoms,
                                  keys, sorted, coef, gq);
  return (int)cudaGetLastError();
}
"""

UNIT_NAME = "grad_clip.cu"
UNIT = r"""
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
// temp null: the bytes of temp it needs
extern "C" int clip_sort(cudaStream_t st, const float* keys, float* sorted, int n, void* temp, size_t* bytes) {
  return (int)cub::DeviceRadixSort::SortKeys(temp, *bytes, keys, sorted, n, 0, 32, st);
}
// a substep's control gradients g (n values) and flags (nw) added to the step's
static __global__ void k_clip_total(int n, int nw, const float* g, const int* flags, float* gu, int* info) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) gu[i] += g[i];
  if (i < nw) info[i] |= flags[i];
}
extern "C" int clip_total(cudaStream_t st, int n, int nw, const float* g, const int* flags, float* gu, int* info) {
  k_clip_total<<<((n > nw ? n : nw) + 255) / 256, 256, 0, st>>>(n, nw, g, flags, gu, info);
  return (int)cudaGetLastError();
}
"""

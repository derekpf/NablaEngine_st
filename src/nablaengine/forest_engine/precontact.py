"""The separated contacts of the forest engine's precontact rows (forest_engine.soft_adjoint): one table per tape record.

k_precontact collides a record's configuration again with every pair's margin widened by the world's precontact width, an
input: a translation unit of its own on the engine text of a model with margins (forest_engine.margin), so that a
contact that is about to touch is found by the collision code, and with the manifold, that the forward finds it with
when it does. A contact at distance d is stored at the impedance position d - margin - width, in [-width, 0) while it is
separated.

MJX only collides the max_geom_pairs pairs of a group (geom types, meshes, condim; not planes) with the closest bounding
spheres, and gives rows only to the max_contact_points closest contacts of a condim, the touching ones included. The same
culling (None: none) selects the contacts here. Where the contacts with a plane may already fill a condim's, they are found
first, and the pairs too far apart to have closer ones are not searched (pre_near).

The convex pairs are searched without the width (core_faces), which finds the final EPA face of the forward for touching
boxes and meshes. The table also holds that face for the record's contacts, the culled ones included, so that the adjoint
does not search for it again.

The searches take most of the time and few of a record's pairs need one, so k_precontact leaves these pairs in a queue
(deferred) for k_pre_ccd, a thread per pair of any record, whose contacts k_pre_merge adds to the table.
"""
import re

import mujoco
import numpy as np

from nablaengine.forest_engine import cylinder, dist_device, ellipsoid, margin, model_hooks, soft_adjoint, step

G = mujoco.mjtGeom
TINY = 1e-30  # (metres) a margin that rounds away next to any width
MAX_TABLE = 255  # contacts of a table (the adjoint counts them in 8 bits)
SEARCHERS = 4096  # warps of k_pre_ccd at most: more than a GPU runs at once
MEMORY = 1 << 28  # (bytes) the searches' scratch memory: a batch that needs more is collided in parts

KERNEL = r"""
// ============================ precontact contacts (nablaengine.forest_engine.precontact) ============================
@DEFINES@
#ifndef COM_STRIDE
#define COM_STRIDE COM_WORDS  // floats per world of the com input (a build without PhysicsParams)
#endif
template <int N>
struct PreFound {  // the contacts found, at most N
  int ncon, key[N];  // pair << 5 | slot
  float pos[N];      // the impedance position
  unsigned char kept[N];
};
struct PreWork {  // k_precontact's to k_pre_ccd and k_pre_merge
  int* njob;     // the deferred pairs, those that k_pre_ccd has taken
  int2* job;     // the deferred pairs: the record; the pair, + PRE_FACE_ONLY for one searched only for its face
  float* pose;   // per record: the collision geoms' centres, then their quaternions
  float* found;  // per record: the number of the deferred pairs' contacts (-1: no such pair), then their key, pos, row
};
#define PRE_FACE_ONLY (1 << 30)
struct PreS : PreFound<PRE_MAXCON> {
  float row[PRE_MAXCON][9];  // the point, the normal, the first tangent
  float q[NQ], zv[NV];
  float Q[NB][4], X[NB][3], W[NB][3], V[NB][3], AL[NB][3], A[NB][3];
  float fixq[NFIX > 0 ? NFIX : 1][4], fixx[NFIX > 0 ? NFIX : 1][3];
  float gx[NGEOMC][3], gq[NGEOMC][4], fric;
  int cand[PRE_NCAND + PRE_CULLED > 0 ? PRE_NCAND + PRE_CULLED : 1];
  int unsupported, min_nu_bits;
#if PRE_JOBS
  PreWork work;
  int rec;  // the record
  bool deferred;  // it has deferred pairs
#endif
#if PRE_NFIRST
  float far[7];  // per condim (pre_near)
#endif
};
// collide_pair's sink. Of a box's opposite corners (slot, 7 - slot) the one above its centre is no contact of it with a
// plane (MuJoCo's plane-box)
__device__ __forceinline__ bool add_contact(PreS& s, int pair, int slot, float dist, const float* p, const float* fr) {
  const int g1 = PG1(pair), g2 = PG2(pair);
  if (c_gtype[g1] == 0 && c_gtype[g2] == 3) {
    const float *z = c_gsize + 3 * g2, l[3] = {slot & 1 ? z[0] : -z[0], slot & 2 ? z[1] : -z[1], slot & 4 ? z[2] : -z[2]};
    float w[3];
    qrot(s.gq[g2], l, w);
    const float up = dot3(w, fr);
    if (up > 0.f || (up == 0.f && slot > 3)) return true;
  }
  const int c = atomicAdd(&s.ncon, 1);
  if (c >= PRE_MAXCON) return false;
  s.key[c] = pair << 5 | slot;
  s.pos[c] = RSUB(dist, PMARGIN(pair));
  for (int k = 0; k < 3; k++) { s.row[c][k] = p[k]; s.row[c][3 + k] = fr[k]; s.row[c][6 + k] = fr[3 + k]; }
  return true;
}

#if PRE_JOBS
// collide_pair leaves the pairs past their OBB test (deferred) to k_pre_ccd
__shared__ int s_job[32];  // the lane's pair, + PRE_FACE_ONLY
__device__ __forceinline__ bool cv_defer(PreS& s, int) {
  s.work.job[atomicAdd(s.work.njob, 1)] = make_int2(s.rec, s_job[threadIdx.x]);
  s.deferred = true;
  return true;
}
struct PreC {  // collide_pair's state in k_pre_ccd
  const float (*gx)[3], (*gq)[4];
  float* found;
  int unsupported, min_nu_bits;
};
__device__ __forceinline__ bool add_contact(PreC& s, int pair, int slot, float dist, const float* p, const float* fr) {
#if PRE_FACE_CONTACTS
  if (s_face_only[threadIdx.x]) return true;  // (a pair that only touches with its margin has no face)
#endif
  const int c = atomicAdd((int*)s.found, 1);
  if (c >= PRE_FOUND) return false;
  float* w = s.found + 1 + PRE_FOUND_WORDS * c;
  w[0] = __int_as_float(pair << 5 | slot);
  w[1] = RSUB(dist, PMARGIN(pair));
  for (int k = 0; k < 3; k++) { w[2 + k] = p[k]; w[5 + k] = fr[k]; w[8 + k] = fr[3 + k]; }
  return true;
}
#endif

// the gap of a pair's bounding spheres, as an impedance position (pos): at most that of its contacts
__device__ __forceinline__ float pre_gap(const PreS& s, int pr) {
  const int g1 = PG1(pr), g2 = PG2(pr);
  const float d[3] = {s.gx[g2][0] - s.gx[g1][0], s.gx[g2][1] - s.gx[g1][1], s.gx[g2][2] - s.gx[g1][2]};
  return sqrtf(dot3(d, d)) - (c_grbound[g1] + c_grbound[g2]) - PMARGIN(pr);
}
// contact c's place among the n found of its condim, the closest first
template <int N>
__device__ int pre_rank(const PreFound<N>& s, int c, int n) {
  const int dim = PDIM(s.key[c] >> 5);
  int rank = 0;
  for (int o = 0; o < n; o++)
    rank += PDIM(s.key[o] >> 5) == dim && (s.pos[o] < s.pos[c] || (s.pos[o] == s.pos[c] && s.key[o] < s.key[c]));
  return rank;
}

// the candidate pairs: those of the groups that are not culled, then each culled group's PRE_KEEP with the closest
// bounding spheres, in reach
__device__ int pre_candidates(PreS& s, int lane) {
  for (int i = lane; i < PRE_NALL; i += 32) s.cand[i] = c_pre_all[i];
  int n = PRE_NALL;
#if PRE_NGROUP && PRE_KEEP
  for (int g = 0; g < PRE_NGROUP; g++) {
    const int a = c_pre_start[g], m = c_pre_start[g + 1] - a;
    float gap[(PRE_GROUP_MAX + 31) / 32];
    for (int h = 0; lane + 32 * h < m; h++) gap[h] = pre_gap(s, c_pre_group[a + lane + 32 * h]);
    for (int k = 0; k < PRE_KEEP; k++) {
      int at = -1;
      float v = 0.f;  // (gaps in reach are < 0)
      for (int h = 0; lane + 32 * h < m; h++)
        if (gap[h] < v) { v = gap[h]; at = lane + 32 * h; }
      for (int o = 16; o; o >>= 1) {  // the warp's smallest, the lowest index first
        const float vo = __shfl_xor_sync(0xffffffffu, v, o);
        const int ao = __shfl_xor_sync(0xffffffffu, at, o);
        if (vo < v || (vo == v && ao >= 0 && ao < at)) { v = vo; at = ao; }
      }
      if (UNIFORM(at < 0)) break;
      if ((at & 31) == lane) { gap[at >> 5] = 0.f; s.cand[n] = c_pre_group[a + at]; }
      n++;
    }
  }
#endif
  return n;
}

#if PRE_NFIRST
// drops the candidates after the first PRE_NFIRST (collided: the plane pairs) with no contact among the PRE_POINTS closest
// of their condim: their bounding spheres are farther apart than the PRE_POINTS-th closest one found. Returns the count left
__device__ int pre_near(PreS& s, int n, int lane) {
  const int nc = uniform_int(min(s.ncon, PRE_MAXCON), PRE_BITS);
  for (int d = lane; d < 7; d += 32) s.far[d] = 1e30f;
  __syncwarp();
  for (int c = lane; c < nc; c += 32)
    if (pre_rank(s, c, nc) == PRE_POINTS - 1) s.far[PDIM(s.key[c] >> 5)] = s.pos[c];
  __syncwarp();
  int left = PRE_NFIRST;
  for (int i0 = PRE_NFIRST; i0 < n; i0 += 32) {
    const int i = i0 + lane, pair = i < n ? s.cand[i] : 0;
    const bool near = i < n && pre_gap(s, pair) <= s.far[PDIM(pair)];
    const unsigned b = __ballot_sync(0xffffffffu, near);
    if (near) s.cand[left + __popc(b & ((1u << lane) - 1u))] = pair;
    left += __popc(b);
    __syncwarp();
  }
  return left;
}
#endif

#if PRE_CULLED
// whether k_pre_ccd finds the pair's EPA face: a mesh with a box or mesh, or boxes that native CCD collides
__device__ __forceinline__ bool pre_has_face(int pair) {
  const int t1 = c_gtype[PG1(pair)], t2 = c_gtype[PG2(pair)];  // (3 a box, 4 a mesh; t1 <= t2)
  return (t1 == 3 || t1 == 4) && (t2 == 4 || (t2 == 3 && PRE_BOX_FACES));
}
// the pairs with a face of the record's contacts (con: sorted by pair) that are not among the n candidates, after them;
// returns the count with them
__device__ int pre_culled(PreS& s, const float* con, int n, int lane) {
  for (int c0 = 0; c0 < PRE_CULLED; c0 += 32) {
    const int c = c0 + lane;
    const unsigned e = c < PRE_CULLED ? __float_as_uint(con[c]) : TAPE_CON_NONE;
    const int pair = e & 0xFFFFu;
    bool add = e != TAPE_CON_NONE;
    if (__all_sync(0xffffffffu, !add)) break;
    if (add) add = pre_has_face(pair);
    if (add) add = !(c && (__float_as_uint(con[c - 1]) & 0xFFFFu) == (unsigned)pair);
    for (int i = 0; add && i < n; i++) add = s.cand[i] != pair;
    const unsigned b = __ballot_sync(0xffffffffu, add);
    if (add) s.cand[n + __popc(b & ((1u << lane) - 1u))] = pair;
    n += __popc(b);
    __syncwarp();
  }
  return n;
}
#endif

// the table t of the contacts found: the separated ones of the PRE_POINTS closest of each condim, by (pair, slot),
// which does not depend on the order the lanes found them in. all: the touching ones too, with their keys (k_pre_merge)
// row_of(c): contact c's row
template <int N, class F>
__device__ __forceinline__ void pre_table(PreFound<N>& s, float width, float* t, int lane, bool all, const F& row_of) {
  const int n = uniform_int(min(s.ncon, N), PRE_BITS);
  for (int c = lane; c < n; c += 32) s.kept[c] = pre_rank(s, c, n) < PRE_POINTS && (all || s.pos[c] >= -width);
  __syncwarp();
  int nk = 0;
  for (int c = lane; c < n; c += 32) {
    if (!s.kept[c]) continue;
    int at = 0;
    for (int o = 0; o < n; o++) at += s.kept[o] && s.key[o] < s.key[c];
    float* w = t + PRE_HEAD_WORDS + PRE_ROW_WORDS * at;
    w[0] = __int_as_float(all ? s.key[c] : s.key[c] >> 5);
    w[1] = s.pos[c];
    const float* row = row_of(c);
    for (int k = 0; k < 9; k++) w[2 + k] = row[k];
    nk++;
  }
  nk = (int)warp_sum((float)nk);
  if (lane == 0) t[0] = __uint_as_float((unsigned)nk);
}

// a warp takes PRE_PACK (1 or 2) records, whose candidate pairs share its lanes: a pair can be a long search
__global__ void __launch_bounds__(32) k_precontact(int nw, int nsub, const float* tape, const float* com,
                                                   const float* soft, float* table, PreWork work) {
  __shared__ __align__(16) PreS sh[PRE_PACK];
  const int lane = threadIdx.x, r0 = blockIdx.x * PRE_PACK, nr = min(PRE_PACK, nw * nsub - r0);
  const auto table_of = [&](int q) { return table + (size_t)(r0 + q) * PRE_TABLE_WORDS; };
  float width[PRE_PACK];
  int first = 0, total = 0, rows[PRE_PACK];  // the candidates of the first record, of all; those with rows
#pragma unroll 1
  for (int q = 0; q < nr; q++) {
    PreS& s = sh[q];
    const int r = r0 + q, w = r / nsub;
    if (lane == 0) { s.ncon = s.unsupported = 0; s.min_nu_bits = 0x7f800000; s.fric = 1.f; }
    for (int i = lane; i < PRE_FACE_WORDS * PRE_FACE_CONTACTS; i += 32) table_of(q)[PRE_FACES + i] = 0.f;
    s_width[lane] = width[q] = fmaxf(soft[(size_t)w * PRE_PARAMS + PRE_WIDTH], 0.f);
    dst_fk(s, tape + (size_t)r * REC_WORDS + OFF_QPOS, com, w, lane);
    for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)
      const int b = c_gbody[g];
#if NFIX
      if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.gx[g], s.gq[g]); continue; }
#endif
      geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);
    }
    __syncwarp();
#if PRE_JOBS
    if (lane == 0) { s.work = work; s.rec = r; s.deferred = false; }
#endif
    int n = rows[q] = pre_candidates(s, lane);
#if PRE_CULLED && !PRE_NFIRST
    __syncwarp();
    n = pre_culled(s, tape + (size_t)r * REC_WORDS + OFF_CON, n, lane);
#endif
    total += n;
    if (q == 0) first = total;
    __syncwarp();
  }
#pragma unroll 1
  for (int begin = 0, end = PRE_NFIRST ? PRE_NFIRST : total; begin < end; begin = end, end = total) {
#if PRE_NFIRST
    if (begin) {  // (a warp has one record: PRE_PACK)
      total = rows[0] = pre_near(sh[0], total, lane);
#if PRE_CULLED
      total = pre_culled(sh[0], tape + (size_t)r0 * REC_WORDS + OFF_CON, total, lane);
#endif
      end = total;
    }
#endif
    for (int i = begin + lane; i < end; i += 32) {
      const int q = PRE_PACK > 1 && i >= first, at = q ? i - first : i, pair = sh[q].cand[at];
      if (PRE_PACK > 1) s_width[lane] = width[q];
      if (PFROZEN(pair)) continue;
#if PRE_JOBS
      s_job[lane] = pair | (at >= rows[q] ? PRE_FACE_ONLY : 0);
#endif
      collide_pair(sh[q], pair);
    }
    __syncwarp();
  }
#pragma unroll 1
  for (int q = 0; q < nr; q++) {
    PreS& s = sh[q];
    bool deferred = false;
#if PRE_JOBS
    deferred = UNIFORM(s.deferred);
    float *pose = work.pose + (size_t)(r0 + q) * 7 * NGEOMC, *found = work.found + (size_t)(r0 + q) * PRE_RECORD_WORDS;
    if (lane == 0) found[0] = __int_as_float(deferred ? 0 : -1);
    for (int g = lane; deferred && g < NGEOMC; g += 32) {
      for (int k = 0; k < 3; k++) pose[3 * g + k] = s.gx[g][k];
      for (int k = 0; k < 4; k++) pose[3 * NGEOMC + 4 * g + k] = s.gq[g][k];
    }
#endif
    pre_table(s, width[q], table_of(q), lane, deferred, [&](int c) { return s.row[c]; });
  }
}

#if PRE_JOBS
// the deferred pair i of the queue, by a lane
__device__ __forceinline__ void pre_search(int i, int nsub, const float* tape, const float* soft, float* table,
                                           const PreWork& work) {
  const int lane = threadIdx.x, r = work.job[i].x, pair = work.job[i].y & ~PRE_FACE_ONLY;
  const float* pose = work.pose + (size_t)r * 7 * NGEOMC;
  PreC s;
  s.gx = (const float(*)[3])pose;
  s.gq = (const float(*)[4])(pose + 3 * NGEOMC);
  s.found = work.found + (size_t)r * PRE_RECORD_WORDS;
  s_width[lane] = fmaxf(soft[(size_t)(r / nsub) * PRE_PARAMS + PRE_WIDTH], 0.f);
#if PRE_FACE_CONTACTS
  s_face_only[lane] = work.job[i].y & PRE_FACE_ONLY;
  s_face[lane][0] = 0u;
#endif
  collide_pair(s, pair);
#if PRE_FACE_CONTACTS
  if (!s_face[lane][0]) return;
  const float* con = tape + (size_t)r * REC_WORDS + OFF_CON;
  for (int c = 0; c < PRE_FACE_CONTACTS; c++) {  // (the pair's contacts in the record)
    const unsigned e = __float_as_uint(con[c]);
    if (e == TAPE_CON_NONE) break;
    if ((e & 0xFFFFu) != (unsigned)pair) continue;
    float* t = table + (size_t)r * PRE_TABLE_WORDS + PRE_FACES + PRE_FACE_WORDS * c;
    for (int k = 0; k < PRE_FACE_WORDS; k++) t[k] = __uint_as_float(s_face[lane][k]);
  }
#endif
}
// a warp takes the next 32 pairs of the queue until none is left
__global__ void __launch_bounds__(32) k_pre_ccd(int nsub, const float* tape, const float* soft, float* table,
                                                PreWork work) {
  const int lane = threadIdx.x, n = work.njob[0];
  for (int i = 0;;) {
    if (lane == 0) i = atomicAdd(work.njob + 1, 32);
    i = __shfl_sync(0xffffffffu, i, 0);
    if (i >= n) return;
    if (i + lane < n) pre_search(i + lane, nsub, tape, soft, table, work);
  }
}

__global__ void __launch_bounds__(32) k_pre_merge(int nsub, const float* soft, float* table, PreWork work) {
  __shared__ PreFound<PRE_FIRST + PRE_FOUND> s;
  float row[(PRE_FIRST + PRE_FOUND + 31) / 32][9];  // the lane's contacts'
  const int lane = threadIdx.x, r = blockIdx.x;
  float* t = table + (size_t)r * PRE_TABLE_WORDS;
  const float* found = work.found + (size_t)r * PRE_RECORD_WORDS;
  const int n = __float_as_int(t[0]), nf = min(__float_as_int(found[0]), PRE_FOUND);
  if (nf < 0) return;
  if (lane == 0) s.ncon = n + nf;
  for (int c = lane; c < n + nf; c += 32) {
    const float* w = c < n ? t + PRE_HEAD_WORDS + PRE_ROW_WORDS * c : found + 1 + PRE_FOUND_WORDS * (c - n);
    s.key[c] = __float_as_int(w[0]);
    s.pos[c] = w[1];
    for (int k = 0; k < 9; k++) row[c >> 5][k] = w[2 + k];
  }
  __syncwarp();
  pre_table(s, fmaxf(soft[(size_t)(r / nsub) * PRE_PARAMS + PRE_WIDTH], 0.f), t, lane, false,
            [&](int c) { return row[c >> 5]; });
}
#endif

// host: the scratch memory of a world's records; the worlds collided at once, whose memory is at most PRE_MEMORY
// (one at least); their bytes (never 0)
static size_t pre_world_bytes(int nsub) {
  return PRE_JOBS ? nsub * (PRE_JOBS * sizeof(int2) + (7 * NGEOMC + PRE_RECORD_WORDS) * sizeof(float)) : 0;
}
static int pre_worlds(int nw, int nsub) {
  return (int)min((size_t)nw, max(PRE_MEMORY / max(pre_world_bytes(nsub), (size_t)1), (size_t)1));
}
static size_t pre_bytes(int nw, int nsub) { return 8 + pre_worlds(nw, nsub) * pre_world_bytes(nsub); }
static int pre_run_worlds(cudaStream_t st, int nw, int nsub, const float* tape, const float* com, const float* soft,
                          float* table, void* scratch) {
  const int records = nw * nsub;
  PreWork work = {};
#if PRE_JOBS
  const int cap = records * PRE_JOBS;
  work.njob = (int*)scratch;
  work.job = (int2*)((char*)scratch + 8);
  work.pose = (float*)(work.job + cap);
  work.found = work.pose + (size_t)records * 7 * NGEOMC;
  if (cudaError_t e = cudaMemsetAsync(scratch, 0, 8, st)) return (int)e;
#endif
  k_precontact<<<(records + PRE_PACK - 1) / PRE_PACK, 32, 0, st>>>(nw, nsub, tape, com, soft, table, work);
#if PRE_JOBS
  k_pre_ccd<<<min((cap + 31) / 32, PRE_SEARCHERS), 32, 0, st>>>(nsub, tape, soft, table, work);
  k_pre_merge<<<records, 32, 0, st>>>(nsub, soft, table, work);
#endif
  return (int)cudaGetLastError();
}
static int pre_run(cudaStream_t st, int nw, int nsub, const float* tape, const float* com, const float* soft,
                   float* table, void* scratch) {
  const int step = pre_worlds(nw, nsub);
  int rc = 0;
  for (int w = 0; w < nw && !rc; w += step) {
    const size_t r = (size_t)w * nsub;
    rc = pre_run_worlds(st, min(step, nw - w), nsub, tape + r * REC_WORDS, com + (size_t)w * COM_STRIDE,
                        soft + (size_t)w * PRE_PARAMS, table + r * PRE_TABLE_WORDS, scratch);
  }
  return rc;
}
"""
# after collide_pair's OBB tests, which k_ccd's pairs alone pass to cv_defer (step.py; the mesh pairs' already do)
_DEFER = (("(DEFER_BOX && cv_defer(s, pair))", "cv_defer(s, pair)"),
          ("if (obb_separated(g1, p1, q1, g2, p2, q2)) return;",
           "if (obb_separated(g1, p1, q1, g2, p2, q2) || cv_defer(s, pair)) return;"))
_PRIMITIVE = {(G.mjGEOM_SPHERE, x) for x in (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE, G.mjGEOM_CYLINDER, G.mjGEOM_BOX)} | {
    (G.mjGEOM_CAPSULE, G.mjGEOM_CAPSULE)}


def deferred(m, pairs):
    """Those of the pairs that are k_pre_ccd's: with a mesh, of a capsule and a box, or convex; none in a model without
    searches (g1_engine.cylccd)."""
    if not (any(model_hooks.ccd_pairs(m)) or cylinder.ccd_pairs(m) or ellipsoid.ccd_pairs(m)):
        return []
    mine = lambda a, b: b == G.mjGEOM_MESH if a == G.mjGEOM_PLANE else (a, b) not in _PRIMITIVE
    return [p for p in pairs if mine(*margin.pair_types(m, p))]


def _contacts(m, p):
    """The most contacts of pair p (4: native CCD's multicontact, and the corners of a box nearest a plane)."""
    types = set(margin.pair_types(m, p))
    if types & {G.mjGEOM_SPHERE, G.mjGEOM_ELLIPSOID}:
        return 1
    if G.mjGEOM_CAPSULE in types and types <= {G.mjGEOM_PLANE, G.mjGEOM_CAPSULE, G.mjGEOM_BOX}:
        return 2
    return 8 if types == {G.mjGEOM_BOX} and model_hooks.box_prim(m) else 4


def widened(m):
    """m whose engine text has the code of a margin on every contact pair: the zero margins become TINY, which a width
    absorbs (run_time_width)."""
    import copy
    m = copy.copy(m)
    m.pair_margin[m.pair_margin == 0] = TINY
    return m


def run_time_width(src):
    """The engine text of a widened model with every pair's margin widened by the width of the lane's world."""
    decl = "#define PMARGIN(pr) (c_pmarg[pr])\n"
    if src.count(decl) != 1:
        raise RuntimeError("forest_engine.precontact: the margins' declaration")
    src = src.replace(decl, "__shared__ float s_width[32];  // (forest_engine.precontact: each lane's width)\n"
                            "#define PRE_LANE_WIDTH s_width[threadIdx.x]\n"
                            "#define PMARGIN(pr) (c_pmarg[pr] + PRE_LANE_WIDTH)\n")
    convex = "return c_cvmk[lo] == key ? c_cvmv[lo] : 0.f;"  # (forest_engine.margin_convex.decl)
    if "c_cvmv" in src and src.count(convex) != 1:
        raise RuntimeError("forest_engine.precontact: the convex pairs' margins")
    src = src.replace(convex, "return c_cvmk[lo] == key ? c_cvmv[lo] + PRE_LANE_WIDTH : 0.f;")
    return re.sub(r"^#define CVM_PMESH_MAX (\S+)$", r"#define CVM_PMESH_MAX (\1 + PRE_LANE_WIDTH)", src, flags=re.M)


_FACE = """    if (*core > -1 && is_discrete(g1.type, g2.type)) {
      int fv[3];
      unsigned f1 = 1u << 30, f2 = 0u;
      bool fits = true;
      face_verts(pt.face[*core], fv);
      for (int k = 0; k < 3; k++) {
        const int a = pt.vidx[2 * fv[k]], b = pt.vidx[2 * fv[k] + 1];
        fits = fits && a < 1024 && b < 1024;
        f1 |= (unsigned)a << 10 * k; f2 |= (unsigned)b << 10 * k;
      }
      s_face[threadIdx.x][0] = fits ? f1 : 0u; s_face[threadIdx.x][1] = f2;
      const real c[3] = {pt.center.x, pt.center.y, pt.center.z};
      for (int k = 0; k < 3; k++) s_face[threadIdx.x][2 + k] = __float_as_uint(cy_val(c[k]));
    }
    if (s_face_only[threadIdx.x]) { *dist = 1.f; return false; }
"""
# (g1_engine.cylccd's text with forest_engine.margin_convex's edits, every instance)
_CORE = (
    ("GJKResult& r,\n                             f3* gn, CyRec* rec, bool use) {\n",
     "GJKResult& r,\n                             f3* gn, CyRec* rec, bool use, Polytope& pt, int* core) {\n"),
    ("  const bool hnm = ((fc1 && fc2) || (g1.type == 2 && fc2) || (fc1 && g2.type == 2)) && (om1 > 0.f || om2 > 0.f);\n",
     "  const bool hnm = om1 > 0.f || om2 > 0.f;  // (forest_engine.precontact: every pair)\n"),
    ("    g1.size = s1; g2.size = s2; g1.margin = om1; g2.margin = om2;\n  }\n",
     "    g1.size = s1; g2.size = s2;  // (forest_engine.precontact: touching, still without the margin)\n"
     "    if (g1.type > 2 && g2.type > 2 && r.dim > 1 && !r.separated) *core = cy_epa_phase(tol, r, g1, g2, pt);\n"
     + _FACE + "    if (*core > -1 && pt.face_norm2[*core] > PRE_DEPTH2) return true;\n    *core = -1;\n"
     "    g1.margin = t_fmin(om1, PRE_ROUND); g2.margin = t_fmin(om2, PRE_ROUND);\n  }\n"),
    ("  const bool needs_epa = face_rec || cy_gjk_phase(tol, CY_GJK_ITERATIONS, g1, g2, &dist, &x1, &x2, r, &gn, rec, "
     "use);\n",
     "  int core = -1;  // (forest_engine.precontact: the face found without the margin)\n"
     "  const real full = g1.margin;\n"
     "  const bool needs_epa = face_rec || cy_gjk_phase(tol, CY_GJK_ITERATIONS, g1, g2, &dist, &x1, &x2, r, &gn, rec, use,\n"
     "                                                  pt, &core);\n"),
    ("    midx = face_rec ? ", "    midx = core > -1 ? core : face_rec ? "),
    ("      else dist = epa_witness(pt, midx, &x1, &x2);\n",
     "      else dist = epa_witness(pt, midx, &x1, &x2);\n"
     "      const real rest = full - g1.margin;  // (the rest of the margin moves the closest points along their normal)\n"
     "      const f3 h = 0.5f * rest * nz3(x1 - x2);\n"
     "      x1 = x1 + h; x2 = x2 - h; dist = dist - rest;\n"
     "      g1.margin = g2.margin = full;\n"))


def core_faces(src, faces):
    """The engine text (run_time_width) whose convex pairs run GJK and EPA without the margin and are then moved out by it:
    rounding the shapes keeps the closest points' normal, but EPA would not converge on shapes that a large width makes
    almost spheres. A touching pair without a face that way (deep spheres and capsules, depths below 10 um) takes a
    margin of at most PRE_ROUND. faces: each lane leaves its last box or mesh pair's face in s_face (word 0 0: none),
    the features of its three vertex pairs, 10 bits each, geom 1's with bit 30, then geom 2's, then the polytope's
    centre; with s_face_only it finds no contacts."""
    n = src.count(" int cy_epa_phase(")
    if not n:
        return src
    for a, b in _DEFER:
        src = src.replace(a, b)
    for a, b in _CORE:
        b = b.replace(_FACE, _FACE if faces else "")
        if src.count(a) != n:
            raise RuntimeError(f"forest_engine.precontact: anchor found {src.count(a)} times (expected {n}): {a[:90]!r}")
        src = src.replace(a, b)
    width = "#define PRE_LANE_WIDTH "
    return src.replace(width, "#define PRE_ROUND 1e-3f    // (core_faces: metres)\n#define PRE_DEPTH2 1e-10f  // (its square)\n"
                              + (f"__shared__ unsigned s_face[32][{soft_adjoint.FACE_WORDS}];\n"
                                 "__shared__ bool s_face_only[32];\n") * bool(faces)
                              + width, 1)


def face_types(m):
    """The geom types whose pairs with a box or mesh the adjoint finds again with EPA."""
    return {G.mjGEOM_MESH} if model_hooks.box_prim(m) or model_hooks.sbb_boxbox(m) else {G.mjGEOM_BOX, G.mjGEOM_MESH}


def has_faces(m):
    """Whether the table holds EPA faces for the adjoint: m has box or mesh pairs without margins of their own, whose
    contacts the adjoint finds again with EPA."""
    epa = face_types(m)
    pairs = [p for p in range(m.npair)
             if (types := set(margin.pair_types(m, p))) <= {G.mjGEOM_BOX, G.mjGEOM_MESH} and types & epa]
    return bool(pairs) and not any(float(m.pair_margin[p]) for p in pairs)


def groups(m, max_geom_pairs=None):
    """(the pairs always collided, [the pairs of each culled group]) under MJX's grouping."""
    keep, by_key = [], {}
    for p in range(m.npair):
        g1, g2 = step.pair_order(m, int(m.pair_geom1[p]), int(m.pair_geom2[p]))
        if max_geom_pairs is None or int(m.geom_type[g1]) == G.mjGEOM_PLANE:
            keep.append(p)
        else:
            key = (*margin.pair_types(m, p), int(m.geom_dataid[g1]), int(m.geom_dataid[g2]), int(m.pair_dim[p]))
            by_key.setdefault(key, []).append(p)
    keep += [p for g in by_key.values() if len(g) <= max_geom_pairs for p in g]
    return sorted(keep), [g for g in by_key.values() if len(g) > max_geom_pairs]


def plane_first(m, keep, culled, candidates, max_contact_points=None):
    """(keep with its plane pairs first, their number): collided ahead of the others, which they can rule out (pre_near)
    where the plane pairs of a condim may find all of its max_contact_points; else (keep, 0), also for candidates that a
    warp collides at once."""
    if candidates <= 32:
        return keep, 0
    plane = [p for p in keep if G.mjGEOM_PLANE in margin.pair_types(m, p)]
    rest = [p for p in keep if p not in plane]
    for d in {int(m.pair_dim[p]) for p in rest + [p for g in culled for p in g]}:
        if max_contact_points and sum(_contacts(m, p) for p in plane if m.pair_dim[p] == d) >= max_contact_points:
            return plane + rest, len(plane)
    return keep, 0


def capacity(m, max_geom_pairs=None, max_contact_points=None, without=()):
    """(contacts a widened collision of m finds at most, contacts of a table), without the pairs of without."""
    if min(max_geom_pairs or 0, max_contact_points or 0) < 0:
        raise ValueError("precontact rows: max_geom_pairs and max_contact_points must be >= 0 (None: no culling)")
    keep, culled = groups(m, max_geom_pairs)
    by_dim = {}
    for pairs, n in [(keep, len(keep))] + [(g, max_geom_pairs) for g in culled]:
        pairs = [p for p in pairs if p not in without]
        for d in {int(m.pair_dim[p]) for p in pairs}:
            most = sorted((_contacts(m, p) for p in pairs if int(m.pair_dim[p]) == d), reverse=True)
            by_dim[d] = by_dim.get(d, 0) + sum(most[:n])
    points = np.inf if max_contact_points is None else max_contact_points
    return max(sum(by_dim.values()), 1), max(int(sum(min(n, points) for n in by_dim.values())), 1)


def check(m, terrain=None):
    """ValueError for a model or build whose separated contacts are not found."""
    if terrain is not None:
        raise ValueError("precontact rows: not with a terrain build (its contacts have no margins)")
    margin.check(m, noslip=int(m.opt.noslip_iterations) > 0)


def kernel(m, max_geom_pairs=None, max_contact_points=None, faces=0):
    """k_precontact and what it needs, to follow the engine text (run_time_width) of widened(m); faces: the record's
    contacts whose EPA faces the table holds (0: none)."""
    found, table = capacity(m, max_geom_pairs, max_contact_points)
    if table > MAX_TABLE:
        raise ValueError(f"precontact rows: up to {table} separated contacts, more than {MAX_TABLE}: cull them with "
                         "max_geom_pairs and max_contact_points")
    keep, culled = groups(m, max_geom_pairs)
    candidates = len(keep) + len(culled) * (max_geom_pairs or 0)
    keep, first = plane_first(m, keep, culled, candidates, max_contact_points)
    wide = widened(m)
    late = deferred(wide, keep + [p for g in culled for p in g[:max_geom_pairs]])
    more = sum(_contacts(m, p) for p in late)
    direct = capacity(m, max_geom_pairs, max_contact_points, set(deferred(wide, range(m.npair))))
    extra = faces if culled or first else 0
    arr = lambda name, x: f"__device__ const int {name}[{max(len(x), 1)}] = {{{', '.join(map(str, x)) or 0}}};\n"
    defines = {
        "PRE_NALL": len(keep), "PRE_NGROUP": len(culled), "PRE_KEEP": max_geom_pairs or 0,
        "PRE_GROUP_MAX": max(map(len, culled), default=0), "PRE_NCAND": candidates,
        "PRE_MAXCON": direct[0], "PRE_FIRST": direct[1], "PRE_BITS": (direct[0] + more).bit_length(),
        "PRE_POINTS": found if max_contact_points is None else max_contact_points,
        "PRE_TABLE_WORDS": soft_adjoint.table_words(table, faces), "PRE_FACES": soft_adjoint.table_words(table),
        "PRE_FACE_CONTACTS": faces, "PRE_CULLED": extra, "PRE_NFIRST": first,
        "PRE_JOBS": len(late) + extra, "PRE_FOUND": more,
        "PRE_BOX_FACES": int(G.mjGEOM_BOX in face_types(m)), "PRE_MEMORY": MEMORY,
        "PRE_SEARCHERS": SEARCHERS,
        "PRE_FOUND_WORDS": 11, "PRE_RECORD_WORDS": "(1 + PRE_FOUND_WORDS * PRE_FOUND)",
        "PRE_FACE_WORDS": soft_adjoint.FACE_WORDS, "PRE_HEAD_WORDS": soft_adjoint.HEAD_WORDS,
        "PRE_ROW_WORDS": soft_adjoint.ROW_WORDS, "PRE_PARAMS": soft_adjoint.PARAMS, "PRE_WIDTH": 6}
    defines["PRE_PACK"] = 2 if 2 * candidates <= 32 else 1
    text = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    text += arr("c_pre_all", keep) + arr("c_pre_group", [p for g in culled for p in g])
    text += arr("c_pre_start", np.cumsum([0] + [len(g) for g in culled]).tolist())
    return dist_device.FK + KERNEL.replace("@DEFINES@", text.rstrip("\n"))

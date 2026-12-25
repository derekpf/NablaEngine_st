"""The separated contacts of the forest engine's precontact rows (forest_engine.soft_adjoint): one table per tape record.

k_precontact collides a record's configuration again with every pair's margin widened by the world's precontact width, an
input: a translation unit of its own on the engine text of a model with margins (forest_engine.margin), so that a
contact that is about to touch is found by the collision code, and with the manifold, that the forward finds it with
when it does. A contact at distance d is stored at the impedance position d - margin - width, in [-width, 0) while it is
separated.

MJX only collides the max_geom_pairs pairs of a group (geom types, meshes, condim; not planes) with the closest bounding
spheres, and gives rows only to the max_contact_points closest contacts of a condim, the touching ones included. The same
culling (None: none) selects the contacts here.
"""
import re

import mujoco
import numpy as np

from nablaengine.forest_engine import dist_device, margin, soft_adjoint, step

G = mujoco.mjtGeom
# The most contacts of a pair (4: native CCD's multicontact); a plane-box pair keeps the box's 4 corners nearest the plane.
_CONTACTS = {(G.mjGEOM_PLANE, G.mjGEOM_SPHERE): 1, (G.mjGEOM_PLANE, G.mjGEOM_CAPSULE): 2,
             (G.mjGEOM_SPHERE, G.mjGEOM_SPHERE): 1, (G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE): 1,
             (G.mjGEOM_CAPSULE, G.mjGEOM_CAPSULE): 2}
_PAIR_CONTACTS = 4
TINY = 1e-30  # (metres) a margin that rounds away next to any width
MAX_TABLE = 255  # contacts of a table (the adjoint counts them in 8 bits)

KERNEL = r"""
// ============================ precontact contacts (nablaengine.forest_engine.precontact) ============================
@DEFINES@
struct PreS {
  float q[NQ], zv[NV];
  float Q[NB][4], X[NB][3], W[NB][3], V[NB][3], AL[NB][3], A[NB][3];
  float fixq[NFIX > 0 ? NFIX : 1][4], fixx[NFIX > 0 ? NFIX : 1][3];
  float gx[NGEOMC][3], gq[NGEOMC][4], fric;
  int cand[PRE_NCAND];
  int ncon, unsupported, min_nu_bits;
  int key[PRE_MAXCON];  // pair << 5 | slot
  float pos[PRE_MAXCON], row[PRE_MAXCON][9];  // the impedance position; the point, the normal, the first tangent
  unsigned char kept[PRE_MAXCON];
};
// collide_pair's sink. A box's corners above its centre are no contacts of it with a plane (MuJoCo's plane-box)
__device__ __forceinline__ bool add_contact(PreS& s, int pair, int slot, float dist, const float* p, const float* fr) {
  const int g1 = PG1(pair), g2 = PG2(pair);
  if (c_gtype[g1] == 0 && c_gtype[g2] == 3) {
    const float d[3] = {s.gx[g2][0] - s.gx[g1][0], s.gx[g2][1] - s.gx[g1][1], s.gx[g2][2] - s.gx[g1][2]};
    if (dist > dot3(d, fr)) return true;
  }
  const int c = atomicAdd(&s.ncon, 1);
  if (c >= PRE_MAXCON) return false;
  s.key[c] = pair << 5 | slot;
  s.pos[c] = RSUB(dist, PMARGIN(pair));
  for (int k = 0; k < 3; k++) { s.row[c][k] = p[k]; s.row[c][3 + k] = fr[k]; s.row[c][6 + k] = fr[3 + k]; }
  return true;
}

// the candidate pairs: those of the groups that are not culled, then each culled group's PRE_KEEP with the closest
// bounding spheres, in reach
__device__ int pre_candidates(PreS& s, int lane) {
  for (int i = lane; i < PRE_NALL; i += 32) s.cand[i] = c_pre_all[i];
  int n = PRE_NALL;
#if PRE_NGROUP
  for (int g = 0; g < PRE_NGROUP; g++) {
    const int a = c_pre_start[g], m = c_pre_start[g + 1] - a;
    float gap[(PRE_GROUP_MAX + 31) / 32];
    for (int h = 0; lane + 32 * h < m; h++) {
      const int pr = c_pre_group[a + lane + 32 * h], g1 = PG1(pr), g2 = PG2(pr);
      const float d[3] = {s.gx[g2][0] - s.gx[g1][0], s.gx[g2][1] - s.gx[g1][1], s.gx[g2][2] - s.gx[g1][2]};
      gap[h] = sqrtf(dot3(d, d)) - (c_grbound[g1] + c_grbound[g2]) - PMARGIN(pr);
    }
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

// the table t of the contacts found: the separated ones of the PRE_POINTS closest of each condim, by (pair, slot),
// which does not depend on the order the lanes found them in
__device__ __forceinline__ void pre_table(PreS& s, float width, float* t, int lane) {
  const int n = uniform_int(min(s.ncon, PRE_MAXCON), 10);
  for (int c = lane; c < n; c += 32) {
    const int dim = PDIM(s.key[c] >> 5);
    int rank = 0;
    for (int o = 0; o < n; o++)
      rank += PDIM(s.key[o] >> 5) == dim && (s.pos[o] < s.pos[c] || (s.pos[o] == s.pos[c] && s.key[o] < s.key[c]));
    s.kept[c] = rank < PRE_POINTS && s.pos[c] >= -width;
  }
  __syncwarp();
  int nk = 0;
  for (int c = lane; c < n; c += 32) {
    if (!s.kept[c]) continue;
    int at = 0;
    for (int o = 0; o < n; o++) at += s.kept[o] && s.key[o] < s.key[c];
    float* w = t + PRE_HEAD_WORDS + PRE_ROW_WORDS * at;
    w[0] = __uint_as_float((unsigned)s.key[c] >> 5);
    w[1] = s.pos[c];
    for (int k = 0; k < 9; k++) w[2 + k] = s.row[c][k];
    nk++;
  }
  nk = (int)warp_sum((float)nk);
  if (lane == 0) t[0] = __uint_as_float((unsigned)nk);
}

// a warp takes PRE_PACK (1 or 2) records, whose candidate pairs share its lanes: a pair can be a long search
__global__ void __launch_bounds__(32) k_precontact(int nw, int nsub, const float* tape, const float* com,
                                                   const float* soft, float* table) {
  __shared__ __align__(16) PreS sh[PRE_PACK];
  const int lane = threadIdx.x, r0 = blockIdx.x * PRE_PACK, nr = min(PRE_PACK, nw * nsub - r0);
  float width[PRE_PACK];
  int first = 0, total = 0;  // the candidates of the first record, of all
#pragma unroll 1
  for (int q = 0; q < nr; q++) {
    PreS& s = sh[q];
    const int r = r0 + q, w = r / nsub;
    if (lane == 0) { s.ncon = s.unsupported = 0; s.min_nu_bits = 0x7f800000; s.fric = 1.f; }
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
    total += pre_candidates(s, lane);
    if (q == 0) first = total;
    __syncwarp();
  }
  for (int i = lane; i < total; i += 32) {
    const int q = PRE_PACK > 1 && i >= first, pair = sh[q].cand[q ? i - first : i];
    if (PRE_PACK > 1) s_width[lane] = width[q];
    if (!PFROZEN(pair)) collide_pair(sh[q], pair);
  }
  __syncwarp();
#pragma unroll 1
  for (int q = 0; q < nr; q++) pre_table(sh[q], width[q], table + (size_t)(r0 + q) * PRE_TABLE_WORDS, lane);
}
"""


def _contacts(m, p):
    return _CONTACTS.get(margin.pair_types(m, p), _PAIR_CONTACTS)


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


def capacity(m, max_geom_pairs=None, max_contact_points=None):
    """(contacts a widened collision of m finds at most, contacts of a table)."""
    keep, culled = groups(m, max_geom_pairs)
    by_dim = {}
    for pairs, n in [(keep, len(keep))] + [(g, max_geom_pairs) for g in culled]:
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


def kernel(m, max_geom_pairs=None, max_contact_points=None):
    """k_precontact and what it needs, to follow the engine text (run_time_width) of the widened model m."""
    found, table = capacity(m, max_geom_pairs, max_contact_points)
    if table > MAX_TABLE:
        raise ValueError(f"precontact rows: up to {table} separated contacts, more than {MAX_TABLE}: cull them with "
                         "max_geom_pairs and max_contact_points")
    keep, culled = groups(m, max_geom_pairs)
    arr = lambda name, x: f"__device__ const int {name}[{max(len(x), 1)}] = {{{', '.join(map(str, x)) or 0}}};\n"
    defines = {
        "PRE_NALL": len(keep), "PRE_NGROUP": len(culled), "PRE_KEEP": max_geom_pairs or 0,
        "PRE_GROUP_MAX": max(map(len, culled), default=0), "PRE_NCAND": len(keep) + len(culled) * (max_geom_pairs or 0),
        "PRE_MAXCON": found, "PRE_POINTS": found if max_contact_points is None else max_contact_points,
        "PRE_TABLE_WORDS": soft_adjoint.table_words(table), "PRE_HEAD_WORDS": soft_adjoint.HEAD_WORDS,
        "PRE_ROW_WORDS": soft_adjoint.ROW_WORDS, "PRE_PARAMS": soft_adjoint.PARAMS, "PRE_WIDTH": 6}
    defines["PRE_PACK"] = 2 if 2 * defines["PRE_NCAND"] <= 32 else 1
    text = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    text += arr("c_pre_all", keep) + arr("c_pre_group", [p for g in culled for p in g])
    text += arr("c_pre_start", np.cumsum([0] + [len(g) for g in culled]).tolist())
    return dist_device.FK + KERNEL.replace("@DEFINES@", text.rstrip("\n"))

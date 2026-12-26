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
  int cand[PRE_NCAND + PRE_CULLED];
  int ncon, unsupported, min_nu_bits;
  int key[PRE_MAXCON];  // pair << 5 | slot
  float pos[PRE_MAXCON], row[PRE_MAXCON][9];  // the impedance position; the point, the normal, the first tangent
  unsigned char kept[PRE_MAXCON];
#if PRE_NFIRST
  float far[7];  // per condim (pre_near)
#endif
};
#if PRE_CULLED
__shared__ bool s_face_only[32];  // the lane's pair is a culled one, searched for its face
#endif
// collide_pair's sink. Of a box's opposite corners (slot, 7 - slot) the one above its centre is no contact of it with a
// plane (MuJoCo's plane-box)
__device__ __forceinline__ bool add_contact(PreS& s, int pair, int slot, float dist, const float* p, const float* fr) {
  const int g1 = PG1(pair), g2 = PG2(pair);
#if PRE_CULLED
  if (s_face_only[threadIdx.x]) return true;
#endif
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

// the gap of a pair's bounding spheres, as an impedance position (pos): at most that of its contacts
__device__ __forceinline__ float pre_gap(const PreS& s, int pr) {
  const int g1 = PG1(pr), g2 = PG2(pr);
  const float d[3] = {s.gx[g2][0] - s.gx[g1][0], s.gx[g2][1] - s.gx[g1][1], s.gx[g2][2] - s.gx[g1][2]};
  return sqrtf(dot3(d, d)) - (c_grbound[g1] + c_grbound[g2]) - PMARGIN(pr);
}
// contact c's place among the n found of its condim, the closest first
__device__ int pre_rank(const PreS& s, int c, int n) {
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
#if PRE_NGROUP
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
  const int nc = uniform_int(min(s.ncon, PRE_MAXCON), 10);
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
// the box and mesh pairs of the record's contacts (con: sorted by pair) that are not among the n candidates, after them;
// returns the count with them
__device__ int pre_culled(PreS& s, const float* con, int n, int lane) {
  for (int c0 = 0; c0 < PRE_CULLED; c0 += 32) {
    const int c = c0 + lane;
    const unsigned e = c < PRE_CULLED ? __float_as_uint(con[c]) : TAPE_CON_NONE;
    const int pair = e & 0xFFFFu;
    bool add = e != TAPE_CON_NONE;
    if (__all_sync(0xffffffffu, !add)) break;
    if (add) add = c_gtype[PG1(pair)] >= 3 && !(c && (__float_as_uint(con[c - 1]) & 0xFFFFu) == (unsigned)pair);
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
// which does not depend on the order the lanes found them in
__device__ __forceinline__ void pre_table(PreS& s, float width, float* t, int lane) {
  const int n = uniform_int(min(s.ncon, PRE_MAXCON), 10);
  for (int c = lane; c < n; c += 32) s.kept[c] = pre_rank(s, c, n) < PRE_POINTS && s.pos[c] >= -width;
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
#if PRE_CULLED
      s_face_only[lane] = at >= rows[q];
#endif
#if PRE_FACE_CONTACTS
      s_face[lane][0] = 0u;
      collide_pair(sh[q], pair);
      if (!s_face[lane][0]) continue;
      const float* con = tape + (size_t)(r0 + q) * REC_WORDS + OFF_CON;
      for (int c = 0; c < PRE_FACE_CONTACTS; c++) {  // (the pair's contacts in the record)
        const unsigned e = __float_as_uint(con[c]);
        if (e == TAPE_CON_NONE) break;
        if ((e & 0xFFFFu) != (unsigned)pair) continue;
        float* t = table_of(q) + PRE_FACES + PRE_FACE_WORDS * c;
        for (int k = 0; k < PRE_FACE_WORDS; k++) t[k] = __uint_as_float(s_face[lane][k]);
      }
#else
      collide_pair(sh[q], pair);
#endif
    }
    __syncwarp();
  }
#pragma unroll 1
  for (int q = 0; q < nr; q++) pre_table(sh[q], width[q], table_of(q), lane);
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


# (g1_engine.cylccd's text with forest_engine.margin_convex's edits, every instance)
_CORE = (
    ("GJKResult& r,\n                             f3* gn, CyRec* rec, bool use) {\n",
     "GJKResult& r,\n                             f3* gn, CyRec* rec, bool use, Polytope& pt, int* core) {\n"),
    ("  const bool hnm = ((fc1 && fc2) || (g1.type == 2 && fc2) || (fc1 && g2.type == 2)) && (om1 > 0.f || om2 > 0.f);\n",
     "  const bool hnm = om1 > 0.f || om2 > 0.f;  // (forest_engine.precontact: every pair)\n"),
    ("    g1.size = s1; g2.size = s2; g1.margin = om1; g2.margin = om2;\n  }\n",
     "    g1.size = s1; g2.size = s2;  // (forest_engine.precontact: touching, still without the margin)\n"
     "    if (g1.type > 2 && g2.type > 2 && r.dim > 1 && !r.separated) *core = cy_epa_phase(tol, r, g1, g2, pt);\n"
     "    if (*core > -1 && is_discrete(g1.type, g2.type)) {\n"
     "      int fv[3];\n      unsigned f1 = 1u << 30, f2 = 0u;\n      bool fits = true;\n"
     "      face_verts(pt.face[*core], fv);\n"
     "      for (int k = 0; k < 3; k++) {\n"
     "        const int a = pt.vidx[2 * fv[k]], b = pt.vidx[2 * fv[k] + 1];\n"
     "        fits = fits && a < 1024 && b < 1024;\n"
     "        f1 |= (unsigned)a << 10 * k; f2 |= (unsigned)b << 10 * k;\n      }\n"
     "      s_face[threadIdx.x][0] = fits ? f1 : 0u; s_face[threadIdx.x][1] = f2;\n    }\n"
     "    if (*core > -1 && pt.face_norm2[*core] > PRE_DEPTH2) return true;\n    *core = -1;\n"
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


def core_faces(src):
    """The engine text (run_time_width) whose convex pairs run GJK and EPA without the margin and are then moved out by it:
    rounding the shapes keeps the closest points' normal, but EPA would not converge on shapes that a large width makes
    almost spheres. A touching pair without a face that way (deep spheres and capsules, depths below 10 um) takes a
    margin of at most PRE_ROUND. Each lane leaves its last box or mesh pair's face in s_face (word 0 0: none): the
    features of its three vertex pairs, 10 bits each, geom 1's with bit 30, then geom 2's."""
    n = src.count(" int cy_epa_phase(")
    if not n:
        return src
    for a, b in _CORE:
        if src.count(a) != n:
            raise RuntimeError(f"forest_engine.precontact: anchor found {src.count(a)} times (expected {n}): {a[:90]!r}")
        src = src.replace(a, b)
    width = "#define PRE_LANE_WIDTH "
    return src.replace(width, "#define PRE_ROUND 1e-3f    // (core_faces: metres)\n#define PRE_DEPTH2 1e-10f  // (its square)\n"
                              "__shared__ unsigned s_face[32][2];\n" + width, 1)


def has_faces(m):
    """Whether the table holds EPA faces for the adjoint: m has box or mesh pairs without margins of their own."""
    pairs = [p for p in range(m.npair) if set(margin.pair_types(m, p)) <= {int(G.mjGEOM_BOX), int(G.mjGEOM_MESH)}]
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


def kernel(m, max_geom_pairs=None, max_contact_points=None, faces=0):
    """k_precontact and what it needs, to follow the engine text (run_time_width) of the widened model m; faces: the
    record's contacts whose EPA faces the table holds (0: none)."""
    found, table = capacity(m, max_geom_pairs, max_contact_points)
    if table > MAX_TABLE:
        raise ValueError(f"precontact rows: up to {table} separated contacts, more than {MAX_TABLE}: cull them with "
                         "max_geom_pairs and max_contact_points")
    keep, culled = groups(m, max_geom_pairs)
    candidates = len(keep) + len(culled) * (max_geom_pairs or 0)
    keep, first = plane_first(m, keep, culled, candidates, max_contact_points)
    arr = lambda name, x: f"__device__ const int {name}[{max(len(x), 1)}] = {{{', '.join(map(str, x)) or 0}}};\n"
    defines = {
        "PRE_NALL": len(keep), "PRE_NGROUP": len(culled), "PRE_KEEP": max_geom_pairs or 0,
        "PRE_GROUP_MAX": max(map(len, culled), default=0), "PRE_NCAND": candidates,
        "PRE_MAXCON": found, "PRE_POINTS": found if max_contact_points is None else max_contact_points,
        "PRE_TABLE_WORDS": soft_adjoint.table_words(table, faces), "PRE_FACES": soft_adjoint.table_words(table),
        "PRE_FACE_CONTACTS": faces, "PRE_CULLED": faces if culled or first else 0,
        "PRE_NFIRST": first,
        "PRE_FACE_WORDS": soft_adjoint.FACE_WORDS, "PRE_HEAD_WORDS": soft_adjoint.HEAD_WORDS,
        "PRE_ROW_WORDS": soft_adjoint.ROW_WORDS, "PRE_PARAMS": soft_adjoint.PARAMS, "PRE_WIDTH": 6}
    defines["PRE_PACK"] = 2 if 2 * candidates <= 32 else 1
    text = "".join(f"#define {k} {v}\n" for k, v in defines.items())
    text += arr("c_pre_all", keep) + arr("c_pre_group", [p for g in culled for p in g])
    text += arr("c_pre_start", np.cumsum([0] + [len(g) for g in culled]).tolist())
    return dist_device.FK + KERNEL.replace("@DEFINES@", text.rstrip("\n"))

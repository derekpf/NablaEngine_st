"""The timing terms of contacts and joint limits that switch on or off, in the forest engine's adjoint (backward-only;
nablaengine.soft_adjoint is the interface).

A substep's constraint rows are those of the contacts and limits whose gap g is negative at its start. The adjoint
differentiates through the substeps with these rows fixed, but a small change of the state also moves the substep at
which a gap crosses 0, and with it the number of substeps in which its rows act. If the gap at a substep's start passes
0 upwards, the rows stop acting in it: its acceleration changes by a_without - a_with (both the integrator's, a_with with
the rows at g = 0: what their force changes with the depth is in the adjoint already). g gets there within a change of
h |g'|, g' the gap's rate at the crossing. Averaged over where in the substep the gap crosses, the acceleration's
derivative therefore has the term

  da = -(a_with - a_without) / (h |g'|) dg,

at the first substep with the rows (touchdown), and at the first one without them (liftoff). It is the discrete form of
the saltation matrix's I + (f+ - f-) dg / g'. A contact of a single substep has both, which must cancel, since a later
touchdown only moves its impulse to the next substep: they do because dg after the substep is -|g'_off| / |g'_on| times
dg before it, once the touchdown's term is in (at the start of the same substep they would add up instead, and a foot
that chatters would multiply the gradient at each touch). The liftoff's a_with and a_without are those of the last
substep with the rows, so that this holds exactly, and its da acts on the velocity that this substep returns.

|g'| is bounded from below as in Smilovich et al. (arXiv 2612.17195, eq. 10), (|g'| + sqrt(g'^2 + 2 |g''| eps)) / 2 with
g'' before the crossing, since a grazing gap has no finite term.

Only the rows' switching by position makes the acceleration jump. The switches inside a closed contact (stick to slip, a
row's force reaching 0) and those of friction loss are kinks: the forces are continuous there, a_with = a_without, the
term is 0 and the adjoint's gradient is already exact (scripts/forest/saltation_check.py).

Four steps, one table of events per tape record:
  k_salt_find   the record's poses and the gaps of its contacts and limits: a gap crossed 0 in the substep before if
                g - h g' + h^2/2 g'' >= 0 (q = q_before + h v holds exactly) and crosses it in this one likewise; the
                records with events go to a queue
  k_salt_small  for the queue's records only: a_with and a_without of each event, both with the rows that the substep's
                other events leave at the time of its crossing. The tape has the substep's solution and its Hessian's
                factor, so the unknowns are only the forces of the rows that change (some 5 to 10): the event's, those of
                the other events, and those that leave their piece of the cost because of them
  k_salt_solve  the events that k_salt_small does not take (more rows than its capacity, a substep whose solver stopped
                early, a model with equality rows): the engine's own substep, twice per event, on the contacts that
                k_salt_find replayed
  k_adjoint     adj_salt_off adds the liftoffs' terms to the cotangents of the substep's output; adj_salt_load takes the
                touchdowns' from its acceleration's, adj_salt_add moves them to the gaps at its start
"""
import re

from nablaengine.forest_engine import soft_adjoint

UNIT_NAME = "saltation.cu"
MAX_EVENTS = 16  # events of a record; more: the record's flag ADJ_ROWS_SKIPPED
SMALL_ROWS = 32  # of k_salt_small's systems at most (one per lane); 0: k_salt_solve only
CONTACT_WORDS = 13  # a replayed contact's: distance, point, frame
WARPS = 4096  # of k_salt_small and k_salt_solve at most: more than a GPU runs at a time
HEAD_WORDS = 4  # a record's words before them: their count, fallback mask, unused
EVENT_WORDS = 12  # an event's: code, bodies, time, point, normal, g', g'' without a, a's part of it; then nv: da / dg


def table_words(nv):
    """The words of one tape record's table."""
    return HEAD_WORDS + (EVENT_WORDS + nv) * MAX_EVENTS


def _defines(nv):
    return (f"#define SALT_Q_HDR 8\n"
            f"#define SALT_FULL_Q(queue) ((queue) + SALT_Q_HDR)\n"
            f"#define SALT_SMALL_Q(queue, records) ((queue) + SALT_Q_HDR + (size_t)(records) * SALT_EVENTS)\n"
            f"#define SALT_PREP_Q(queue, records) ((queue) + SALT_Q_HDR + 2 * (size_t)(records) * SALT_EVENTS)\n"
            f"#define SALT_CCD_Q(queue) ((queue) + SALT_Q_HDR)\n"
            f"#define SALT_EVENTS {MAX_EVENTS}\n#define SALT_WARPS {WARPS}\n"
            f"#define SALT_HEAD_WORDS {HEAD_WORDS}\n#define SALT_GAIN {EVENT_WORDS}\n"
            f"#define SALT_CON {CONTACT_WORDS}\n"
            f"#define SALT_WORDS {EVENT_WORDS + nv}\n#define SALT_TABLE_WORDS {table_words(nv)}\n")


KERNELS = r"""
// ============================ timing terms (nablaengine.forest_engine.saltation) ============================
@DEFINES@
#if SALT_SMALL
#define SALT_ROWS (NEFC < 128 ? NEFC : 128)
#define SALT_CONS (MAXCON < 32 ? MAXCON : 32)
#endif
#ifndef COM_STRIDE
#define COM_STRIDE COM_WORDS  // floats per world of the com input (a build without PhysicsParams)
#endif
#if NB > 32
typedef unsigned long long SaltBodyMask;
#define SALT_BODY_FFS(m) __ffsll((long long)(m))
__device__ __forceinline__ SaltBodyMask salt_warp_or(SaltBodyMask m) {
  for (int o = 16; o > 0; o >>= 1) m |= __shfl_xor_sync(0xffffffffu, m, o);
  return m;
}
#else
typedef unsigned SaltBodyMask;
#define SALT_BODY_FFS(m) __ffs((int)(m))
__device__ __forceinline__ SaltBodyMask salt_warp_or(SaltBodyMask m) {
  for (int o = 16; o > 0; o >>= 1) m |= __shfl_xor_sync(0xffffffffu, m, o);
  return m;
}
#endif
// an event's code: 1 switches off in the substep (else: on just before it) | 2 a limit (else: a contact) | index << 2
struct SaltReplay { int br; float d, p[3], fr[9], nu; @MEMBERS@ };
// the slot of a record's contact c, e its word; in a terrain build the contact's element is above it, as add_contact's
__device__ __forceinline__ int salt_slot(const float* rec, int c, unsigned e) {
#ifdef OFF_TELEM
  return (int)(e >> 16 | ((__float_as_uint(rec[OFF_TELEM + (c >> 1)]) >> 16 * (c & 1)) & 0xFFFFu) << 8);
#else
  return (int)(e >> 16);
#endif
}
#if SALT_PRE_TABLE_WORDS && !SALT_PRE_WRITE
__device__ __forceinline__ void salt_face(const float* t, CyRec& rec) {
  const unsigned f1 = __float_as_uint(t[0]), f2 = __float_as_uint(t[1]);
  if (!f1) return;
  rec.kind = 1;
  rec.n = 0;
  for (int k = 0; k < 3; k++) {
    rec.v1[k] = f1 >> 10 * k & 1023u; rec.v2[k] = f2 >> 10 * k & 1023u; rec.fv[k] = k;
    rec.c[k] = t[2 + k];
  }
}
#endif
struct SaltFind {
  float q[NQ], v[NV], adv[NV];
  float Q[NB][4], X[NB][3], W[NB][3], V[NB][3], AL[NB][3], A[NB][3];  // at v and no acceleration
  float dAL[NB][3], dA[NB][3];                                       // linear acceleration part of adv
  float fixq[NFIX > 0 ? NFIX : 1][4], fixx[NFIX > 0 ? NFIX : 1][3];
#if !SALT_CCD
  float gx[NGEOMC][3], gq[NGEOMC][4];
#endif
};
// position-only FK (also computes world joint axis z[b] for non-free joints)
__device__ __forceinline__ void salt_fk_pos(int b, const float* Qp, const float* Xp, const float* qpos,
                                            float* Q, float* X, float* z) {
  const int jt = JT_OF(b);
  if (jt == JFREE) {
    const float* qp = qpos + c_qadr[b];
    const float n = rsqrtf(RFMA(qp[6], qp[6], RFMA(qp[5], qp[5], RFMA(qp[3], qp[3], RMUL(qp[4], qp[4])))));
    for (int k = 0; k < 4; k++) Q[k] = RMUL(qp[3 + k], n);
    for (int k = 0; k < 3; k++) X[k] = qp[k];
    return;
  }
  float q0[4];
  fwd_hinge_pos(Qp, Xp, c_quat + 4 * b, c_pos + 3 * b, q0, X);
  const float qj = qpos[c_qadr[b]];
  if (jt == JSLIDE) {
    float aw[3];
    for (int k = 0; k < 4; k++) Q[k] = q0[k];
    qrot_rn(Q, c_axis + 3 * b, aw);
    for (int k = 0; k < 3; k++) { X[k] = RFMA(aw[k], qj, X[k]); z[k] = aw[k]; }
    return;
  }
  float ha[4];
  fwd_hinge_rot(qj, c_axis + 3 * b, ha);
  qmul_rn(q0, ha, Q);
  qrot_rn(Q, c_axis + 3 * b, z);
}
#if SALT_CCD
struct SaltPoses {
  float q[NQ], Q[NB][4], X[NB][3];
  float fixq[NFIX > 0 ? NFIX : 1][4], fixx[NFIX > 0 ? NFIX : 1][3];
};
struct SaltPoseView {
  const float (*gx)[3], (*gq)[4];
};
__global__ void __launch_bounds__(32) k_salt_poses(int nw, int nsub, const float* tape, const float* com, float* table,
                                                   float* pose_buf, unsigned* queue, float* pre) {
  __shared__ __align__(16) SaltPoses s;
  const int lane = threadIdx.x & 31, r = blockIdx.x, w = r / nsub;
  const unsigned below = (1u << lane) - 1u;
  const float* rec = tape + (size_t)r * REC_WORDS;
  float* const t = table + (size_t)r * SALT_TABLE_WORDS;
  const unsigned hdr = __float_as_uint(rec[OFF_HDR]);
  const int ncon = hdr & 255;
#if SALT_PRE_TABLE_WORDS && SALT_PRE_WRITE
  float* const pre_rec = pre ? pre + (size_t)r * SALT_PRE_TABLE_WORDS : nullptr;
  if (lane == 0 && pre_rec) pre_rec[0] = 0.f;  // (before early return: s.npre = 0 in k_adjoint)
#endif
  if (lane == 0) { t[0] = __int_as_float(0); t[1] = __uint_as_float(0u); }
  if (!((hdr >> 8) & 1023) || !ncon) return;
  for (int i = lane; i < NQ; i += 32) s.q[i] = rec[OFF_QPOS + i];
  load_fixtures(s, com, w, lane);
  if (lane == 0) {
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
    for (int k = 0; k < 3; k++) s.X[0][k] = 0.f;
  }
  __syncwarp();
  SaltBodyMask con_mask = 0;
  for (int c = lane; c < ncon; c += 32) {
    const int pr = __float_as_uint(rec[OFF_CON + c]) & 0xFFFFu;
    con_mask |= c_ancmask[c_gbody[PG1(pr)]] | c_ancmask[c_gbody[PG2(pr)]];
  }
  con_mask = salt_warp_or(con_mask);
  if (UNIFORM(con_mask)) {
#pragma unroll 1
    for (int L = 1; L <= MAXD; L++) {
      bool any = false;
      for (int b = lane; b < NB; b += 32) {
        if (c_depth[b] != L || !((con_mask >> b) & 1u)) continue;
        any = true;
        const int p = c_parent[b];
        const float *Qp = s.Q[p], *Xp = s.X[p];
#if NFIX
        if (c_fixb[b] >= 0) { Qp = s.fixq[c_fixb[b]]; Xp = s.fixx[c_fixb[b]]; }
#endif
        float ztmp[3];
        salt_fk_pos(b, Qp, Xp, s.q, s.Q[b], s.X[b], ztmp);
      }
      __syncwarp();
      if (UNIFORM(!__any_sync(0xffffffffu, any))) break;
    }
  }
  float* const pose = pose_buf + (size_t)r * (7 * NGEOMC);
  for (int g = lane; g < NGEOMC; g += 32) {
    const int b = c_gbody[g];
    float gx[3], gq[4];
#if NFIX
    if (c_fixg[g] >= 0) {
      geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], gx, gq);
    } else
#endif
    if (b == 0 || ((con_mask >> b) & 1u)) {
      geom_pose(g, s.Q[b], s.X[b], gx, gq);
    } else continue;
    for (int k = 0; k < 3; k++) pose[3 * g + k] = gx[k];
    for (int k = 0; k < 4; k++) pose[3 * NGEOMC + 4 * g + k] = gq[k];
  }
  unsigned* const cq = SALT_CCD_Q(queue);
#pragma unroll 1
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const unsigned pr = c < ncon ? (__float_as_uint(rec[OFF_CON + c]) & 0xFFFFu) : 0xFFFFu;
    const bool is_start = c < ncon && (c == 0 || pr != (__float_as_uint(rec[OFF_CON + c - 1]) & 0xFFFFu));
    const unsigned b = __ballot_sync(0xffffffffu, is_start);
    unsigned base = 0u;
    if (lane == 0 && b) base = atomicAdd(queue + 6, (unsigned)__popc(b));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (is_start) cq[base + __popc(b & below)] = (unsigned)r * MAXCON + (unsigned)c;
  }
}
__global__ void __launch_bounds__(32) k_salt_ccd(const float* tape, const float* pose_buf, float* contacts,
                                                 unsigned* queue, float* pre) {
  const int lane = threadIdx.x & 31, total = queue[6];
  unsigned* const cq = SALT_CCD_Q(queue);
#pragma unroll 1
  for (;;) {
    unsigned i = lane == 0 ? atomicAdd(queue + 7, 32u) : 0u;
    i = __shfl_sync(0xffffffffu, i, 0);
    if (UNIFORM(i >= (unsigned)total)) return;
    if (i + lane < (unsigned)total) {
      const unsigned item = cq[i + lane];
      const int r = (int)(item / MAXCON), c0 = (int)(item % MAXCON);
      const float* rec = tape + (size_t)r * REC_WORDS;
      const int ncon = __float_as_uint(rec[OFF_HDR]) & 255;
      const int pair = (int)(__float_as_uint(rec[OFF_CON + c0]) & 0xFFFFu);
      const float* pose = pose_buf + (size_t)r * (7 * NGEOMC);
      const SaltPoseView s = {(const float(*)[3])pose, (const float(*)[4])(pose + 3 * NGEOMC)};
#if SALT_PRE_TABLE_WORDS && SALT_PRE_WRITE
      float* const pre_rec = pre ? pre + (size_t)r * SALT_PRE_TABLE_WORDS : nullptr;
#endif
      SaltReplay o;
      o.rec.kind = -1;
#if SALT_PRE_TABLE_WORDS && !SALT_PRE_WRITE
      if (pre) salt_face(pre + (size_t)r * SALT_PRE_TABLE_WORDS + SALT_PRE_FACES + SALT_FACE_STRIDE * c0, o.rec);
#endif
      float* const geo_base = contacts + (size_t)r * (SALT_CON * MAXCON);
      unsigned f1 = 0u, f2 = 0u;
      bool packed = false;
#pragma unroll 1
      for (int c = c0; c < ncon; c++) {
        const unsigned e = __float_as_uint(rec[OFF_CON + c]);
        if ((e & 0xFFFFu) != (unsigned)pair) break;
        const int slot = salt_slot(rec, c, e);
        o.br = -1;
        o.d = 0.f;
        for (int k = 0; k < 3; k++) { o.p[k] = 0.f; o.fr[k] = 0.f; }
@REPLAY_CCD@
        float* const q = geo_base + SALT_CON * c;
        q[0] = o.br >= 0 ? o.d : __int_as_float(0x7fc00000);
        for (int k = 0; k < 3; k++) q[1 + k] = o.p[k];
        for (int k = 0; k < 9; k++) q[4 + k] = o.fr[k];
#if SALT_PRE_TABLE_WORDS && SALT_PRE_WRITE
        if (pre_rec) {
          if (!packed && o.br >= 0 && o.rec.kind == 1) {
            bool fits = true;
            unsigned a1 = 1u << 30, a2 = 0u;
            for (int k = 0; k < 3; k++) {
              const int v1 = o.rec.v1[k], v2 = o.rec.v2[k];
              fits = fits && v1 >= 0 && v1 < 1024 && v2 >= 0 && v2 < 1024;
              a1 |= (unsigned)v1 << 10 * k; a2 |= (unsigned)v2 << 10 * k;
            }
            if (fits) { f1 = a1; f2 = a2; }
            packed = true;
          }
          float* const fw = pre_rec + SALT_PRE_FACES + SALT_FACE_STRIDE * c;
          fw[0] = __uint_as_float(f1); fw[1] = __uint_as_float(f2);
          for (int k = 0; k < 3; k++) fw[2 + k] = o.rec.c[k];
        }
#endif
      }
    }
    __syncwarp();
  }
}
#endif
// single-pass FK at v with qacc=0 (Q, X, W, V, AL, A: bitwise identical to fwd_body) plus linear adv acceleration (dAL, dA)
__device__ __forceinline__ void salt_fwd_body(int b, const float* Qp, const float* Xp, const float* Wp, const float* Vp,
                                              const float* ALp, const float* Ap, const float* dALp, const float* dAp,
                                              const float* qpos, const float* qvel, const float* adv,
                                              float* Q, float* X, float* W, float* V, float* AL, float* A,
                                              float* dAL, float* dA) {
  const int jt = JT_OF(b);
  if (jt == JFREE) {
    const float* qp = qpos + c_qadr[b];
    const float* qv = qvel + c_dadr[b];
    const float* qa = adv + c_dadr[b];
    const float n = rsqrtf(RFMA(qp[6], qp[6], RFMA(qp[5], qp[5], RFMA(qp[3], qp[3], RMUL(qp[4], qp[4])))));
    for (int k = 0; k < 4; k++) Q[k] = RMUL(qp[3 + k], n);
    for (int k = 0; k < 3; k++) { X[k] = qp[k]; V[k] = qv[k]; A[k] = -c_grav[k]; AL[k] = 0.f; dA[k] = qa[k]; }
    qrot_rn(Q, qv + 3, W);
    qrot_rn(Q, qa + 3, dAL);
    return;
  }
  float q0[4];
  fwd_hinge_pos(Qp, Xp, c_quat + 4 * b, c_pos + 3 * b, q0, X);
  const float qj = qpos[c_qadr[b]], qd = qvel[c_dadr[b]], qdd = adv[c_dadr[b]];
  if (jt == JSLIDE) {
    float aw[3], r[3], u[3], u2[3], wr[3], awd[3], c2[3];
    for (int k = 0; k < 4; k++) Q[k] = q0[k];
    qrot_rn(Q, c_axis + 3 * b, aw);
    for (int k = 0; k < 3; k++) { X[k] = RFMA(aw[k], qj, X[k]); r[k] = RSUB(X[k], Xp[k]); awd[k] = RMUL(aw[k], qd); }
    for (int k = 0; k < 3; k++) { W[k] = Wp[k]; AL[k] = ALp[k]; dAL[k] = dALp[k]; }
    cross_rn(Wp, r, u);
    for (int k = 0; k < 3; k++) V[k] = RADD(RADD(Vp[k], u[k]), awd[k]);
    cross_rn(ALp, r, u);
    cross_rn(Wp, r, wr);
    cross_rn(Wp, wr, u2);
    cross_rn(Wp, awd, c2);
    for (int k = 0; k < 3; k++) A[k] = RADD(RADD(RADD(Ap[k], u[k]), u2[k]), RMUL(2.f, c2[k]));
    cross_rn(dALp, r, u);
    for (int k = 0; k < 3; k++) dA[k] = RFMA(aw[k], qdd, RADD(dAp[k], u[k]));
    return;
  }
  float ha[4], aw[3], awd[3], r[3], u[3], u2[3], wr[3];
  fwd_hinge_rot(qj, c_axis + 3 * b, ha);
  qmul_rn(q0, ha, Q);
  qrot_rn(Q, c_axis + 3 * b, aw);
  for (int k = 0; k < 3; k++) { r[k] = RSUB(X[k], Xp[k]); awd[k] = RMUL(aw[k], qd); W[k] = RADD(Wp[k], awd[k]); }
  cross_rn(Wp, r, u);
  for (int k = 0; k < 3; k++) V[k] = RADD(Vp[k], u[k]);
  cross_rn(Wp, awd, u);
  for (int k = 0; k < 3; k++) { AL[k] = RADD(ALp[k], u[k]); dAL[k] = RFMA(aw[k], qdd, dALp[k]); }
  cross_rn(ALp, r, u);
  cross_rn(Wp, r, wr);
  cross_rn(Wp, wr, u2);
  for (int k = 0; k < 3; k++) A[k] = RADD(RADD(Ap[k], u[k]), u2[k]);
  cross_rn(dALp, r, u);
  for (int k = 0; k < 3; k++) dA[k] = RADD(dAp[k], u[k]);
}
// a gap g < 0 of rate v, curvature c (g'' at no acceleration) and rate of change of the rate a: did it cross 0 in the
// substep before, does it in this one. t, r: the time since the crossing, the rate at it
__device__ __forceinline__ bool salt_on(float g, float v, float c, float h, float* t, float* r) {
  *t = v < 0.f ? fminf(g / v, h) : 0.f; *r = v;
  return v < 0.f && g - h * v + 0.5f * h * h * c >= 0.f;
}
__device__ __forceinline__ bool salt_off(float g, float v, float c, float a, float h, float* t, float* r) {
  const float v1 = v + h * a, g1 = g + h * v + h * h * (a - 0.5f * c);
  *t = v1 > 0.f ? fminf(g1 / v1, h) : 0.f; *r = v1;
  return v1 > 0.f && g1 >= 0.f;
}
// the velocity, curvature (g'' at no acceleration), and adv acceleration part, along n, of body b's point p
__device__ __forceinline__ void salt_point(const SaltFind& s, int b, const float* p, const float* n, float* o) {
  float r[3], u[3], w[3];
  for (int k = 0; k < 3; k++) r[k] = p[k] - s.X[b][k];
  cross(s.W[b], r, u);
  cross(s.W[b], u, w);
  o[0] = dot3(n, s.V[b]) + dot3(n, u);
  cross(s.AL[b], r, u);
  o[1] = dot3(n, s.A[b]) + dot3(n, u) + dot3(n, w);
  cross(s.dAL[b], r, u);
  o[2] = dot3(n, s.dA[b]) + dot3(n, u);
}
__global__ void __launch_bounds__(32) k_salt_find(int nw, int nsub, const float* tape, const float* com, float* table,
                                                  float* contacts, unsigned* queue, float* pre) {
  __shared__ __align__(16) SaltFind s;
  const int lane = threadIdx.x & 31, r = blockIdx.x, w = r / nsub;
  const unsigned below = (1u << lane) - 1u;
  const float h = c_misc[0];
  const float* rec = tape + (size_t)r * REC_WORDS;
  float* const t = table + (size_t)r * SALT_TABLE_WORDS;
  float* const geo = contacts + (size_t)r * (SALT_CON * MAXCON);
  const unsigned hdr = __float_as_uint(rec[OFF_HDR]);
  const int ncon = hdr & 255;
#if !SALT_CCD
#if SALT_PRE_TABLE_WORDS && SALT_PRE_WRITE
  float* const pre_rec = pre ? pre + (size_t)r * SALT_PRE_TABLE_WORDS : nullptr;
  if (lane == 0 && pre_rec) pre_rec[0] = 0.f;  // (before early return: s.npre = 0 in k_adjoint)
#endif
  if (lane == 0) { t[0] = __int_as_float(0); t[1] = __uint_as_float(0u); }
#endif
  if (!((hdr >> 8) & 1023)) return;  // (no rows)
  for (int i = lane; i < NQ; i += 32) s.q[i] = rec[OFF_QPOS + i];
  for (int i = lane; i < NV; i += 32) { s.v[i] = rec[OFF_QVEL + i]; s.adv[i] = rec[OFF_QADV + i]; }
  load_fixtures(s, com, w, lane);
  if (lane == 0) {
    s.Q[0][0] = 1.f; s.Q[0][1] = s.Q[0][2] = s.Q[0][3] = 0.f;
    for (int k = 0; k < 3; k++) {
      s.X[0][k] = s.W[0][k] = s.V[0][k] = s.AL[0][k] = s.dAL[0][k] = s.dA[0][k] = 0.f;
      s.A[0][k] = -c_grav[k];
    }
  }
  __syncwarp();
  if (ncon) {
#pragma unroll 1
    for (int L = 1; L <= MAXD; L++) {
      for (int b = lane; b < NB; b += 32) {
        if (c_depth[b] != L) continue;
        const int p = c_parent[b];
        const float *Qp = s.Q[p], *Xp = s.X[p];
#if NFIX
        if (c_fixb[b] >= 0) { Qp = s.fixq[c_fixb[b]]; Xp = s.fixx[c_fixb[b]]; }  // (a fixture's moving part)
#endif
        salt_fwd_body(b, Qp, Xp, s.W[p], s.V[p], s.AL[p], s.A[p], s.dAL[p], s.dA[p], s.q, s.v, s.adv,
                      s.Q[b], s.X[b], s.W[b], s.V[b], s.AL[b], s.A[b], s.dAL[b], s.dA[b]);
      }
      __syncwarp();
    }
#if !SALT_CCD
    for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)
      const int b = c_gbody[g];
#if NFIX
      if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.gx[g], s.gq[g]); continue; }
#endif
      geom_pose(g, s.Q[b], s.X[b], s.gx[g], s.gq[g]);
    }
    __syncwarp();
#endif
  }
  int n = 0;
  bool lost = false;  // a contact without a replay (the adjoint's ADJ_REPLAY_MISMATCH): no events in this record
  const auto put = [&](bool is, int code, int bodies, float tau, const float* p, const float* nrm, float rate, float curv,
                       float acc) {
    const unsigned all = __ballot_sync(0xffffffffu, is);
    const int e = n + __popc(all & below);
    n += __popc(all);
    if (!is || e >= SALT_EVENTS) return;
    float* o = t + SALT_HEAD_WORDS + SALT_WORDS * e;
    o[0] = __int_as_float(code); o[1] = __int_as_float(bodies); o[2] = tau;
    for (int k = 0; k < 3; k++) { o[3 + k] = p[k]; o[6 + k] = nrm[k]; }
    o[9] = rate; o[10] = curv; o[11] = acc;
  };
#if SALT_CCD
#pragma unroll 1
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const unsigned e = c < ncon ? __float_as_uint(rec[OFF_CON + c]) : TAPE_CON_NONE;
    const int pair = e & 0xFFFFu;
    bool on = false, off = false;
    float t0 = 0.f, t1 = 0.f, r0 = 0.f, r1 = 0.f, curv = 0.f, acc = 0.f, d = 0.f;
    float op[3] = {0.f, 0.f, 0.f}, ofr[3] = {0.f, 0.f, 0.f};
    int bodies = 0;
    if (c < ncon) {
      const float* const q = geo + SALT_CON * c;
      d = q[0];
      for (int k = 0; k < 3; k++) { op[k] = q[1 + k]; ofr[k] = q[4 + k]; }
      lost = lost || isnan(d);
    }
    if (c < ncon && !isnan(d) && !PFROZEN(pair)) {
      const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
      float p1[3], p2[3], m1[3], m2[3];  // a sphere's or a capsule's gap is that of its centre
      const float R1 = c_gtype[g1] == 1 || c_gtype[g1] == 2 ? c_gsize[3 * g1] : 0.f;
      const float R2 = c_gtype[g2] == 1 || c_gtype[g2] == 2 ? c_gsize[3 * g2] : 0.f;
      for (int k = 0; k < 3; k++) { p1[k] = op[k] - R1 * ofr[k]; p2[k] = op[k] + R2 * ofr[k]; }
      salt_point(s, b1, p1, ofr, m1);
      salt_point(s, b2, p2, ofr, m2);
      const float v = m2[0] - m1[0];
      curv = m2[1] - m1[1]; acc = m2[2] - m1[2];
      bodies = b1 | b2 << 8;
      if (d < 0.f) { on = salt_on(d, v, curv, h, &t0, &r0); off = salt_off(d, v, curv, curv + acc, h, &t1, &r1); }
    }
    put(on, c << 2, bodies, t0, op, ofr, r0, curv, acc);
    put(off, c << 2 | 1, bodies, t1, op, ofr, r1, curv, acc);
  }
#elif MAXCON <= 32
  SaltReplay saved;
  saved.br = -1;
  saved.d = 0.f;
  for (int k = 0; k < 3; k++) { saved.p[k] = 0.f; saved.fr[k] = 0.f; }
  if (ncon) {
    const int c = lane;
    const unsigned e = c < ncon ? __float_as_uint(rec[OFF_CON + c]) : TAPE_CON_NONE;
    const int pair = e & 0xFFFFu, slot = c < ncon ? salt_slot(rec, c, e) : 0;
    bool on = false, off = false;
    float t0 = 0.f, t1 = 0.f, r0 = 0.f, r1 = 0.f, curv = 0.f, acc = 0.f;
    int bodies = 0;
    SaltReplay& o = saved;
    if (c < ncon) {
@REPLAY_SAVE@
      lost = lost || o.br < 0;
    }
    if (c < ncon && o.br >= 0 && !PFROZEN(pair)) {
      const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
      float p1[3], p2[3], m1[3], m2[3];  // a sphere's or a capsule's gap is that of its centre
      const float R1 = c_gtype[g1] == 1 || c_gtype[g1] == 2 ? c_gsize[3 * g1] : 0.f;
      const float R2 = c_gtype[g2] == 1 || c_gtype[g2] == 2 ? c_gsize[3 * g2] : 0.f;
      for (int k = 0; k < 3; k++) { p1[k] = o.p[k] - R1 * o.fr[k]; p2[k] = o.p[k] + R2 * o.fr[k]; }
      salt_point(s, b1, p1, o.fr, m1);
      salt_point(s, b2, p2, o.fr, m2);
      const float v = m2[0] - m1[0];
      curv = m2[1] - m1[1]; acc = m2[2] - m1[2];
      bodies = b1 | b2 << 8;
      if (o.d < 0.f) { on = salt_on(o.d, v, curv, h, &t0, &r0); off = salt_off(o.d, v, curv, curv + acc, h, &t1, &r1); }
    }
    put(on, c << 2, bodies, t0, o.p, o.fr, r0, curv, acc);
    put(off, c << 2 | 1, bodies, t1, o.p, o.fr, r1, curv, acc);
  }
#else
#pragma unroll 1
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const unsigned e = c < ncon ? __float_as_uint(rec[OFF_CON + c]) : TAPE_CON_NONE;
    const int pair = e & 0xFFFFu, slot = c < ncon ? salt_slot(rec, c, e) : 0;
    bool on = false, off = false;
    float t0 = 0.f, t1 = 0.f, r0 = 0.f, r1 = 0.f, curv = 0.f, acc = 0.f;
    int bodies = 0;
    SaltReplay o;
    for (int k = 0; k < 3; k++) o.p[k] = o.fr[k] = 0.f;
    if (c < ncon) {
@REPLAY@
      lost = lost || o.br < 0;
      float* const q = geo + SALT_CON * c;
      q[0] = o.d;
      for (int k = 0; k < 3; k++) q[1 + k] = o.p[k];
      for (int k = 0; k < 9; k++) q[4 + k] = o.fr[k];
    }
    if (c < ncon && o.br >= 0 && !PFROZEN(pair)) {
      const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
      float p1[3], p2[3], m1[3], m2[3];  // a sphere's or a capsule's gap is that of its centre
      const float R1 = c_gtype[g1] == 1 || c_gtype[g1] == 2 ? c_gsize[3 * g1] : 0.f;
      const float R2 = c_gtype[g2] == 1 || c_gtype[g2] == 2 ? c_gsize[3 * g2] : 0.f;
      for (int k = 0; k < 3; k++) { p1[k] = o.p[k] - R1 * o.fr[k]; p2[k] = o.p[k] + R2 * o.fr[k]; }
      salt_point(s, b1, p1, o.fr, m1);
      salt_point(s, b2, p2, o.fr, m2);
      const float v = m2[0] - m1[0];
      curv = m2[1] - m1[1]; acc = m2[2] - m1[2];
      bodies = b1 | b2 << 8;
      if (o.d < 0.f) { on = salt_on(o.d, v, curv, h, &t0, &r0); off = salt_off(o.d, v, curv, curv + acc, h, &t1, &r1); }
    }
    put(on, c << 2, bodies, t0, o.p, o.fr, r0, curv, acc);
    put(off, c << 2 | 1, bodies, t1, o.p, o.fr, r1, curv, acc);
  }
#endif
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {  // the joint limits (substep_pre's rows)
    const int i = min(i0 + lane, NV - 1);
    float dmin, dmax, t0 = 0.f, t1 = 0.f, r0 = 0.f, r1 = 0.f;
    limit_dists(i, s.q[DQADR(i)], &dmin, &dmax);
    const float g = fminf(dmin, dmax), nrm[3] = {dmin < dmax ? 1.f : -1.f, 0.f, 0.f}, z[3] = {0.f, 0.f, 0.f};
    const bool row = i0 + lane < NV && c_jlim[i] != 0.f && g < 0.f;
    const bool on = row && salt_on(g, nrm[0] * s.v[i], 0.f, h, &t0, &r0);
    const bool off = row && salt_off(g, nrm[0] * s.v[i], 0.f, nrm[0] * s.adv[i], h, &t1, &r1);
    put(on, i << 2 | 2, 0, t0, z, nrm, r0, 0.f, nrm[0] * s.adv[i]);
    put(off, i << 2 | 3, 0, t1, z, nrm, r1, 0.f, nrm[0] * s.adv[i]);
  }
  lost = __any_sync(0xffffffffu, lost);
#if !SALT_CCD && MAXCON <= 32
  if (UNIFORM(n && !lost) && lane < ncon) {
    float* const q = geo + SALT_CON * lane;
    q[0] = saved.d;
    for (int k = 0; k < 3; k++) q[1 + k] = saved.p[k];
    for (int k = 0; k < 9; k++) q[4 + k] = saved.fr[k];
  }
#endif
  if (lane == 0 && n && !lost) {
    t[0] = __int_as_float(n);
    n = min(n, SALT_EVENTS);
#if SALT_SMALL
    const bool to_full = ((__float_as_uint(rec[OFF_FLAGS]) & TAPE_NONCONV) != 0u)
                         || ncon > SALT_CONS || (int)((hdr >> 8) & 1023) > SALT_ROWS;
    if (to_full) {
      unsigned* const fq = SALT_FULL_Q(queue);
      const unsigned base = atomicAdd(queue, (unsigned)n);
      for (int e = 0; e < n; e++) fq[base + e] = (unsigned)r * SALT_EVENTS + (unsigned)e;
    } else {
      unsigned* const pq = SALT_PREP_Q(queue, nw * nsub);
      pq[atomicAdd(queue + 4, 1u)] = (unsigned)r;
    }
#else
    unsigned* const fq = SALT_FULL_Q(queue);
    const unsigned base = atomicAdd(queue, (unsigned)n);
    for (int e = 0; e < n; e++) fq[base + e] = (unsigned)r * SALT_EVENTS + (unsigned)e;
#endif
  }
}

// row parameters as substep_pre's: of dof i's friction loss (kind 0) or limit (1), or a contact of pair i (2), at pos
struct SaltRow { float D, kpos, b; };
struct SaltRow0 { float D0, kpos; };
template <class S>
__device__ __forceinline__ void salt_row_imp(const S& s, int kind, int i, float mu, float& iw, const float*& sref,
                                             const float*& simp, float* fsi) {
  if (kind < 2) {
    const bool fl = kind == 0;
    iw = c_dinvw[i];
@DOF_IMPEDANCE@
  } else {
    iw = contact_invw(i, mu); sref = PSOLREF(i); simp = PSOLIMP(i);
#ifdef PW_OFF
    if (PFOOT(i)) {  // (the world's foot-pair impedance)
      if (PW_SOLREF >= 0) sref = s.pw + (PW_SOLREF >= 0 ? PW_SOLREF : 0);
      if (PW_SOLIMP >= 0) {
        for (int q = 0; q < 4; q++) fsi[q] = s.pw[(PW_SOLIMP >= 0 ? PW_SOLIMP : 0) + q];
        fsi[4] = PSOLIMP(i)[4];
        simp = fsi;
      }
    }
#endif
  }
  (void)fsi;
}
template <class S>
__device__ __noinline__ SaltRow salt_row_at(const S& s, int kind, int i, float mu, float pos) {
  const float *sref, *simp;
  float iw, fsi[5], k, imp;
  SaltRow o;
  salt_row_imp(s, kind, i, mu, iw, sref, simp, fsi);
  kbimp(sref, simp, pos, c_misc[0], &k, &o.b, &imp);
  o.D = efc_D(iw, imp);
  o.kpos = k * imp * pos;
  return o;
}
template <class S>
__device__ __noinline__ SaltRow0 salt_row_0(const S& s, int kind, int i, float mu, float pos) {
  const float *sref, *simp;
  float iw, fsi[5], k, b, imp;
  SaltRow0 o;
  salt_row_imp(s, kind, i, mu, iw, sref, simp, fsi);
  kbimp(sref, simp, 0.f, c_misc[0], &k, &b, &imp);
  o.D0 = efc_D(iw, imp);
  kbimp(sref, simp, pos, c_misc[0], &k, &b, &imp);
  o.kpos = k * imp * pos;
  return o;
}

@SMALL@
struct SaltSolve {
  Sim sim;
  float on_a[NV];
};
// one event (r, e) of the full-solve queue: runs substep_pre, then on solve first (warm-started at rec[OFF_QACC],
// skipping off solve when all event rows are inactive)
__device__ __forceinline__ void salt_solve(SaltSolve& o, int r, int e, int nsub, const float* tape, const float* ctrl,
                                           const float* fric, const float* com, int iterations, float eps,
                                           const float* contacts, float* table, int lane) {
  Sim& s = o.sim;
  const int w = r / nsub;
  const float* rec = tape + (size_t)r * REC_WORDS;
  float* const t = table + (size_t)r * SALT_TABLE_WORDS;
  const int n = min(__float_as_int(t[0]), SALT_EVENTS);
  float* const ev = t + SALT_HEAD_WORDS + SALT_WORDS * e;
  const int code = __float_as_int(ev[0]), x = code >> 2, off = code & 1;
  const bool limit = code & 2;
  // the substep's rows (k_substep's loads)
  for (int i = lane; i < NQ; i += 32) s.qpos[i] = rec[OFF_QPOS + i];
  for (int i = lane; i < NV; i += 32) { s.qvel[i] = rec[OFF_QVEL + i]; s.qacc[i] = rec[OFF_QACC + i]; }
  if (lane < 3) s.com[lane] = com[(size_t)w * COM_STRIDE + lane];
#ifdef PW_OFF
  for (int i = lane; i < NPARAM; i += 32) s.pw[i] = com[(size_t)w * COM_STRIDE + PW_OFF + i];
  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);
#endif
  load_fixtures(s, com, w, lane);
  if (lane == 0) {
    s.fric = fric[w]; s.unsupported = 0; s.oforce = nullptr;
    s.ncon = 0; s.min_nu_bits = 0x7f800000;
  }
  __syncwarp();
  const float* geo = contacts + (size_t)r * (SALT_CON * MAXCON);
  for (int c = lane; c < MAXCON; c += 32) {
    const unsigned xv = __float_as_uint(rec[OFF_CON + c]);
    if (xv == TAPE_CON_NONE) continue;
    float g[SALT_CON];
    for (int k = 0; k < SALT_CON; k++) g[k] = geo[SALT_CON * c + k];
#ifdef PMARGIN
    g[0] = RADD(g[0], PMARGIN((int)(xv & 0xFFFFu)));  // (add_contact subtracts it)
#endif
    add_contact(s, (int)(xv & 0xFFFFu), salt_slot(rec, c, xv), g[0], g + 1, g + 4);
  }
  __syncwarp();
  substep_pre<2>(s, ctrl + (size_t)w * NU, lane, nullptr);  // (it sorts the contacts: the tape's order)
  __syncwarp();
  const auto rows_of = [&](int i, int c) {  // row i is of the event's contact or limit
    return s.efc_a[i] == c >> 2 && (c & 2 ? s.efc_kind[i] == 1 : s.efc_kind[i] >= 2);
  };
  // zero other events' rows in crossing order
#pragma unroll 1
  for (int j = 0; j < n; j++) {
    const float* v = t + SALT_HEAD_WORDS + SALT_WORDS * j;
    const int cj = __float_as_int(v[0]);
    const float dt = off ? v[2] - ev[2] : ev[2] - v[2];  // (v[2]: the time since the crossing)
    if (UNIFORM(j == e || (cj & 1) != off || dt < 0.f || (dt == 0.f && j > e))) continue;
    for (int i = lane; i < s.nefc; i += 32)
      if (rows_of(i, cj)) s.efc_D[i] = 0.f;
    __syncwarp();
  }
  float dmin = 0.f, dmax = 0.f;
  if (limit) limit_dists(x, rec[OFF_QPOS + DQADR(x)], &dmin, &dmax);
  const SaltRow0 at = limit ? salt_row_0(s, 1, x, 0.f, fminf(dmin, dmax))
                            : salt_row_0(s, 2, s.con_pair[x], s.con_mu[x], s.con_dist[x]);
  for (int i = lane; i < s.nefc; i += 32)
    if (rows_of(i, code)) { s.efc_D[i] = at.D0; s.efc_aref[i] += at.kpos; }
  __syncwarp();
  int niter = 0;
  substep_post(s, iterations, lane, &niter, nullptr);  // on solve first (warm-started at rec[OFF_QACC])
  niter = __shfl_sync(0xffffffffu, niter, 0);
  bool active = false;
  for (int i = lane; i < s.nefc; i += 32)
    if (rows_of(i, code) && s.efc_jar[i] < 0.f) active = true;
  if (UNIFORM(niter < iterations && !__any_sync(0xffffffffu, active))) {
    for (int i = lane; i < NV; i += 32) ev[SALT_GAIN + i] = 0.f;
    __syncwarp();
    return;
  }
  for (int i = lane; i < NV; i += 32) o.on_a[i] = s.tmp[i];
  for (int i = lane; i < s.nefc; i += 32)
    if (rows_of(i, code)) s.efc_D[i] = 0.f;
  __syncwarp();
  substep_post(s, iterations, lane, nullptr, nullptr);  // off solve second (warm-started at a_on)
  const float* const before = off ? o.on_a : s.tmp;
  float acc = 0.f;  // of the gap before the crossing, but for ev[10]
  if (limit) {
    if ((x & 31) == lane) acc = ev[6] * before[x];
  } else if (x < s.ncon)
    for (int k = lane; k < s.con_nd[x]; k += 32) acc += s.con_J[x][0][k] * before[s.con_dof[x][k]];
  acc = warp_sum(acc) + ev[10];
  const float v = fabsf(ev[9]), bound = 0.5f * (v + sqrtf(v * v + 2.f * fabsf(acc) * eps));
  const float gain = bound > 0.f ? -1.f / (c_misc[0] * bound) : 0.f;
  for (int i = lane; i < NV; i += 32) ev[SALT_GAIN + i] = gain * (o.on_a[i] - s.tmp[i]);
  __syncwarp();
}
__global__ void k_salt_solve(int nsub, const float* tape, const float* ctrl, const float* fric, const float* com,
                             int iterations, float eps, const float* contacts, float* table, unsigned* queue) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  SaltSolve& o = *reinterpret_cast<SaltSolve*>(dk_smem);
  const int lane = threadIdx.x & 31;
  unsigned* const fq = SALT_FULL_Q(queue);
#pragma unroll 1
  for (;;) {  // the warp takes events until none is left
    unsigned i = lane == 0 ? atomicAdd(queue + 1, 1u) : 0u;
    i = __shfl_sync(0xffffffffu, i, 0);
    if (UNIFORM(i >= queue[0])) return;
    const unsigned item = fq[i];
    salt_solve(o, (int)(item / SALT_EVENTS), (int)(item % SALT_EVENTS), nsub, tape, ctrl, fric, com, iterations, eps,
               contacts, table, lane);
  }
}

// host: queue layout: [0]=n_full, [1]=next_full, [2]=n_small, [3]=next_small, [4]=n_prep, [5]=next_prep,
// [6]=n_ccd, [7]=next_ccd; then full_q (aliases ccd_q), small_q, prep_q.
// scratch + q_bytes holds pose_buf (during k_salt_poses -> k_salt_ccd) and prep_buf (during k_salt_prep -> k_salt_small).
static int g_ccd_warps[64], g_prep_warps[64], g_small_warps[64], g_solve_warps[64];
static size_t salt_q_bytes(int nw, int nsub) {
  const size_t records = (size_t)nw * nsub;
  size_t q_elems = records * (2 * (size_t)SALT_EVENTS + 1);
#if SALT_CCD
  const size_t ccd_elems = records * (size_t)MAXCON;
  if (ccd_elems > q_elems) q_elems = ccd_elems;
#endif
  return ((SALT_Q_HDR + q_elems) * sizeof(unsigned) + 15) & ~(size_t)15;
}
static size_t salt_bytes(int nw, int nsub) {
  const size_t records = (size_t)nw * nsub;
  size_t aux = 0;
#if SALT_CCD
  const size_t pose_bytes = records * (size_t)(7 * NGEOMC) * sizeof(float);
  if (pose_bytes > aux) aux = pose_bytes;
#endif
#if SALT_SMALL
  const size_t prep_bytes = records * sizeof(SaltPrep);
  if (prep_bytes > aux) aux = prep_bytes;
#endif
  return salt_q_bytes(nw, nsub) + aux;
}
static int salt_run(cudaStream_t st, int nw, int nsub, int iterations, float eps, const float* tape, const float* ctrl,
                    const float* fric, const float* com, float* contacts, float* table, void* scratch, float* pre) {
  const int records = nw * nsub;
  unsigned* const queue = (unsigned*)scratch;
  void* const aux = (char*)scratch + salt_q_bytes(nw, nsub);
  int dev = 0;
  cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) dev = 0;
  if (cudaError_t e = cudaMemsetAsync(queue, 0, SALT_Q_HDR * sizeof(unsigned), st)) return (int)e;
#if SALT_CCD
  float* const pose_buf = (float*)aux;
  const int cw = g_ccd_warps[dev] > 0 ? g_ccd_warps[dev] : SALT_WARPS;
  k_salt_poses<<<records, 32, 0, st>>>(nw, nsub, tape, com, table, pose_buf, queue, pre);
  k_salt_ccd<<<min((records * MAXCON + 31) / 32, cw), 32, 0, st>>>(tape, pose_buf, contacts, queue, pre);
#endif
  k_salt_find<<<records, 32, 0, st>>>(nw, nsub, tape, com, table, contacts, queue, pre);
#if SALT_SMALL
  SaltPrep* const prep_buf = (SaltPrep*)aux;
  const int pw = g_prep_warps[dev] > 0 ? g_prep_warps[dev] : SALT_WARPS;
  k_salt_prep<<<min(records, pw), 32, sizeof(SaltPrepWork), st>>>(nw, nsub, tape, fric, com, contacts, table,
                                                                  queue, prep_buf);
  const int sw = g_small_warps[dev] > 0 ? g_small_warps[dev] : SALT_WARPS;
  k_salt_small<<<min(records * SALT_EVENTS, sw), 32, sizeof(SaltSmall), st>>>(nw, nsub, tape, eps, contacts, table,
                                                                              queue, prep_buf);
#endif
  const int fw = g_solve_warps[dev] > 0 ? g_solve_warps[dev] : SALT_WARPS;
  k_salt_solve<<<min(records * SALT_EVENTS, fw), 32, sizeof(SaltSolve), st>>>(nsub, tape, ctrl, fric, com, iterations,
                                                                              eps, contacts, table, queue);
  return (int)cudaGetLastError();
}
"""

SMALL = r"""
#if SALT_SMALL
// ---------------------------------------------------------------- the events' solves in the space of the rows they change
// The taped solution a* has the Hessian H = M + J' D J of its quadratic rows, factored on the tape. With the rows S changed
// (the event's: at g = 0 or gone; those of other events: gone) and every other row on its piece of the cost, the solution
// is a* + H^-1 J_S' y with y_S the change of the rows' forces against the pieces' continuation: |S| unknowns. Rows outside
// S that leave their piece join it, so the result is the full solve's.
// The warps' state is in shared memory, whose size sets how many of them run at once: its capacities are what the robots'
// records need (a record beyond them: the full solves), the contacts stay in global memory
#define SALT_Q @SALT_Q@  // the integrator's Q is not M
#define SALT_NTRI_S (SALT_SMALL * (SALT_SMALL + 1) / 2)
#define SALT_G2D (NTRI <= 300)
#define SALT_REG_NACT 16
struct alignas(16) SaltPrep {
  int r, nrow;
  float Q[NB][4], X[NB][3], z[NB][3];
  float x0[SALT_ROWS], D[SALT_ROWS];                                 // the rows: J a* - aref; efc_D
  float mu[SALT_CONS];
  unsigned short pair[SALT_CONS];
  unsigned char of[SALT_ROWS], edge[SALT_ROWS], piece[SALT_ROWS];    // dof or contact; kind|edge; row_piece at a*
  float rdiag[NV];                                                   // 1 / L_H's diagonal
  float ev_D0[SALT_EVENTS], ev_kpos[SALT_EVENTS];
};
struct SaltPrepWork {
  SaltPrep p;
  const float* geo;
  float qpos[NQ];
  float fixq[NFIX > 0 ? NFIX : 1][4], fixx[NFIX > 0 ? NFIX : 1][3];
#ifdef PW_OFF
  float pw[NPARAM];
  const float* dampw;
#endif
  float x[2][NV], W[2][NB][3], V[2][NB][3];
  unsigned char state[SALT_ROWS];
};
struct SaltSmall {
  SaltPrep p;                                                        // loaded coalesced from L2-cached prep_buf
  const float* rec;                                                  // the tape record (OFF_LH, OFF_LQ, OFF_QPOS)
  const float* geo;                                                  // the record's contacts
  float Y[SALT_SMALL][NV | 1];
  union {
    struct { float x[2][NV], W[2][NB][3], V[2][NB][3]; };            // two vectors of the dofs, twin twist buffer
    float F[SALT_NTRI_S];                                            // packed workspace for nact > SALT_REG_NACT LDL^T
  };
  unsigned char state[SALT_ROWS];                                    // SALT_ROW_*
  float L[NTRI];
  float y[2][SALT_SMALL];
#if SALT_G2D
  float G[SALT_SMALL][SALT_SMALL + 1];
#else
  float G[SALT_NTRI_S];                                              // packed lower triangle of Y Y'
#endif
  unsigned char set[SALT_SMALL], use[SALT_SMALL];                    // S's rows; salt_forces' part of them
};
#define SALT_ROW_IN 1     // in S
#define SALT_ROW_EVENT 2  // the event's (in S)
#define SALT_ROW_GONE 4   // another event's

__device__ __forceinline__ float salt_G(const SaltSmall& s, int a, int b) {
#if SALT_G2D
  return s.G[b][a];
#else
  return a >= b ? s.G[TRI(a, b)] : s.G[TRI(b, a)];
#endif
}
__device__ __forceinline__ float salt_row_D(const SaltSmall& s, int R) {
  return s.p.D[R];
}

// the twists of vec into slot (0 or 1), only for bodies in mask
template <class S>
__device__ __noinline__ void salt_twists(S& s, int slot, const float* vec, SaltBodyMask mask, int lane) {
  if (lane < 3) s.W[slot][0][lane] = s.V[slot][0][lane] = 0.f;
  __syncwarp();
#pragma unroll 1
  for (int L = 1; L <= MAXD; L++) {
    bool any = false;
    for (int b = lane; b < NB; b += 32) {
      if (c_depth[b] != L || !((mask >> b) & 1u)) continue;
      any = true;
      const int p = c_parent[b], i = c_dadr[b];
      const float r[3] = {s.p.X[b][0] - s.p.X[p][0], s.p.X[b][1] - s.p.X[p][1], s.p.X[b][2] - s.p.X[p][2]};
      adj_twist(b, s.p.Q[b], s.p.z[b], r, s.W[slot][p], s.V[slot][p], vec, vec[i], s.W[slot][b], s.V[slot][b]);
    }
    __syncwarp();
    if (UNIFORM(!__any_sync(0xffffffffu, any))) break;
  }
}
// fused twists of both v0 (slot 0) and v1 (slot 1) in a single depth pass
template <class S>
__device__ __noinline__ void salt_twists2(S& s, const float* v0, const float* v1, SaltBodyMask mask, int lane) {
  if (lane < 3) s.W[0][0][lane] = s.V[0][0][lane] = s.W[1][0][lane] = s.V[1][0][lane] = 0.f;
  __syncwarp();
#pragma unroll 1
  for (int L = 1; L <= MAXD; L++) {
    bool any = false;
    for (int b = lane; b < NB; b += 32) {
      if (c_depth[b] != L || !((mask >> b) & 1u)) continue;
      any = true;
      const int p = c_parent[b], i = c_dadr[b];
      const float r[3] = {s.p.X[b][0] - s.p.X[p][0], s.p.X[b][1] - s.p.X[p][1], s.p.X[b][2] - s.p.X[p][2]};
      adj_twist(b, s.p.Q[b], s.p.z[b], r, s.W[0][p], s.V[0][p], v0, v0[i], s.W[0][b], s.V[0][b]);
      adj_twist(b, s.p.Q[b], s.p.z[b], r, s.W[1][p], s.V[1][p], v1, v1[i], s.W[1][b], s.V[1][b]);
    }
    __syncwarp();
    if (UNIFORM(!__any_sync(0xffffffffu, any))) break;
  }
}
// contact c's relative motion of twist buffer slot in its frame (con_dot)
template <class S>
__device__ __forceinline__ void salt_dot(const S& s, int slot, int c, float g[CD]) {
  const float *p = s.geo + SALT_CON * c + 1, *fr = p + 3;
  const int b1 = c_gbody[PG1(s.p.pair[c])], b2 = c_gbody[PG2(s.p.pair[c])];
  float r1[3], r2[3], f[9], u1[3], u2[3], v[3];
  for (int k = 0; k < 3; k++) { r1[k] = p[k] - s.p.X[b1][k]; r2[k] = p[k] - s.p.X[b2][k]; }
  for (int k = 0; k < 9; k++) f[k] = fr[k];
  cross(s.W[slot][b1], r1, u1);
  cross(s.W[slot][b2], r2, u2);
  for (int k = 0; k < 3; k++) v[k] = (s.V[slot][b2][k] + u2[k]) - (s.V[slot][b1][k] + u1[k]);
  for (int k = 0; k < 3; k++) g[k] = dot3(f + 3 * k, v);
#if HAS_CONDIM4
  for (int k = 0; k < 3; k++) v[k] = s.W[slot][b2][k] - s.W[slot][b1][k];
  g[3] = dot3(f, v);
#endif
}
// contact c's relative motion for both twist slots, loading global geo once
template <class S>
__device__ __forceinline__ void salt_dot2(const S& s, int c, float g0[CD], float g1[CD]) {
  const float *p = s.geo + SALT_CON * c + 1, *fr = p + 3;
  const int b1 = c_gbody[PG1(s.p.pair[c])], b2 = c_gbody[PG2(s.p.pair[c])];
  float r1[3], r2[3], f[9];
  for (int k = 0; k < 3; k++) { r1[k] = p[k] - s.p.X[b1][k]; r2[k] = p[k] - s.p.X[b2][k]; }
  for (int k = 0; k < 9; k++) f[k] = fr[k];
  for (int slot = 0; slot < 2; slot++) {
    float u1[3], u2[3], v[3];
    float* g = slot ? g1 : g0;
    cross(s.W[slot][b1], r1, u1);
    cross(s.W[slot][b2], r2, u2);
    for (int k = 0; k < 3; k++) v[k] = (s.V[slot][b2][k] + u2[k]) - (s.V[slot][b1][k] + u1[k]);
    for (int k = 0; k < 3; k++) g[k] = dot3(f + 3 * k, v);
#if HAS_CONDIM4
    for (int k = 0; k < 3; k++) v[k] = s.W[slot][b2][k] - s.W[slot][b1][k];
    g[3] = dot3(f, v);
#endif
  }
}
// J x of a contact row from its weights on con_dot (rows_jv): the normal's is 1, w that of frame row k
template <class S>
__device__ __forceinline__ float salt_weight(const S& s, int c, int edge, int* k) {
  const int t = edge >> 2;
  *k = 1;
  if ((edge & 3) == 3) return 0.f;
  const float sg = (t & 1) ? -1.f : 1.f;
#if HAS_CONDIM4
  if (t >= 4) { *k = 3; return sg * PMUS(s.p.pair[c]); }
#endif
  *k = 1 + (t >> 1);
  return sg * s.p.mu[c];
}
// row R's J at dof i
__device__ __forceinline__ float salt_J(const SaltSmall& s, int R, int i) {
  const int edge = s.p.edge[R], a = s.p.of[R];
  if ((edge & 3) < 2) return i == a ? (edge >> 2 ? 1.f : -1.f) : 0.f;
  const int b1 = c_gbody[PG1(s.p.pair[a])], b2 = c_gbody[PG2(s.p.pair[a])], b = c_dofbody[i], jt = JT_OF(b), j = i - c_dadr[b];
  const SaltBodyMask m1 = c_ancmask[b1], m2 = c_ancmask[b2];
  if (!(((m1 ^ m2) >> b) & 1u)) return 0.f;
  const float *p = s.geo + SALT_CON * a + 1, *fr = p + 3;
  int q;
  const float w = salt_weight(s, a, edge, &q);
  float d[3] = {fr[0], fr[1], fr[2]}, e[3] = {0.f, 0.f, 0.f}, J;  // the row's force and moment
  if (q == 3) for (int k = 0; k < 3; k++) e[k] = w * fr[k];
  else for (int k = 0; k < 3; k++) d[k] += w * fr[3 * q + k];
  if (jt == JFREE && j < 3) J = d[j];
  else {
    float z[3] = {s.p.z[b][0], s.p.z[b][1], s.p.z[b][2]}, u[3];
    if (jt == JFREE) {
      const float ej[3] = {j == 3 ? 1.f : 0.f, j == 4 ? 1.f : 0.f, j == 5 ? 1.f : 0.f};
      qrot(s.p.Q[b], ej, z);
    }
    if (jt == JSLIDE) J = dot3(z, d);
    else {
      const float r[3] = {p[0] - s.p.X[b][0], p[1] - s.p.X[b][1], p[2] - s.p.X[b][2]};
      cross(z, r, u);
      J = dot3(u, d) + dot3(z, e);
    }
  }
  return ((m2 >> b) & 1u) ? J : -J;
}
// normal row's J of contact c at dof i (salt_J with weight 0)
__device__ __forceinline__ float salt_J_normal(const SaltSmall& s, int c, int i) {
  const int b1 = c_gbody[PG1(s.p.pair[c])], b2 = c_gbody[PG2(s.p.pair[c])], b = c_dofbody[i], jt = JT_OF(b), j = i - c_dadr[b];
  const SaltBodyMask m1 = c_ancmask[b1], m2 = c_ancmask[b2];
  if (!(((m1 ^ m2) >> b) & 1u)) return 0.f;
  const float *p = s.geo + SALT_CON * c + 1, *fr = p + 3;
  float J;
  if (jt == JFREE && j < 3) J = fr[j];
  else {
    float z[3] = {s.p.z[b][0], s.p.z[b][1], s.p.z[b][2]}, u[3];
    if (jt == JFREE) {
      const float ej[3] = {j == 3 ? 1.f : 0.f, j == 4 ? 1.f : 0.f, j == 5 ? 1.f : 0.f};
      qrot(s.p.Q[b], ej, z);
    }
    if (jt == JSLIDE) J = dot3(z, fr);
    else {
      const float r[3] = {p[0] - s.p.X[b][0], p[1] - s.p.X[b][1], p[2] - s.p.X[b][2]};
      cross(z, r, u);
      J = dot3(u, fr);
    }
  }
  return ((m2 >> b) & 1u) ? J : -J;
}
// a row's force on a piece of its cost at x
__device__ __forceinline__ float salt_force(int piece, float x, float D, float F) {
  return piece == 1 ? -D * x : piece == 2 ? F : piece == 3 ? -F : 0.f;
}
__device__ __forceinline__ int salt_piece(int R, float x, float D, float F) {
  float ds, dd;
  return row_piece(R, x, D, F, &ds, &dd);
}
__device__ __forceinline__ float salt_floss(const SaltSmall& s, int R) { return (s.p.edge[R] & 3) == 0 ? c_floss[s.p.of[R]] : 0.f; }

// the record's poses, contacts and rows; their number, or -1 if they are not the tape's, not at its solution or too many
__device__ __noinline__ int salt_load(SaltPrepWork& s, const float* rec, const float* geo, const float* com, float fric,
                                      int w, int lane) {
  LANE_BOUND(lane);
  const unsigned below = (1u << lane) - 1u, hdr = __float_as_uint(rec[OFF_HDR]);
  const int ncon = hdr & 255;
  if (UNIFORM((__float_as_uint(rec[OFF_FLAGS]) & TAPE_NONCONV) != 0u || ncon > SALT_CONS)) return -1;
  for (int i = lane; i < NQ; i += 32) s.qpos[i] = rec[OFF_QPOS + i];
  for (int i = lane; i < NV; i += 32) { s.x[1][i] = rec[OFF_QVEL + i]; s.x[0][i] = rec[OFF_QACC + i]; }
#ifdef PW_OFF
  for (int i = lane; i < NPARAM; i += 32) s.pw[i] = com[(size_t)w * COM_STRIDE + PW_OFF + i];
  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);
#endif
  load_fixtures(s, com, w, lane);
  if (lane == 0) {
    s.geo = geo;
    s.p.Q[0][0] = 1.f; s.p.Q[0][1] = s.p.Q[0][2] = s.p.Q[0][3] = 0.f;
    for (int k = 0; k < 3; k++) s.p.X[0][k] = s.p.z[0][k] = 0.f;
  }
  __syncwarp();
  SaltBodyMask con_mask = 0;
  if (lane < ncon) {
    const int pr = __float_as_uint(rec[OFF_CON + lane]) & 0xFFFFu;
    s.p.pair[lane] = (unsigned short)pr;
    s.p.mu[lane] = PFOOT(pr) ? fric : PMU(pr);
    con_mask = c_ancmask[c_gbody[PG1(pr)]] | c_ancmask[c_gbody[PG2(pr)]];
  }
  con_mask = salt_warp_or(con_mask);
  if (UNIFORM(con_mask)) {
#pragma unroll 1
    for (int L = 1; L <= MAXD; L++) {
      bool any = false;
      for (int b = lane; b < NB; b += 32) {
        if (c_depth[b] != L || !((con_mask >> b) & 1u)) continue;
        any = true;
        const int p = c_parent[b];
        const float *Qp = s.p.Q[p], *Xp = s.p.X[p];
#if NFIX
        if (c_fixb[b] >= 0) { Qp = s.fixq[c_fixb[b]]; Xp = s.fixx[c_fixb[b]]; }  // (a fixture's moving part)
#endif
        salt_fk_pos(b, Qp, Xp, s.qpos, s.p.Q[b], s.p.X[b], s.p.z[b]);
      }
      __syncwarp();
      if (UNIFORM(!__any_sync(0xffffffffu, any))) break;
    }
  }
  float g0[CD], g1[CD];
  if (ncon) {
    salt_twists2(s, s.x[0], s.x[1], con_mask, lane);
    if (lane < ncon) salt_dot2(s, lane, g0, g1);
  }
  int n = 0;
#pragma unroll 1
  for (int kind = 0; kind < 2; kind++)  // substep_pre's order of the rows
#pragma unroll 1
    for (int i0 = 0; i0 < NV; i0 += 32) {
      const int i = min(i0 + lane, NV - 1);
      float dmin = 0.f, dmax = 0.f;
      if (kind && i0 + lane < NV && c_jlim[i] != 0.f) limit_dists(i, s.qpos[DQADR(i)], &dmin, &dmax);
      const float pos = kind ? fminf(dmin, dmax) : 0.f;
      const bool on = i0 + lane < NV && (kind ? c_jlim[i] != 0.f && pos < 0.f : c_floss[i] > 0.f);
      const unsigned all = __ballot_sync(0xffffffffu, on);
      const int R = n + __popc(all & below);
      n += __popc(all);
      if (!on || R >= SALT_ROWS) continue;
      const SaltRow o = salt_row_at(s, kind, i, 0.f, pos);
      const bool up = !kind || dmin < dmax;
      const float sg = up ? 1.f : -1.f;
      s.p.of[R] = i; s.p.edge[R] = kind | (up ? 4 : 0);
      s.p.D[R] = o.D; s.p.x0[R] = sg * s.x[0][i] + o.kpos + o.b * (sg * s.x[1][i]);
    }
  {
    const int c = lane, dim = c < ncon ? PDIM(s.p.pair[c]) : 0, nr = dim == 4 ? 6 : dim == 3 ? 4 : dim ? 1 : 0;
    const unsigned b1 = __ballot_sync(0xffffffffu, nr >= 1), b3 = __ballot_sync(0xffffffffu, nr >= 4),
                   b4 = __ballot_sync(0xffffffffu, nr >= 6);
    const int r0 = n + __popc(b1 & below) + 3 * __popc(b3 & below) + 2 * __popc(b4 & below);
    n += __popc(b1) + 3 * __popc(b3) + 2 * __popc(b4);
    if (nr) {
      const SaltRow o = salt_row_at(s, 2, s.p.pair[c], s.p.mu[c], geo[SALT_CON * c]);
      for (int t = 0; t < nr && r0 + t < SALT_ROWS; t++) {
        const int R = r0 + t, edge = (dim >= 3 ? 2 : 3) | t << 2;
        int k;
        const float w = salt_weight(s, c, edge, &k);
        s.p.of[R] = c; s.p.edge[R] = edge; s.p.D[R] = o.D;
        s.p.x0[R] = (g0[0] + w * g0[k]) + o.kpos + o.b * (g1[0] + w * g1[k]);
      }
    }
  }
  if (UNIFORM(n != (int)((hdr >> 8) & 1023) || n > SALT_ROWS)) return -1;
  __syncwarp();
  for (int R = lane; R < n; R += 32) {
    const bool quad = (__float_as_uint(rec[OFF_ZONE + (R >> 5)]) >> (R & 31)) & 1u;
    s.p.piece[R] = quad ? 1 : (s.p.edge[R] & 3) == 0 ? (s.p.x0[R] < 0.f ? 2 : 3) : 0;
  }
  __syncwarp();
  return n;
}

__global__ void k_salt_prep(int nw, int nsub, const float* tape, const float* fric, const float* com,
                            const float* contacts, float* table, unsigned* queue, SaltPrep* prep_buf) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  SaltPrepWork& s = *reinterpret_cast<SaltPrepWork*>(dk_smem);
  const int lane = threadIdx.x & 31;
  unsigned* const pq = SALT_PREP_Q(queue, nw * nsub);
#pragma unroll 1
  for (;;) {
    unsigned job = lane == 0 ? atomicAdd(queue + 5, 1u) : 0u;
    job = __shfl_sync(0xffffffffu, job, 0);
    if (UNIFORM(job >= queue[4])) return;
    const int prep_id = (int)job, r = (int)pq[job], w = r / nsub;
    const float* rec = tape + (size_t)r * REC_WORDS;
    const float* geo = contacts + (size_t)r * (SALT_CON * MAXCON);
    float* const t = table + (size_t)r * SALT_TABLE_WORDS;
    const int n = uniform_int(min(__float_as_int(t[0]), SALT_EVENTS), 5);
    const int nrow = salt_load(s, rec, geo, com, fric[w], w, lane);
    if (UNIFORM(nrow < 0)) {
      if (lane == 0) {
        unsigned* const fq = SALT_FULL_Q(queue);
        const unsigned base = atomicAdd(queue, (unsigned)n);
        for (int e = 0; e < n; e++) fq[base + e] = (unsigned)r * SALT_EVENTS + (unsigned)e;
      }
      continue;
    }
    const auto rows_of = [&](int R, int c) {
      const int kind = s.p.edge[R] & 3;
      return s.p.of[R] == c >> 2 && (c & 2 ? kind == 1 : kind >= 2);
    };
    unsigned active_mask = 0u;
#pragma unroll 1
    for (int e = 0; e < n; e++) {
      float* const ev = t + SALT_HEAD_WORDS + SALT_WORDS * e;
      const int code = __float_as_int(ev[0]), x = code >> 2, off = code & 1;
      const bool limit = code & 2;
      for (int R = lane; R < nrow; R += 32)
        s.state[R] = rows_of(R, code) ? SALT_ROW_EVENT : 0;
#pragma unroll 1
      for (int j = 0; j < n; j++) {
        const float* v = t + SALT_HEAD_WORDS + SALT_WORDS * j;
        const int cj = __float_as_int(v[0]);
        const float dt = off ? v[2] - ev[2] : ev[2] - v[2];
        if (UNIFORM(j == e || (cj & 1) != off || dt < 0.f || (dt == 0.f && j > e))) continue;
        for (int R = lane; R < nrow; R += 32)
          if (rows_of(R, cj)) s.state[R] = SALT_ROW_GONE;
      }
      __syncwarp();
      float dmin = 0.f, dmax = 0.f;
      if (limit) limit_dists(x, rec[OFF_QPOS + DQADR(x)], &dmin, &dmax);
      const SaltRow0 o = limit ? salt_row_0(s, 1, x, 0.f, fminf(dmin, dmax))
                               : salt_row_0(s, 2, s.p.pair[x], s.p.mu[x], geo[SALT_CON * x]);
      if (lane == 0) { s.p.ev_D0[e] = o.D0; s.p.ev_kpos[e] = o.kpos; }
      bool any_act = false;
      for (int R = lane; R < nrow; R += 32) {
        const int st = s.state[R];
        any_act = any_act || (((st & SALT_ROW_EVENT) || (st & SALT_ROW_GONE)) && s.p.piece[R] == 1)
                          || ((st & SALT_ROW_EVENT) && s.p.x0[R] - o.kpos < 0.f);
      }
      if (UNIFORM(!__any_sync(0xffffffffu, any_act))) {
        for (int i = lane; i < NV; i += 32) ev[SALT_GAIN + i] = 0.f;
      } else {
        active_mask |= 1u << e;
      }
    }
    if (UNIFORM(!active_mask)) continue;
    if (lane == 0) { s.p.r = r; s.p.nrow = nrow; }
    for (int i = lane; i < NV; i += 32) s.p.rdiag[i] = 1.f / rec[OFF_LH + TRI(i, i)];
    __syncwarp();
    const unsigned* src_w = reinterpret_cast<const unsigned*>(&s.p);
    unsigned* dst_w = reinterpret_cast<unsigned*>(prep_buf + prep_id);
    constexpr int NPW = (int)(sizeof(SaltPrep) / sizeof(unsigned));
    for (int i = lane; i < NPW; i += 32) dst_w[i] = src_w[i];
    __syncwarp();
    if (lane == 0) {
      unsigned* const sq = SALT_SMALL_Q(queue, nw * nsub);
      unsigned base = atomicAdd(queue + 2, (unsigned)__popc(active_mask));
      for (unsigned m = active_mask; m; m &= m - 1u)
        sq[base++] = (unsigned)prep_id * SALT_EVENTS + (unsigned)(__ffs((int)m) - 1);
    }
  }
}

// S's rows n0 .. n - 1, four at a time: Y = L^-1 J' (a lane per dof), G = Y Y' (a lane per column)
__device__ __noinline__ void salt_grow(SaltSmall& s, int n0, int n, int lane) {
  LANE_BOUND(lane);
  const int i0 = min(lane, NV - 1), i1 = min(lane + 32, NV - 1), t0 = TRI(i0, 0), t1 = TRI(i1, 0);
  const bool has1 = lane + 32 < NV;
#pragma unroll 1
  for (int r0 = n0; r0 < n; r0 += 4) {
    const int m = min(4, n - r0);
    // 4 consecutive rows of the same condim 3/4 contact satisfy J3 = J0 + J1 - J2, so y3 = y0 + y1 - y2
    const bool c3 = m == 4
                    && s.p.edge[s.set[r0]] == 2 && s.p.edge[s.set[r0 + 1]] == 6
                    && s.p.edge[s.set[r0 + 2]] == 10 && s.p.edge[s.set[r0 + 3]] == 14
                    && s.p.of[s.set[r0]] == s.p.of[s.set[r0 + 1]]
                    && s.p.of[s.set[r0]] == s.p.of[s.set[r0 + 2]]
                    && s.p.of[s.set[r0]] == s.p.of[s.set[r0 + 3]];
    const int solve_m = c3 ? 3 : m;
    float y0[4], y1[4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      y0[q] = q < solve_m && lane < NV ? salt_J(s, s.set[r0 + min(q, m - 1)], i0) : 0.f;
      y1[q] = q < solve_m && has1 ? salt_J(s, s.set[r0 + min(q, m - 1)], i1) : 0.f;
    }
    const unsigned nz_lo = __ballot_sync(0xffffffffu, lane < NV && (y0[0] != 0.f || y0[1] != 0.f || y0[2] != 0.f || y0[3] != 0.f));
    const unsigned nz_hi = NV > 32 ? __ballot_sync(0xffffffffu, has1 && (y1[0] != 0.f || y1[1] != 0.f || y1[2] != 0.f || y1[3] != 0.f)) : 0u;
    const int k_min = nz_lo ? (__ffs((int)nz_lo) - 1) : (nz_hi ? 32 + __ffs((int)nz_hi) - 1 : NV);
    if (UNIFORM(c3)) {
#pragma unroll 5
      for (int k = k_min; k < NV; k++) {
        const float d = s.p.rdiag[k], l0 = i0 > k ? s.L[t0 + k] : 0.f, l1 = has1 && i1 > k ? s.L[t1 + k] : 0.f;
#pragma unroll
        for (int q = 0; q < 3; q++) {
          const float yk = __shfl_sync(0xffffffffu, k < 32 ? y0[q] : y1[q], k & 31) * d;
          y0[q] = i0 == k ? yk : (i0 > k ? y0[q] - l0 * yk : y0[q]);
          y1[q] = i1 == k ? yk : (has1 && i1 > k ? y1[q] - l1 * yk : y1[q]);
        }
      }
      y0[3] = y0[0] + y0[1] - y0[2];
      y1[3] = y1[0] + y1[1] - y1[2];
    } else {
#pragma unroll 5
      for (int k = k_min; k < NV; k++) {  // (tri_solve_packed's first half)
        const float d = s.p.rdiag[k], l0 = i0 > k ? s.L[t0 + k] : 0.f, l1 = has1 && i1 > k ? s.L[t1 + k] : 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float yk = __shfl_sync(0xffffffffu, k < 32 ? y0[q] : y1[q], k & 31) * d;
          y0[q] = i0 == k ? yk : (i0 > k ? y0[q] - l0 * yk : y0[q]);
          y1[q] = i1 == k ? yk : (has1 && i1 > k ? y1[q] - l1 * yk : y1[q]);
        }
      }
    }
#pragma unroll
    for (int q = 0; q < 4; q++) {
      if (q < m && lane < NV) s.Y[r0 + q][i0] = y0[q];
      if (q < m && has1) s.Y[r0 + q][i1] = y1[q];
    }
    __syncwarp();
    if (lane < r0 + m) {
      float g[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 6
      for (int k = k_min; k < NV; k++) {
        const float v = s.Y[lane][k];
#pragma unroll
        for (int q = 0; q < 4; q++) g[q] += v * s.Y[r0 + min(q, m - 1)][k];
      }
#pragma unroll
      for (int q = 0; q < 4; q++)
        if (q < m && lane <= r0 + q) {
#if SALT_G2D
          s.G[r0 + q][lane] = g[q];
          s.G[lane][r0 + q] = g[q];
#else
          s.G[TRI(r0 + q, lane)] = g[q];
#endif
        }
    }
    __syncwarp();
  }
}

// the changes y of S's forces: h = 0 without the event's rows, 1 with them at g = 0 (D0, and kpos less in x): the
// minimum of a convex, piecewise quadratic function by Newton steps, each cut at the minimum on its line if the pieces
// of its end are others. From the s.y there; writes final x1 + u + du into *x_out; false: not found
__device__ __noinline__ bool salt_forces(SaltSmall& s, int h, int n, float D0, float kpos, float* x_out, int lane) {
  LANE_BOUND(lane);
  const bool on = lane < n;
  const int R = s.set[on ? lane : 0], st = s.state[R], was = s.p.piece[R];
  const bool ev = st & SALT_ROW_EVENT;
  const float D = salt_row_D(s, R), F = salt_floss(s, R), f0 = salt_force(was, s.p.x0[R], D, F), Dw = was == 1 ? D : 0.f;
  const float D1 = (st & SALT_ROW_GONE) || (ev && h == 0) ? 0.f : ev ? D0 : D, x1 = ev ? s.p.x0[R] - kpos : s.p.x0[R];
  float* const ys = s.y[h];
  const auto piece = [&](float x) { return D1 == 0.f ? 0 : salt_piece(R, x, D1, F); };
  float y = on ? ys[lane] : 0.f, u = 0.f;
  unsigned nz = __ballot_sync(0xffffffffu, y != 0.f);
  while (nz) {
    const int c = __ffs((int)nz) - 1;
    nz &= nz - 1u;
    if (on) u += salt_G(s, lane, c) * ys[c];
  }
  __syncwarp();
#pragma unroll 1
  for (int it = 0; it < 24; it++) {
    // y + gam G y = b. Pack active rows (gam != 0) into use[0..nact-1], rest (b != 0, gam == 0) into use[nact..num-1]
    const int now = piece(x1 + u);
    const float gam = on ? (now == 1 ? D1 : 0.f) - Dw : 0.f, b = on ? salt_force(now, x1, D1, F) - f0 : 0.f;
    const unsigned act = __ballot_sync(0xffffffffu, gam != 0.f);
    const unsigned rest = __ballot_sync(0xffffffffu, b != 0.f) & ~act;
    const int nact = __popc(act), nrest = __popc(rest), num = nact + nrest;
    const unsigned below = (1u << lane) - 1u;
    const bool in = (act >> lane) & 1u, is_rest = (rest >> lane) & 1u;
    const int k_act = __popc(act & below);
    const int k_rest = nact + __popc(rest & below);
    if (in) s.use[k_act] = (unsigned char)lane;
    if (is_rest) { s.use[k_rest] = (unsigned char)lane; ys[k_rest] = b; }
    __syncwarp();
    float end = b;
    if (nact > 0) {
      if (UNIFORM(nact <= SALT_REG_NACT)) {
        const bool own = lane < nact;
        const int row_me = own ? (int)s.use[lane] : 0;
        const float gam_me = __shfl_sync(0xffffffffu, gam, row_me);
        const float b_me = __shfl_sync(0xffffffffu, b, row_me);
        const float ig = own ? 1.f / gam_me : 0.f;
        float f = own ? ig * b_me : 0.f;
        if (nrest > 0) {
          for (int c = nact; c < num; c++) {
            const float v = own ? salt_G(s, row_me, (int)s.use[c]) * ys[c] : 0.f;
            f -= v;
          }
        }
        float A[SALT_REG_NACT];
#pragma unroll
        for (int c = 0; c < SALT_REG_NACT; c++) {
          if (c >= nact) { A[c] = 0.f; continue; }
          const float g = own && c <= lane ? salt_G(s, row_me, (int)s.use[c]) : 0.f;
          A[c] = own && c <= lane ? (c == lane ? g + ig : g) : 0.f;
        }
        float r_val = 0.f;
#pragma unroll
        for (int p = 0; p < SALT_REG_NACT; p++) {
          if (p >= nact) break;
          const float ap = A[p];
          const float q = 1.f / __shfl_sync(0xffffffffu, ap, p);
          const float fp = __shfl_sync(0xffffffffu, f, p);
          const bool later = own && lane > p;
          const float l = later ? ap * q : 0.f;
          if (own && lane == p) r_val = q;
          if (later) f -= l * fp;
#pragma unroll
          for (int c = p + 1; c < SALT_REG_NACT; c++) {
            if (c >= nact) break;
            const float acp = __shfl_sync(0xffffffffu, ap, c);
            if (own && lane >= c) A[c] -= l * acp;
          }
          if (later) A[p] = l;
        }
        float ysol = 0.f;
#pragma unroll
        for (int p = SALT_REG_NACT - 1; p >= 0; p--) {
          if (p >= nact) continue;
          float st_ = (own && lane > p) ? A[p] * ysol : 0.f;
          if constexpr (SALT_REG_NACT > 8) st_ += __shfl_xor_sync(0xffffffffu, st_, 8);
          st_ += __shfl_xor_sync(0xffffffffu, st_, 4);
          st_ += __shfl_xor_sync(0xffffffffu, st_, 2);
          st_ += __shfl_xor_sync(0xffffffffu, st_, 1);
          if (own && lane == p) ysol = f * r_val - st_;
        }
        const float y_back = __shfl_sync(0xffffffffu, ysol, in ? k_act : 0);
        end = in ? y_back : b;
      } else {
        // nact > SALT_REG_NACT: packed upper triangle s.F indexed by (row c, col k = lane), zero __syncwarp needed
        const auto fidx = [](int c, int k) { return ((c * (2 * SALT_SMALL - 1 - c)) >> 1) + k; };
        const bool own = lane < nact;
        const int row_me = own ? (int)s.use[lane] : 0;
        const float gam_me = __shfl_sync(0xffffffffu, gam, row_me);
        const float b_me = __shfl_sync(0xffffffffu, b, row_me);
        const float ig = own ? 1.f / gam_me : 0.f;
        float f = own ? ig * b_me : 0.f;
        for (int c = nact; c < num; c++) {
          const float v = own ? salt_G(s, row_me, (int)s.use[c]) * ys[c] : 0.f;
          f -= v;
        }
        for (int c = 0; c <= lane && own; c++) {
          const float g = salt_G(s, row_me, (int)s.use[c]);
          s.F[fidx(c, lane)] = c == lane ? g + ig : g;
        }
        float r_val = 0.f;
#pragma unroll 1
        for (int p = 0; p < nact; p++) {
          const int bp = (p * (2 * SALT_SMALL - 1 - p)) >> 1;
          const float ap = own && lane >= p ? s.F[bp + lane] : 0.f;
          const float q = 1.f / __shfl_sync(0xffffffffu, ap, p);
          const float fp = __shfl_sync(0xffffffffu, f, p);
          const bool later = own && lane > p;
          const float l = later ? ap * q : 0.f;
          if (own && lane == p) r_val = q;
          if (later) f -= l * fp;
          for (int c = p + 1; c < nact; c++) {
            const float acp = __shfl_sync(0xffffffffu, ap, c);
            if (own && lane >= c) s.F[fidx(c, lane)] -= l * acp;
          }
          if (later) s.F[bp + lane] = l;
        }
        float ysol = 0.f;
#pragma unroll 1
        for (int p = nact - 1; p >= 0; p--) {
          const int bp = (p * (2 * SALT_SMALL - 1 - p)) >> 1;
          const float st_ = warp_sum((own && lane > p) ? s.F[bp + lane] * ysol : 0.f);
          if (own && lane == p) ysol = f * r_val - st_;
        }
        const float y_back = __shfl_sync(0xffffffffu, ysol, in ? k_act : 0);
        end = in ? y_back : b;
      }
    }
    const float dy = end - y;
    __syncwarp();
    if (in) ys[k_act] = end;
    else if (is_rest) ys[k_rest] = end;
    __syncwarp();
    float du = 0.f;
    for (int c0 = 0; c0 < num; c0 += 4) {
      const int u0 = (int)s.use[c0], u1 = c0 + 1 < num ? (int)s.use[c0 + 1] : u0,
                u2 = c0 + 2 < num ? (int)s.use[c0 + 2] : u0, u3 = c0 + 3 < num ? (int)s.use[c0 + 3] : u0;
      const float y0 = ys[c0], y1 = c0 + 1 < num ? ys[c0 + 1] : 0.f,
                  y2 = c0 + 2 < num ? ys[c0 + 2] : 0.f, y3 = c0 + 3 < num ? ys[c0 + 3] : 0.f;
      if (on)
        du += salt_G(s, lane, u0) * y0 + salt_G(s, lane, u1) * y1 + salt_G(s, lane, u2) * y2
              + salt_G(s, lane, u3) * y3;
    }
    du = on ? du - u : 0.f;
    const float x = x1 + u + du;
    if (__any_sync(0xffffffffu, !(fabsf(du) < 1e30f))) return false;
    // (a piece that differs by the forces' rounding only is the same)
    const int z1 = piece(x);
    const float f_x = salt_force(z1, x, D1, F);
    const float scale = 1e-6f * warp_sum(fabsf(end));
    __syncwarp();
    if (__all_sync(0xffffffffu, !on || fabsf(salt_force(now, x, D1, F) - f_x) <= scale)) {
      if (on) ys[lane] = end;
      *x_out = x;
      __syncwarp();
      return true;
    }
    float t = 1.f, lo = 0.f, hi = 1.f;
#pragma unroll 1
    for (int i = 0; i < 10; i++) {  // the slope along the step
      const float ut = i == 0 ? u + du : u + t * du;
      const int z = i == 0 ? z1 : piece(x1 + ut);
      const float fz = i == 0 ? f_x : salt_force(z, x1 + ut, D1, F);
      float sl = du * (y + t * dy - fz - Dw * ut + f0);
      float cv = du * (dy + ((z == 1 ? D1 : 0.f) - Dw) * du);
      for (int o_ = 16; o_ > 0; o_ >>= 1) {
        sl += __shfl_xor_sync(0xffffffffu, sl, o_);
        cv += __shfl_xor_sync(0xffffffffu, cv, o_);
      }
      if (i == 0 && sl <= 0.f) break;
      if (sl > 0.f) hi = t; else lo = t;
      const float next = t - sl / cv;
      const float t_new = next > lo && next < hi ? next : 0.5f * (lo + hi);
      const bool done_ls = (hi - lo < 1e-6f) || (sl == 0.f)
                           || (fabsf(t_new - t) < 1e-6f && fabsf(sl) <= 1e-5f * fabsf(cv));
      t = t_new;
      if (done_ls) break;
    }
    y += t * dy; u += t * du;
  }
  return false;
}

// s.x = L'^-1 Y' y for the active vectors; returns bitmask (1 for h=0 nonzero, 2 for h=1 nonzero when !same)
__device__ __noinline__ unsigned salt_change(SaltSmall& s, int n, bool same, int lane) {
  const int r0 = min(lane, NV - 1), r1 = min(lane + 32, NV - 1);
  const bool has1 = lane + 32 < NV;
  const unsigned nz0 = __ballot_sync(0xffffffffu, lane < n && s.y[0][lane] != 0.f);
  const unsigned nz1 = same ? 0u : __ballot_sync(0xffffffffu, lane < n && s.y[1][lane] != 0.f);
  unsigned both = nz0 | nz1;
  float x[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 1
  while (both) {
    const int c = __ffs((int)both) - 1;
    both &= both - 1u;
    const float a = s.Y[c][r0], b = NV > 32 ? s.Y[c][r1] : 0.f;
    const float y0 = s.y[0][c], y1 = same ? 0.f : s.y[1][c];
    x[0][0] += a * y0; x[0][1] += b * y0;
    if (!same) { x[1][0] += a * y1; x[1][1] += b * y1; }
  }
  if (UNIFORM(nz0 && nz1)) {
#pragma unroll 5
    for (int k = NV - 1; k >= 0; k--) {
      const int tk = TRI(k, 0);
      const float d = s.p.rdiag[k], l0 = r0 < k ? s.L[tk + r0] : 0.f, l1 = has1 && r1 < k ? s.L[tk + r1] : 0.f;
      for (int h = 0; h < 2; h++) {
        const float xk = __shfl_sync(0xffffffffu, k < 32 ? x[h][0] : x[h][1], k & 31) * d;
        x[h][0] = r0 == k ? xk : (r0 < k ? x[h][0] - l0 * xk : x[h][0]);
        x[h][1] = r1 == k ? xk : (has1 && r1 < k ? x[h][1] - l1 * xk : x[h][1]);
      }
    }
  } else if (UNIFORM(nz0 || nz1)) {
    const bool use0 = nz0 != 0u;
    float a0 = use0 ? x[0][0] : x[1][0];
    float a1 = use0 ? x[0][1] : x[1][1];
#pragma unroll 5
    for (int k = NV - 1; k >= 0; k--) {
      const int tk = TRI(k, 0);
      const float d = s.p.rdiag[k], l0 = r0 < k ? s.L[tk + r0] : 0.f, l1 = has1 && r1 < k ? s.L[tk + r1] : 0.f;
      const float xk = __shfl_sync(0xffffffffu, k < 32 ? a0 : a1, k & 31) * d;
      a0 = r0 == k ? xk : (r0 < k ? a0 - l0 * xk : a0);
      a1 = r1 == k ? xk : (has1 && r1 < k ? a1 - l1 * xk : a1);
    }
    if (use0) { x[0][0] = a0; x[0][1] = a1; }
    else { x[1][0] = a0; x[1][1] = a1; }
  }
  if (lane < NV) { s.x[0][r0] = x[0][0]; s.x[1][r0] = same ? x[0][0] : x[1][0]; }
  if (has1) { s.x[0][r1] = x[0][1]; s.x[1][r1] = same ? x[0][1] : x[1][1]; }
  __syncwarp();
  return (nz0 ? 1u : 0u) | (nz1 ? 2u : 0u);
}

#if SALT_Q
// s.x to the changes of the integrator's a_adv = Q^-1 M a = a - Q^-1 (Q - M) a (both RHS in one LQ pass from smem)
__device__ __noinline__ void salt_advance(SaltSmall& s, int lane) {
  const float h = c_misc[0];
  (void)h;
  const int r0 = min(lane, NV - 1), r1 = min(lane + 32, NV - 1);
  const bool has1 = lane + 32 < NV;
  const int t0 = TRI(r0, 0), t1 = TRI(r1, 0);
  const float* const LQ = s.rec + OFF_LQ;
  for (int i = lane; i < NTRI; i += 32) s.L[i] = LQ[i];
  __syncwarp();
  for (int i = lane; i < NV; i += 32) s.p.rdiag[i] = 1.f / s.L[TRI(i, i)];
  __syncwarp();
  float w0 = 0.f, w1 = 0.f;
  if (lane < NV) {
    const int i = r0;
    float w = 0.f;
@ADVANCE@
    w0 = w;
  }
  if (has1) {
    const int i = r1;
    float w = 0.f;
@ADVANCE@
    w1 = w;
  }
  float y0[2], y1[2];
  for (int h_ = 0; h_ < 2; h_++) {
    y0[h_] = lane < NV ? w0 * s.x[h_][r0] : 0.f;
    y1[h_] = has1 ? w1 * s.x[h_][r1] : 0.f;
  }
#pragma unroll 5
  for (int k = 0; k < NV; k++) {
    const float d = s.p.rdiag[k], l0 = r0 > k ? s.L[t0 + k] : 0.f, l1 = has1 && r1 > k ? s.L[t1 + k] : 0.f;
    for (int h_ = 0; h_ < 2; h_++) {
      const float yk = __shfl_sync(0xffffffffu, k < 32 ? y0[h_] : y1[h_], k & 31) * d;
      y0[h_] = r0 == k ? yk : (r0 > k ? y0[h_] - l0 * yk : y0[h_]);
      y1[h_] = r1 == k ? yk : (has1 && r1 > k ? y1[h_] - l1 * yk : y1[h_]);
    }
  }
#pragma unroll 5
  for (int k = NV - 1; k >= 0; k--) {
    const int tk = TRI(k, 0);
    const float d = s.p.rdiag[k], l0 = r0 < k ? s.L[tk + r0] : 0.f, l1 = has1 && r1 < k ? s.L[tk + r1] : 0.f;
    for (int h_ = 0; h_ < 2; h_++) {
      const float xk = __shfl_sync(0xffffffffu, k < 32 ? y0[h_] : y1[h_], k & 31) * d;
      y0[h_] = r0 == k ? xk : (r0 < k ? y0[h_] - l0 * xk : y0[h_]);
      y1[h_] = r1 == k ? xk : (has1 && r1 < k ? y1[h_] - l1 * xk : y1[h_]);
    }
  }
  for (int h_ = 0; h_ < 2; h_++) {
    if (lane < NV) s.x[h_][r0] -= y0[h_];
    if (has1) s.x[h_][r1] -= y1[h_];
  }
  __syncwarp();
}
#endif

// event e of the record's table t: true and its da / dg in the table, or false if its rows are too many for S or no
// solution is found. One active event per job (early1 already filtered in k_salt_prep).
__device__ __noinline__ bool salt_event(SaltSmall& s, float* t, int e, int n, int nrow, int ncon, float eps, int lane) {
  LANE_BOUND(lane);
  const unsigned below = (1u << lane) - 1u;
  float* const ev = t + SALT_HEAD_WORDS + SALT_WORDS * e;
  const int code = __float_as_int(ev[0]), x = code >> 2, off = code & 1;
  const bool limit = code & 2;
  const auto rows_of = [&](int R, int c) {
    const int kind = s.p.edge[R] & 3;
    return s.p.of[R] == c >> 2 && (c & 2 ? kind == 1 : kind >= 2);
  };
  for (int R = lane; R < nrow; R += 32)
    s.state[R] = rows_of(R, code) ? SALT_ROW_EVENT : 0;
#pragma unroll 1
  for (int j = 0; j < n; j++) {  // the other events' rows that are gone (salt_solve)
    const float* v = t + SALT_HEAD_WORDS + SALT_WORDS * j;
    const int cj = __float_as_int(v[0]);
    const float dt = off ? v[2] - ev[2] : ev[2] - v[2];
    if (UNIFORM(j == e || (cj & 1) != off || dt < 0.f || (dt == 0.f && j > e))) continue;
    for (int R = lane; R < nrow; R += 32)
      if (rows_of(R, cj)) s.state[R] = SALT_ROW_GONE;
  }
  __syncwarp();
  const float ev_D0 = s.p.ev_D0[e], ev_kpos = s.p.ev_kpos[e];
  int size = 0, done = 0;
  const auto join = [&](bool is, int R) {  // the lanes' rows into S
    const unsigned all = __ballot_sync(0xffffffffu, is);
    const int at = size + __popc(all & below);
    size += __popc(all);
    if (is && at < SALT_SMALL) { s.set[at] = R; s.state[R] |= SALT_ROW_IN; s.y[0][at] = s.y[1][at] = 0.f; }
  };
#pragma unroll 1
  for (int R0 = 0; R0 < nrow; R0 += 32) {
    const int R = min(R0 + lane, nrow - 1);
    const int st = s.state[R];
    join(R0 + lane < nrow && ((st & SALT_ROW_EVENT) || ((st & SALT_ROW_GONE) && s.p.piece[R] == 1)), R);
  }
  bool same = false, first_h1 = true;
#pragma unroll 1
  for (;;) {
    if (size > SALT_SMALL) return false;
    __syncwarp();
    salt_grow(s, done, size, lane);
    done = size;
    float x0_out = 0.f, x1_out = 0.f;
    if (!salt_forces(s, 0, size, ev_D0, ev_kpos, &x0_out, lane)) return false;
    // Exact early exit 2: if all event rows are inactive at h=0 solution, h=1 solution equals h=0
    const bool ev_act = lane < size && (s.state[s.set[lane]] & SALT_ROW_EVENT) && x0_out < 0.f;
    same = !__any_sync(0xffffffffu, ev_act);
    if (UNIFORM(same)) {
      if (lane < size) s.y[1][lane] = s.y[0][lane];
      __syncwarp();
    } else {
      if (first_h1) {  // warm-start non-event/gone rows of h=1 from h=0
        if (lane < size) s.y[1][lane] = (s.state[s.set[lane]] & SALT_ROW_EVENT) ? 0.f : s.y[0][lane];
        __syncwarp();
        first_h1 = false;
      }
      if (!salt_forces(s, 1, size, ev_D0, ev_kpos, &x1_out, lane)) return false;
    }
    const unsigned nz_mask = salt_change(s, size, same, lane);
    // Find which contacts actually have rows outside S (avoid twists/dots when none or for unrelated bodies)
    SaltBodyMask need_b = 0;
    unsigned need_c = 0u;
    for (int R = lane; R < nrow; R += 32) {
      if ((s.p.edge[R] & 3) >= 2 && !(s.state[R] & (SALT_ROW_IN | SALT_ROW_GONE))) {
        const int c = s.p.of[R];
        need_c |= 1u << c;
        need_b |= c_ancmask[c_gbody[PG1(s.p.pair[c])]] | c_ancmask[c_gbody[PG2(s.p.pair[c])]];
      }
    }
    for (int off_ = 16; off_ > 0; off_ >>= 1) need_c |= __shfl_xor_sync(0xffffffffu, need_c, off_);
    need_b = salt_warp_or(need_b);
    float g[2][CD];
    for (int h = 0; h < 2; h++)
      for (int k = 0; k < CD; k++) g[h][k] = 0.f;
    if (UNIFORM(need_b)) {
      if (UNIFORM(!same && nz_mask == 3u)) {
        salt_twists2(s, s.x[0], s.x[1], need_b, lane);
        if (lane < ncon && ((need_c >> lane) & 1u)) salt_dot2(s, lane, g[0], g[1]);
      } else {
        if (UNIFORM(nz_mask & 1u)) {
          salt_twists(s, 0, s.x[0], need_b, lane);
          if (lane < ncon && ((need_c >> lane) & 1u)) salt_dot(s, 0, lane, g[0]);
        }
        if (same) {
          for (int k = 0; k < CD; k++) g[1][k] = g[0][k];
        } else if (UNIFORM(nz_mask & 2u)) {
          salt_twists(s, 1, s.x[1], need_b, lane);
          if (lane < ncon && ((need_c >> lane) & 1u)) salt_dot(s, 1, lane, g[1]);
        }
      }
    }
#pragma unroll 1
    for (int R0 = 0; R0 < nrow; R0 += 32) {
      const int R = min(R0 + lane, nrow - 1), edge = s.p.edge[R], a = s.p.of[R], st = s.state[R], was = s.p.piece[R];
      const bool check = R0 + lane < nrow && !(st & (SALT_ROW_IN | SALT_ROW_GONE));
      const bool con = (edge & 3) >= 2;
      const float F = salt_floss(s, R), D = salt_row_D(s, R), x0 = s.p.x0[R];
      int k;
      const float w = con ? salt_weight(s, a, edge, &k) : 0.f, sg = edge >> 2 ? 1.f : -1.f;
      bool out = false;
      for (int h = 0; h < 2; h++) {
        if (h == 1 && same) break;
        if (!(nz_mask & (1u << h))) continue;
        float d[CD];
        for (int q = 0; q < CD; q++) d[q] = __shfl_sync(0xffffffffu, g[h][q], a & 31);
        if (check) {
          const float j = !con ? sg * s.x[h][a] : d[0] + w * (k == 1 ? d[1] : k == 2 ? d[2] : d[CD - 1]);
          out = out || salt_piece(R, x0 + j, D, F) != was;
        }
      }
      join(check && out, R);
    }
    if (UNIFORM(size == done)) break;
  }
  if (UNIFORM(same)) {
    for (int i = lane; i < NV; i += 32) ev[SALT_GAIN + i] = 0.f;
    __syncwarp();
    return true;
  }
#if SALT_Q
  salt_advance(s, lane);
#endif
  const int before = off ? 1 : 0;
  float ja = 0.f;
  if (!limit) {
    for (int i = lane; i < NV; i += 32) ja += salt_J_normal(s, x, i) * s.x[before][i];
  }
  const float acc = ev[10] + ev[11] + (limit ? ev[6] * s.x[before][x] : warp_sum(ja));
  const float v = fabsf(ev[9]), bound = 0.5f * (v + sqrtf(v * v + 2.f * fabsf(acc) * eps));
  const float gain = bound > 0.f ? -1.f / (c_misc[0] * bound) : 0.f;
  for (int i = lane; i < NV; i += 32) ev[SALT_GAIN + i] = gain * (s.x[1][i] - s.x[0][i]);
  __syncwarp();
  return true;
}
__global__ void k_salt_small(int nw, int nsub, const float* tape, float eps, const float* contacts, float* table,
                             unsigned* queue, const SaltPrep* prep_buf) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  SaltSmall& s = *reinterpret_cast<SaltSmall*>(dk_smem);
  const int lane = threadIdx.x & 31;
  unsigned* const sq = SALT_SMALL_Q(queue, nw * nsub);
  constexpr int NPW = (int)(sizeof(SaltPrep) / sizeof(unsigned));
#pragma unroll 1
  for (;;) {  // the warp takes active events until none is left
    unsigned job = lane == 0 ? atomicAdd(queue + 3, 1u) : 0u;
    job = __shfl_sync(0xffffffffu, job, 0);
    if (UNIFORM(job >= queue[2])) return;
    const unsigned item = sq[job];
    const int prep_id = (int)(item / SALT_EVENTS), e = (int)(item % SALT_EVENTS);
    const unsigned* src_w = reinterpret_cast<const unsigned*>(prep_buf + prep_id);
    unsigned* dst_w = reinterpret_cast<unsigned*>(&s.p);
    for (int i = lane; i < NPW; i += 32) dst_w[i] = src_w[i];
    __syncwarp();
    const int r = s.p.r, nrow = s.p.nrow;
    const float* rec = tape + (size_t)r * REC_WORDS;
    if (lane == 0) { s.rec = rec; s.geo = contacts + (size_t)r * (SALT_CON * MAXCON); }
    for (int i = lane; i < NTRI; i += 32) s.L[i] = rec[OFF_LH + i];
    __syncwarp();
    float* const t = table + (size_t)r * SALT_TABLE_WORDS;
    const int n = uniform_int(min(__float_as_int(t[0]), SALT_EVENTS), 5), ncon = __float_as_uint(rec[OFF_HDR]) & 255;
    const bool done = salt_event(s, t, e, n, nrow, ncon, eps, lane);
    if (!done && lane == 0) SALT_FULL_Q(queue)[atomicAdd(queue, 1u)] = (unsigned)r * SALT_EVENTS + (unsigned)e;
  }
}
#endif
"""

UNIT = r"""
#include <cuda_runtime.h>
namespace {
@ENGINE@
}  // namespace
extern "C" int salt_contact_words() { return SALT_CON * MAXCON; }
extern "C" size_t salt_scratch_bytes(int nw, int nsub) { return salt_bytes(nw, nsub); }
extern "C" int salt_upload(const float* p, cudaStream_t st) {
@LOAD_CONSTS@
#if SALT_SMALL
  if (cudaError_t e = cudaFuncSetAttribute(k_salt_prep, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           (int)sizeof(SaltPrepWork))) return (int)e;
  if (cudaError_t e = cudaFuncSetAttribute(k_salt_small, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           (int)sizeof(SaltSmall))) return (int)e;
#endif
  if (cudaError_t e = cudaFuncSetAttribute(k_salt_solve, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           (int)sizeof(SaltSolve))) return (int)e;
  int dev = -1, sm = 0, bc = 0, bp = 0, bs = 0, bf = 0;
  if (cudaError_t e = cudaGetDevice(&dev)) return (int)e;
  if (dev >= 0 && dev < 64) {
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
#if SALT_CCD
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bc, k_salt_ccd, 32, 0);
#endif
#if SALT_SMALL
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bp, k_salt_prep, 32, sizeof(SaltPrepWork));
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bs, k_salt_small, 32, sizeof(SaltSmall));
#endif
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bf, k_salt_solve, 32, sizeof(SaltSolve));
    g_ccd_warps[dev] = max(1, min(SALT_WARPS, sm * bc));
    g_prep_warps[dev] = max(1, min(SALT_WARPS, sm * bp));
    g_small_warps[dev] = max(1, min(SALT_WARPS, sm * bs));
    g_solve_warps[dev] = max(1, min(SALT_WARPS, sm * bf));
  }
  return (int)cudaGetLastError();
}
extern "C" int salt_launch(cudaStream_t st, int nw, int nsub, int iterations, float eps, const float* tape,
                           const float* ctrl, const float* fric, const float* com, float* contacts, float* table,
                           void* scratch, float* pre) {
  return salt_run(st, nw, nsub, iterations, eps, tape, ctrl, fric, com, contacts, table, scratch, pre);
}
"""

# ---------------------------------------------------------------- the adjoint's part
DEVICE = r"""
// the events t (forest_engine.saltation) that switch rows off in the substep, at the cotangents of its output, before
// adj_integrator: qbar += J' (h da / dg)' vbar, with the gaps' J at the substep's poses. s.ny: free here
__device__ __noinline__ void adj_salt_off(Adj& s, const float* t, int lane) {
  LANE_BOUND(lane);
  const int n = uniform_int(min(__float_as_int(t[0]), SALT_EVENTS), 5);
  const float h = c_misc[0];
  float g[SOFT_NH];
#pragma unroll
  for (int k = 0; k < SOFT_NH; k++) g[k] = 0.f;
  bool any = false;
#pragma unroll 1
  for (int e = 0; e < n; e++) {
    const float* ev = t + SALT_HEAD_WORDS + SALT_WORDS * e;
    const int code = __float_as_int(ev[0]);
    if (UNIFORM(!(code & 1))) continue;
    any = true;
    float sigma = 0.f;
    for (int i = lane; i < NV; i += 32) sigma += ev[SALT_GAIN + i] * s.vbar[i];
    sigma = h * warp_sum(sigma);
    const int bs = __float_as_int(ev[1]);
    const BodyMask m1 = c_ancmask[bs & 255], m2 = c_ancmask[bs >> 8];
#pragma unroll
    for (int k = 0; k < SOFT_NH; k++) {
      const int i = lane + 32 * k;
      if (i >= NV) continue;
      if (code & 2) {
        if (i == code >> 2) g[k] += sigma * ev[6];
        continue;
      }
      const int b = c_dofbody[i], jt = JT_OF(b), j = i - c_dadr[b];
      if (!(((m1 ^ m2) >> b) & 1u)) continue;
      float J;
      if (jt == JFREE && j < 3) J = ev[6 + j];
      else {
        const float ej[3] = {j == 3 ? 1.f : 0.f, j == 4 ? 1.f : 0.f, j == 5 ? 1.f : 0.f};
        float z[3], u[3];
        qrot(s.Q[b], jt == JFREE ? ej : c_axis + 3 * b, z);
        if (jt != JSLIDE) {
          const float d[3] = {ev[3] - s.X[b][0], ev[4] - s.X[b][1], ev[5] - s.X[b][2]};
          cross(z, d, u);
          for (int q = 0; q < 3; q++) z[q] = u[q];
        }
        J = z[0] * ev[6] + z[1] * ev[7] + z[2] * ev[8];
      }
      g[k] += ((m2 >> b) & 1u) ? sigma * J : -sigma * J;
    }
  }
  if (UNIFORM(!any)) return;
#pragma unroll
  for (int k = 0; k < SOFT_NH; k++)
    if (lane + 32 * k < NV) s.ny[lane + 32 * k] = g[k];
  __syncwarp();
  for (int i = lane; i < NV; i += 32)
    if (JT_OF(c_dofbody[i]) != JFREE) s.qbar[DQADR(i)] += s.ny[i];
  for (int b = lane; b < NB; b += 32) {  // (adj_compose's, at the output's quaternion)
    if (b == 0 || JT_OF(b) != JFREE) continue;
    const int qa = c_qadr[b], d0 = c_dadr[b];
    float q[7], v[6], u[4];
    for (int k = 0; k < 7; k++) q[k] = s.q[qa + k];
    for (int k = 0; k < 6; k++) v[k] = s.v[d0 + k] + h * s.aadv[d0 + k];
    integrate_root(q, v, h);
    const float l[4] = {0.f, s.ny[d0 + 3], s.ny[d0 + 4], s.ny[d0 + 5]};
    qmul(q + 3, l, u);
    for (int k = 0; k < 3; k++) s.qbar[qa + k] += s.ny[d0 + k];
    for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] += 2.f * u[k];
  }
  __syncwarp();
}
// the gaps' cotangents s.salt_g = (da / dg)' abar of the events that switched rows on (not the others'), after
// adj_integrator; returns the events' number
__device__ __noinline__ int adj_salt_load(Adj& s, const float* t, int lane) {
  LANE_BOUND(lane);
  const int n = uniform_int(min(__float_as_int(t[0]), SALT_EVENTS), 5);
#pragma unroll 1
  for (int e = 0; e < n; e++) {
    const float* ev = t + SALT_HEAD_WORDS + SALT_WORDS * e;
    float g = 0.f;
    if (UNIFORM(__float_as_int(ev[0]) & 1)) continue;
    for (int i = lane; i < NV; i += 32) g += ev[SALT_GAIN + i] * s.abar[i];
    g = warp_sum(g);
    if (lane == 0) s.salt_g[e] = g;
  }
  __syncwarp();
  return n;
}
// and these cotangents as the contacts' (adj_contacts) and the limits' (adj_limits), after adj_tree_down
__device__ __noinline__ void adj_salt_add(Adj& s, const float* t, int n, int lane) {
  LANE_BOUND(lane);
#pragma unroll 1
  for (int e = 0; e < n; e++) {
    const float* ev = t + SALT_HEAD_WORDS + SALT_WORDS * e;
    const int code = __float_as_int(ev[0]);
    if (UNIFORM(code & 1)) continue;
    const int i = code >> 2, b1 = __float_as_int(ev[1]) & 255, b2 = __float_as_int(ev[1]) >> 8;
    if (code & 2) {
      if ((i & 31) == lane) s.Pq[i] -= ev[6] * s.salt_g[e];
      continue;
    }
    float f[12];
    soft_distance_vjp(s, b1, b2, ev + 3, ev + 6, -s.salt_g[e], f);
#pragma unroll 1
    for (int g = b1 ? 0 : 1; g < 2; g++) {  // (the world takes none)
      const int b = g ? b2 : b1;
      if ((b & 31) != lane) continue;
      for (int k = 0; k < 3; k++) { s.fb[b][k] += f[6 * g + k]; s.tb[b][k] += f[6 * g + 3 + k]; }
    }
    __syncwarp();  // (two events of one body)
  }
  __syncwarp();
}

"""
SUBSTEP_HEAD = "__device__ void adj_substep(Adj& s, const float* rec, int lane, float* dbg, const float* ctrl) {\n"
EDITS = (
    ("  int npre;\n", "  int npre;\n  const float* salt;  // the substep's events (forest_engine.saltation), or null\n"
     "  float salt_g[SALT_EVENTS];\n"),
    ("  adj_integrator(s, lane);  // A1\n  APROF(APROF_INTEGRATOR);\n",
     "  const bool salt = UNIFORM(s.salt && __float_as_int(s.salt[0]) > 0);  // (saltation)\n"
     "  if (salt) adj_salt_off(s, s.salt, lane);\n"
     "  adj_integrator(s, lane);  // A1\n  APROF(APROF_INTEGRATOR);\n"
     "  const int nsalt = salt ? adj_salt_load(s, s.salt, lane) : 0;\n"),
    ("  adj_tree_down(s, s.lam, s.ny, lane);  // A3 (channel 2, twists), A4\n",
     "  adj_tree_down(s, s.lam, s.ny, lane);  // A3 (channel 2, twists), A4\n"
     "  if (UNIFORM(nsalt > 0)) adj_salt_add(s, s.salt, nsalt, lane);  // (saltation)\n"),
    ("\n                          int only, float* clip, float* gsoft) {\n",
     "\n                          int only, float* clip, float* gsoft, const float* salt) {\n"),
    ("    if (lane == 0) {  // (soft_adjoint: pre holds a table per tape record)\n",
     "    if (lane == 0) {  // (soft_adjoint: pre holds a table per tape record)\n"
     "      s.salt = salt ? salt + r * SALT_TABLE_WORDS : nullptr;  // (saltation: as pre)\n"
     "      if (s.salt && __float_as_int(s.salt[0]) > SALT_EVENTS) s.flags |= ADJ_ROWS_SKIPPED;\n"),
    ("                           int only, float* clip, float* gsoft) {\n",
     "                           int only, float* clip, float* gsoft, const float* salt) {\n"),
    ("soft, stop_grad, pre, only, clip, gsoft);", "soft, stop_grad, pre, only, clip, gsoft, salt);"),
)


def apply(unit, nv):
    """soft_adjoint.apply's unit with the events' terms; its <unit>_adjoint then also takes their table (last; null: none)."""
    struct = soft_adjoint.STRUCT_ANCHOR
    return soft_adjoint._edit(unit, ((struct, _defines(nv) + struct), (SUBSTEP_HEAD, DEVICE + SUBSTEP_HEAD), *EDITS))


def _advance(engine):
    """The engine's lines that add the diagonal of Q - M at dof i to w (its integrators: a_adv = Q^-1 M a), "" for Q = M."""
    text = soft_adjoint._find(r"  for \(int i = lane; i < NV; i \+= 32\) \{  // kv off at the actuator forcerange.*?\n"
                              r"([\s\S]*?)    s\.tmp\[i\] = s\.Ma\[i\];\n  \}\n", engine, "substep_post's implicit diagonal")
    if "s.L[TRI(i, i)] += " not in text:
        return ""
    return (text.replace("s.L[TRI(i, i)] += ", "w += ")
            .replace("s.kvoff[i >> 5]", "__float_as_uint(s.rec[OFF_KVOFF + (i >> 5)])")
            .replace("s.kvw[i]", "s.rec[OFF_KVW + i]"))


def unit(engine, load, nv, equalities=False, pre_faces=None):
    """The unit that finds and solves the events, on the engine text of dist_query.engine_text and its constant loader.
    equalities: the model has equality rows, which only the full solves take.
    pre_faces: optional (table_words, faces_offset, write) for sharing EPA faces with k_precontact / k_adjoint."""
    one = soft_adjoint._function(engine, "float adj_contact_one(Adj& s, int c, int pair")
    _, replay, members = soft_adjoint._share_replay(one, 0)
    replay = replay.replace("s.pre", "nullptr").replace("s.taux[c]", "__float_as_uint(rec[OFF_TAUX + c])")
    has_rec = "&o.rec" in replay
    pre_tw, pre_off, pre_write = pre_faces if (pre_faces and has_rec) else (0, 0, False)
    replay_ccd = replay
    if has_rec:
        replay_ccd = soft_adjoint._rep(replay_ccd, "    o.rec.kind = -1;\n", "")
    face_write = ""
    if pre_tw and not pre_write:
        replay = soft_adjoint._rep(
            replay,
            "    o.rec.kind = -1;\n",
            "    o.rec.kind = -1;\n    if (pre) salt_face(pre + (size_t)r * SALT_PRE_TABLE_WORDS + SALT_PRE_FACES + SALT_FACE_STRIDE * c, o.rec);\n",
        )
    elif pre_tw and pre_write:
        face_write = (
            "if (pre_rec) {\n"
            "  unsigned f1 = 0u, f2 = 0u;\n"
            "  if (o.br >= 0 && o.rec.kind == 1) {\n"
            "    bool fits = true;\n"
            "    unsigned a1 = 1u << 30, a2 = 0u;\n"
            "    for (int k = 0; k < 3; k++) {\n"
            "      const int v1 = o.rec.v1[k], v2 = o.rec.v2[k];\n"
            "      fits = fits && v1 >= 0 && v1 < 1024 && v2 >= 0 && v2 < 1024;\n"
            "      a1 |= (unsigned)v1 << 10 * k; a2 |= (unsigned)v2 << 10 * k;\n"
            "    }\n"
            "    if (fits) { f1 = a1; f2 = a2; }\n"
            "  }\n"
            "  float* const fw = pre_rec + SALT_PRE_FACES + SALT_FACE_STRIDE * c;\n"
            "  fw[0] = __uint_as_float(f1); fw[1] = __uint_as_float(f2);\n"
            "  for (int k = 0; k < 3; k++) fw[2 + k] = o.rec.c[k];\n"
            "}\n")
    replay_full = re.sub("^", "  ", replay + ("\n" + face_write if face_write else ""), flags=re.M)
    replay_ccd_full = re.sub("^", "  ", replay_ccd, flags=re.M)
    impedance = [soft_adjoint._find(rf"\b({x} = fl \? [^;]*;)", engine, f"substep_pre's {x} of the dof rows")
                 for x in ("sref", "simp")]
    advance = _advance(engine)
    small = SMALL.replace("@ADVANCE@", advance).replace("@SALT_Q@", str(int(bool(advance))))
    defines = (_defines(nv)
               + f"#define SALT_SMALL {0 if equalities else SMALL_ROWS}\n"
               + f"#define SALT_CCD {int(bool(has_rec))}\n"
               + f"#define SALT_PRE_TABLE_WORDS {pre_tw}\n#define SALT_FACE_STRIDE {soft_adjoint.FACE_WORDS}\n"
               + f"#define SALT_PRE_FACES {pre_off}\n"
               + f"#define SALT_PRE_WRITE {int(bool(pre_write))}\n")
    kernels = (KERNELS.replace("@SMALL@", small).replace("@DOF_IMPEDANCE@", "    " + " ".join(impedance))
               .replace("@DEFINES@", defines).replace("@MEMBERS@", members)
               .replace("@REPLAY_CCD@", replay_ccd_full)
               .replace("@REPLAY_SAVE@", replay_full)
               .replace("@REPLAY@", replay_full))
    return UNIT.replace("@LOAD_CONSTS@", load).replace("@ENGINE@", engine + kernels)


def check(m, terrain=None):
    """ValueError for a model or terrain build (its TerrainConfig) whose rows this module does not take."""
    if terrain is not None and (terrain.objects or terrain.terrain_material):
        raise ValueError("saltation: not with a terrain's object slots or materials")
    if m.nv > 64 or m.nbody > 64:
        raise ValueError(f"saltation: at most 64 dofs and bodies (nv {m.nv}, nbody {m.nbody})")

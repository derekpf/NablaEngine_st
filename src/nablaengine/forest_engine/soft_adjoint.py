"""Constraint cost smoothing and precontact rows of the forest engine's adjoint, both backward-only (nablaengine.soft_adjoint
is the interface).

Every row keeps the forward's hard force in the step. The adjoint differentiates softened rows at the forward's hard
acceleration a* (softjax's straight-through estimator: no other solve): with y = J a* - aref a row's softened force f(y)
takes the place of the hard one and its slope K = -df/dy that of the zone's constant D, so that

  H lambda = a* bar,   H = M + J' K J,   P = the partials of lambda' (M a* - J' f(y))

The tape has the factor of the hard H = M + J' Z D J (Z: the zone bits); adj_soft_hessian multiplies it out, adds
J' (K - Z D) J of the softened rows and factors the sum.

The softened force is that of MJX's opt.*_softness (diff-mjx mjx/_src/solver.py, MuJoCo Warp _src/constraint_adjoint.py),
softjax's c1 relu S over a band tau, the softness times a length scale held constant:
  limit rows          f = D tau S(-y / tau),  tau = limit k imp width
  friction loss rows  f = D (x - tau S((x - b) / tau) + tau S((-x - b) / tau)),  x = -y, b = loss / D,
                      tau = frictionloss b
  pyramidal contacts  minus the gradient of sum_e D tau^2 F(-y_e / tau), F' = S, over the contact's rows, tau a function
                      of their mean n: l0 (1 + S(stickslip (-n) / l0)), l0 = liftoff k imp width / (1 + S(0))
                      (liftoff 0: stickslip max(-n, 0)); a band of 0 leaves the rows hard

The precontact rows are those of the separated contacts that forest_engine.precontact finds within the precontact solimp's
width: that solimp's impedance at the separation minus the width, the pair's own solref, and the reference acceleration
-b J v (nothing of the separation, which would push the contact apart). They enter H and P as the other contacts do.
"""
import re

from nablaengine.forest_engine import adjoint, grad_clip, surrogate

ROW_WORDS = 12  # a precontact contact's words: pair, impedance position, point, normal, first tangent, unused
HEAD_WORDS = 4  # a record's words before them: the count, unused


def table_words(maxcon):
    """The words of one tape record's precontact table with room for maxcon contacts."""
    return HEAD_WORDS + ROW_WORDS * maxcon


STRUCT = r"""
// ------------------------------------------------- softened rows (nablaengine.forest_engine.soft_adjoint)
struct Softening {
  float slip, lift, limit, floss;  // MJX's opt.stickslip, liftoff, limit and frictionloss_softness
  float solimp[5];                 // opt.precontact_solimp (width 0: no precontact rows)
  int stop_grad;                   // opt.contact_stop_grad: contact points and frames held constant
};
#if NV <= 32  // the softened Hessian's solve (one call: chol_solve_reg's unrolled code does not pay)
#define SOFT_CHOL chol_solve_small
#else
#define SOFT_CHOL CHOL_SOLVE
#endif
"""
STRUCT_ANCHOR = "struct Adj {\n"

FIELDS = r"""
  Softening sf;
  const float* pre;  // the substep's precontact table (forest_engine.precontact), its count
  int npre;
  float flk[NV], lmk[NV], lmf[NV];  // the friction loss rows' slope, the limit rows' slope and -force, per dof
  float sgx[NGEOMC][3], sgq[NGEOMC][4];  // the collision geoms' poses for adj_soft_hessian
  alignas(16) float scb[CHOL_CB];  // SOFT_CHOL's scratch
""" + grad_clip.FIELD

DEVICE = r"""
#if NB > 32
typedef unsigned long long BodyMask;
#define BODY_FFS(m) __ffsll((long long)(m))
#else
typedef unsigned BodyMask;
#define BODY_FFS(m) __ffs((int)(m))
#endif
#define SOFT_EPS 1e-15f
#define SOFT_ROWS (HAS_CONDIM4 ? 6 : 4)

// softjax's c1 relu S and its slope on |x| < 5; below 0, 0, above x, 1
__device__ __forceinline__ float soft_relu(float x) {
  const float t = 0.1f * x + 0.5f;
  return x <= -5.f ? 0.f : x >= 5.f ? x : 10.f * t * t * t * (1.f - 0.5f * t);
}
__device__ __forceinline__ float soft_step(float x) {
  const float t = fminf(fmaxf(0.1f * x + 0.5f, 0.f), 1.f);
  return t * t * (3.f - 2.f * t);
}
__device__ __forceinline__ float soft_step_slope(float x) {
  const float t = fminf(fmaxf(0.1f * x + 0.5f, 0.f), 1.f);
  return 0.6f * t * (1.f - t);
}
// the length scale of a limit or contact row's band
__device__ __forceinline__ float soft_scale(float k, float imp, float width) {
  return fmaxf(k * imp * fmaxf(width, SOFT_EPS), SOFT_EPS);
}

// one contact's row parameters: D, dD (its derivative by the impedance position), the reference acceleration -b J v - g
// with gd = dg / d position, the band's length scale
struct SoftImp { float D, dD, b, g, gd, ell; };
__device__ __forceinline__ SoftImp soft_touching(int pair, float mu, float d) {
  float r[6];  // k, b, imp, dimp, D, dD
  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), r);
  return {r[4], r[5], r[1], r[0] * r[2] * d, r[0] * (r[2] + r[3] * d), soft_scale(r[0], r[2], PSOLIMP(pair)[2])};
}
__device__ __forceinline__ SoftImp soft_separated(const Softening& sf, int pair, float mu, float pos) {
  float own[6], r[6];
  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), pos, contact_invw(pair, mu), own);
  adj_row_impedance(PSOLREF(pair), sf.solimp, pos, contact_invw(pair, mu), r);
  return {r[4], r[5], own[1], 0.f, 0.f, soft_scale(own[0], r[2], sf.solimp[2])};
}

// a contact's pyramid row e: n + sm (frame row c), c = 3 the normal's angular row (condim 4); condim 1: n
__device__ __forceinline__ int soft_nrow(int dim) { return dim >= 3 ? (dim == 4 ? 6 : 4) : 1; }
__device__ __forceinline__ float soft_edge(int e, int dim, float mu, float mus) {
  return dim < 3 ? 0.f : (e & 1 ? -1.f : 1.f) * (e < 4 ? mu : mus);
}
#define SOFT_COMP(e) (1 + ((e) >> 1))

// a contact's softened rows at y: their forces f and K = -df/dy = diag(k) + al 1' + 1 al' + c 1 1'
struct SoftRows { float f[SOFT_ROWS], k[SOFT_ROWS], al[SOFT_ROWS], c; };
__device__ __forceinline__ void soft_rows(const float* y, int nr, float D, float ell, float slip, float lift,
                                          SoftRows& o) {
  float n = 0.f;
  for (int e = 0; e < nr; e++) n += y[e];
  n /= nr;
  float tau = 0.f, d1 = 0.f, d2 = 0.f;  // the band and its derivatives by n
  if (lift > 0.f) {
    const float l0 = lift * ell / 1.9375f, z = -slip * n / l0;
    tau = l0 * (1.f + soft_relu(z)); d1 = -slip * soft_step(z); d2 = slip * slip / l0 * soft_step_slope(z);
  } else if (n < 0.f) {
    tau = -slip * n; d1 = -slip;
  }
  const bool soft = tau > SOFT_EPS;
  const float a = d1 / nr;
  float gs = 0.f, hs = 0.f;
  for (int e = 0; e < nr; e++) {
    if (!soft) {
      const bool on = y[e] < 0.f;
      o.f[e] = on ? -D * y[e] : 0.f; o.k[e] = on ? D : 0.f; o.al[e] = 0.f;
      continue;
    }
    // G(u) = 2 F(u) - u S(u), the band's derivative of tau^2 F(u) over tau, and its slope
    const float u = -y[e] / tau, v = fminf(fmaxf(0.2f * u, -1.f), 1.f), v1 = v + 1.f, w = 1.f - v * v;
    const float G = v1 * v1 * v1 * ((0.9375f * v - 2.8125f) * v + 2.5f), G1 = 0.9375f * w * w;
    gs += G; hs += G - u * G1;
    o.f[e] = D * tau * soft_relu(u); o.k[e] = D * soft_step(u); o.al[e] = -a * D * G1;
  }
  if (soft)
    for (int e = 0; e < nr; e++) o.f[e] -= a * D * tau * gs;
  o.c = a * a * D * hs + d2 / (nr * nr) * D * tau * gs;
}

// contact_psi_vjp with the softened rows (its inputs and outputs; mus, O*, AW*: condim 4's). Returns whether a row
// takes part
__device__ __forceinline__ bool soft_contact_vjp(const float* Vv, const float* Va, const float* Vl, const float* Ov,
                                                 const float* Oa, const float* Ol, const float* fr, float mu, float mus,
                                                 int dim, const SoftImp& si, const Softening& sf, float* Wv, float* Wa,
                                                 float* Wl, float* AWv, float* AWa, float* AWl, float* dbar,
                                                 float* frbar) {
  const int nr = soft_nrow(dim);
  float ab[3], ob[3], yf[4], lf[4], y[SOFT_ROWS], l[SOFT_ROWS];
  for (int i = 0; i < 3; i++) { ab[i] = Va[i] + si.b * Vv[i]; ob[i] = Oa[i] + si.b * Ov[i]; }
  for (int j = 0; j < 3; j++) { yf[j] = dot3(fr + 3 * j, ab); lf[j] = dot3(fr + 3 * j, Vl); }
  yf[3] = dot3(fr, ob); lf[3] = dot3(fr, Ol);
  for (int e = 0; e < nr; e++) {
    const float sm = soft_edge(e, dim, mu, mus);
    y[e] = yf[0] + sm * yf[SOFT_COMP(e)] + si.g; l[e] = lf[0] + sm * lf[SOFT_COMP(e)];
  }
  SoftRows o;
  soft_rows(y, nr, si.D, si.ell, sf.slip, sf.lift, o);
  bool any = false;
  float ls = 0.f, as = 0.f;
  for (int e = 0; e < nr; e++) { any = any || o.k[e] > 0.f; ls += l[e]; as += o.al[e] * l[e]; }
  float cl[4] = {0.f, 0.f, 0.f, 0.f}, ca[4] = {0.f, 0.f, 0.f, 0.f}, db = 0.f;  // frame components of W_lam, W_a
  for (int e = 0; e < nr; e++) {
    const float sm = soft_edge(e, dim, mu, mus), kl = o.k[e] * l[e] + o.al[e] * ls + as + o.c * ls;
    cl[0] -= o.f[e]; ca[0] += kl;
    cl[SOFT_COMP(e)] -= sm * o.f[e]; ca[SOFT_COMP(e)] += sm * kl;
    db += kl * si.gd - l[e] * o.f[e] * (si.dD / si.D);
  }
  for (int i = 0; i < 3; i++) {
    Wl[i] = cl[0] * fr[i] + cl[1] * fr[3 + i] + cl[2] * fr[6 + i];
    Wa[i] = ca[0] * fr[i] + ca[1] * fr[3 + i] + ca[2] * fr[6 + i];
    Wv[i] = si.b * Wa[i];
    AWl[i] = cl[3] * fr[i]; AWa[i] = ca[3] * fr[i]; AWv[i] = si.b * AWa[i];
    for (int j = 0; j < 3; j++) frbar[3 * j + i] = cl[j] * Vl[i] + ca[j] * ab[i];
    frbar[i] += cl[3] * Ol[i] + ca[3] * ob[i];
  }
  *dbar = db;
  return any;
}

// the relative motion V, O (linear at p, angular) of bodies b2 and b1 for the dof vector x(i)
template <class F>
__device__ __forceinline__ void soft_motion(const Adj& s, int b1, int b2, const float* p, F x, float* V, float* O) {
  for (int t = 0; t < 3; t++) V[t] = O[t] = 0.f;
  const BodyMask m1 = c_ancmask[b1], m2 = c_ancmask[b2];
  BodyMask hb = (m1 ^ m2) & ~(BodyMask)1;
#pragma unroll 1
  while (hb) {
    const int b = BODY_FFS(hb) - 1, jt = JT_OF(b), i0 = c_dadr[b];
    hb &= hb - 1;
    const float sg = (m2 >> b) & 1u ? 1.f : -1.f;
    float w[3] = {0.f, 0.f, 0.f}, r[3], u[3];  // the joint's angular velocity
    if (jt == JFREE) {
      const float wl[3] = {x(i0 + 3), x(i0 + 4), x(i0 + 5)};
      qrot(s.Q[b], wl, w);
      for (int t = 0; t < 3; t++) V[t] += sg * x(i0 + t);
    } else {
      float z[3];
      qrot(s.Q[b], c_axis + 3 * b, z);
      const float xi = x(i0);
      for (int t = 0; t < 3; t++)
        if (jt == JSLIDE) V[t] += sg * xi * z[t]; else w[t] = xi * z[t];
    }
    for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[b][t];
    cross(w, r, u);
    for (int t = 0; t < 3; t++) { V[t] += sg * u[t]; O[t] += sg * w[t]; }
  }
}

// a precontact contact's frame from its table row
__device__ __forceinline__ void soft_frame(const float* row, float* fr) {
  for (int t = 0; t < 6; t++) fr[t] = row[5 + t];
  cross(fr, fr + 3, fr + 6);
}
__device__ __forceinline__ float soft_mus(int pair) {
#if HAS_CONDIM4
  return PDIM(pair) == 4 ? PMUS(pair) : 0.f;
#else
  (void)pair;
  return 0.f;
#endif
}

// adj_contact_one for a precontact contact: cw as its cs. The point and the frame are constants, and the distance moves
// with the bodies' normal velocity at the point: the geoms' closest points share it, being on the normal through it.
// Returns the contact's bodies as adj_contacts packs them, -1 for none
__device__ __noinline__ int adj_separated_contact(const Adj& s, const float* row, float* cw) {
  const int pair = (int)__float_as_uint(row[0]), b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
  const float mu = PMU(pair), p[3] = {row[2], row[3], row[4]}, zero[3] = {0.f, 0.f, 0.f};
  const SoftImp si = soft_separated(s.sf, pair, mu, row[1]);
  float fr[9], Va[3], Oa[3], Vl[3], Ol[3], AW[9], dbar, frbar[9];
  soft_frame(row, fr);
  soft_motion(s, b1, b2, p, [&](int i) { return s.a[i] + si.b * s.v[i]; }, Va, Oa);
  soft_motion(s, b1, b2, p, [&](int i) { return s.lam[i]; }, Vl, Ol);
  if (!soft_contact_vjp(zero, Va, Vl, zero, Oa, Ol, fr, mu, soft_mus(pair), PDIM(pair), si, s.sf, cw, cw + 3, cw + 6,
                        AW, AW + 3, AW + 6, &dbar, frbar))
    return -1;
  for (int t = 0; t < 3; t++) cw[9 + t] = p[t];
  for (int g = 0; g < 2; g++) {  // the distance's cotangent as a wrench on each body, about its origin
    const float* X = s.X[g ? b2 : b1];
    float r[3], *f = cw + 12 + 6 * g;
    for (int t = 0; t < 3; t++) { f[t] = (g ? dbar : -dbar) * fr[t]; r[t] = p[t] - X[t]; }
    cross(r, f, f + 3);
  }
#if HAS_CONDIM4
  for (int t = 0; t < 9; t++) cw[24 + t] = AW[t];
#endif
  return b1 | b2 << 8;
}

// whether adj_contact_one gave the contact a weight (W_a or W_lam)
__device__ __forceinline__ bool soft_used(const float* cw) {
  bool any = false;
  for (int t = 3; t < 9; t++) any = any || cw[t] != 0.f;
  return any;
}
"""
DEVICE_ANCHOR = surrogate.PARAM_ANCHOR
DECL = (surrogate.DECL_ANCHOR,
        "__device__ __noinline__ void adj_soft_hessian(Adj& s, int lane);  // (soft_adjoint)\n" + surrogate.DECL_ANCHOR)

SOLVE = (surrogate.SOLVE,
         "  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);\n"
         "  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];\n"
         "  __syncwarp();\n"
         "  adj_soft_hessian(s, lane);  // (soft_adjoint)\n"
         "  SOFT_CHOL(s.L, s.L, s.lam, lane, s.scb);\n}\n")

HESSIAN = r"""
#define SOFT_NH ((NV + 31) / 32)
// what softening one contact adds to the Hessian, one lane per contact: cw = its point (0-2), frame (3-11) and the
// symmetric block B = sum_ee' P_e (K - Z D)_ee' P_e' on the contact's components (n, t1, t2, the normal's angular row),
// P_e = n + sm (component c_e): B_00, B_01, B_02, B_03, B_11, B_22, B_33 (12-18; the pyramid's others are 0)
__device__ __forceinline__ void soft_block(const Adj& s, int pair, const float* p, const float* fr, const SoftImp& si,
                                           unsigned zone, float* cw) {
  const int dim = PDIM(pair), nr = soft_nrow(dim);
  const float mu = PMU(pair), mus = soft_mus(pair);
  float V[3], O[3], y[SOFT_ROWS];
  soft_motion(s, c_gbody[PG1(pair)], c_gbody[PG2(pair)], p, [&](int i) { return s.a[i] + si.b * s.v[i]; }, V, O);
  const float yf[4] = {dot3(fr, V), dot3(fr + 3, V), dot3(fr + 6, V), dot3(fr, O)};
  for (int e = 0; e < nr; e++) y[e] = yf[0] + soft_edge(e, dim, mu, mus) * yf[SOFT_COMP(e)] + si.g;
  SoftRows o;
  soft_rows(y, nr, si.D, si.ell, s.sf.slip, s.sf.lift, o);
  for (int t = 0; t < 3; t++) cw[t] = p[t];
  for (int t = 0; t < 9; t++) cw[3 + t] = fr[t];
  float* B = cw + 12;
  B[0] = nr * nr * o.c;
  for (int e = 0; e < nr; e++) {  // (the rows sum to nr n: 1 al' + al 1' and 1 1' reach only B's first row)
    const int c = SOFT_COMP(e);
    const float sm = soft_edge(e, dim, mu, mus), dk = o.k[e] - ((zone >> e) & 1u ? si.D : 0.f);
    B[0] += dk + 2.f * nr * o.al[e];
    B[c] += sm * (dk + nr * o.al[e]);
    B[3 + c] += sm * sm * dk;
  }
}

// s.L holds the factor of the hard Hessian on entry and the softened Hessian on return; s.flk, s.lmk, s.lmf: the dof
// rows' slopes and forces for adj_limits
__device__ __noinline__ void adj_soft_hessian(Adj& s, int lane) {
  LANE_BOUND(lane);
  const unsigned below = (1u << lane) - 1u;
  for (int i = NV - 1; i >= 0; i--) {  // H = L L' in place: row i from the rows <= i of L
    float h[SOFT_NH];
    for (int t = 0; t < SOFT_NH; t++) {
      const int j = lane + 32 * t;
      h[t] = 0.f;
      for (int q = 0; j <= i && q <= j; q++) h[t] += s.L[TRI(i, q)] * s.L[TRI(j, q)];
    }
    __syncwarp();
    for (int t = 0; t < SOFT_NH; t++)
      if (lane + 32 * t <= i) s.L[TRI(i, lane + 32 * t)] = h[t];
    __syncwarp();
  }
@FLOSS@
  int nl = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {  // the limit rows (adj_limits)
    const int i = min(i0 + lane, NV - 1);
    float dmin, dmax;
    limit_dists(i, s.q[DQADR(i)], &dmin, &dmax);
    const bool on = i0 + lane < NV && c_jlim[i] != 0.f && fminf(dmin, dmax) < 0.f;
    const unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
@LIMIT_ROW@
      const float pos = fminf(dmin, dmax), sg = dmin < dmax ? 1.f : -1.f;
      float r6[6];
      adj_row_impedance(c_jsolref, c_jsolimp, pos, c_dinvw[i], r6);
      const float D = r6[4], y = sg * s.a[i] + r6[0] * r6[2] * pos + r6[1] * (sg * s.v[i]);
      const float hard = (s.zone[r >> 5] >> (r & 31)) & 1u ? D : 0.f;
      const float tau = s.sf.limit * soft_scale(r6[0], r6[2], c_jsolimp[2]);
      s.lmk[i] = tau > SOFT_EPS ? D * soft_step(-y / tau) : hard;
      s.lmf[i] = tau > SOFT_EPS ? -D * tau * soft_relu(-y / tau) : hard * y;
      s.L[TRI(i, i)] += s.lmk[i] - hard;
    }
    nl += __popc(bal);
  }
  for (int g = lane; g < NGEOMC; g += 32) {  // the contacts, with adj_contacts' geom poses, rows and selection
    const int b = c_gbody[g];
#if NFIX
    if (c_fixg[g] >= 0) { geom_pose(g, s.fixq[c_fixg[g]], s.fixx[c_fixg[g]], s.sgx[g], s.sgq[g]); continue; }
#endif
    geom_pose(g, s.Q[b], s.X[b], s.sgx[g], s.sgq[g]);
  }
  __syncwarp();
  const int ncon = uniform_int(s.hdr & 255, 8), ntot = ncon + uniform_int(s.npre, 8);
  const int nlim = ((unsigned)s.hdr >> 18) & 63;
  int ntri = 0, nquad = 0;
  for (int c0 = 0; c0 < ntot; c0 += 32) {
    const int c = c0 + lane, nb = min(32, ntot - c0);
    const bool on = c < ncon && (s.sf.slip > 0.f || s.sf.lift > 0.f);  // (hard contacts are in the factor)
    const unsigned e = on ? s.con[c] : 0u;
    const int slot = e >> 16, dim = on ? PDIM(e & 0xFFFFu) : 0;
    int pair = e & 0xFFFFu;
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3), b4 = __ballot_sync(0xffffffffu, dim == 4);
@ROW0@
    const int r0x = r0 + 2 * (nquad + __popc(b4 & below));
    ntri += __popc(b3);
    nquad += __popc(b4);
@USE@
    float cw[19];
#pragma unroll
    for (int q = 0; q < 19; q++) cw[q] = 0.f;
    int cp = -1;  // the pair
    if (use && r0x < NEFC) {
      unsigned long long zz = s.zone[r0x >> 5];
      if ((r0x >> 5) + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[(r0x >> 5) + 1] << 32;
      float d, p[3], fr[9], nu;
@REPLAY@
      soft_block(s, pair, p, fr, soft_touching(pair, PMU(pair), d), (unsigned)(zz >> (r0x & 31)), cw);
      cp = pair;
    } else if (c >= ncon && c < ntot) {
      const float* row = s.pre + SOFT_HEAD_WORDS + SOFT_ROW_WORDS * (c - ncon);
      const float p[3] = {row[2], row[3], row[4]};
      float fr[9];
      cp = pair = (int)__float_as_uint(row[0]);
      soft_frame(row, fr);
      soft_block(s, pair, p, fr, soft_separated(s.sf, pair, PMU(pair), row[1]), 0u, cw);
    }
    bool any = false;  // (softening leaves a contact far from its switches as it is)
#pragma unroll
    for (int q = 12; q < 19; q++) any = any || cw[q] != 0.f;
    if (!any) cp = -1;
#pragma unroll 1
    for (int j = 0; j < nb; j++) {  // H += J' B J, J the rows of the contact's components on its support's dofs
      const int pj = __shfl_sync(0xffffffffu, cp, j);
      if (UNIFORM(pj < 0)) continue;
      float w[19];
#pragma unroll
      for (int q = 0; q < 19; q++) w[q] = __shfl_sync(0xffffffffu, cw[q], j);
      const float* B = w + 12;
      const BodyMask m1 = c_ancmask[c_gbody[PG1(pj)]], m2 = c_ancmask[c_gbody[PG2(pj)]];
      float J[SOFT_NH][4], BJ[SOFT_NH][4];
#pragma unroll
      for (int t = 0; t < SOFT_NH; t++) {
        const int i = lane + 32 * t, b = i < NV ? c_dofbody[i] : 0;
        float col[3] = {0.f, 0.f, 0.f}, ang[3] = {0.f, 0.f, 0.f};
        if (i < NV && (((m1 ^ m2) >> b) & 1u)) {
          const float sg = (m2 >> b) & 1u ? 1.f : -1.f;
          const int jt = JT_OF(b), k = i - c_dadr[b];
          float z[3], r[3];
          if (jt == JFREE && k < 3) {
            col[k] = sg;
          } else {
            const float ek[3] = {k == 3 ? sg : 0.f, k == 4 ? sg : 0.f, k == 5 ? sg : 0.f};
            const float ax[3] = {sg * c_axis[3 * b], sg * c_axis[3 * b + 1], sg * c_axis[3 * b + 2]};
            qrot(s.Q[b], jt == JFREE ? ek : ax, z);
            for (int q = 0; q < 3; q++) { r[q] = w[q] - s.X[b][q]; (jt == JSLIDE ? col : ang)[q] = z[q]; }
            if (jt != JSLIDE) cross(z, r, col);
          }
        }
        J[t][0] = dot3(w + 3, col); J[t][1] = dot3(w + 6, col); J[t][2] = dot3(w + 9, col); J[t][3] = dot3(w + 3, ang);
        BJ[t][0] = B[0] * J[t][0] + B[1] * J[t][1] + B[2] * J[t][2] + B[3] * J[t][3];
#pragma unroll
        for (int q = 1; q < 4; q++) BJ[t][q] = B[q] * J[t][0] + B[3 + q] * J[t][q];
      }
      BodyMask hb = (m1 ^ m2) & ~(BodyMask)1;
#pragma unroll 1
      while (hb) {
        const int b = BODY_FFS(hb) - 1, nd = JT_OF(b) == JFREE ? 6 : 1;
        hb &= hb - 1;
#pragma unroll 1
        for (int a = c_dadr[b]; a < c_dadr[b] + nd; a++) {
          float Ja[4];
#pragma unroll
          for (int q = 0; q < 4; q++) Ja[q] = __shfl_sync(0xffffffffu, J[SOFT_NH > 1 ? a >> 5 : 0][q], a & 31);
#pragma unroll
          for (int t = 0; t < SOFT_NH; t++)
            if (lane + 32 * t <= a)
              s.L[TRI(a, lane + 32 * t)] += Ja[0] * BJ[t][0] + Ja[1] * BJ[t][1] + Ja[2] * BJ[t][2] + Ja[3] * BJ[t][3];
        }
      }
    }
  }
  __syncwarp();
}
"""
HESSIAN_ANCHOR = surrogate.HESSIAN_ANCHOR

FLOSS_HESSIAN = r"""  int nf = 0;
#pragma unroll 1
  for (int i0 = 0; i0 < NV; i0 += 32) {  // the friction loss rows (adj_limits)
    const int i = i0 + lane;
    const bool on = i < NV && c_floss[i] > 0.f;
    const unsigned bal = __ballot_sync(0xffffffffu, on);
    if (on) {
      const int r = nf + __popc(bal & below);
      float r6[6];
      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], r6);
      const float D = r6[4], x = -(s.a[i] + r6[1] * s.v[i]), edge = c_floss[i] / D, tau = s.sf.floss * edge;
      const float hard = (s.zone[r >> 5] >> (r & 31)) & 1u ? D : 0.f;
      s.flk[i] = tau > SOFT_EPS ? D * (1.f - soft_step((x - edge) / tau) - soft_step((-x - edge) / tau)) : hard;
      s.L[TRI(i, i)] += s.flk[i] - hard;
    }
    nf += __popc(bal);
  }"""
FLOSS = ("""      const int r = nf + __popc(bal & below);
      if ((s.zone[r >> 5] >> (r & 31)) & 1u) {
        float ri[6];
        adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
        s.Pv[i] += ri[4] * ri[1] * s.lam[i];
      }
""", """      float ri[6];
      adj_row_impedance(c_dsolref, c_dsolimp, 0.f, c_dinvw[i], ri);
      s.Pv[i] += s.flk[i] * ri[1] * s.lam[i];  // (soft_adjoint: the slope for D on the zone)
""")
LIMIT = ("""      if (act) {
        limit_row_vjp(sg, pos, s.a[i], s.v[i], s.lam[i], k, b, imp, dimp, D, dD, &pq, &pv);
        s.Pq[i] += pq;
        s.Pv[i] += pv;
      }
""", """      pq = s.lam[i] * (s.lmf[i] * (dD / D) + s.lmk[i] * (k * (imp + dimp * pos)));  // (soft_adjoint: limit_row_vjp
      pv = s.lmk[i] * b * s.lam[i];                                                 // with the row's force and slope)
      s.Pq[i] += pq;
      s.Pv[i] += pv;
""")

PSI = ("#if HAS_CONDIM4\n  float AWv[3], AWa[3], AWl[3];\n" + surrogate.PSI_CALL4 + "#else\n" + surrogate.PSI_CALL3
       + "#endif\n",
       """  float AWv[3], AWa[3], AWl[3];  // (soft_adjoint: contact_psi_vjp with the softened rows)
  const SoftImp si = {D, dD, b, k * imp * d, k * (imp + dimp * d), soft_scale(k, imp, PSOLIMP(pair)[2])};
  const bool active = soft_contact_vjp(Vv, Va, Vl, Ov, Oa, Ol, fr, mu, soft_mus(pair), dim, si, s.sf, Wv, Wa, Wl, AWv,
                                       AWa, AWl, cot, cot + 4);
""")
STOP_GRAD = ("  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n",
             "  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n"
             "  if (s.sf.stop_grad)  // (soft_adjoint: the point and the frame are constants)\n"
             "    for (int t = 1; t < 13; t++) cot[t] = 0.f;\n"
             "  if (s.clip && !b1) clip_world(s, c, fr, cot);  // (grad_clip)\n")
PRIMITIVE = ("  if (zone) {  // the primitive's VJP", "  if (active) {  // the primitive's VJP")

CONTACT_LOOP = (
    ("  for (int c0 = 0; c0 < ncon; c0 += 32) {\n    const int c = c0 + lane, nb = min(32, ncon - c0);\n",
     "  const int ntot = ncon + uniform_int(s.npre, 8);  // (soft_adjoint: the precontact contacts after the tape's)\n"
     "  if (s.clip) clip_begin(s, ntot, lane);\n"
     "  for (int c0 = 0; c0 < ntot; c0 += 32) {\n    const int c = c0 + lane, nb = min(32, ntot - c0);\n"),
    ("    if (use && (zone || dbg)) {  // a contact without a quadratic row adds nothing (MuJoCo Warp's "
     "_contact_any_active)\n",
     "    if (c >= ncon && c < ntot) {  // (soft_adjoint)\n"
     "      cb = adj_separated_contact(s, s.pre + SOFT_HEAD_WORDS + SOFT_ROW_WORDS * (c - ncon), cw);\n"
     "    } else if (use) {  // (soft_adjoint: a contact without a quadratic row can have a slope)\n"),
    ("    const unsigned skip = __ballot_sync(0xffffffffu, on && !use)",
     "    if (s.clip && c < ntot)  // (grad_clip)\n"
     "      clip_store(s, c, c < ncon ? pair : (int)__float_as_uint(s.pre[SOFT_HEAD_WORDS + SOFT_ROW_WORDS * (c - ncon)]),\n"
     "                 cb >= 0, c < ncon && !(cb & 255), cw);\n"
     "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use)"))
_USED = re.compile(r"      if \(zone((?: && dr != ADJ_NO_REPLAY)?)\) cb = ")

KERNEL_SIG = (surrogate.KERNEL_SIG[0], "                          const float* ctrl ADJ_SOFT_PARAM, Softening soft, "
              "const float* pre, int only, float* clip) {\n")
KERNEL_INIT = (surrogate.KERNEL_INIT[0], surrogate.KERNEL_INIT[0] + "  if (lane == 0) {  // (soft_adjoint)\n"
               "    s.sf = soft;\n    s.clip = clip ? clip + (size_t)w * CLIP_WORDS : nullptr;\n  }\n")
KERNEL_LOOP = ("  for (int k = nsub - 1; k >= 0; k--) {\n    const size_t r = (size_t)w * nsub + k;\n",
               "  // (soft_adjoint: only the substep `only`, if >= 0)\n"
               "  for (int k = only < 0 ? nsub - 1 : only; k >= max(only, 0); k--) {\n"
               "    const size_t r = (size_t)w * nsub + k;\n")
KERNEL_STEP = ("    adj_substep(s, tape + r * REC_WORDS, lane,",
               "    if (lane == 0) {  // (soft_adjoint: pre holds a table per tape record)\n"
               "      s.pre = pre ? pre + r * SOFT_TABLE_WORDS : nullptr;\n"
               "      s.npre = pre ? (int)__float_as_uint(s.pre[0]) : 0;\n    }\n"
               "    adj_substep(s, tape + r * REC_WORDS, lane,")
# a variant unit's <unit>_adjoint (jax_ffi.VARIANT_UNIT)
UNIT = (("int* info, const float* ctrl, float clamp_soft) {",
         "int* info, const float* ctrl, float clamp_soft, const float* soft, int stop_grad, const float* pre,\n"
         "                           int only, float* clip) {\n"
         "  Softening sf = {soft[0], soft[1], soft[2], soft[3], {soft[4], soft[5], soft[6], soft[7], soft[8]}, stop_grad};"),
        ("ADJ_SOFT_ARG(clamp_soft));", "ADJ_SOFT_ARG(clamp_soft), sf, pre, only, clip);"))


def _rep(src, a, b):
    if src.count(a) != 1:
        raise RuntimeError(f"forest_engine.soft_adjoint: anchor found {src.count(a)} times: {a[:90]!r}")
    return src.replace(a, b)


def _find(pattern, src, what):
    found = re.findall(pattern, src, flags=re.M)
    if len(found) != 1:
        raise RuntimeError(f"forest_engine.soft_adjoint: {what} found {len(found)} times")
    return found[0]


def _function(src, head):
    """The text of the device function whose definition starts with head."""
    i = src.index(head)
    return src[i:src.index("\n}\n", i) + 3]


def _replay(contact_one):
    """adj_contact_one's replay of a contact's distance, point and frame, on adj_soft_hessian's geom poses."""
    call = _find(r"^  const int br = (adj_pair_geom[^\n]*;)\n", contact_one, "adj_contact_one's replay")
    margin = "  d = RSUB(d, PMARGIN(pair));"
    lines = ["      CyRec crec;", "      crec.kind = -1;"] if "&crec" in call else []
    lines.append("      " + call.replace("s.gx, s.gq", "s.sgx, s.sgq"))
    if margin in contact_one:
        lines.append("    " + margin)
    return "\n".join(lines)


def check(m):
    """ValueError for a model whose rows this module does not soften."""
    import mujoco
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        raise ValueError("soft_adjoint: the pyramidal friction cone only (the model has opt.cone = elliptic)")
    if m.nv > 64 or m.nbody > 64:
        raise ValueError(f"soft_adjoint: at most 64 dofs and bodies (nv {m.nv}, nbody {m.nbody})")
    if int(m.opt.noslip_iterations) > 0:
        raise ValueError("soft_adjoint: not with noslip (opt.noslip_iterations > 0)")
    if m.ntendon and (any(m.tendon_limited) or any(m.tendon_frictionloss)):
        raise ValueError("soft_adjoint: not with tendon limits or tendon friction loss")


def apply(unit, maxcon):
    """An adjoint variant's unit (jax_ffi.library_sources) with the softened rows; its <unit>_adjoint then also takes the
    softnesses and the precontact solimp (9 floats), contact_stop_grad, the precontact tables of the tape's records
    (table_words(maxcon) words each; null: none), the one substep to run (-1: all) and grad_clip's store (null: no clip)."""
    row0 = adjoint.contact_row_line(unit)
    limits = _function(unit, "void adj_limits(Adj& s, int lane")
    limit_row = _find(r"^(      const int r = [^\n]*nl \+[^\n]*)\n", limits, "adj_limits' limit row")
    contacts = _function(unit, "void adj_contacts(Adj& s, int lane")
    use = _find(r"^(    const bool use = [^;]*;[^\n]*)\n", contacts, "adj_contacts' selection")
    one = _function(unit, "float adj_contact_one(Adj& s, int c, int pair")
    floss = FLOSS[0] in unit
    words = (f"#define SOFT_MAXPRE {maxcon}\n#define SOFT_HEAD_WORDS {HEAD_WORDS}\n#define SOFT_ROW_WORDS {ROW_WORDS}\n"
             f"#define SOFT_TABLE_WORDS {table_words(maxcon)}\n")
    hessian = (HESSIAN.replace("@FLOSS@", FLOSS_HESSIAN if floss else "").replace("@LIMIT_ROW@", limit_row)
               .replace("@ROW0@", row0).replace("@USE@", use).replace("@REPLAY@", _replay(one)))
    end = surrogate.ADJ_STRUCT[0]
    edits = [(STRUCT_ANCHOR, STRUCT + STRUCT_ANCHOR), (end, end[:-len("};")] + FIELDS.lstrip("\n") + "};"),
             (DEVICE_ANCHOR, words + grad_clip.DEVICE + DEVICE + DEVICE_ANCHOR), DECL, SOLVE, LIMIT, PSI,
             STOP_GRAD, PRIMITIVE, (HESSIAN_ANCHOR, hessian + HESSIAN_ANCHOR), KERNEL_SIG, KERNEL_INIT, KERNEL_LOOP,
             KERNEL_STEP, *UNIT]
    if floss:
        edits.append(FLOSS)
    new = contacts
    for a, b in CONTACT_LOOP:
        new = _rep(new, a, b)
    new, n = _USED.subn(r"      if (soft_used(cw)\1) cb = ", new)
    if n != 1:
        raise RuntimeError(f"forest_engine.soft_adjoint: adj_contacts' use of a contact found {n} times")
    unit = _rep(unit, contacts, new)
    for a, b in edits:
        unit = _rep(unit, a, b)
    if maxcon:  # the precontact solimp's power is its own, not the one all the model's rows share
        unit = re.sub(r"^#define SOLIMP_POW2 1", "#define SOLIMP_POW2 0", unit, flags=re.M)
        unit = re.sub(r"^#define ADJ_SOLIMP_POWER [^\n]*\n", "", unit, flags=re.M)
    return unit + grad_clip.KERNELS

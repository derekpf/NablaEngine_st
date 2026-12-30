"""Constraint cost smoothing and precontact rows of the forest engine's adjoint, both backward-only (nablaengine.soft_adjoint
is the interface).

Every row keeps the forward's hard force in the step. The adjoint differentiates softened rows at the forward's hard
acceleration a* (softjax's straight-through estimator: no other solve): with y = J a* - aref a row's softened force f(y)
takes the place of the hard one and its slope K = -df/dy that of the zone's constant D, so that

  H lambda = a* bar,   H = M + J' K J,   P = the partials of lambda' (M a* - J' f(y))

The tape has the factor of the hard H = M + J' Z D J (Z: the zone bits); adj_soft_hessian multiplies it out, adds
J' (K - Z D) J of the softened rows and factors the sum. A world without softened rows keeps the tape's factor.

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

The softnesses and the precontact solimp are inputs of each world. The softened step's derivative by such a parameter
theta is lambda' J' df/dtheta at a*, which the adjoint sums over the rows as it goes (Adj::gsoft), where it is asked for.
"""
import re

from nablaengine.forest_engine import adjoint, grad_clip, surrogate

ROW_WORDS = 12  # a precontact contact's words: pair, impedance position, point, normal, first tangent, unused
PARAMS = 9  # a world's parameters: the four softnesses (Softening's order), then the precontact solimp
HEAD_WORDS = 4  # a record's words before them: the count, unused
FACE_WORDS = 5  # a tape contact's words after them: its pair's final EPA face (forest_engine.precontact.core_faces)


def table_words(maxcon, faces=0):
    """The words of one tape record's precontact table with room for maxcon contacts and the EPA faces of `faces` contacts
    of the record."""
    return HEAD_WORDS + ROW_WORDS * maxcon + FACE_WORDS * faces


STRUCT = r"""
// ------------------------------------------------- softened rows (nablaengine.forest_engine.soft_adjoint)
struct Softening {
  float slip, lift, limit, floss;  // MJX's opt.stickslip, liftoff, limit and frictionloss_softness
  float solimp[5];                 // opt.precontact_solimp (width 0: no precontact rows)
  int stop_grad;                   // opt.contact_stop_grad: contact points and frames held constant
  int grad;                        // whether these parameters' own cotangents are asked for
};
#define SOFT_CON 7  // the parameters of the contact rows: slip, lift, solimp
// a world's parameters (a negative softness counts as 0)
__device__ __forceinline__ Softening soft_load(const float* p, int stop_grad, int grad) {
  return {fmaxf(p[0], 0.f), fmaxf(p[1], 0.f), fmaxf(p[2], 0.f), fmaxf(p[3], 0.f), {p[4], p[5], p[6], p[7], p[8]},
          stop_grad, grad};
}
#define SOFT_EPS 1e-15f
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
// S(u) - u S'(u): the derivative of tau S(y / tau) by tau, u = y / tau
__device__ __forceinline__ float soft_tau_slope(float u) {
  const float t = fminf(fmaxf(0.1f * u + 0.5f, 0.f), 1.f), w = t * (1.f - t);
  return 15.f * w * w;
}
// the length scale of a limit or contact row's band
__device__ __forceinline__ float soft_scale(float k, float imp, float width) {
  return fmaxf(k * imp * fmaxf(width, SOFT_EPS), SOFT_EPS);
}
// a limit row's force and slope K = -df/dy at y: softened over the band tau, else the hard row's (on: its zone's bit)
__device__ __forceinline__ void soft_limit(float y, float D, float tau, bool on, float* f, float* K) {
  const bool soft = tau > SOFT_EPS;
  *K = soft ? D * soft_step(-y / tau) : on ? D : 0.f;
  *f = soft ? D * tau * soft_relu(-y / tau) : -*K * y;
}
// a friction loss row's slope at x = -y, edge = loss / D
__device__ __forceinline__ float soft_floss(float x, float D, float edge, float tau, bool on) {
  return tau > SOFT_EPS ? D * (1.f - soft_step((x - edge) / tau) - soft_step((-x - edge) / tau)) : on ? D : 0.f;
}
#if NV <= 32  // the softened Hessian's solve (one call: chol_solve_reg's unrolled code does not pay)
#define SOFT_CHOL chol_solve_small
#else
#define SOFT_CHOL CHOL_SOLVE
#endif
"""
STRUCT_ANCHOR = "struct Adj {\n"

FIELDS = r"""
  Softening sf;
  float gsoft[SOFT_PARAMS];  // the cotangents of sf's parameters, summed over the substeps
  const float* pre;  // the substep's precontact table (forest_engine.precontact), its count
  int npre;
  float gx[NGEOMC][3], gq[NGEOMC][4];  // the collision geoms' poses (soft_replay)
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
#define SOFT_ROWS (HAS_CONDIM4 ? 6 : 4)
// a contact's rows e < nr, unrolled: the rows' arrays are registers, not stack
#define SOFT_EACH_ROW(e, nr) _Pragma("unroll") for (int e = 0; e < SOFT_ROWS; e++) if (e < (nr))

// one contact's row parameters: D, dD (its derivative by the impedance position), the reference acceleration -b J v - g
// with gd = dg / d position, the band's length scale
struct SoftImp { float D, dD, b, g, gd, ell; };
__device__ __forceinline__ SoftImp soft_touching(int pair, float mu, float d) {
  float r[6];  // k, b, imp, dimp, D, dD
  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, contact_invw(pair, mu), r);
  return {r[4], r[5], r[1], r[0] * r[2] * d, r[0] * (r[2] + r[3] * d), soft_scale(r[0], r[2], PSOLIMP(pair)[2])};
}
// a solimp's impedance curve at pos, imp = dmin + y (dmax - dmin), of any power p: y = u or 1 - u (yc = 1 - y) at or
// beyond x = mid, x = |pos| / width, with u = v e, e = r^(p - 1). (Not adj_row_impedance: the model's rows can share one
// power, that function's constant.)
struct SoftCurve { float dmin, dmax, mid, width, p, x, r, e, u, y, yc, span; bool lo; };
__device__ __noinline__ float soft_pow(float r, float q) { return powf(r, q); }
__device__ __forceinline__ SoftCurve soft_curve(const float* solimp, float pos) {
  const auto clamped = [](float v) { return fminf(fmaxf(v, 1e-4f), 0.9999f); };
  SoftCurve c;
  c.dmin = clamped(solimp[0]); c.dmax = clamped(solimp[1]); c.mid = clamped(solimp[3]);
  c.width = fmaxf(solimp[2], SOFT_EPS); c.p = fmaxf(solimp[4], 1.f); c.x = fminf(fabsf(pos) / c.width, 1.f);
  c.lo = c.x <= c.mid;
  const float v = c.lo ? c.x : 1.f - c.x;
  c.r = v / (c.lo ? c.mid : 1.f - c.mid);
  c.e = c.p == 1.f ? 1.f : c.p == 2.f ? c.r : soft_pow(c.r, c.p - 1.f);
  c.u = v * c.e;
  const bool flat = c.dmax < c.dmin;  // (kbimp: dmax)
  c.yc = flat ? 0.f : c.lo ? 1.f - c.u : c.u; c.y = flat ? 1.f : c.lo ? c.u : 1.f - c.u;
  c.span = fmaxf(c.dmax - c.dmin, 0.f);
  return c;
}
// a precontact row: the pair's own k and b with the precontact solimp's impedance at pos <= 0
__device__ __forceinline__ SoftImp soft_separated(int pair, float mu, const SoftCurve& c) {
  float k, b, own, D, dD;
  kbimp(PSOLREF(pair), PSOLIMP(pair), 0.f, c_misc[0], &k, &b, &own);
  const float imp = c.dmin + c.y * (c.dmax - c.dmin), dimp = c.x < 1.f ? -c.span * c.p * c.e / c.width : 0.f;
  efc_D_d(contact_invw(pair, mu), imp, dimp, &D, &dD);
  return {D, dD, b, 0.f, 0.f, soft_scale(k, imp, c.width)};
}

// a contact's pyramid row e: n + sm (frame row c), c = 3 the normal's angular row (condim 4); condim 1: n
__device__ __forceinline__ int soft_nrow(int dim) { return dim >= 3 ? (dim == 4 ? 6 : 4) : 1; }
__device__ __forceinline__ float soft_edge(int e, int dim, float mu, float mus) {
  return dim < 3 ? 0.f : (e & 1 ? -1.f : 1.f) * (e < 4 ? mu : mus);
}
#define SOFT_COMP(e) (1 + ((e) >> 1))

// a contact's softened rows at y, of mean n: their forces f and K = -df/dy = diag(k) - a (ft 1' + 1 ft') + c 1 1', with
// the band tau's slope a over the number of rows; df/dtau = ft - ht 1 and df/da = -gt 1
struct SoftRows { float f[SOFT_ROWS], k[SOFT_ROWS], ft[SOFT_ROWS], n, a, c, ht, gt; };
__device__ __forceinline__ void soft_rows(const float* y, int nr, float D, float ell, float slip, float lift,
                                          SoftRows& o) {
  float n = 0.f;
  SOFT_EACH_ROW(e, nr) n += y[e];
  n /= nr;
  float tau = 0.f, d1 = 0.f, d2 = 0.f;  // the band and its derivatives by n
  const float l0 = lift * ell / 1.9375f;
  if (l0 > SOFT_EPS) {
    const float z = -slip * n / l0;
    tau = l0 * (1.f + soft_relu(z)); d1 = -slip * soft_step(z); d2 = slip * slip / l0 * soft_step_slope(z);
  } else if (n < 0.f) {
    tau = -slip * n; d1 = -slip;
  }
  const bool soft = tau > SOFT_EPS;
  const float a = d1 / nr;
  float gs = 0.f, hs = 0.f;
  SOFT_EACH_ROW(e, nr) {
    if (!soft) {
      const bool on = y[e] < 0.f;
      o.f[e] = on ? -D * y[e] : 0.f; o.k[e] = on ? D : 0.f; o.ft[e] = 0.f;
      continue;
    }
    // G(u) = 2 F(u) - u S(u), the band's derivative of tau^2 F(u) over tau, and its slope
    const float u = -y[e] / tau, v = fminf(fmaxf(0.2f * u, -1.f), 1.f), v1 = v + 1.f, w = 1.f - v * v;
    const float G = v1 * v1 * v1 * ((0.9375f * v - 2.8125f) * v + 2.5f), G1 = 0.9375f * w * w;
    gs += G; hs += G - u * G1;
    o.f[e] = D * tau * soft_relu(u); o.k[e] = D * soft_step(u); o.ft[e] = D * G1;
  }
  o.n = n; o.a = a; o.ht = a * D * hs; o.gt = D * tau * gs;
  if (soft)
    SOFT_EACH_ROW(e, nr) o.f[e] -= a * o.gt;
  o.c = a * o.ht + d2 / (nr * nr) * o.gt;
}
// the derivatives of soft_rows' tau and a by slip and lift
__device__ __forceinline__ void soft_band_grad(float n, int nr, float ell, float slip, float lift, float* tau_,
                                               float* a_) {
  const float unit = ell / 1.9375f, l0 = lift * unit;
  if (l0 > SOFT_EPS) {
    const float z = -slip * n / l0, s1 = soft_step(z), s2 = soft_step_slope(z);
    tau_[0] = -n * s1; a_[0] = -(s1 + z * s2) / nr;
    tau_[1] = unit * (1.f + soft_tau_slope(z)); a_[1] = unit * slip * z * s2 / l0 / nr;
  } else {
    const bool on = n < 0.f;
    tau_[0] = on ? -n : 0.f; a_[0] = on ? -1.f / nr : 0.f;
    tau_[1] = on ? unit : 0.f; a_[1] = 0.f;
  }
}

// contact_psi_vjp with the softened rows (its inputs and outputs; mus, O*, AW*: condim 4's); gth (with sf.grad): the
// cotangents of slip, lift and D. Returns whether a row takes part
__device__ __forceinline__ bool soft_contact_vjp(const float* Vv, const float* Va, const float* Vl, const float* Ov,
                                                 const float* Oa, const float* Ol, const float* fr, float mu, float mus,
                                                 int dim, const SoftImp& si, const Softening& sf, float* Wv, float* Wa,
                                                 float* Wl, float* AWv, float* AWa, float* AWl, float* dbar,
                                                 float* frbar, float* gth) {
  const int nr = soft_nrow(dim);
  float ab[3], ob[3], yf[4], lf[4], y[SOFT_ROWS], l[SOFT_ROWS];
  for (int i = 0; i < 3; i++) { ab[i] = Va[i] + si.b * Vv[i]; ob[i] = Oa[i] + si.b * Ov[i]; }
  for (int j = 0; j < 3; j++) { yf[j] = dot3(fr + 3 * j, ab); lf[j] = dot3(fr + 3 * j, Vl); }
  yf[3] = dot3(fr, ob); lf[3] = dot3(fr, Ol);
  SOFT_EACH_ROW(e, nr) {
    const float sm = soft_edge(e, dim, mu, mus);
    y[e] = yf[0] + sm * yf[SOFT_COMP(e)] + si.g; l[e] = lf[0] + sm * lf[SOFT_COMP(e)];
  }
  SoftRows o;
  soft_rows(y, nr, si.D, si.ell, sf.slip, sf.lift, o);
  bool any = false;
  float ls = 0.f, lt = 0.f, lf_D = 0.f;
  SOFT_EACH_ROW(e, nr) {
    any = any || o.k[e] > 0.f;
    ls += l[e]; lt += o.ft[e] * l[e]; lf_D += l[e] * o.f[e] / si.D;
  }
  if (sf.grad) {
    float tau_[2], a_[2];
    soft_band_grad(o.n, nr, si.ell, sf.slip, sf.lift, tau_, a_);
    for (int i = 0; i < 2; i++) gth[i] = tau_[i] * (lt - o.ht * ls) - a_[i] * o.gt * ls;
    gth[2] = lf_D;
  }
  const float all = o.c * ls - o.a * lt;  // K l = k l - a ft ls + all
  float cl[4] = {0.f, 0.f, 0.f, 0.f}, ca[4] = {0.f, 0.f, 0.f, 0.f}, db = -lf_D * si.dD;  // frame parts of W_lam, W_a
  SOFT_EACH_ROW(e, nr) {
    const float sm = soft_edge(e, dim, mu, mus), kl = o.k[e] * l[e] - o.a * o.ft[e] * ls + all;
    cl[0] -= o.f[e]; ca[0] += kl;
    cl[SOFT_COMP(e)] -= sm * o.f[e]; ca[SOFT_COMP(e)] += sm * kl;
    db += kl * si.gd;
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

// g[0..4] = Dbar dD/dsolimp of a precontact contact on curve c, whose impedance position pos = separation - width moves
// with the width; D's derivatives by the values clamped in c are 0
__device__ __forceinline__ void soft_solimp_vjp(const float* solimp, const SoftCurve& c, float invw, float Dbar,
                                                float* g) {
  const float om = 1.f - (c.dmin + c.y * (c.dmax - c.dmin)), a = Dbar / (invw * om * om), as = a * c.span;
  g[0] = c.dmin == solimp[0] ? a * c.yc : 0.f;
  g[1] = c.dmax == solimp[1] ? a * c.y : 0.f;
  g[2] = as * c.p * c.e * (1.f - c.x) / c.width;
  g[3] = c.mid == solimp[3] ? as * (1.f - c.p) * c.e * c.r : 0.f;
  g[4] = c.p == solimp[4] && c.r > 0.f ? as * (c.lo ? c.u : -c.u) * logf(c.r) : 0.f;
}

// adj_contact_one for a precontact contact: cw as its cs. The point and the frame are constants, and the distance moves
// with the bodies' normal velocity at the point: the geoms' closest points share it, being on the normal through it.
// Returns the contact's bodies as adj_contacts packs them, -1 for none
// the cotangent dbar of the distance of two bodies' closest or deepest points, at p along n, as a wrench on each body
// about its origin (f: body b1's, b2's)
__device__ __forceinline__ void soft_distance_vjp(const Adj& s, int b1, int b2, const float* p, const float* n,
                                                  float dbar, float* f) {
  for (int g = 0; g < 2; g++, f += 6) {
    const float* X = s.X[g ? b2 : b1];
    float r[3];
    for (int t = 0; t < 3; t++) { f[t] = (g ? dbar : -dbar) * n[t]; r[t] = p[t] - X[t]; }
    cross(r, f, f + 3);
  }
}
#if CC_COOP_ON
// whether a box pair's contact at p with distance d is at the deepest points of the two, those of the final EPA face
// rec, whose unit normal is n; else it is one of the clipped faces' points, which slide along them as the boxes move,
// or too shallow for the normal's sign
__device__ __noinline__ bool soft_deepest(const Adj& s, int pair, const CyRec& rec, float d, const float* p, float* n) {
  const int g1 = PG1(pair), g2 = PG2(pair);
  float x[2][3][3], m[3][3], u[3], v[3], o[3], mid[3] = {0.f, 0.f, 0.f};  // the face's vertices per box, about p
  for (int g = 0; g < 2; g++)
    for (int k = 0; k < 3; k++) {
      const int i = g ? g2 : g1, c = g ? rec.v2[k] : rec.v1[k];
      const float* z = c_gsize + 3 * i;
      const float l[3] = {c & 1 ? z[0] : -z[0], c & 2 ? z[1] : -z[1], c & 4 ? z[2] : -z[2]};
      qrot(s.gq[i], l, x[g][k]);
      for (int t = 0; t < 3; t++) x[g][k][t] += s.gx[i][t] - p[t];
    }
  for (int k = 0; k < 3; k++)
    for (int t = 0; t < 3; t++) m[k][t] = x[0][k][t] - x[1][k][t];
  for (int t = 0; t < 3; t++) { u[t] = m[1][t] - m[0][t]; v[t] = m[2][t] - m[0][t]; }
  cross(u, v, n);
  const float nn = dot3(n, n), size = sqrtf(nn), h = dot3(n, m[0]) / nn;
  for (int t = 0; t < 3; t++) o[t] = h * n[t];  // the origin's projection on the face, and its barycentric weights
  for (int k = 0; k < 3; k++) {
    float a[3], b[3], w[3];
    for (int t = 0; t < 3; t++) { a[t] = m[(k + 1) % 3][t] - o[t]; b[t] = m[(k + 2) % 3][t] - o[t]; }
    cross(a, b, w);
    const float weight = 0.5f * dot3(w, n) / nn;
    for (int t = 0; t < 3; t++) mid[t] += weight * (x[0][k][t] + x[1][k][t]);
  }
  for (int t = 0; t < 3; t++) n[t] /= h < 0.f ? -size : size;
  const float tol = 1e-5f * (c_grbound[g1] + c_grbound[g2]);
  return d < -tol && fabsf(fabsf(h) * size + d) < tol && dot3(mid, mid) < tol * tol;
}
#endif

__device__ __noinline__ int adj_separated_contact(const Adj& s, const float* row, float* cw) {
  const int pair = (int)__float_as_uint(row[0]), b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
  const float mu = PMU(pair), p[3] = {row[2], row[3], row[4]}, zero[3] = {0.f, 0.f, 0.f};
  const SoftCurve curve = soft_curve(s.sf.solimp, row[1]);
  const SoftImp si = soft_separated(pair, mu, curve);
  float fr[9], Va[3], Oa[3], Vl[3], Ol[3], AW[9], dbar, frbar[9], gth[3];
  soft_frame(row, fr);
  soft_motion(s, b1, b2, p, [&](int i) { return s.a[i] + si.b * s.v[i]; }, Va, Oa);
  soft_motion(s, b1, b2, p, [&](int i) { return s.lam[i]; }, Vl, Ol);
  if (!soft_contact_vjp(zero, Va, Vl, zero, Oa, Ol, fr, mu, soft_mus(pair), PDIM(pair), si, s.sf, cw, cw + 3, cw + 6,
                        AW, AW + 3, AW + 6, &dbar, frbar, gth))
    return -1;
  if (s.sf.grad) {
    cw[CS_N] = gth[0]; cw[CS_N + 1] = gth[1];
    soft_solimp_vjp(s.sf.solimp, curve, contact_invw(pair, mu), gth[2], cw + CS_N + 2);
  }
  for (int t = 0; t < 3; t++) cw[9 + t] = p[t];
  soft_distance_vjp(s, b1, b2, p, fr, dbar, cw + 12);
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
// the lanes' contacts' parameter cotangents (cw's SOFT_CON words after CS_N) into s.gsoft
__device__ __forceinline__ void soft_total(Adj& s, const float* g, int lane) {
  for (int t = 0; t < SOFT_CON; t++) {
    const float sum = warp_sum(g[t]);
    if (lane == 0) s.gsoft[t < 2 ? t : t + 2] += sum;
  }
}
"""
DEVICE_ANCHOR = surrogate.PARAM_ANCHOR
DECL = (surrogate.DECL_ANCHOR,
        "struct SoftReplay;  // (soft_adjoint)\n"
        "__device__ __noinline__ bool adj_soft_hessian(Adj& s, const SoftReplay* geo, int lane);\n"
        + surrogate.DECL_ANCHOR)

SOLVE = (surrogate.SOLVE,
         "  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldcs(rec + OFF_LH + e);\n"
         "  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];\n"
         "  __syncwarp();\n"
         "  if (UNIFORM(adj_soft_hessian(s, geo, lane))) SOFT_CHOL(s.L, s.L, s.lam, lane, s.scb);  // (soft_adjoint)\n"
         "  else tri_solve_packed(s.L, s.lam, lane);\n}\n")

REPLAY = r"""
#if SOFT_FACES
// the final EPA face that k_precontact found for a contact of the tape (t: its words), as cy_pair's record
__device__ __forceinline__ void soft_face(const float* t, CyRec& rec) {
  const unsigned f1 = __float_as_uint(t[0]), f2 = __float_as_uint(t[1]);
  if (!f1) return;
  rec.kind = 1;
  rec.n = 0;
  for (int k = 0; k < 3; k++) {
    rec.v1[k] = f1 >> 10 * k & 1023u; rec.v2[k] = f2 >> 10 * k & 1023u; rec.fv[k] = k;
    rec.c[k] = t[2 + k];  // (which side of the face is inside: the origin of a pair that barely touches can be outside)
  }
}
#endif
// the replay of a contact of the tape on its lane, for adj_soft_hessian and adj_contacts: a mesh pair's is a search
struct SoftReplay { int br; float d, p[3], fr[9], nu; @MEMBERS@ };
#define SOFT_BATCHES ((MAXCON + 31) / 32)
__device__ __noinline__ void soft_replay(Adj& s, SoftReplay* geo, int lane) {
  LANE_BOUND(lane);
@POSES@
  __syncwarp();
  const int ncon = uniform_int(s.hdr & 255, 8);
  for (int c = lane; c < ncon; c += 32) {
    const bool on = true;  // (the selection's)
    const unsigned e = s.con[c];
@PAIR@
@USE@
    if (!use) continue;
    SoftReplay& o = geo[c >> 5];
@REPLAY@
  }
}
"""

HESSIAN = r"""
#define SOFT_NH ((NV + 31) / 32)
// what softening one contact adds to the Hessian, one lane per contact: G (its upper triangle by rows) of the relative
// motion (linear about ref, angular) of the contact's bodies, G = T' B T with the contact's components (n, t1, t2, the
// normal's angular row) as T's rows and B = sum_ee' P_e (K - Z D)_ee' P_e', P_e = n + sm (component c_e), whose entries
// are 0 but for the first row's and the diagonal's
__device__ __forceinline__ void soft_block(const Adj& s, int pair, const float* p, const float* fr, const SoftImp& si,
                                           unsigned zone, const float* ref, float* G) {
  const int dim = PDIM(pair), nr = soft_nrow(dim);
  const float mu = PMU(pair), mus = soft_mus(pair);
  float V[3], O[3], y[SOFT_ROWS];
  soft_motion(s, c_gbody[PG1(pair)], c_gbody[PG2(pair)], p, [&](int i) { return s.a[i] + si.b * s.v[i]; }, V, O);
  const float yf[4] = {dot3(fr, V), dot3(fr + 3, V), dot3(fr + 6, V), dot3(fr, O)};
  SOFT_EACH_ROW(e, nr) y[e] = yf[0] + soft_edge(e, dim, mu, mus) * yf[SOFT_COMP(e)] + si.g;
  SoftRows o;
  soft_rows(y, nr, si.D, si.ell, s.sf.slip, s.sf.lift, o);
  float B0[4] = {nr * nr * o.c, 0.f, 0.f, 0.f}, B[4] = {0.f, 0.f, 0.f, 0.f};  // the first row, the diagonal after it
  SOFT_EACH_ROW(e, nr) {  // (the rows sum to nr n: 1 ft' + ft 1' and 1 1' reach only B's first row)
    const int c = SOFT_COMP(e);
    const float sm = soft_edge(e, dim, mu, mus), dk = o.k[e] - ((zone >> e) & 1u ? si.D : 0.f), al = -nr * o.a * o.ft[e];
    B0[0] += dk + 2.f * al;
    B0[c] += sm * (dk + al);
    B[c] += sm * sm * dk;
  }
  float T[4][6], BT[4][6];
  const float d[3] = {p[0] - ref[0], p[1] - ref[1], p[2] - ref[2]};
#pragma unroll
  for (int c = 0; c < 3; c++) {
    for (int t = 0; t < 3; t++) T[c][t] = fr[3 * c + t];
    cross(d, fr + 3 * c, T[c] + 3);
  }
  for (int t = 0; t < 3; t++) { T[3][t] = 0.f; T[3][3 + t] = fr[t]; }
#pragma unroll
  for (int t = 0; t < 6; t++) {
    BT[0][t] = B0[0] * T[0][t] + B0[1] * T[1][t] + B0[2] * T[2][t] + B0[3] * T[3][t];
    for (int c = 1; c < 4; c++) BT[c][t] = B0[c] * T[0][t] + B[c] * T[c][t];
  }
  int q = 0;
#pragma unroll
  for (int i = 0; i < 6; i++)
#pragma unroll
    for (int j = i; j < 6; j++)
      G[q++] = T[0][i] * BT[0][j] + T[1][i] * BT[1][j] + T[2][i] * BT[2][j] + T[3][i] * BT[3][j];
}

// s.L holds the factor of the hard Hessian on entry and the softened Hessian on return; false: no row can be softened, it
// still holds the factor
__device__ __noinline__ bool adj_soft_hessian(Adj& s, const SoftReplay* geo, int lane) {
  LANE_BOUND(lane);
  const unsigned below = (1u << lane) - 1u;
  if (!UNIFORM(s.sf.slip > 0.f || s.sf.lift > 0.f || s.sf.limit > 0.f || s.sf.floss > 0.f || s.npre > 0)) return false;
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
      adj_row_impedance(@LIMIT_SOL@, pos, c_dinvw[i], r6);
      const float D = r6[4], y = sg * s.a[i] + r6[0] * r6[2] * pos + r6[1] * (sg * s.v[i]);
      const float tau = s.sf.limit * soft_scale(r6[0], r6[2], (@LIMIT_IMP@)[2]);
      const bool act = (s.zone[r >> 5] >> (r & 31)) & 1u;
      float f, K;
      soft_limit(y, D, tau, act, &f, &K);
      s.L[TRI(i, i)] += K - (act ? D : 0.f);
    }
    nl += __popc(bal);
  }
  __syncwarp();
  // the contacts, with adj_contacts' rows and selection
  const int ncon = uniform_int(s.hdr & 255, 8), ntot = ncon + uniform_int(s.npre, 8);
  const int nlim = ((unsigned)s.hdr >> 18) & 63;
  bool slide[SOFT_NH];  // the lane's dofs: translations along axis, or rotations about it
  float axis[SOFT_NH][3];
#pragma unroll
  for (int t = 0; t < SOFT_NH; t++) {
    const int i = min(lane + 32 * t, NV - 1), b = c_dofbody[i], jt = JT_OF(b), k = i - c_dadr[b];
    const float e[3] = {k % 3 == 0 ? 1.f : 0.f, k % 3 == 1 ? 1.f : 0.f, k % 3 == 2 ? 1.f : 0.f};
    slide[t] = jt == JSLIDE || (jt == JFREE && k < 3);
    if (jt == JFREE && k < 3) for (int q = 0; q < 3; q++) axis[t][q] = e[q];
    else qrot(s.Q[b], jt == JFREE ? e : c_axis + 3 * b, axis[t]);
  }
  int ntri = 0, nquad = 0;
  for (int c0 = 0; c0 < ntot; c0 += 32) {
    const int c = c0 + lane;
    const bool on = c < ncon && (s.sf.slip > 0.f || s.sf.lift > 0.f);  // (hard contacts are in the factor)
    const unsigned e = on ? s.con[c] : 0u;
    const int dim = on ? PDIM(e & 0xFFFFu) : 0;
    int pair = e & 0xFFFFu;
    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3), b4 = __ballot_sync(0xffffffffu, dim == 4);
@ROW0@
    const int r0x = r0 + 2 * (nquad + __popc(b4 & below));
    ntri += __popc(b3);
    nquad += __popc(b4);
@USE@
    float cw[21], ref[3];
#pragma unroll
    for (int q = 0; q < 21; q++) cw[q] = 0.f;
    if (c >= ncon && c < ntot) pair = (int)__float_as_uint(s.pre[SOFT_HEAD_WORDS + SOFT_ROW_WORDS * (c - ncon)]);
    const int b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
    for (int t = 0; t < 3; t++) ref[t] = s.X[b2 ? b2 : b1][t];
    if (use && r0x < NEFC && geo[c >> 5].br >= 0) {
      unsigned long long zz = s.zone[r0x >> 5];
      if ((r0x >> 5) + 1 < (NEFC + 31) / 32) zz |= (unsigned long long)s.zone[(r0x >> 5) + 1] << 32;
      const SoftReplay& o = geo[c >> 5];
      soft_block(s, pair, o.p, o.fr, soft_touching(pair, PMU(pair), o.d), (unsigned)(zz >> (r0x & 31)), ref,
                 cw);
    } else if (c >= ncon && c < ntot) {
      const float* row = s.pre + SOFT_HEAD_WORDS + SOFT_ROW_WORDS * (c - ncon);
      const float p[3] = {row[2], row[3], row[4]};
      float fr[9];
      soft_frame(row, fr);
      soft_block(s, pair, p, fr, soft_separated(pair, PMU(pair), soft_curve(s.sf.solimp, row[1])), 0u, ref, cw);
    }
    bool any = false;  // (softening leaves a contact far from its switches as it is)
#pragma unroll
    for (int q = 0; q < 21; q++) any = any || cw[q] != 0.f;
    const int bodies = any ? b1 | b2 << 8 : -1;
    unsigned todo = __ballot_sync(0xffffffffu, any);
#pragma unroll 1
    while (UNIFORM(todo)) {  // H += J' G J for the contacts between two bodies, J their relative motion about ref
      const int bs = __shfl_sync(0xffffffffu, bodies, __ffs((int)todo) - 1), c1 = bs & 255, c2 = bs >> 8;
      unsigned same = __ballot_sync(0xffffffffu, bodies == bs);
      todo &= ~same;
      float G[21], J[SOFT_NH][6], GJ[SOFT_NH][6];
#pragma unroll
      for (int q = 0; q < 21; q++) G[q] = 0.f;
#pragma unroll 1
      for (; UNIFORM(same); same &= same - 1u) {
        const int j = __ffs((int)same) - 1;
#pragma unroll
        for (int q = 0; q < 21; q++) G[q] += __shfl_sync(0xffffffffu, cw[q], j);
      }
      const BodyMask m1 = c_ancmask[c1], m2 = c_ancmask[c2];
      const float* X0 = s.X[c2 ? c2 : c1];
#pragma unroll
      for (int t = 0; t < SOFT_NH; t++) {
        const int i = lane + 32 * t, b = i < NV ? c_dofbody[i] : 0;
        float *lin = J[t], *ang = J[t] + 3;
        for (int q = 0; q < 6; q++) J[t][q] = 0.f;
        if (i < NV && (((m1 ^ m2) >> b) & 1u)) {
          const float sg = (m2 >> b) & 1u ? 1.f : -1.f;
          for (int q = 0; q < 3; q++) (slide[t] ? lin : ang)[q] = sg * axis[t][q];
          if (!slide[t]) {
            const float d[3] = {X0[0] - s.X[b][0], X0[1] - s.X[b][1], X0[2] - s.X[b][2]};
            cross(ang, d, lin);
          }
        }
#pragma unroll
        for (int a = 0; a < 6; a++) {
          GJ[t][a] = 0.f;
#pragma unroll
          for (int e = 0; e < 6; e++) GJ[t][a] += G[a < e ? a * (11 - a) / 2 + e : e * (11 - e) / 2 + a] * J[t][e];
        }
      }
      BodyMask hb = (m1 ^ m2) & ~(BodyMask)1;
#pragma unroll 1
      while (hb) {
        const int b = BODY_FFS(hb) - 1, nd = JT_OF(b) == JFREE ? 6 : 1;
        hb &= hb - 1;
#pragma unroll 1
        for (int a = c_dadr[b]; a < c_dadr[b] + nd; a++) {
          float h[SOFT_NH];
#pragma unroll
          for (int t = 0; t < SOFT_NH; t++) h[t] = 0.f;
#pragma unroll
          for (int q = 0; q < 6; q++) {
            const float Ja = __shfl_sync(0xffffffffu, J[SOFT_NH > 1 ? a >> 5 : 0][q], a & 31);
#pragma unroll
            for (int t = 0; t < SOFT_NH; t++) h[t] += Ja * GJ[t][q];
          }
#pragma unroll
          for (int t = 0; t < SOFT_NH; t++)
            if (lane + 32 * t <= a) s.L[TRI(a, lane + 32 * t)] += h[t];
        }
      }
    }
  }
  __syncwarp();
  return true;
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
      adj_row_impedance(@FLOSS_SOL@, 0.f, c_dinvw[i], r6);
      const float D = r6[4], x = -(s.a[i] + r6[1] * s.v[i]), edge = c_floss[i] / D;
      const bool act = (s.zone[r >> 5] >> (r & 31)) & 1u;
      s.L[TRI(i, i)] += soft_floss(x, D, edge, s.sf.floss * edge, act) - (act ? D : 0.f);
    }
    nf += __popc(bal);
  }"""
# adj_limits' own text of a friction loss row and of a limit row, with their solref and solimp
FLOSS = r"""      if \(\(s\.zone\[r >> 5\] >> \(r & 31\)\) & 1u\) \{
        float ri\[6\];
        adj_row_impedance\((c_dsolref.*), 0\.f, c_dinvw\[i\], ri\);.*
        s\.Pv\[i\] \+= ri\[4\] \* ri\[1\] \* s\.lam\[i\];
      \}
"""
FLOSS_NEW = """      float ri[6];
      adj_row_impedance(@FLOSS_SOL@, 0.f, c_dinvw[i], ri);
      const bool act = (s.zone[r >> 5] >> (r & 31)) & 1u;
      const float x = -(s.a[i] + ri[1] * s.v[i]), edge = c_floss[i] / ri[4], tau = s.sf.floss * edge;
      s.Pv[i] += soft_floss(x, ri[4], edge, tau, act) * ri[1] * s.lam[i];  // (soft_adjoint: the slope for D on the zone)
      if (s.sf.grad && tau > SOFT_EPS)
        gfloss += s.lam[i] * c_floss[i] * (soft_tau_slope((-x - edge) / tau) - soft_tau_slope((x - edge) / tau));
"""
LIMIT_SOL = r"^      adj_row_impedance\((c_jsolref[^,]*), (c_jsolimp[^,]*), pos, c_dinvw\[i\], ri\);"
LIMIT = ("""      if (act) {
        limit_row_vjp(sg, pos, s.a[i], s.v[i], s.lam[i], k, b, imp, dimp, D, dD, &pq, &pv);
        s.Pq[i] += pq;
        s.Pv[i] += pv;
      }
""", """      // (soft_adjoint: limit_row_vjp with the row's force and slope)
      const float unit = soft_scale(k, imp, (@LIMIT_IMP@)[2]), tau = s.sf.limit * unit;
      const float y = sg * s.a[i] + k * imp * pos + b * (sg * s.v[i]);
      float f, K;
      soft_limit(y, D, tau, act, &f, &K);
      pq = s.lam[i] * (K * (k * (imp + dimp * pos)) - f * (dD / D));
      pv = K * b * s.lam[i];
      s.Pq[i] += pq;
      s.Pv[i] += pv;
      if (s.sf.grad && tau > SOFT_EPS) glimit += sg * s.lam[i] * D * unit * soft_tau_slope(-y / tau);
""")
LIMIT_SUMS = (
    ("  const unsigned below = (1u << lane) - 1u;\n",
     "  const unsigned below = (1u << lane) - 1u;\n"
     "  float glimit = 0.f, gfloss = 0.f;  // (soft_adjoint: the softnesses' cotangents from the lane's rows)\n"),
    ("  if (lane == 0 && nl != ",
     "  if (s.sf.grad) {\n"
     "    glimit = warp_sum(glimit); gfloss = warp_sum(gfloss);\n"
     "    if (lane == 0) { s.gsoft[2] += glimit; s.gsoft[3] += gfloss; }\n  }\n"
     "  if (lane == 0 && nl != "))

PSI = ("#if HAS_CONDIM4\n  float AWv[3], AWa[3], AWl[3];\n" + surrogate.PSI_CALL4 + "#else\n" + surrogate.PSI_CALL3
       + "#endif\n",
       """  float AWv[3], AWa[3], AWl[3], gth[3];  // (soft_adjoint: contact_psi_vjp with the softened rows)
  const SoftImp si = {D, dD, b, k * imp * d, k * (imp + dimp * d), soft_scale(k, imp, PSOLIMP(pair)[2])};
  const bool active = soft_contact_vjp(Vv, Va, Vl, Ov, Oa, Ol, fr, mu, soft_mus(pair), dim, si, s.sf, Wv, Wa, Wl, AWv,
                                       AWa, AWl, cot, cot + 4, gth);
  if (s.sf.grad) { cs[CS_N] = gth[0]; cs[CS_N + 1] = gth[1]; }
""")
STOP_GRAD = ("  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n",
             "  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n"
             "  if (s.sf.stop_grad)  // (soft_adjoint: the point and the frame are constants)\n"
             "    for (int t = 1; t < 13; t++) cot[t] = 0.f;\n"
             "  if (s.clip && !b1) clip_world(s, c, fr, cot);  // (grad_clip)\n")
PRIMITIVE = ("  if (zone) {  // the primitive's VJP", """#if CC_COOP_ON
  float nf[3];
  if (active && s.sf.stop_grad && CC_COOP_PAIR(pair) && crec.kind == 1 && soft_deepest(s, pair, crec, d, p, nf)) {
    soft_distance_vjp(s, b1, b2, p, nf, cot[0], fg);  // (soft_adjoint: no replay for the distance alone)
    if (!b1) for (int t = 0; t < 6; t++) fg[t] = 0.f;
    crec.kind = -1;
  } else
#endif
  if (active) {  // the primitive's VJP""")

CONTACT_LOOP = (
    ("adj_contacts(Adj& s, int lane, float* dbg_in) {",
     "adj_contacts(Adj& s, const SoftReplay* geo, int lane, float* dbg_in) {"),
    ("    float cw[CS_N];", "    float cw[CS_N + SOFT_CON];"),
    ("    for (int k = 0; k < CS_N; k++) cw[k] = 0.f;", "    for (int k = 0; k < CS_N + SOFT_CON; k++) cw[k] = 0.f;"),
    ("  for (int c0 = 0; c0 < ncon; c0 += 32) {\n    const int c = c0 + lane, nb = min(32, ncon - c0);\n",
     "  const int ntot = ncon + uniform_int(s.npre, 8);  // (soft_adjoint: the precontact contacts after the tape's)\n"
     "  if (s.clip) clip_begin(s, ntot, lane);\n"
     "  for (int c0 = 0; c0 < ntot; c0 += 32) {\n    const int c = c0 + lane, nb = min(32, ntot - c0);\n"),
    ("    if (use && (zone || dbg)) {  // a contact without a quadratic row adds nothing (MuJoCo Warp's "
     "_contact_any_active)\n",
     "    if (c >= ncon && c < ntot) {  // (soft_adjoint)\n"
     "      cb = adj_separated_contact(s, s.pre + SOFT_HEAD_WORDS + SOFT_ROW_WORDS * (c - ncon), cw);\n"
     "    } else if (use && r0x < NEFC) {  // (soft_adjoint: a contact without a quadratic row can have a slope)\n"),
    ("    const unsigned skip = __ballot_sync(0xffffffffu, on && !use)",
     "    if (s.clip && c < ntot)  // (grad_clip)\n"
     "      clip_store(s, c, c < ncon ? pair : (int)__float_as_uint(s.pre[SOFT_HEAD_WORDS + SOFT_ROW_WORDS * (c - ncon)]),\n"
     "                 cb >= 0, c < ncon && !(cb & 255), cw);\n"
     "    if (s.sf.grad) soft_total(s, cw + CS_N, lane);\n"
     "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use)"))

SOLVES_SIG = ("void adj_solves(Adj& s, const float* rec, int lane) {",
              "void adj_solves(Adj& s, const float* rec, const SoftReplay* geo, int lane) {")
SUBSTEP = (("  // A0\n", "  SoftReplay geo[SOFT_BATCHES];  // (soft_adjoint: the lane's contacts)\n  // A0\n"),
           ("  adj_solves(s, rec, lane);", "  soft_replay(s, geo, lane);\n  adj_solves(s, rec, geo, lane);"),
           ("adj_contacts<true>(s, lane,", "adj_contacts<true>(s, geo, lane,"),
           ("adj_contacts<false>(s, lane,", "adj_contacts<false>(s, geo, lane,"))
_POSES = r"  for \(int g = lane; g < NGEOMC; g \+= 32\) \{  // geom_poses \(step\.py\)\n(?:.*\n)*?  \}\n"
_UNION_POSES = r"^          float gx\[NGEOMC\]\[3\], gq\[NGEOMC\]\[4\];[^\n]*\n"  # (FIELDS has them)
KERNEL_SIG = (surrogate.KERNEL_SIG[0], "                          const float* ctrl ADJ_SOFT_PARAM, const float* soft, "
              "int stop_grad, const float* pre,\n                          int only, float* clip, float* gsoft) {\n")
KERNEL_INIT = (surrogate.KERNEL_INIT[0], surrogate.KERNEL_INIT[0] + "  if (lane == 0) {  // (soft_adjoint)\n"
               "    s.sf = soft_load(soft + (size_t)w * SOFT_PARAMS, stop_grad, gsoft != nullptr);\n"
               "    s.clip = clip ? clip + (size_t)w * CLIP_WORDS : nullptr;\n  }\n"
               "  if (lane < SOFT_PARAMS) s.gsoft[lane] = 0.f;\n")
KERNEL_END = ("  if (lane == 0) info[w] = s.flags;\n", "  if (lane == 0) info[w] = s.flags;\n"
              "  if (gsoft && lane < SOFT_PARAMS) gsoft[(size_t)w * SOFT_PARAMS + lane] = s.gsoft[lane];  // (soft_adjoint)\n")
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
         "                           int only, float* clip, float* gsoft) {"),
        ("ADJ_SOFT_ARG(clamp_soft));", "ADJ_SOFT_ARG(clamp_soft), soft, stop_grad, pre, only, clip, gsoft);"))


def _rep(src, a, b, first=False):
    if first and a in src:
        return src.replace(a, b, 1)
    if src.count(a) != 1:
        raise RuntimeError(f"forest_engine.soft_adjoint: anchor found {src.count(a)} times: {a[:90]!r}")
    return src.replace(a, b)


def _edit(src, edits):
    for a, b in edits:
        src = _rep(src, a, b)
    return src


def _find(pattern, src, what):
    found = re.findall(pattern, src, flags=re.M)
    if len(found) != 1:
        raise RuntimeError(f"forest_engine.soft_adjoint: {what} found {len(found)} times")
    return found[0]


def _function(src, head):
    """The text of the device function whose definition starts with head."""
    i = src.index(head)
    return src[i:src.index("\n}\n", i) + 3]


def _share_replay(contact_one, faces):
    """(adj_contact_one with the replay it is given, soft_replay's lines of the same replay, SoftReplay's members for the
    call's own outputs)."""
    call = _find(r"^  const int br = (adj_pair_geom[^\n]*;)\n", contact_one, "adj_contact_one's replay")
    margin = re.findall(r"^  d = RSUB\(d, PMARGIN\(pair\)\);[^\n]*\n", contact_one, flags=re.M)
    rec, vertex = "&crec" in call, "&mvid" in call  # (cylccd's record; model_hooks.ADJ_MESH's plane-mesh vertex)
    fill = ["o.rec.kind = -1;"] * rec + ["o.mvid = -1;"] * vertex
    if faces:
        fill.append("if (s.pre) soft_face(s.pre + SOFT_FACES + SOFT_FACE_WORDS * c, o.rec);")
    fill.append("o.br = " + call.replace("&d, p, fr, &nu", "&o.d, o.p, o.fr, &o.nu").replace("&crec", "&o.rec")
                .replace("&mvid", "&o.mvid"))
    if margin:
        fill.append("o.d = RSUB(o.d, PMARGIN(pair));")
        contact_one = _rep(contact_one, margin[0], "")
    contact_one = _rep(contact_one, ") {\n", ", const SoftReplay& rp) {  // (soft_adjoint: rp)\n", first=True)
    contact_one = _rep(contact_one, "  float d, p[3], fr[9], nu;\n",
                       "  const float d = rp.d, *p = rp.p, *fr = rp.fr, nu = rp.nu;\n")
    contact_one = _rep(contact_one, f"  const int br = {call}\n",
                       "  const int br = rp.br;\n" + "  crec = rp.rec;\n" * rec + "  mvid = rp.mvid;\n" * vertex)
    return contact_one, "\n".join("    " + x for x in fill), "CyRec rec; " * rec + "int mvid;" * vertex


def check(m, params=None):
    """ValueError for a model or per-world parameters (nablaengine.params) that this module does not take."""
    import mujoco
    from nablaengine.forest_engine import muscle
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        raise ValueError("soft_adjoint: the pyramidal friction cone only (the model has opt.cone = elliptic)")
    if m.nv > 64 or m.nbody > 64:
        raise ValueError(f"soft_adjoint: at most 64 dofs and bodies (nv {m.nv}, nbody {m.nbody})")
    if int(m.opt.noslip_iterations) > 0:
        raise ValueError("soft_adjoint: not with noslip (opt.noslip_iterations > 0)")
    if m.ntendon and (any(m.tendon_limited) or any(m.tendon_frictionloss)):
        raise ValueError("soft_adjoint: not with tendon limits or tendon friction loss")
    if muscle.applies(m):
        raise ValueError("soft_adjoint: not with muscles, activation states and other general actuators")
    refused = ("dof_frictionloss", "frictionloss_solref", "frictionloss_solimp", "object_size")
    if params and (params.invweight0 != "model" or set(refused) & set(params.fields)):
        raise ValueError(f"soft_adjoint: not with the per-world parameters {', '.join(refused)} and invweight0='per_world'")


def apply(unit, maxcon, faces=0):
    """An adjoint variant's unit (jax_ffi.library_sources) with the softened rows; its <unit>_adjoint then also takes the
    worlds' PARAMS parameters each, contact_stop_grad, the precontact tables of the tape's records (table_words(maxcon, faces)
    words each; null: none), the one substep to run (-1: all), grad_clip's store (null: no clip) and the parameters'
    cotangents to write (null: not asked for)."""
    row0 = adjoint.contact_row_line(unit)
    limits = _function(unit, "void adj_limits(Adj& s, int lane")
    limit_row = _find(r"^(      const int r = [^\n]*nl \+[^\n]*)\n", limits, "adj_limits' limit row")
    contacts = _function(unit, "void adj_contacts(Adj& s, int lane")
    use = _find(r"^(    const bool use = [^;]*;[^\n]*)\n", contacts, "adj_contacts' selection")
    poses = _find(_POSES, contacts, "adj_contacts' geom poses")
    call = _find(r"adj_contact_one\(s, c, [^()\n]*\)", contacts, "adj_contacts' call of adj_contact_one")
    used = _find(r"^      if \(zone(?: && dr != ADJ_NO_REPLAY)?\) cb = ", contacts, "adj_contacts' use of a contact")
    one = _function(unit, "float adj_contact_one(Adj& s, int c, int pair")
    new_one, replay, members = _share_replay(one, faces)
    substep = _function(unit, "void adj_substep(Adj& s, const float* rec")
    ref, imp = _find(LIMIT_SOL, limits, "adj_limits' solref and solimp")
    sol = {"@LIMIT_SOL@": f"{ref}, {imp}", "@LIMIT_IMP@": imp}
    new_limits = _edit(limits, (*LIMIT_SUMS, LIMIT))
    floss = "c_floss[i] > 0.f" in limits
    if floss:
        sol["@FLOSS_SOL@"] = _find(FLOSS, limits, "adj_limits' friction loss row")
        new_limits = re.sub(FLOSS, lambda _: FLOSS_NEW, new_limits)
    words = (f"#define SOFT_MAXPRE {maxcon}\n#define SOFT_HEAD_WORDS {HEAD_WORDS}\n#define SOFT_ROW_WORDS {ROW_WORDS}\n"
             f"#define SOFT_TABLE_WORDS {table_words(maxcon, faces)}\n#define SOFT_FACE_WORDS {FACE_WORDS}\n"
             f"#define SOFT_FACES {table_words(maxcon) if faces else 0}  // the EPA faces' offset (0: none)\n")
    shared = (REPLAY.replace("@MEMBERS@", members).replace("@POSES@", poses.rstrip("\n"))
              .replace("@PAIR@", adjoint.contact_pair_lines(unit)).replace("@USE@", use).replace("@REPLAY@", replay))
    hessian = (HESSIAN.replace("@FLOSS@", FLOSS_HESSIAN if floss else "").replace("@LIMIT_ROW@", limit_row)
               .replace("@ROW0@", row0).replace("@USE@", use))
    for key, expr in sol.items():
        hessian, new_limits = hessian.replace(key, expr), new_limits.replace(key, expr)
    new_substep = substep
    for a, b in SUBSTEP:
        if a not in substep:
            raise RuntimeError(f"forest_engine.soft_adjoint: adj_substep's {a!r}")
        new_substep = new_substep.replace(a, b)
    end = surrogate.ADJ_STRUCT[0]
    for old, new in (
            (contacts, _edit(contacts, ((poses, ""), (call, call[:-1] + ", geo[c >> 5])"),
                                        (used, used.replace("zone", "soft_used(cw)")), *CONTACT_LOOP))),
            (limits, new_limits), (one, new_one), (substep, new_substep)):
        unit = _rep(unit, old, new)
    unit = _edit(unit, (
        (STRUCT_ANCHOR, f"#define SOFT_PARAMS {PARAMS}\n" + STRUCT + STRUCT_ANCHOR),
        (_find(_UNION_POSES, unit, "Adj's geom poses"), ""),
        (end, end[:-len("};")] + FIELDS.lstrip("\n") + "};"),
        (DEVICE_ANCHOR, words + grad_clip.DEVICE + DEVICE + shared + DEVICE_ANCHOR), DECL, SOLVES_SIG, SOLVE,
        PSI, STOP_GRAD, PRIMITIVE, (HESSIAN_ANCHOR, hessian + HESSIAN_ANCHOR), KERNEL_SIG, KERNEL_INIT, KERNEL_LOOP,
        KERNEL_STEP, KERNEL_END, *UNIT))
    return unit + grad_clip.KERNELS

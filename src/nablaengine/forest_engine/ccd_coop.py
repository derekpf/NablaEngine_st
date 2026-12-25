"""The cooperative VJP pass of the forest engine's native-CCD box-box contacts (DK_CCD_COOP, default 1)."""

HEAD = r"""#ifndef DK_CCD_COOP
#define DK_CCD_COOP 1  // (forest_engine.ccd_coop; sm_90: nablaengine.cuda.forest_hold_defines)
#endif
#define CC_COOP_ON (DK_CCD_COOP && CY_REC)
#ifndef CC_TEST_RECHECK
#define CC_TEST_RECHECK 0  // (tests: 1 fails every record's check in cc_dir: the full replay's path)
#endif
#define CC_COOP_PAIR(pair) (BOX_BOX_CCD && c_gtype[PG1(pair)] == 3 && c_gtype[PG2(pair)] == 3)
#if CC_COOP_ON
#define CC_REC_PARAM , CyRec& crec
#define CC_REC_ARG , crec
#else
#define CC_REC_PARAM
#define CC_REC_ARG
#endif
"""

DEFER = """#if CC_COOP_ON
    if (cot && crec && crec->kind == 1 && t1 == 3 && t2 == 3) return br;  // (ADJ_CCD_DEFER: forest_engine.ccd_coop's
    // pass, cc_coop, takes its VJP)
#endif
"""

DEVICE = r"""#if CC_COOP_ON
#define CC_NJ (6 / CY_NT)  // jobs (direction groups) per pair
// (forest_engine.ccd_coop) job jj of box-box pair `pair`: one DN pass from the record rec (kind 1) along geom 2's pose
// directions CY_NT jj .. CY_NT jj + CY_NT - 1 (cyc_tangents), out[k] = sum over the pair's contacts i < nm (slots sl[i];
// cr[i]: d bar, p bar, n bar) of cr . (dist', pos', nrm') of direction CY_NT jj + k. Returns whether the record gave the
// contacts cb (dist, pos, frame: the forward's bits)
__device__ __noinline__ bool cc_dir(const float (*gx)[3], const float (*gq)[4], int pair, int jj, CyRec* rec, int nm,
                                    const int* sl, const float (*cr)[7], const float (*cb)[13], float* out) {
  const int g1 = PG1(pair), g2 = PG2(pair);
  cycd::Sink d;
  cyc_tangents(3, g1, gx[g1], gq[g1], c_gsize + 3 * g1, 3, g2, gx[g2], gq[g2], c_gsize + 3 * g2, CY_NT * jj, rec, d);
  for (int k = 0; k < CY_NT; k++) out[k] = 0.f;
  bool same = true;
  for (int i = 0; i < nm; i++) {
    const int c = cyc_find(d.slot, d.n, sl[i]);
    if (c < 0) { same = false; continue; }
    // the record's check (cyc_adj's RF replay of the record, here from the pass' values: DN's values are RF's bits)
    same = same && __float_as_int(d.dist[c].v) == __float_as_int(cb[i][0]);
    for (int t = 0; t < 3; t++) same = same && __float_as_int(d.pos[c][t].v) == __float_as_int(cb[i][1 + t]);
    for (int t = 0; t < 9; t++) same = same && __float_as_int(d.fr[c][t].v) == __float_as_int(cb[i][4 + t]);
    for (int k = 0; k < CY_NT; k++) out[k] += cyc_dot(d, c, cr[i], k);
  }
  return same && !CC_TEST_RECHECK;
}
// (forest_engine.ccd_coop) the batch's deferred box-box contacts (mine: this lane's contact (pair, slot), its record
// crec and cotangent in cw[12..18]): their pose cotangents on the bodies into cw[12..23] (geom 2's: the pair's sum on its
// leader lane, zeros on its other contacts')
__device__ __forceinline__ void cc_coop(Adj& s, int lane, bool mine, int pair, int slot, float* cw, const CyRec& crec) {
  if (!__ballot_sync(0xffffffffu, mine)) return;  // (uniform)
  const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);  // this lane's pair's lanes
  const bool lead = mine && __ffs(grp) - 1 == lane;
  const unsigned L = __ballot_sync(0xffffffffu, lead);
  const int nj = CC_NJ * __popc(L), u0 = __popc(L & ((1u << lane) - 1u));  // jobs; this leader's pair index
  float gb[12];
#pragma unroll
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
  bool bad = false;  // (the leader: a job of its pair failed the record's check)
#pragma unroll 1
  for (int i0 = 0; i0 < nj; i0 += 32) {  // (uniform)
    const int t = i0 + lane, u = t < nj ? t / CC_NJ : 0, jj = t - CC_NJ * u;
    int c = 0;  // the leader lane of pair u: the last lane c with leaders(lanes < c) <= u
#pragma unroll
    for (int b = 16; b; b >>= 1)
      if (__popc(L & ((1u << (c + b)) - 1u)) <= u) c += b;
    const unsigned gm = __shfl_sync(0xffffffffu, grp, c);
    const int pr = __shfl_sync(0xffffffffu, pair, c);
    CyRec r;  // the leader's record (the fields cy_pair reads with kind 1)
    r.kind = __shfl_sync(0xffffffffu, crec.kind, c);
    r.n = __shfl_sync(0xffffffffu, crec.n, c);
#pragma unroll
    for (int k = 0; k < 3; k++) {
      r.v1[k] = __shfl_sync(0xffffffffu, crec.v1[k], c);
      r.v2[k] = __shfl_sync(0xffffffffu, crec.v2[k], c);
      r.fv[k] = __shfl_sync(0xffffffffu, crec.fv[k], c);
      r.c[k] = __shfl_sync(0xffffffffu, crec.c[k], c);
    }
    r.v1[3] = r.v2[3] = 0;
    int sl[4], nm = 0;
    float cr[4][7], cb[4][13];
    unsigned mm = gm;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // the pair's contacts in lane order (CY_SINK_MAX 4)
      const int src = mm ? __ffs(mm) - 1 : c;
      sl[i] = __shfl_sync(0xffffffffu, slot, src);
#pragma unroll
      for (int k = 0; k < 7; k++) cr[i][k] = __shfl_sync(0xffffffffu, cw[12 + k], src);
      cb[i][0] = __shfl_sync(0xffffffffu, crec.dist, src);  // (its bits: the forward's contact)
#pragma unroll
      for (int k = 0; k < 3; k++) cb[i][1 + k] = __shfl_sync(0xffffffffu, crec.pos[k], src);
#pragma unroll
      for (int k = 0; k < 9; k++) cb[i][4 + k] = __shfl_sync(0xffffffffu, crec.fr[k], src);
      if (mm) { nm++; mm &= mm - 1u; }
    }
    float g[CY_NT];
    bool ok = true;
    if (t < nj) ok = cc_dir(s.gx, s.gq, pr, jj, &r, nm, sl, cr, cb, g);
    else
      for (int k = 0; k < CY_NT; k++) g[k] = 0.f;
    const unsigned okm = __ballot_sync(0xffffffffu, ok);
#pragma unroll
    for (int k = 0; k < 6; k++) {  // direction k of this leader's pair: job CC_NJ u0 + k / CY_NT, its tangent k % CY_NT
      const int sk = CC_NJ * u0 + k / CY_NT - i0;
      const float x = __shfl_sync(0xffffffffu, g[k % CY_NT], sk & 31);
      if (lead && sk >= 0 && sk < 32) {
        gb[6 + k] = x;
        bad = bad || !((okm >> sk) & 1u);
      }
    }
  }
  bad = __shfl_sync(0xffffffffu, bad, __ffs(grp) - 1);  // (the pair's leader's verdict)
  if (mine) {
    const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
    const float *p1 = s.gx[g1], *p2 = s.gx[g2];
    if (bad)  // (rare) a record that does not reproduce the forward's contact: the pair's contacts search on their lanes
      cyc_geom2(3, g1, p1, s.gq[g1], c_gsize + 3 * g1, 3, g2, p2, s.gq[g2], c_gsize + 3 * g2, slot, cw + 12, nullptr,
                gb + 6);
    cyc_geom1(p1, p2, crec.pos, crec.fr, cw + 12, gb);
    float fg[12];  // adj_contact_one's geom_to_body_vjp
    for (int t = 0; t < 12; t++) fg[t] = 0.f;
    if (b1) geom_to_body_vjp(p1, s.X[b1], gb, gb + 3, fg, fg + 3);
    geom_to_body_vjp(p2, s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
    for (int t = 0; t < 12; t++) cw[12 + t] = fg[t];
  }
}
#endif

"""

G2B = ("    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
       "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n")
G2B_NEW = ("#if CC_COOP_ON\n"
           "    if (CC_COOP_PAIR(pair) && crec.kind == 1) {  // the record for cc_coop (forest_engine.ccd_coop)\n"
           "      for (int t = 0; t < 4; t++) fg[t] = cot[t];\n"
           "      make_frame_vjp(fr, cot + 4, fg + 4);\n"
           "    } else\n"
           "#endif\n"
           "    {\n" + G2B + "    }\n")

ONE_HEAD = ("__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,\n"
            "                                                 float* dbg) {\n")
REC_DECL = ("  CyRec crec;  // (g1_engine.cylccd: the replay's record for the VJP's call)\n"
            "  crec.kind = -1;\n")
CALL = "adj_contact_one(s, c, pair, slot, zone, cw, dbg)"
BATCH = "    bool bad = false;\n    int cb = -1;"
SKIP = "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n"


def apply(src):
    """src (an adjoint text after g1_engine.cylccd.apply_rec, with model_hooks' ADJ_CCD branch for box-box) with the
    pass: HEAD and DEVICE ahead of adj_contacts, DEFER in the branch, the record hoisted to adj_contacts' batch, the
    deferred contact's record in adj_contact_one and cc_coop after the batch's calls."""
    def one(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError(f"ccd_coop.apply: anchor found {s.count(a)} times: {a[:70]!r}")
        return s.replace(a, b)
    ver = "    if (search && rec->kind > 0) {  // the record over RF: the forward's bits, else the full replay\n"
    src = one(src, ver, "#if CC_COOP_ON  // (box-box with adj_contact_one's record: cc_dir checks it, forest_engine.ccd_coop)\n"
                        "    if (search && rec->kind > 0 && !(!cot && rec != &lrec && t1 == 3 && t2 == 3 && BOX_BOX_CCD)) {\n#else\n"
                        + ver + "#endif\n")
    cyc = "    if (cyc_adj(CYT(t1), p1, q1, sz1, CYT(t2), p2, q2, sz2, slot, cot, gb, dist, pos, fr, crec) < 0) return -1;\n"
    src = one(src, cyc, DEFER + cyc)
    fn = "// the forward's contact `slot` of a convex pair with a cylinder (dist, pos, fr: its bits) and, with cot, its VJP"
    src = one(src, fn, HEAD + fn)
    src = one(src, ONE_HEAD, ONE_HEAD.replace("float* dbg) {", "float* dbg CC_REC_PARAM) {"))
    src = one(src, REC_DECL, "#if !CC_COOP_ON\n" + REC_DECL + "#endif\n")
    src = one(src, G2B, G2B_NEW)
    src = one(src, CALL, "adj_contact_one(s, c, pair, slot, zone, cw, dbg CC_REC_ARG)")
    src = one(src, BATCH, "#if CC_COOP_ON\n    CyRec crec;  // (forest_engine.ccd_coop: adj_contact_one's record, read by "
                          "cc_coop)\n    crec.kind = -1;\n#endif\n" + BATCH)
    src = one(src, SKIP, "#if CC_COOP_ON\n    cc_coop(s, lane, cb >= 0 && CC_COOP_PAIR(pair) && crec.kind == 1, pair, slot, "
                         "cw, crec);  // (forest_engine.ccd_coop)\n#endif\n" + SKIP)
    adj = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
    return one(src, adj, DEVICE + adj)

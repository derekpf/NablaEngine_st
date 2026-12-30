"""The forest engine's step gradient with constraint cost smoothing and precontact rows (JAX).

The forward keeps the engine's hard constraint forces; only the gradient changes. It differentiates softened constraint
rows at the forward's own hard solution (no second solve), so that it sees contacts, stick and slip, joint limits and
friction loss a little before and after they switch:

- constraint cost smoothing blends each switch over a band around it (MJX's opt.stickslip_softness, liftoff_softness,
  limit_softness and frictionloss_softness; 0: hard);
- precontact rows act on contacts still separated by less than the precontact solimp's width (opt.precontact_solimp);
- contact_stop_grad holds the contact points and frames constant (opt.contact_stop_grad);
- collision_grad_clip_wrt_med limits each geom's pose cotangent from its contacts (forest_engine.grad_clip);
- saltation adds the timing terms of contacts and joint limits that switch on or off (forest_engine.saltation).

    jax_ffi.init(model=model, foot_pairs=[])
    adj = SoftAdjoint(model, precontact=True, max_geom_pairs=12, max_contact_points=30)
    qpos1, qvel1, warm1, info, tape = jax_ffi.forward(...)         # the unchanged step
    soft = softening(stickslip=0.02, liftoff=0.02, limit=0.02, frictionloss=0.02,
                     precontact_solimp=(0.0, 0.02, 1.0, 1.0, 10.0))
    g = adj.backward(tape, friction, com, g_qpos, g_qvel, soft, substeps=1, contact_stop_grad=True)

backward returns what jax_ffi.backward returns, and the softened step's gradient by soft: the softnesses and the
precontact solimp are inputs, which can be traced, trained and differ between worlds. The rows' definitions are in
forest_engine.soft_adjoint, the separated contacts' in forest_engine.precontact. The adjoint is a library of its own next
to jax_ffi's, which stays as it is.
"""
import collections
import ctypes
import re

import numpy as np

VARIANT = (1, 3)  # the adjoint's (clamp_kv, normal): jax_ffi's normal, clamped actuator forces differentiated exactly
PREFIX = "libdk_soft"
PRE_UNIT = "precontact.cu"
_BUILT = collections.Counter()  # the SoftAdjoints of each library in this process

PRECONTACT = r"""
#include <cuda_runtime.h>
namespace {
@ENGINE@
}  // namespace
extern "C" int pre_upload(const float* p, cudaStream_t st) {
@LOAD_CONSTS@
  return (int)cudaGetLastError();
}
extern "C" int pre_launch(cudaStream_t st, int nw, int nsub, const float* tape, const float* com, const float* soft,
                          float* table, void* scratch) {
  return pre_run(st, nw, nsub, tape, com, soft, table, scratch);
}
extern "C" size_t pre_scratch(int nw, int nsub) { return pre_bytes(nw, nsub); }
"""

FFI = r"""
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "xla/ffi/api/ffi.h"
namespace ffi = xla::ffi;
@DEFINES@
extern "C" int @ADJ@_upload(const float*, cudaStream_t);
extern "C" int @ADJ@_adjoint(cudaStream_t, int, int, const float*, const float*, const float*, const float*, const float*,
                             float*, float*, float*, int*, const float*, float, const float*, int, const float*, int,
                             float*, float*
#if SALT_WORDS
                             , const float*
#endif
                             );
extern "C" void clip_sizes(long long*);
extern "C" int clip_geoms(cudaStream_t, int, const float*, float*, float*);
extern "C" int clip_sort(cudaStream_t, const float*, float*, int, void*, size_t*);
extern "C" int clip_apply(cudaStream_t, int, int, int, const float*, const float*, const float*, const float*, const float*,
                          float, float*);
extern "C" int clip_total(cudaStream_t, int, int, const float*, const int*, float*, int*);
#if PRE_WORDS
extern "C" int pre_upload(const float*, cudaStream_t);
extern "C" size_t pre_scratch(int, int);
extern "C" int pre_launch(cudaStream_t, int, int, const float*, const float*, const float*, float*, void*);
#endif
#if SALT_WORDS
extern "C" int salt_upload(const float*, cudaStream_t);
extern "C" int salt_launch(cudaStream_t, int, int, int, float, const float*, const float*, const float*, const float*,
                           float*, float*, void*, float*);
extern "C" int salt_contact_words();
extern "C" size_t salt_scratch_bytes(int, int);
#endif

static std::vector<float> g_consts[3];  // the packed constants of the adjoint, the precontact and the saltation unit
static std::mutex g_mu;
static bool g_ready[64];
extern "C" void soft_set_constants(int unit, const float* p, long long n) { g_consts[unit].assign(p, p + n); }

static ffi::Error bad(const std::string& m) { return ffi::Error::InvalidArgument("nablaengine.soft_adjoint: " + m); }
static ffi::Error cuda_error(int e, const char* what) {
  if (e == cudaSuccess) return ffi::Error::Success();
  return ffi::Error::Internal(std::string("nablaengine.soft_adjoint: ") + what + ": "
                              + (e > 0 ? cudaGetErrorString((cudaError_t)e) : "launch configuration"));
}
static ffi::Error ensure_ready(cudaStream_t st) {
  int dev = -1;
  cudaGetDevice(&dev);
  std::lock_guard<std::mutex> lock(g_mu);
  if (dev < 0 || dev >= 64) return bad("device ordinal out of range");
  if (g_ready[dev]) return ffi::Error::Success();
  int rc = @ADJ@_upload(g_consts[0].data(), st);
#if PRE_WORDS
  if (!rc) rc = pre_upload(g_consts[1].data(), st);
#endif
#if SALT_WORDS
  if (!rc) rc = salt_upload(g_consts[2].data(), st);
#endif
  if (!rc) rc = (int)cudaStreamSynchronize(st);
  if (rc) return cuda_error(rc, "constant upload");
  g_ready[dev] = true;
  return ffi::Error::Success();
}
template <class B> static bool dims_are(const B& b, std::initializer_list<int64_t> want) {
  auto d = b.dimensions();
  if (d.size() != want.size()) return false;
  size_t i = 0;
  for (int64_t n : want)
    if (d[i++] != n) return false;
  return true;
}
typedef ffi::Buffer<ffi::F32> BufF;
typedef ffi::Result<ffi::Buffer<ffi::F32>> RetF;
static ffi::Error backward_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF tape, BufF fric, BufF com, BufF gq1,
                                BufF gv1, BufF soft, BufF ctrl, int32_t substeps, int32_t stop_grad, float clip,
                                int32_t iterations, float salt_eps, RetF gq, RetF gv,
                                RetF gu, ffi::Result<ffi::Buffer<ffi::S32>> info, RetF gsoft) {
  if (tape.dimensions().size() != 2) return bad("tape must be (B, substeps * rec_words) float32");
  const int64_t B = tape.dimensions()[0];
  if (substeps < 1 || !dims_are(tape, {B, (int64_t)substeps * REC_WORDS}) || !dims_are(fric, {B})
      || !dims_are(com, {B, COM_W}) || !dims_are(gq1, {B, NQ}) || !dims_are(gv1, {B, NV}) || !dims_are(*gq, {B, NQ})
      || !dims_are(*gv, {B, NV}) || !dims_are(*gu, {B, GRAD_W}) || !dims_are(*info, {B})
      || !dims_are(soft, {B, SOFT_PARAMS})
      || !(dims_are(*gsoft, {B, SOFT_PARAMS}) || dims_are(*gsoft, {B, 0})))
    return bad("shapes: tape (B, substeps * rec_words), friction (B,), com (B, com_words), cotangents (B, nq), (B, nv), "
               "softening (B, SOFT_PARAMS), its gradient (B, SOFT_PARAMS) or (B, 0)");
  if (SALT_WORDS && !dims_are(ctrl, {B, NU})) return bad("saltation needs the step's ctrl, (B, nu)");
  if (B * substeps > INT_MAX) return bad("B too large");
  if (B == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  auto allocate = [&](size_t bytes) -> float* {
    std::optional<void*> a = scratch.Allocate(std::max<size_t>(bytes, 1), 16);  // (0 bytes: a null pointer)
    return a ? static_cast<float*>(*a) : nullptr;
  };
  const ffi::Error no_memory = ffi::Error::Internal("nablaengine.soft_adjoint: no scratch memory");
  float* table = nullptr;
#if PRE_WORDS
  float* const work = allocate(pre_scratch((int)B, substeps));
  if (!work || !(table = allocate((size_t)B * substeps * PRE_WORDS * sizeof(float)))) return no_memory;
  if (int rc = pre_launch(st, (int)B, substeps, tape.typed_data(), com.typed_data(), soft.typed_data(), table, work))
    return cuda_error(rc, "k_precontact launch");
#elif SALT_FACE_WORDS
  if (!(table = allocate((size_t)B * substeps * SALT_FACE_WORDS * sizeof(float)))) return no_memory;
#endif
#if SALT_WORDS
  float* const events = allocate((size_t)B * substeps * SALT_WORDS * sizeof(float));
  float* const contacts = allocate((size_t)B * substeps * salt_contact_words() * sizeof(float));
  float* const salt_work = allocate(salt_scratch_bytes((int)B, substeps));
  if (!events || !contacts || !salt_work) return no_memory;
  if (int rc = salt_launch(st, (int)B, substeps, iterations, salt_eps, tape.typed_data(), ctrl.typed_data(),
                           fric.typed_data(), com.typed_data(), contacts, events, salt_work, table))
    return cuda_error(rc, "k_salt_find, k_salt_solve launch");
#endif
  float* const gs_all = gsoft->dimensions()[1] ? gsoft->typed_data() : nullptr;  // (null: not asked for)
  auto adjoint = [&](const float* gqo, const float* gvo, float* gctrl, int* flags, float* gs, int only,
                     float* store) {
    return @ADJ@_adjoint(st, (int)B, substeps, tape.typed_data(), fric.typed_data(), com.typed_data(), gqo, gvo,
                         gq->typed_data(), gv->typed_data(), gctrl, flags, nullptr, 0.f, soft.typed_data(), stop_grad,
                         table, only, store, gs
#if SALT_WORDS
                         , events
#endif
                         );
  };
  if (!(clip > 0.f))
    return cuda_error(adjoint(gq1.typed_data(), gv1.typed_data(), gu->typed_data(), info->typed_data(),
                              gs_all, -1, nullptr), "k_adjoint launch");
  // a substep at a time (forest_engine.grad_clip)
  long long size[2];
  clip_sizes(size);
  const size_t n = (size_t)B * size[1];
  if (n > INT_MAX) return bad("B too large");
  size_t bytes = 0;
  if (int rc = clip_sort(st, nullptr, nullptr, (int)n, nullptr, &bytes)) return cuda_error(rc, "clip_sort");
  float *store = allocate(B * size[0] * sizeof(float)), *geoms = allocate(6 * n * sizeof(float)),
        *keys = allocate(n * sizeof(float)), *sorted = allocate(n * sizeof(float)), *temp = allocate(bytes),
        *part = allocate(B * GRAD_W * sizeof(float)), *flags = allocate(B * sizeof(int)),
        *spart = allocate(gs_all ? B * SOFT_PARAMS * sizeof(float) : 0);
  if (!store || !geoms || !keys || !sorted || !temp || !part || !flags || !spart) return no_memory;
  int rc = 0;
  for (int k = substeps - 1; k >= 0 && !rc; k--) {
    const bool last = k == substeps - 1;
    rc = adjoint(last ? gq1.typed_data() : gq->typed_data(), last ? gv1.typed_data() : gv->typed_data(),
                 last ? gu->typed_data() : part, last ? info->typed_data() : (int*)flags,
                 last || !gs_all ? gs_all : spart, k, store);
    if (!rc) rc = clip_geoms(st, (int)B, store, geoms, keys);
    if (!rc) rc = clip_sort(st, keys, sorted, (int)n, temp, &bytes);
    if (!rc)
      rc = clip_apply(st, (int)B, substeps, k, tape.typed_data(), store, geoms, keys, sorted, clip, gq->typed_data());
    if (!rc && !last)
      rc = clip_total(st, (int)B * GRAD_W, (int)B, part, (const int*)flags, gu->typed_data(), info->typed_data());
    if (!rc && !last && gs_all)
      rc = clip_total(st, (int)B * SOFT_PARAMS, 0, spart, nullptr, gs_all, nullptr);
  }
  return cuda_error(rc, "k_adjoint launch");
}
#define F32ARG .Arg<BufF>()
#define F32RET .Ret<BufF>()
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkSoftBwd, backward_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()
                                  F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG F32ARG .Attr<int32_t>("substeps")
                                  .Attr<int32_t>("stop_grad").Attr<float>("clip").Attr<int32_t>("iterations")
                                  .Attr<float>("salt_eps")
                                  F32RET F32RET F32RET .Ret<ffi::Buffer<ffi::S32>>() F32RET);
"""


def library_sources(m, *, com_body=None, params=None, terrain=None, max_contacts=None, max_rows=None, precontact=False,
                    max_geom_pairs=None, max_contact_points=None, saltation=False, arch=None):
    """({unit: source}, [the packed constants of the adjoint, the precontact and the saltation unit], {unit: -D options}):
    jax_ffi's VARIANT adjoint unit with forest_engine.soft_adjoint's rows, forest_engine.precontact's unit (with
    precontact), forest_engine.saltation's (with saltation) and the FFI unit."""
    from nablaengine import cuda, dist_query, engines, jax_ffi
    from nablaengine.forest_engine import grad_clip, precontact as pre, saltation as salt, soft_adjoint
    soft_adjoint.check(m, params)
    kw = dict(max_contacts=max_contacts, max_rows=max_rows, params=params)
    base, consts, defines = jax_ffi.library_sources(m, [], forward_unit=True, target=arch, terrain=terrain,
                                                    com_body=com_body, variants=(VARIANT,), **kw)
    tag = jax_ffi._tag(VARIANT)
    adj, ffi, words = f"{tag}.cu", base["dk_ffi.cu"], 0
    # (without jax_ffi.latency_mode's warps per world: one here)
    units, consts, defines = {}, [consts], {adj: [d for d in defines[adj] if not d.startswith("-DDK_ADJ_WARPS=")]}
    faces = 0
    pre_faces = None
    salt_face_words = 0
    if precontact and m.npair:
        pre.check(m, terrain)
        wide = pre.widened(m)
        engines.prefer_forest(wide)
        e = dist_query.engine_text(wide, [], com_body, who="nablaengine.soft_adjoint", **kw)
        cull = (max_geom_pairs, max_contact_points)
        table = pre.capacity(m, *cull)[1]
        faces = int(re.search(r"#define MAXCON (\d+)", e["engine"]).group(1)) if pre.has_faces(m) else 0
        engine = pre.core_faces(pre.run_time_width(e["engine"]), faces)
        words = soft_adjoint.table_words(table, faces)
        units[PRE_UNIT] = (PRECONTACT.replace("@LOAD_CONSTS@", e["load"])
                           .replace("@ENGINE@", engine + pre.kernel(m, *cull, faces=faces)))
        consts.append(e["consts"])
        defines[PRE_UNIT] = cuda.forest_hold_defines(arch, units[PRE_UNIT], [])
        units[adj] = soft_adjoint.apply(base[adj], table, faces)
    else:
        units[adj] = soft_adjoint.apply(base[adj], 0)
    if saltation:
        salt.check(m, terrain)
        e = dist_query.engine_text(m, [], com_body, terrain=terrain, who="nablaengine.soft_adjoint", **kw)
        if not precontact and terrain is None and m.npair and pre.has_faces(m):
            faces = int(re.search(r"#define MAXCON (\d+)", e["engine"]).group(1))
            salt_face_words = soft_adjoint.table_words(0, faces)
            units[adj] = soft_adjoint.apply(base[adj], 0, faces)
            pre_faces = (salt_face_words, soft_adjoint.table_words(0), True)
        elif precontact and faces:
            pre_faces = (words, soft_adjoint.table_words(table), False)
        units[adj] = salt.apply(units[adj], m.nv)
        units[salt.UNIT_NAME] = salt.unit(e["engine"], e["load"], m.nv, bool(m.neq), pre_faces=pre_faces)
        if terrain is not None:
            units[salt.UNIT_NAME] += dist_query.terrain_unit("salt", e["ter"])
        consts += [np.zeros(0, np.float32)] * (2 - len(consts)) + [e["consts"]]
        defines[salt.UNIT_NAME] = cuda.forest_hold_defines(arch, units[salt.UNIT_NAME], [])
    shape = lambda pattern: re.search(pattern, ffi).group(1)
    defs = [(n, shape(rf"#define {n} (\d+)")) for n in ("NQ", "NV", "NU", "REC_WORDS")]
    defs += [("COM_W", shape(r"dims_are\(com, \{B, (\d+)\}\)")), ("GRAD_W", shape(r"dims_are\(\*gu, \{B, (\w+)\}\)")),
             ("PRE_WORDS", words), ("SOFT_PARAMS", soft_adjoint.PARAMS),
             ("SALT_WORDS", salt.table_words(m.nv) if saltation else 0), ("SALT_EVENTS", salt.MAX_EVENTS),
             ("SALT_FACE_WORDS", salt_face_words)]
    units[grad_clip.UNIT_NAME] = grad_clip.UNIT
    defines[grad_clip.UNIT_NAME] = []
    units["dk_ffi.cu"] = (FFI.replace("@DEFINES@", "\n".join(f"#define {k} {v}" for k, v in defs))
                          .replace("@ADJ@", tag))
    defines["dk_ffi.cu"] = []
    return units, consts, defines


def softening(stickslip=0.0, liftoff=0.0, limit=0.0, frictionloss=0.0, precontact_solimp=None):
    """The parameters of SoftAdjoint.backward, float32 (9,): MJX's softnesses (0: hard rows), then the precontact solimp
    (None: no precontact rows). Of traced values the range is not checked: a negative softness counts as 0."""
    import jax
    import jax.numpy as jnp
    values = (stickslip, liftoff, limit, frictionloss, (0.0,) * 5 if precontact_solimp is None else precontact_solimp)
    if [np.shape(x) for x in values] != [()] * 4 + [(5,)]:
        raise ValueError("soft_adjoint: scalar softnesses and a precontact_solimp of 5 values")
    for i, x in enumerate(values):
        if not isinstance(x, jax.core.Tracer) and not (np.isfinite(x).all() and (i == 4 or x >= 0)):
            raise ValueError("soft_adjoint: softnesses must be finite and >= 0, precontact_solimp finite")
    return jnp.concatenate([jnp.asarray(x, jnp.float32).reshape(-1) for x in values])


class SoftAdjoint:
    """The softened adjoint of the current jax_ffi library's steps (module docstring), built on first use and cached on
    disk as jax_ffi's libraries.

    model, params, terrain, max_contacts, max_rows: those of the current library's jax_ffi.init, else a ValueError (the
    forest engine, without foot pairs and actuator models); its terrain (jax_ffi.set_terrain) is this adjoint's too.
    precontact: with precontact rows, of any solimp. max_geom_pairs, max_contact_points: MJX's culling of the contacts
    that take them (forest_engine.precontact; None: none). saltation: with the timing terms of forest_engine.saltation."""

    def __init__(self, model, *, params=None, terrain=None, max_contacts=None, max_rows=None, precontact=False,
                 max_geom_pairs=None, max_contact_points=None, saltation=False):
        import jax
        from nablaengine import cuda, dist_query, jax_ffi
        from nablaengine.params import as_params
        info, params = jax_ffi.init(), as_params(params)
        if info["engine"] != "forest" or info["foot_pairs"] or info["actuator"]:
            raise ValueError("soft_adjoint: the forest engine's builds without foot pairs and actuator models only")
        units, consts, defines = library_sources(
            model, com_body=info["com_body"], params=params, terrain=terrain, max_contacts=max_contacts, max_rows=max_rows,
            precontact=precontact, max_geom_pairs=max_geom_pairs, max_contact_points=max_contact_points,
            saltation=saltation, arch=info["arch"])
        built = (consts[0].tobytes(), *jax_ffi.capacity(model, terrain, max_contacts, max_rows)[2:],
                 params.key() if params else None, terrain.key() if terrain else None)
        if built != (jax_ffi._STATE["consts"].tobytes(), *(info[k] for k in ("maxcon", "nefc", "params", "terrain"))):
            raise ValueError("soft_adjoint: not the model and build options of the current jax_ffi library")
        flags = cuda.arch_flags(None, info["arch"])
        unit_arch = {n: flags for n in units} if flags != [f"-arch={info['arch']}"] else None
        path, _, key = jax_ffi._build(units, defines, info["arch"], jax.ffi.include_dir(), np.concatenate(consts),
                                      unit_arch, prefix=PREFIX)
        lib = jax_ffi.load_library(path)
        for unit, c in enumerate(consts):
            c = np.ascontiguousarray(c, np.float32)
            lib.soft_set_constants(ctypes.c_int(unit), ctypes.c_void_p(c.ctypes.data), ctypes.c_longlong(len(c)))
        if terrain is not None:
            dist_query.jax_terrain_hooks(lib, [jax_ffi._tag(VARIANT)] + ["salt"] * saltation,
                                         who="nablaengine.soft_adjoint")
        self.info, self.precontact, self.saltation, self._lib = info, precontact, saltation, lib
        # (each has a library of its own; names that repeat from run to run, for JAX's compilation cache)
        _BUILT[key] += 1
        self._target = f"dk_soft_bwd_{key[:8]}_{_BUILT[key]}"
        jax.ffi.register_ffi_target(self._target, jax.ffi.pycapsule(lib.DkSoftBwd), platform="CUDA")

    def backward(self, tape, friction, com, g_qpos, g_qvel, soft, *, substeps, soft_grad=True,
                 contact_stop_grad=False, collision_grad_clip_wrt_med=0.0, ctrl=None, iterations=10,
                 saltation_eps=1e-3):
        """jax_ffi.backward of a tape with the softened rows: (g_qpos, g_qvel, g_ctrl, info, g_soft), then g_params and
        g_friction in a build with params. soft: softening()'s parameters, (9,) or one row per world, (B, 9); g_soft: each
        world's gradient by its own, (B, 9), or None with soft_grad False, which saves its time. The precontact solimp
        takes part in a precontact build only. collision_grad_clip_wrt_med: forest_engine.grad_clip's k (0: no clip), whose
        median is over the worlds of the call. In a build with saltation: ctrl and iterations, those of jax_ffi.forward,
        and saltation_eps (m), which bounds the terms of grazing gaps."""
        import jax
        import jax.numpy as jnp
        clip = np.float32(collision_grad_clip_wrt_med)
        if not 0 <= clip < np.inf:
            raise ValueError("soft_adjoint: collision_grad_clip_wrt_med must be finite and >= 0")
        B, f32, info = tape.shape[0], jnp.float32, self.info
        if self.saltation:
            if ctrl is None or not 0 <= np.float32(saltation_eps) < np.inf:
                raise ValueError("soft_adjoint: saltation needs the step's ctrl and a finite saltation_eps >= 0")
        else:
            ctrl = jnp.zeros((B, 0), f32)
        nu, npw = info["nu"], info["param_words"]
        outs = [jax.ShapeDtypeStruct((B, n), f32) for n in (info["nq"], info["nv"], nu + (npw + 1 if npw else 0))]
        soft = jnp.broadcast_to(soft, (B, soft.shape[-1]))
        outs += [jax.ShapeDtypeStruct((B,), jnp.int32), jax.ShapeDtypeStruct((B, soft.shape[1] if soft_grad else 0), f32)]
        gq, gv, gu, flags, gs = jax.ffi.ffi_call(self._target, outs)(
            tape, friction, com, g_qpos, g_qvel, soft, ctrl, substeps=np.int32(substeps),
            stop_grad=np.int32(bool(contact_stop_grad)), clip=clip, iterations=np.int32(iterations),
            salt_eps=np.float32(saltation_eps))
        gs = gs if soft_grad else None
        if npw:
            return gq, gv, gu[:, :nu], flags, gs, gu[:, nu:nu + npw], gu[:, nu + npw]
        return gq, gv, gu, flags, gs

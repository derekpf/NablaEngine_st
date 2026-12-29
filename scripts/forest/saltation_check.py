"""The adjoint with the timing terms (nablaengine.forest_engine.saltation) against the engine's own forward.

F(x(s)) is the outcome after some substeps along a line of start states x(s), s in [0, 1]. With a smooth window w that
is 0 at both ends, int w (grad F . dx/ds) ds = -int w' F ds, whose right side needs no gradient. A gradient that misses
the jumps of F where a constraint row switches on or off at another substep breaks this by their sum. SCENE has a body
for every way an inequality row switches, each moved alone along its line:

  by position (the acceleration jumps): a contact and a joint limit, on and off;
  by force (it does not): stick and slip and a force that reaches 0 in contacts that stay closed, and friction loss.

Prints, per case, the switches along the line and the left side with the hard gradient and with the timing terms as
fractions of the right one (least squares over random projections F of the final state), and exits with status 1 unless
the latter is within 5 % (by position; its error is O(timestep), the bound 100 / s times it) or 1 % (by force), a case has switches of its kind, and the
terms leave the gradients alone whose rows switch by force only. Last, the gradient of 8 substeps in one call against that
of the substeps one by one.

  python scripts/forest/saltation_check.py [--worlds 4096] [--timestep 0.0005]
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

SCENE = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="@H@" iterations="50" tolerance="1e-10" integrator="@INTEGRATOR@"/>
  <default><geom contype="0" conaffinity="0"/><joint damping="0.01"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1"/>
    <body name="ball" pos="0 0 0"><freejoint/><geom name="ball" type="sphere" size="0.05" mass="0.3"/></body>
    <body name="block" pos="0 1 0.049"><joint name="block" type="slide" axis="1 0 0" damping="0"/>
      <geom name="block" type="sphere" size="0.05" mass="0.5"/></body>
    <body name="lift" pos="0 2 0.05"><joint name="lift" type="slide" axis="0 0 1" damping="0"/>
      <geom name="lift" type="sphere" size="0.05" mass="0.5"/></body>
    <body name="arm" pos="0 3 1"><joint name="arm" axis="0 1 0" range="-0.5 0.5" limited="true" solreflimit="0.5 0.02"/>
      <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.02" mass="0.3"/></body>
    <body name="rub" pos="0 4 1"><joint name="rub" axis="0 0 1" frictionloss="0.05"/>
      <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.02" mass="0.3"/></body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="ball" condim="3" solref="0.5 0.02" friction="0.7 0.7 0.005 0.0001 0.0001"/>
    <pair geom1="floor" geom2="block" condim="3" friction="0.7 0.7 0.005 0.0001 0.0001"/>
    <pair geom1="floor" geom2="lift" condim="3" friction="0.7 0.7 0.005 0.0001 0.0001"/>
  </contact>
  <actuator><motor joint="block"/><motor joint="lift"/><motor joint="arm"/><motor joint="rub"/></actuator>
</mujoco>"""
BALL, BLOCK, LIFT, ARM, RUB = range(5)
# The ball's contact and the arm's limit are springs of 100 rad/s with little damping, which still push at a gap of 0 when
# they open. (name, by position, body, from (q, v), to (q, v), seconds, ctrl(time) of the body's motor); the ball's q, v:
# z and (vx, vz)
CASES = (
    ("contact on", True, BALL, (0.055, (0.4, -1.0)), (0.085, (0.4, -1.0)), 0.036, None),
    ("damped contact on", True, LIFT, (0.005, -1.0), (0.035, -1.0), 0.036, None),
    ("contact off", True, BALL, (0.0405, (0.4, -0.5)), (0.048, (0.4, 0.6)), 0.040, None),
    ("contact on and off", True, BALL, (0.051, (0.4, -1.0)), (0.071, (0.4, -1.0)), 0.080, None),
    ("limit on", True, ARM, (0.40, 3.0), (0.49, 3.0), 0.030, None),
    ("limit off", True, ARM, (0.535, 1.0), (0.510, -3.0), 0.040, None),
    ("stick and slip", False, BLOCK, (0.0, 0.02), (0.0, 0.10), 0.050, lambda t: 60.0 * np.sin(225 * t)),
    ("force to 0, closed", False, LIFT, (-0.010, 0.0), (-0.009, 0.25), 0.050, lambda t: 4.0 * np.sin(300 * t)),
    ("friction loss", False, RUB, (0.0, 0.0), (0.0, 0.3), 0.050, lambda t: 0.12 * np.sin(300 * t)),
)


def zone_words(m):
    """The words of a tape record that say which rows have a force that depends on the state."""
    from nablaengine.forest_engine import tape
    off, n = tape.layout(m)["zone"]
    return slice(off, off + n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4096)
    ap.add_argument("--timestep", type=float, default=0.0005)
    ap.add_argument("--integrator", default="Euler")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablaengine import jax_ffi, soft_adjoint

    m = mujoco.MjModel.from_xml_string(SCENE.replace("@H@", str(a.timestep)).replace("@INTEGRATOR@", a.integrator))
    info = jax_ffi.init(model=m, foot_pairs=[], variants=[soft_adjoint.VARIANT])
    plain = soft_adjoint.SoftAdjoint(m)
    timed = soft_adjoint.SoftAdjoint(m, saltation=True)
    B, nq, nv = a.worlds, m.nq, m.nv
    zone = zone_words(m)
    soft, one = soft_adjoint.softening(), jnp.ones(B, jnp.float32)
    com = jnp.zeros((B, info["com_words"]), jnp.float32)
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    qa = [0] + [int(m.joint(n).qposadr[0]) for n in ("block", "lift", "arm", "rub")]
    va = [0] + [int(m.joint(n).dofadr[0]) for n in ("block", "lift", "arm", "rub")]
    rng = np.random.default_rng(0)
    q0 = np.zeros(nq)
    q0[:7] = 0, 0, 1.0, 1, 0, 0, 0
    q0[qa[LIFT]] = 0.3
    ok = True
    print(f"{B} worlds per line, substeps of {a.timestep * 1e3:g} ms, {a.integrator}")
    print(f"{'':22s}{'switches':>9s}{'jump of a':>11s}{'hard':>10s}{'timing':>10s}   (gradient's side / F's)")
    for name, position, body, x0, x1, seconds, u in CASES:
        K = round(seconds / a.timestep)
        s = (np.arange(B) + 0.5) / B
        w, dw = np.sin(np.pi * s) ** 2, np.pi * np.sin(2 * np.pi * s)
        q, v = np.tile(q0, (B, 1)), np.zeros((B, nv))
        dq, dv = np.zeros(nq), np.zeros(nv)
        if body == BALL:
            q[:, 2], dq[2] = x0[0] + s * (x1[0] - x0[0]), x1[0] - x0[0]
            for i, k in ((0, 0), (1, 2)):
                v[:, k], dv[k] = x0[1][i] + s * (x1[1][i] - x0[1][i]), x1[1][i] - x0[1][i]
            qs, vs = list(range(7)), list(range(6))
        else:
            q[:, qa[body]], dq[qa[body]] = x0[0] + s * (x1[0] - x0[0]), x1[0] - x0[0]
            v[:, va[body]], dv[va[body]] = x0[1] + s * (x1[1] - x0[1]), x1[1] - x0[1]
            qs, vs = [qa[body]], [va[body]]
        state, tapes, ctrls = (f32(q), f32(v), jnp.zeros((B, nv), jnp.float32)), [], []
        zones = []
        for k in range(K):
            c = np.zeros((B, m.nu))
            if u is not None:
                c[:, body - 1] = u(k * a.timestep)
            ctrls.append(f32(c))
            *state, inf, tape = jax_ffi.forward(*state, ctrls[-1], one, com, iterations=50, substeps=1, tape=True)[:5]
            tapes.append(tape)
            zones.append((np.asarray(inf)[:, 2], np.asarray(tape[:, zone]).view(np.uint32)))
        qT, vT = np.asarray(state[0], np.float64), np.asarray(state[1], np.float64)
        ratios = {"hard": [], "timing": []}
        moved = 0.0
        for _ in range(6):
            wq, wv = np.zeros(nq), np.zeros(nv)  # (F's weights)
            wq[qs], wv[vs] = 20 * rng.standard_normal(len(qs)), rng.standard_normal(len(vs))
            if body == BALL:
                wq[3:7] = 0
            F = qT @ wq + vT @ wv
            grads = {}
            for key, adj in (("hard", plain), ("timing", timed)):
                gq, gv = f32(np.tile(wq, (B, 1))), f32(np.tile(wv, (B, 1)))
                for k in reversed(range(K)):
                    kw = dict(ctrl=ctrls[k], iterations=50, saltation_eps=1e-9) if key == "timing" else {}
                    gq, gv = adj.backward(tapes[k], one, com, gq, gv, soft, substeps=1, soft_grad=False, **kw)[:2]
                g = np.asarray(gq, np.float64) @ dq + np.asarray(gv, np.float64) @ dv
                ratios[key].append(((w * g).mean(), -(dw * F).mean()))
                grads[key] = g
            moved = max(moved, np.abs(grads["timing"] - grads["hard"]).max() / np.abs(grads["hard"]).max())
        r = {}
        for key, x in ratios.items():  # least squares over the weights
            x = np.array(x)
            r[key] = x[:, 0] @ x[:, 1] / (x[:, 1] @ x[:, 1]), np.abs(x[:, 0] - x[:, 1]).max() / np.abs(x[:, 1]).max()
        # substeps that change the row count (by position) or, with the same rows, the ones with a force or on their slope
        n, z = (np.array(x) for x in zip(*zones))
        new = n[1:] != n[:-1]
        by_force = ~new & (z[1:] != z[:-1]).any(-1)
        switches = f"{new.sum(0).max()} + {by_force.sum(0).max()}"
        good = r["timing"][1] < (100 * a.timestep if position else 0.01) and (position or moved == 0)
        good &= bool((new if position else by_force).any())
        ok &= good
        print(f"{name:22s}{switches:>9s}{'yes' if position else 'no':>11s}"
              f"{r['hard'][0]:10.4f}{r['timing'][0]:10.4f}   worst error {r['timing'][1]:.1e}"
              f"  terms move the gradient by {moved:.1e}  {'ok' if good else 'FAIL'}", flush=True)
    # the ball and the arm through their switches, 8 substeps a call
    q, v = np.tile(q0, (B, 1)), np.zeros((B, nv))
    q[:, 2], v[:, 2] = 0.05 + 8 * a.timestep * s, -1.0
    q[:, qa[ARM]], v[:, va[ARM]] = 0.5 - 24 * a.timestep * s, 3.0
    zero, g = jnp.zeros((B, m.nu), jnp.float32), (f32(np.ones((B, nq))), f32(np.ones((B, nv))))
    kw = dict(ctrl=zero, iterations=50)
    state = f32(q), f32(v), jnp.zeros((B, nv), jnp.float32)
    tape = jax_ffi.forward(*state, zero, one, com, iterations=50, substeps=8, tape=True)[4]
    whole = timed.backward(tape, one, com, *g, soft, substeps=8, soft_grad=False, **kw)[:3]
    ctrl = 0.0
    for part in reversed(jnp.split(tape, 8, axis=1)):
        *g, du = timed.backward(part, one, com, *g, soft, substeps=1, soft_grad=False, **kw)[:3]
        ctrl = ctrl + du
    diff = max(float(jnp.abs(x - y).max() / jnp.abs(y).max()) for x, y in zip(whole, (*g, ctrl)))
    ok &= diff < 1e-5
    print(f"8 substeps in one call: relative difference from one by one {diff:.1e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

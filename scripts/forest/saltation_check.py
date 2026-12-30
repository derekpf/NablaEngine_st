"""The adjoint with the timing terms (nablaengine.forest_engine.saltation) against the engine's own forward.

F(x(s)) is the outcome after some substeps along a line of start states x(s), s in [0, 1]. With a smooth window w that
is 0 at both ends, int w (grad F . dx/ds) ds = -int w' F ds, whose right side needs no gradient. A gradient that misses
the jumps of F where a constraint row switches on or off at another substep breaks this by their sum. ROUND has a body
for every way an inequality row switches, each moved alone along its line; CONVEX has boxes and a mesh, whose contacts
the module finds by another kernel, several at a time; COUPLED has an equality row, with which every event takes full
solves; TERRAIN has a heightfield under each body, TERRAIN_CONVEX also a box on a box:

  by position (the acceleration jumps): a contact and a joint limit, on and off;
  by force (it does not): stick and slip and a force that reaches 0 in contacts that stay closed, and friction loss.

Prints, per case, the switches along the line and the left side with the hard gradient and with the timing terms as
fractions of the right one (least squares over random projections F of the final state), and exits with status 1 unless
the latter is within 5 % (by position; its error is O(timestep), the bound 100 / s times it) or 1 % (by force), a case
has switches of its kind, and the terms leave the gradients alone whose rows switch by force only. 8 substeps a call
must give the gradient of one by one.

Last, the shortcuts, on a cube that touches a box in any orientation, nm to um deep, where a face found once is easily
taken for its opposite: the faces that the adjoint takes from the precontact rows' and the events' searches against its
own (without precontact rows, and with a saltation_eps that leaves nothing of the terms), and the small systems against
full solves.

  python scripts/forest/saltation_check.py [--worlds 4096] [--timestep 0.0005] [--integrator Euler] [PART ...]

PART: round, convex, coupled, terrain, terrain_convex, shortcuts (default: all).
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

ROUND = """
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
CONVEX = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="@H@" iterations="50" tolerance="1e-10" integrator="@INTEGRATOR@"/>
  <default><geom contype="0" conaffinity="0"/><joint damping="0.01"/></default>
  <asset><mesh name="wedge" vertex="-0.03 -0.02 0.03  0.03 -0.02 0.03  0 0.03 0.03  0.01 0 -0.04"/></asset>
  <worldbody>
    <geom name="table0" type="box" size="0.1 0.1 0.05" pos="0 0 -0.05"/>
    <geom name="table1" type="box" size="0.1 0.1 0.05" pos="0 1 -0.05"/>
    <geom name="table2" type="box" size="0.1 0.1 0.05" pos="0 2 -0.05"/>
    <geom name="table3" type="box" size="0.1 0.1 0.05" pos="0 3 -0.05"/>
    <body name="cube" pos="0 0 0" euler="0.5 0.4 0.1"><freejoint/>
      <geom name="cube" type="box" size="0.05 0.04 0.03" mass="0.3"/></body>
    <body name="slab" pos="0 1 0.049"><joint name="slab" type="slide" axis="1 0 0" damping="0"/>
      <geom name="slab" type="box" size="0.05 0.04 0.05" mass="0.5"/></body>
    <body name="press" pos="0 2 0.05"><joint name="press" type="slide" axis="0 0 1" damping="0"/>
      <geom name="press" type="box" size="0.05 0.04 0.05" mass="0.5"/></body>
    <body name="peck" pos="-0.15 3 0.04"><joint name="peck" axis="0 1 0"/>
      <geom name="peck" type="mesh" mesh="wedge" pos="0.15 0 0" mass="0.3"/></body>
  </worldbody>
  <contact>
    <pair geom1="table0" geom2="cube" condim="3" solref="0.5 0.02" friction="0.7 0.7 0.005 0.0001 0.0001"/>
    <pair geom1="table1" geom2="slab" condim="3" friction="0.7 0.7 0.005 0.0001 0.0001"/>
    <pair geom1="table2" geom2="press" condim="3" friction="0.7 0.7 0.005 0.0001 0.0001"/>
    <pair geom1="table3" geom2="peck" condim="3" solref="0.5 0.02" friction="0.7 0.7 0.005 0.0001 0.0001"/>
  </contact>
  <actuator><motor joint="slab"/><motor joint="press"/><motor joint="peck"/></actuator>
</mujoco>"""
# (a heightfield for each, so that a contact must be with the right one)
TERRAIN = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="@H@" iterations="50" tolerance="1e-10" integrator="@INTEGRATOR@"/>
  <default><geom contype="0" conaffinity="0"/><joint damping="0.01"/></default>
  <asset><hfield name="bumps" nrow="5" ncol="5" size="0.2 0.2 0.02 0.1" elevation="
    3 7 2 8 4  9 1 6 3 7  2 8 5 9 1  6 3 7 2 8  4 9 1 6 5"/></asset>
  <worldbody>
    <geom name="ground0" type="hfield" hfield="bumps"/>
    <geom name="ground1" type="hfield" hfield="bumps" pos="0 1 0.01"/>
    <geom name="ground2" type="hfield" hfield="bumps" pos="0 2 0.02"/>
    <body name="ball" pos="0.04 0.03 0"><freejoint/><geom name="ball" type="sphere" size="0.05" mass="0.3"/></body>
    <body name="foot" pos="0.02 1.01 0.05" euler="0.1 0.05 0.3">
      <joint name="foot" type="slide" axis="0 0 1" damping="0"/>
      <geom name="foot" type="box" size="0.05 0.04 0.02" mass="0.5"/></body>
    <body name="shin" pos="-0.12 2.03 0.08"><joint name="shin" axis="0 1 0"/>
      <geom name="shin" type="capsule" fromto="0.1 0 0 0.2 0.02 0" size="0.02" mass="0.3"/></body>
  </worldbody>
  <contact>
    <pair geom1="ground0" geom2="ball" condim="3" solref="0.5 0.02" friction="0.7 0.7 0.005 0.0001 0.0001"/>
    <pair geom1="ground1" geom2="foot" condim="3" friction="0.7 0.7 0.005 0.0001 0.0001"/>
    <pair geom1="ground2" geom2="shin" condim="3" solref="0.5 0.02" friction="0.7 0.7 0.005 0.0001 0.0001"/>
  </contact>
  <actuator><motor joint="foot"/><motor joint="shin"/></actuator>
</mujoco>"""
# A scene's bodies: the first has a free joint, the others one of their name and a motor; where they wait, clear of all.
COUPLED = ROUND.replace("  </worldbody>", """\
    <body name="tail" pos="0 2 1"><joint name="tail" type="slide" axis="0 0 1" damping="0"/>
      <geom type="sphere" size="0.05" mass="0.4"/></body>
  </worldbody>
  <equality><joint joint1="tail" joint2="lift"/></equality>""")
TERRAIN_CONVEX = TERRAIN.replace("  </worldbody>", """\
    <geom name="table" type="box" size="0.1 0.1 0.05" pos="0 3 -0.05"/>
    <body name="press" pos="0 3 0.05"><joint name="press" type="slide" axis="0 0 1" damping="0"/>
      <geom name="press" type="box" size="0.05 0.04 0.05" mass="0.5"/></body>
  </worldbody>""").replace("  </contact>", """\
    <pair geom1="table" geom2="press" condim="3" friction="0.7 0.7 0.005 0.0001 0.0001"/>
  </contact>""").replace("  </actuator>", '<motor joint="press"/></actuator>')
# Contacts and limits that open are springs of 100 rad/s with little damping, which still push at a gap of 0.
# (name, by position, body, from (q, v), to (q, v), seconds, ctrl(time) of the body's motor); a free body's q, v: z and
# (vx, vz)
SCENES = dict(
    round=("spheres and capsules", ROUND, dict(ball=1.0, block=0.0, lift=0.3, arm=0.0, rub=0.0), (
        ("contact on", True, "ball", (0.055, (0.4, -1.0)), (0.085, (0.4, -1.0)), 0.036, None),
        ("damped contact on", True, "lift", (0.005, -1.0), (0.035, -1.0), 0.036, None),
        ("contact off", True, "ball", (0.0405, (0.4, -0.5)), (0.048, (0.4, 0.6)), 0.040, None),
        ("contact on and off", True, "ball", (0.051, (0.4, -1.0)), (0.071, (0.4, -1.0)), 0.080, None),
        ("limit on", True, "arm", (0.40, 3.0), (0.49, 3.0), 0.030, None),
        ("limit off", True, "arm", (0.535, 1.0), (0.510, -3.0), 0.040, None),
        ("stick and slip", False, "block", (0.0, 0.02), (0.0, 0.10), 0.050, lambda t: 60.0 * np.sin(225 * t)),
        ("force to 0, closed", False, "lift", (-0.010, 0.0), (-0.009, 0.25), 0.050, lambda t: 4.0 * np.sin(300 * t)),
        ("friction loss", False, "rub", (0.0, 0.0), (0.0, 0.3), 0.050, lambda t: 0.12 * np.sin(300 * t)))),
    convex=("boxes and a mesh", CONVEX, dict(cube=1.0, slab=0.0, press=0.3, peck=-1.0), (
        ("box corner on", True, "cube", (0.062, (0.4, -1.0)), (0.092, (0.4, -1.0)), 0.036, None),
        ("box face on", True, "press", (0.005, -1.0), (0.035, -1.0), 0.036, None),
        ("mesh corner on", True, "peck", (-0.20, 6.0), (-0.05, 6.0), 0.036, None),
        ("mesh corner on and off", True, "peck", (-0.15, 6.0), (-0.03, 6.0), 0.080, None),
        ("box stick and slip", False, "slab", (0.0, 0.02), (0.0, 0.10), 0.050, lambda t: 240.0 * np.sin(225 * t)))),
    coupled=("with an equality row", COUPLED, dict(ball=1.0, block=0.0, lift=0.3, arm=0.0, rub=0.0, tail=0.3), (
        ("contact on and off", True, "ball", (0.051, (0.4, -1.0)), (0.071, (0.4, -1.0)), 0.080, None),
        ("coupled contact on", True, "lift", (0.005, -1.0), (0.035, -1.0), 0.036, None),
        ("limit on", True, "arm", (0.40, 3.0), (0.49, 3.0), 0.030, None),
        ("friction loss", False, "rub", (0.0, 0.0), (0.0, 0.3), 0.050, lambda t: 0.12 * np.sin(300 * t)))),
    terrain=("on heightfields", TERRAIN, dict(ball=1.0, foot=0.3, shin=-1.5), (
        ("sphere on", True, "ball", (0.065, (0.4, -1.0)), (0.095, (0.4, -1.0)), 0.036, None),
        ("sphere on and off", True, "ball", (0.061, (0.4, -1.0)), (0.081, (0.4, -1.0)), 0.080, None),
        ("box on", True, "foot", (0.008, -0.5), (0.020, -0.5), 0.036, None),
        ("capsule on", True, "shin", (0.03, 3.0), (0.13, 3.0), 0.036, None))),
    terrain_convex=("and a box on a box", TERRAIN_CONVEX, dict(ball=1.0, foot=0.3, shin=-1.5, press=0.3), (
        ("sphere on and off", True, "ball", (0.061, (0.4, -1.0)), (0.081, (0.4, -1.0)), 0.080, None),
        ("box on a heightfield", True, "foot", (0.008, -0.5), (0.020, -0.5), 0.036, None),
        ("box on a box", True, "press", (0.005, -1.0), (0.035, -1.0), 0.036, None))),
)


# (the hinges turn the box any way and hold it up: of two falling bodies the gap's acceleration is 0, and no
# saltation_eps then bounds its terms)
TOUCH = """
<mujoco>
  <option timestep="0.004"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <body><joint axis="1 0 0"/><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
      <body><joint axis="0 1 0"/><inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <body><joint axis="0 0 1"/><geom name="box" type="box" size="0.022 0.026 0.023" mass="0.3"/></body></body></body>
    <body name="cube"><freejoint/><geom name="cube" type="box" size="0.035 0.035 0.035" mass="0.1"/></body>
  </worldbody>
  <contact><pair geom1="box" geom2="cube"/></contact>
</mujoco>"""


def zone_words(m, max_contacts, terrain):
    """The words of a tape record that say which rows have a force that depends on the state."""
    from nablaengine.forest_engine import tape
    off, n = tape.layout(m, max_contacts, tape.kind(terrain))["zone"]
    return slice(off, off + n)


def f32(x):
    import jax.numpy as jnp
    return jnp.asarray(x, jnp.float32)


def lines(name, scene, rest, cases, a):
    """Whether the cases of a scene are as they should."""
    import jax.numpy as jnp
    from nablaengine import jax_ffi, soft_adjoint, terrain
    from nablaengine.params import PhysicsParams

    scene = scene.replace("@H@", str(a.timestep)).replace("@INTEGRATOR@", a.integrator)
    m, build = mujoco.MjModel.from_xml_string(scene), {}
    if m.nhfield:  # (as MJX's bridge has them: a plane in place of each, every prism's contact, per-world parameters)
        floors = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD]
        ground = terrain.Terrain.from_model(m, geoms=floors)
        m = mujoco.MjModel.from_xml_string(scene.replace('type="hfield" hfield="bumps"', 'type="plane" size="1 1 1"'))
        geoms = [int(g) for floor, g in zip(m.pair_geom1, m.pair_geom2) if floor in floors]
        config = terrain.TerrainConfig(geoms=geoms, floors=floors, mode="mujoco", maxcon=32 if m.npair == 3 else 48)
        build = dict(terrain=config, params=PhysicsParams(("xfrc",), xfrc_bodies=[1]))
    info = jax_ffi.init(model=m, foot_pairs=[], variants=[soft_adjoint.VARIANT], **build)
    if build:
        jax_ffi.set_terrain(ground)
    with ThreadPoolExecutor(2) as pool:  # (a compiler run each)
        plain, timed = pool.map(lambda timed: soft_adjoint.SoftAdjoint(m, saltation=timed, **build), (False, True))
    B, nq, nv = a.worlds, m.nq, m.nv
    zone = zone_words(m, info["maxcon"], build.get("terrain"))
    soft, one = soft_adjoint.softening(), jnp.ones(B, jnp.float32)
    com = jnp.zeros((B, info["com_words"]), jnp.float32)
    free, *hinged = rest
    qa, va = ({n: int(x[0]) for n, x in ((n, getattr(m.joint(n), f)) for n in hinged)} for f in ("qposadr", "dofadr"))
    rng = np.random.default_rng(0)
    q0 = m.qpos0.copy()
    q0[2] = rest[free]
    for n in hinged:
        q0[qa[n]] = rest[n]
    ok = True
    print(f"{name:22s}{'switches':>9s}{'jump of a':>11s}{'hard':>10s}{'timing':>10s}   (gradient's side / F's)")
    s = (np.arange(B) + 0.5) / B

    def line(body, x0, x1):
        """The states along a case's line, their derivative along it and the body's coordinates."""
        q, v = np.tile(q0, (B, 1)), np.zeros((B, nv))
        dq, dv = np.zeros(nq), np.zeros(nv)
        if body == free:
            q[:, 2], dq[2] = x0[0] + s * (x1[0] - x0[0]), x1[0] - x0[0]
            for i, k in ((0, 0), (1, 2)):
                v[:, k], dv[k] = x0[1][i] + s * (x1[1][i] - x0[1][i]), x1[1][i] - x0[1][i]
            return q, v, dq, dv, list(range(3)), list(range(6))  # (F takes no part of the quaternion)
        for n in (body, *(m.joint(i).name for i, j in zip(m.eq_obj1id, m.eq_obj2id) if j == m.joint(body).id)):
            q[:, qa[n]], dq[qa[n]] = x0[0] + s * (x1[0] - x0[0]), x1[0] - x0[0]
            v[:, va[n]], dv[va[n]] = x0[1] + s * (x1[1] - x0[1]), x1[1] - x0[1]
        return q, v, dq, dv, [qa[body]], [va[body]]

    for name, position, body, x0, x1, seconds, u in cases:
        K = round(seconds / a.timestep)
        w, dw = np.sin(np.pi * s) ** 2, np.pi * np.sin(2 * np.pi * s)
        q, v, dq, dv, qs, vs = line(body, x0, x1)
        state, tapes, ctrls = (f32(q), f32(v), jnp.zeros((B, nv), jnp.float32)), [], []
        zones = []
        for k in range(K):
            c = np.zeros((B, m.nu))
            if u is not None:
                c[:, hinged.index(body)] = u(k * a.timestep)
            ctrls.append(f32(c))
            *state, inf, tape = jax_ffi.forward(*state, ctrls[-1], one, com, iterations=50, substeps=1, tape=True)[:5]
            tapes.append(tape)
            zones.append((np.asarray(inf)[:, 2], np.asarray(tape[:, zone]).view(np.uint32)))
        qT, vT = np.asarray(state[0], np.float64), np.asarray(state[1], np.float64)

        def pull(adj, gq, gv, size=1, **kw):
            """The gradient of the start state and, summed, of the controls, size substeps a call."""
            du = 0.0
            for k in reversed(range(0, K, size)):
                part = tapes[k:k + size]
                if kw:
                    kw["ctrl"] = ctrls[k]
                gq, gv, g = adj.backward(jnp.concatenate(part, 1), one, com, gq, gv, soft, substeps=len(part),
                                         soft_grad=False, **kw)[:3]
                du = du + g
            return gq, gv, du

        ratios = {"hard": [], "timing": []}
        moved = calls = 0.0
        for draw in range(6):
            wq, wv = np.zeros(nq), np.zeros(nv)  # (F's weights)
            wq[qs], wv[vs] = 20 * rng.standard_normal(len(qs)), rng.standard_normal(len(vs))
            F = qT @ wq + vT @ wv
            grads = {}
            for key, adj in (("hard", plain), ("timing", timed)):
                start = f32(np.tile(wq, (B, 1))), f32(np.tile(wv, (B, 1)))
                kw = dict(iterations=50, saltation_eps=1e-9) if key == "timing" else {}
                gq, gv, du = pull(adj, *start, **kw)
                if kw and draw == 0 and u is None:
                    calls = max(float(jnp.abs(x - y).max() / jnp.maximum(jnp.abs(y).max(), 1e-9))
                                for x, y in zip(pull(adj, *start, 8, **kw), (gq, gv, du)))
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
        good &= bool((new if position else by_force).any()) and calls < 1e-5
        ok &= good
        print(f"{name:22s}{switches:>9s}{'yes' if position else 'no':>11s}"
              f"{r['hard'][0]:10.4f}{r['timing'][0]:10.4f}   worst error {r['timing'][1]:.1e}"
              f"  terms move the gradient by {moved:.1e}  8 a call {calls:.0e}  {'ok' if good else 'FAIL'}", flush=True)
    return ok


def touching(n):
    """States of TOUCH: a face of the cube on the box's, almost parallel, 0.3 to 30 um deep, the two turned any way."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(0)
    turn, zero = rng.uniform(-np.pi, np.pi, (n, 3)), np.zeros(n)
    box = Rotation.from_euler("XYZ", turn)
    a, tilt = rng.uniform(0, 2 * np.pi, n), 10 ** rng.uniform(-6, -2.5, (n, 1))
    cube = Rotation.from_rotvec(tilt * np.c_[np.cos(a), np.sin(a), zero])
    cube *= Rotation.from_rotvec(np.c_[zero, zero, rng.uniform(-np.pi, np.pi, n)])
    cube *= Rotation.from_quat(Rotation.create_group("O").as_quat()[rng.integers(0, 24, n)])
    corners = 0.035 * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    low = np.min([cube.apply(c)[:, 2] for c in corners], axis=0)
    pos = np.c_[rng.uniform(-0.05, 0.05, (n, 2)), 0.023 - low - 10 ** rng.uniform(-6.5, -4.5, n)]
    return np.c_[turn, box.apply(pos), (box * cube).as_quat()[:, [3, 0, 1, 2]]], rng.normal(0, 0.05, (n, 9))


def shortcuts(n=1 << 15):
    """Whether the faces found once and the small systems give the gradients of the adjoint's own search and full
    solves."""
    import jax.numpy as jnp
    from nablaengine import engines, jax_ffi, soft_adjoint
    from nablaengine.forest_engine import saltation

    m = mujoco.MjModel.from_xml_string(TOUCH)
    engines.prefer_forest(m)
    info = jax_ffi.init(model=m, foot_pairs=[])
    (q, v), one, ctrl = touching(n), jnp.ones(n, jnp.float32), jnp.zeros((n, 0), jnp.float32)
    com = jnp.zeros((n, info["com_words"]), jnp.float32)
    tape = jax_ffi.forward(f32(q), f32(v), f32(0 * v), ctrl, one, com, iterations=50, substeps=1, tape=True)[4]
    rng = np.random.default_rng(1)
    gq, gv = (f32(np.tile(rng.normal(size=k), (n, 1))) for k in (m.nq, m.nv))

    def gradient(adj, eps=0.0, options=None):
        kw = dict(ctrl=ctrl, iterations=50, saltation_eps=eps) if eps else {}
        soft = soft_adjoint.softening(**options or {})
        g = adj.backward(tape, one, com, gq, gv, soft, substeps=1, soft_grad=False, **kw)
        return np.concatenate([np.asarray(x, np.float64) for x in g[:2]], 1)

    def report(name, g, want, limits):
        error = np.linalg.norm(g - want, axis=1) / np.linalg.norm(want, axis=1)
        error = np.quantile(np.where(np.isfinite(error), error, np.inf), (0.5, 0.999, 1), method="nearest")
        good = all(error < limits)
        print(f"{name:42s} difference: median {error[0]:.1e}  99.9 % {error[1]:.1e}  max {error[2]:.1e}"
              f"  {'ok' if good else 'FAIL'}", flush=True)
        return good

    print(f"a cube that touches a box, {n} worlds")
    smooth = dict(stickslip=0.02, liftoff=0.02, limit=0.02, frictionloss=0.02)
    no_rows = dict(smooth, precontact_solimp=(0, 0.02, 0, 0.1, 10))  # (0 wide)
    build = lambda timed, wide: soft_adjoint.SoftAdjoint(m, saltation=timed, precontact=wide)
    with ThreadPoolExecutor(4) as pool:  # (a compiler run each)
        plain, wide, timed, both = pool.map(build, (False, False, True, True), (False, True, False, True))
    with mock.patch.object(saltation, "SMALL_ROWS", 0):
        full = build(True, False)
    hard, soft, same = gradient(plain), gradient(plain, options=smooth), (1e-5, 1e-3, 1e-3)
    ok = (report("faces of the precontact search", gradient(wide, options=no_rows), soft, same),
          report("faces of the events' search", gradient(timed, 1e20), hard, same),
          report("faces of both", gradient(both, 1e20, no_rows), soft, same),
          report("small systems, from full solves", gradient(timed, 1e-2), gradient(full, 1e-2), (1e-5, 1e-2, 1)))
    return all(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4096)
    ap.add_argument("--timestep", type=float, default=0.0005)
    ap.add_argument("--integrator", default="Euler")
    ap.add_argument("parts", nargs="*", metavar="PART", help=", ".join((*SCENES, "shortcuts")))
    a = ap.parse_args()
    parts = a.parts or (*SCENES, "shortcuts")
    if not {*SCENES, "shortcuts"}.issuperset(parts):
        ap.error(f"no such part: {parts}")
    print(f"{a.worlds} worlds per line, substeps of {a.timestep * 1e3:g} ms, {a.integrator}")
    ok = [shortcuts() if part == "shortcuts" else lines(*SCENES[part], a) for part in parts]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())

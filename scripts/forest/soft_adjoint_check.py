"""The softened adjoint (nablaengine.soft_adjoint) against a float64 reference on MuJoCo C.

Model: SCENE below, spheres and capsules on a floor (condim 1, 3 and 4) next to a two-link arm with joint limits and
friction loss, in states around contact and the limits.
Reference: the residual r(x, a) = M a - qfrc_smooth - J' f(J a - aref) with the softened row forces f, written out here,
at the state x and MuJoCo C's hard solution a*. The softened step takes a(x) = a* - (dr/da)^-1 (r(x, a*) - r(x0, a*));
its gradient is a central difference. The contacts are those of the model with its margins widened by the precontact
width; their points and frames are constants (contact_stop_grad) and their distances move with the bodies.
collision_grad_clip_wrt_med: the geoms' cotangents from the distances' derivatives, scaled per geom; and, with moving
contact points and frames (clip_exact; also on BOXES, contacts between bodies and with the world's box and capsule),
from MuJoCo C's step with the geom moved on its body.
Precontact on boxes just apart: BOXES, whose first pair is a sphere and a box, with its box's mass a parameter, a
world at a time; and
CULLED, 8 contacts without native CCD, next to a pair of boxes that touch and have no precontact rows (max_geom_pairs).
TURNED with native CCD, a corner, an edge or a face on the table: the gradient of the distance alone
(contact_stop_grad), which skips the replay of a contact at the boxes' deepest points, against the one with every
contact replayed.
Prints each option set's relative gradient error per world (qpos in tangent coordinates, qvel, ctrl), how far the options
move the gradient, and the largest relative error over the worlds of the gradient by a softness or a value of the
precontact solimp; exit status 1 if a median exceeds 1e-3 or the worst world or parameter 1e-2, if the clipped gradient of
several substeps is not that of the substeps one by one, or if SPARE bodies ahead of the scene's (more than 32 in all:
several to a lane) change it.

  python scripts/forest/soft_adjoint_check.py [--worlds 16]
"""
import argparse
import functools
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

SCENE = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.004" iterations="100" tolerance="1e-14"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1"/>
    <body name="ball" pos="0 0 0.05"><freejoint/><geom name="ball" type="sphere" size="0.05" mass="0.3"/></body>
    <body name="rod" pos="0.12 0 0.03"><freejoint/>
      <geom name="rod" type="capsule" size="0.03 0.06" euler="0 1.5707963 0" mass="0.3"/></body>
    <body name="top" pos="0.3 0 0.04"><freejoint/>
      <geom name="top" type="sphere" size="0.04" mass="0.2"/></body>
    <body name="arm" pos="-0.3 0 0.3">
      <joint name="shoulder" axis="0 1 0" range="-0.5 0.5" limited="true" frictionloss="0.3"/>
      <geom type="capsule" fromto="0 0 0 0.15 0 0" size="0.02" mass="0.3"/>
      <body name="link" pos="0.15 0 0">
        <joint name="elbow" axis="0 1 0" range="0 1.2" limited="true" frictionloss="0.1"/>
        <geom type="capsule" fromto="0 0 0 0.1 0 -0.1" size="0.02" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="ball" condim="1"/>
    <pair geom1="floor" geom2="rod" condim="3"/>
    <pair geom1="floor" geom2="top" condim="4" friction="0.8 0.8 0.02 0.0001 0.0001"/>
  </contact>
  <actuator><motor joint="shoulder"/><motor joint="elbow"/></actuator>
</mujoco>
"""
SPARE = 30  # hinged bodies that touch nothing
MANY = SCENE.replace("<body", "".join(
    f'<body pos="{i} 5 1"><joint/><geom type="sphere" size="0.05" mass="0.1"/></body>' for i in range(SPARE)) + "<body", 1)
BOXES = """
<mujoco>
  <option timestep="0.004" iterations="100" tolerance="1e-14"/>
  <default><geom contype="0" conaffinity="0" mass="0.3"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" pos="0 0 0.05"/>
    <geom name="table" type="box" size="0.3 0.3 0.05"/>
    <geom name="rail" type="capsule" size="0.03 0.2" pos="0 0.0795 0.1" euler="0 90 0"/>
    <body name="box" pos="0 0 0.111"><freejoint/><geom name="box" type="box" size="0.05 0.05 0.06"/></body>
    <body name="ball" pos="0.09 0 0.1"><freejoint/><geom name="ball" type="sphere" size="0.05"/></body>
    <body name="rod" pos="0 -0.08 0.08"><freejoint/>
      <geom name="rod" type="capsule" size="0.03 0.04" euler="0 90 0"/></body>
  </worldbody>
  <contact>
    <pair geom1="ball" geom2="box"/><pair geom1="ball" geom2="table"/><pair geom1="rail" geom2="box"/>
    <pair geom1="rod" geom2="box"/><pair geom1="rod" geom2="table"/><pair geom1="floor" geom2="box"/>
  </contact>
</mujoco>
"""
TURNED = """
<mujoco>
  <option timestep="0.004" iterations="100" tolerance="1e-14"><flag nativeccd="disable"/></option>
  <worldbody>
    <geom name="table" type="box" size="0.1 0.1 0.05" contype="0"/>
    <body name="box" pos="0 0 0.103" euler="0 0 45"><freejoint/>
      <geom name="box" type="box" size="0.1 0.1 0.05" mass="0.3" contype="0"/></body>
  </worldbody>
  <contact><pair geom1="table" geom2="box"/></contact>
</mujoco>
"""  # (8 contacts)
CULLED = TURNED.replace("</worldbody>", """
    <geom name="side" type="box" size="0.1 0.1 0.05" pos="1 0 0" contype="0"/>
    <body name="tilted" pos="1 0 0"><freejoint/>
      <geom name="tilted" type="box" size="0.1 0.1 0.05" mass="0.3" contype="0"/></body>
    <geom name="wedge" type="mesh" mesh="wedge" pos="0 5 0" contype="0"/>
  </worldbody>
  <asset><mesh name="wedge" vertex="0 0 0 0.1 0 0 0 0.1 0 0 0 0.1"/></asset>""").replace(
      "</contact>", '<pair name="culled" geom1="side" geom2="tilted"/><pair geom1="wedge" geom2="box"/></contact>')
SMOOTH = dict(stickslip=0.1, liftoff=0.3, limit=0.5, frictionloss=0.5)
PRECONTACT = dict(precontact_solimp=(0.1, 0.6, 0.1, 0.3, 3.0))
OPTIONS = {"stop_grad": {}, "stickslip": dict(stickslip=0.1), "liftoff": dict(liftoff=0.3), "limit": dict(limit=0.5),
           "frictionloss": dict(frictionloss=0.5), "smoothing": SMOOTH, "precontact": PRECONTACT,
           "all": {**SMOOTH, **PRECONTACT}, "clip": dict(collision_grad_clip_wrt_med=0.5),
           "all_clip": {**SMOOTH, **PRECONTACT, "collision_grad_clip_wrt_med": 0.5}}


def soft_relu(x):
    """softjax's c1 relu and its antiderivative."""
    t = 0.1 * x + 0.5
    mid = np.abs(x) < 5
    S = np.where(mid, 10 * t**3 * (1 - t / 2), np.maximum(x, 0))
    return S, np.where(mid, 100 * (t**4 / 4 - t**5 / 10), np.where(x > 0, x * x / 2 + 2.5, 0))


def impedance(solref, solimp, pos, h):
    """MuJoCo's stiffness, damping and impedance."""
    lo, hi, width, mid, power = solimp
    lo, hi, mid = np.clip((lo, hi, mid), 1e-4, 0.9999)
    tc, x = max(solref[0], 2 * h), min(abs(pos) / width, 1.0)
    y = x**power / mid ** (power - 1) if x <= mid else 1 - (1 - x) ** power / (1 - mid) ** (power - 1)
    return 1 / (hi * tc * solref[1]) ** 2, 2 / (hi * tc), lo + y * (hi - lo)


class Reference:
    def __init__(self, m, q, v, u, opt, culled=()):  # (culled: the pairs without precontact rows)
        self.m, self.q, self.v, self.u, self.opt = m, q, v, u, opt
        self.d = mujoco.MjData(m)
        mujoco.mj_resetData(m, self.d)
        self.d.qpos[:], self.d.qvel[:], self.d.ctrl[:] = q, v, u
        mujoco.mj_forward(m, self.d)
        self.a = self.d.qacc.copy()
        self.solimp = opt.get("precontact_solimp")
        width = self.solimp[2] if self.solimp else 0.0
        wide = m.__copy__()
        wide.pair_margin[:] = width
        wide.pair_margin[list(culled)] = 0.0
        dw = mujoco.MjData(wide)
        dw.qpos[:] = q
        mujoco.mj_forward(wide, dw)
        self.contacts = [(c.dist, c.pos.copy(), c.frame.reshape(3, 3).copy(), c.dim, c.friction.copy(),
                          [int(m.geom_bodyid[g]) for g in c.geom], c.solref.copy(), c.solimp.copy())
                         for c in dw.contact]
        self.geoms = [c.geom.copy() for c in dw.contact]
        self.shift = np.zeros(len(self.contacts))  # of the contacts' distances
        self.scale_geoms(np.ones(m.ngeom))
        self.ell = self.rows(np.zeros(m.nv), v)[1]
        self.a0 = self.residual(np.zeros(m.nv), v, u, self.a)
        H = np.zeros((m.nv, m.nv))
        for i in range(m.nv):
            e = 1e-5 * np.eye(m.nv)[i]
            H[:, i] = (self.residual(np.zeros(m.nv), v, u, self.a + e)
                       - self.residual(np.zeros(m.nv), v, u, self.a - e)) / 2e-5
        self.Hinv = np.linalg.inv(H)

    def contact_jac(self, c):
        """The contact's frame rows n, t1, t2 and the normal's angular row, at self.d's poses and the fixed point."""
        P, R = np.zeros((2, 3, self.m.nv)), np.zeros((2, 3, self.m.nv))
        for k in (0, 1):
            mujoco.mj_jac(self.m, self.d, P[k], R[k], c[1], c[5][k])
        return np.vstack([c[2] @ (P[1] - P[0]), c[2][:1] @ (R[1] - R[0])])

    def scale_geoms(self, scale):
        """The distances' Jacobians with each geom's motion scaled (the clip)."""
        self.J0 = []
        for c, geoms in zip(self.contacts, self.geoms):
            P = np.zeros((2, 3, self.m.nv))
            for k in (0, 1):
                mujoco.mj_jac(self.m, self.d, P[k], None, c[1], c[5][k])
            self.J0.append(c[2][0] @ (scale[geoms[1]] * P[1] - scale[geoms[0]] * P[0]))

    def geom_norms(self, wq, wv):
        """The norm of each geom's pose cotangent: its contacts' distance cotangents as wrenches about its centre."""
        W, x0 = np.zeros((self.m.ngeom, 6)), (np.zeros(self.m.nv), self.v, self.u)
        for i, (c, geoms) in enumerate(zip(self.contacts, self.geoms)):
            L = []
            for self.shift[i] in (1e-7, -1e-7):
                q1, v1 = self.step(*x0)
                L.append(wq @ q1 + wv @ v1)
            self.shift[i] = 0.0
            self.set(*x0)
            for g, s in zip(geoms, (-1, 1)):
                f = s * (L[0] - L[1]) / 2e-7 * c[2][0]
                W[g] += np.concatenate([f, 2 * np.cross(c[1] - self.d.geom_xpos[g], f)])
        return np.linalg.norm(W, axis=1)

    def rows(self, dq, v):
        """Row groups at self.d's state: (kind, J, D, aref, edge), their band scales."""
        m, h, groups, ell = self.m, self.m.opt.timestep, [], []
        for i in np.flatnonzero(m.dof_frictionloss):
            _, b, imp = impedance(m.dof_solref[i], m.dof_solimp[i], 0.0, h)
            D = imp / ((1 - imp) * m.dof_invweight0[i])
            groups.append(("floss", np.eye(m.nv)[i : i + 1], D, -b * v[i : i + 1], m.dof_frictionloss[i] / D))
            ell.append(m.dof_frictionloss[i] / D)
        for j in np.flatnonzero(m.jnt_limited):
            i, q = m.jnt_dofadr[j], self.d.qpos[m.jnt_qposadr[j]]
            lo, hi = q - m.jnt_range[j, 0], m.jnt_range[j, 1] - q
            pos, sg = min(lo, hi), 1.0 if lo < hi else -1.0
            if pos < 0:
                k, b, imp = impedance(m.jnt_solref[j], m.jnt_solimp[j], pos, h)
                D = imp / ((1 - imp) * m.dof_invweight0[i])
                groups.append(("limit", sg * np.eye(m.nv)[i : i + 1], D, np.array([-b * sg * v[i] - k * imp * pos]), 0))
                ell.append(k * imp * m.jnt_solimp[j][2])
        for c, J0, shift in zip(self.contacts, self.J0, self.shift):
            dist0, _, _, dim, fric, bodies, solref, solimp = c
            pos, F = dist0 + J0 @ dq + shift, self.contact_jac(c)
            k, b, imp = impedance(solref, solimp, min(pos, 0.0), h)
            width, stiff = solimp[2], k * imp * pos
            if dist0 >= 0:
                imp, width, stiff = impedance(solref, self.solimp, pos - self.solimp[2], h)[2], self.solimp[2], 0.0
            J, iw = F[:1], sum(m.body_invweight0[x, 0] for x in bodies)
            if dim > 1:
                edges = [(1, fric[0]), (2, fric[1])] + ([(3, fric[2])] if dim == 4 else [])
                J = np.array([F[0] + s * mu * F[a] for a, mu in edges for s in (1, -1)])
                iw = iw * (1 + fric[0] ** 2) * 2 * fric[0] ** 2 / m.opt.impratio
            groups.append(("contact", J, imp / ((1 - imp) * iw), -b * (J @ v) - stiff, 0))
            ell.append(k * imp * width)
        return groups, ell

    def force(self, kind, y, D, edge, ell):
        o = self.opt
        if kind == "floss":
            tau = o.get("frictionloss", 0) * edge
            if tau == 0:
                return -D * np.clip(y, -edge, edge)
            S = lambda x: soft_relu(x / tau)[0] * tau
            return -D * (y - S(y - edge) + S(-y - edge))
        if kind == "limit":
            tau = o.get("limit", 0) * ell
            return D * (np.maximum(-y, 0) if tau == 0 else tau * soft_relu(-y / tau)[0])
        slip, lift, n = o.get("stickslip", 0), o.get("liftoff", 0), y.mean()
        t, dt = slip * max(-n, 0.0), -slip * (n < 0)  # the band tau(n) and its slope
        if lift:
            l0 = lift * ell / (1 + soft_relu(0.0)[0])
            z = -slip * n / l0
            s = np.clip(0.1 * z + 0.5, 0, 1)
            t, dt = l0 * (1 + soft_relu(z)[0]), -slip * s * s * (3 - 2 * s)
        if t < 1e-12:
            return D * np.maximum(-y, 0)
        S, F = soft_relu(-y / t)
        return D * t * S - dt / len(y) * D * t * (2 * F + y / t * S).sum()  # minus the gradient of D t^2 F(-y / t)

    def set(self, dq, v, u):
        self.d.qpos[:] = self.q
        mujoco.mj_integratePos(self.m, self.d.qpos, dq, 1.0)
        self.d.qvel[:], self.d.ctrl[:] = v, u
        mujoco.mj_fwdPosition(self.m, self.d)
        mujoco.mj_fwdVelocity(self.m, self.d)
        mujoco.mj_fwdActuation(self.m, self.d)
        mujoco.mj_fwdAcceleration(self.m, self.d)

    def residual(self, dq, v, u, a):
        self.set(dq, v, u)
        Ma = np.zeros(self.m.nv)
        mujoco.mj_mulM(self.m, self.d, Ma, a)
        r = Ma - self.d.qfrc_smooth
        for (kind, J, D, aref, edge), ell in zip(self.rows(dq, v)[0], self.ell):
            r -= J.T @ self.force(kind, J @ a - aref, D, edge, ell)
        return r

    def step(self, dq, v, u):
        """The softened step: qpos' as its displacement from the hard step's, qvel'."""
        m, h = self.m, self.m.opt.timestep
        a = self.a - self.Hinv @ (self.residual(dq, v, u, self.a) - self.a0)
        v1, q1 = v + h * a, self.d.qpos.copy()
        mujoco.mj_integratePos(m, q1, v1, h)
        return q1, v1

    def gradient(self, wq, wv):
        x0, out = [np.zeros(self.m.nv), self.v, self.u], []
        for k, x in enumerate(x0):
            g = np.zeros(len(x))
            for i in range(len(x)):
                L = []
                for s in (1e-6, -1e-6):
                    y = [z.copy() for z in x0]
                    y[k][i] += s
                    q1, v1 = self.step(*y)
                    L.append(wq @ q1 + wv @ v1)
                g[i] = (L[0] - L[1]) / 2e-6
            out.append(g)
        return out

    def parameter_gradient(self, wq, wv):
        """By the nonzero softnesses, then the values of the precontact solimp (the bands' scales and rows held)."""
        base, out = (self.opt, self.solimp), []
        x0 = np.zeros(self.m.nv), self.v, self.u
        for k in [k for k in SMOOTH if base[0].get(k)] + list(range(5 if self.solimp else 0)):
            L = []
            for s in (1e-6, -1e-6):
                self.opt, self.solimp = dict(base[0]), list(base[1] or ())
                if k in SMOOTH:
                    self.opt[k] += s
                else:
                    self.solimp[k] += s
                q1, v1 = self.step(*x0)
                L.append(wq @ q1 + wv @ v1)
            self.opt, self.solimp = base
            out.append((L[0] - L[1]) / 2e-6)
        return np.array(out)


def states(m, n):
    rng = np.random.default_rng(0)
    q = np.tile(m.qpos0, (n, 1))
    for j in np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
        a = m.jnt_qposadr[j]
        q[:, a + 2] += rng.uniform(-0.002, 0.01, n)
        q[:, a + 3 : a + 7] += rng.normal(0, 0.02, (n, 4))
        q[:, a + 3 : a + 7] /= np.linalg.norm(q[:, a + 3 : a + 7], axis=1, keepdims=True)
    q[:, -2], q[:, -1] = rng.choice((-0.5, 0.5), n), 0.0
    q[:, -2:] += rng.uniform(-0.002, 0.002, (n, 2))
    return q, rng.normal(0, 0.05, (n, m.nv)), rng.normal(0, 0.3, (n, m.nu))


def box_states(m, n):
    """BOXES pushed together for a few steps."""
    rng, d = np.random.default_rng(0), mujoco.MjData(m)
    q, v = np.zeros((n, m.nq)), np.zeros((n, m.nv))
    for w in range(n):
        mujoco.mj_resetData(m, d)
        d.qvel[:] = rng.normal(0, 0.05, m.nv)
        for _ in range(20):
            d.qfrc_applied[:] = [0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
            mujoco.mj_step(m, d)
        q[w], v[w] = d.qpos, d.qvel + rng.normal(0, 0.02, m.nv)
    return q, v, np.zeros((n, 0))


def lifted(m, q):
    """The states q with every free body a little higher."""
    q, rng = q.copy(), np.random.default_rng(2)
    q[:, 2::7] += rng.uniform(0.002, 0.01, q[:, 2::7].shape)
    return q


def tumbled(m, n):
    """States of TURNED's box in n orientations, a third of them close to flat, up to 1 mm into the table."""
    rng, d, out = np.random.default_rng(3), mujoco.MjData(m), []
    for w in range(n):
        quat = rng.normal(size=4) * ([1, 0.03, 0.03, 1] if w % 3 == 0 else 1)
        d.qpos[:7] = [*rng.uniform(-0.08, 0.08, 2), 0.3, *quat / np.linalg.norm(quat)]
        while not d.ncon or d.contact.dist.min() > -1e-5:
            d.qpos[2] -= rng.uniform(1e-4, 1e-3)
            mujoco.mj_forward(m, d)
        out.append(d.qpos.copy())
        mujoco.mj_resetData(m, d)
    return np.array(out)


def tangent(m, q, g):
    """The gradient in qpos as one in the tangent coordinates of mj_integratePos."""
    out = np.zeros(m.nv)
    for i in range(m.nv):
        e, hi, lo = 1e-6 * np.eye(m.nv)[i], q.copy(), q.copy()
        mujoco.mj_integratePos(m, hi, e, 1.0)
        mujoco.mj_integratePos(m, lo, -e, 1.0)
        out[i] = g @ (hi - lo) / 2e-6
    return out


def clip_scales(norms, k):
    """Each geom's scale (worlds, geoms): at most k times the lower median of the nonzero norms."""
    some = np.sort(norms[norms > 0])
    top = k * some[(len(some) + 1) // 2 - 1]
    return np.minimum(1.0, top / np.where(norms > 0, norms, top))


def clip_exact(m, q, v, u, wq, wv, k):
    """The hard step's gradient by qpos (tangent), clipped, by central differences of MuJoCo C: a geom's cotangent is the
    derivative by its pose on its body."""
    m = m.__copy__()
    m.opt.tolerance, m.opt.iterations, d, e = 0, 200, mujoco.MjData(m), 1e-6
    m.geom_sameframe[:] = 0  # (geom_pos and geom_quat are used)

    def loss(w, dq):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q[w], v[w], u[w]
        mujoco.mj_integratePos(m, d.qpos, dq, 1.0)
        mujoco.mj_step(m, d)
        return wq @ d.qpos + wv @ d.qvel

    W, J, G, z = np.zeros((len(q), m.ngeom, 6)), np.zeros((len(q), m.ngeom, 6, m.nv)), [], np.zeros(m.nv)
    for w in range(len(q)):
        G.append([(loss(w, e * x) - loss(w, -e * x)) / (2 * e) for x in np.eye(m.nv)])
        d.qpos[:] = q[w]
        mujoco.mj_forward(m, d)
        R = d.xmat[m.geom_bodyid].reshape(-1, 3, 3).copy()
        for g in range(m.ngeom):
            mujoco.mj_jacGeom(m, d, J[w, g, :3], J[w, g, 3:], g)
        for g in range(m.ngeom):
            pos, quat = m.geom_pos[g].copy(), m.geom_quat[g].copy()
            for i in range(6):
                axis, L = R[g].T[:, i % 3], []
                for s in (e, -e):
                    if i < 3:
                        m.geom_pos[g] = pos + s * axis
                    else:
                        turn = np.zeros(4)
                        mujoco.mju_axisAngle2Quat(turn, axis, s)
                        mujoco.mju_mulQuat(m.geom_quat[g], turn, quat)
                    L.append(loss(w, z))
                    m.geom_pos[g], m.geom_quat[g] = pos, quat
                W[w, g, i] = (L[0] - L[1]) / (2 * e)
    W[np.abs(W).max(axis=2) < 1e-7] = 0.0  # (no contact: the differences' rounding)
    scale = clip_scales(np.linalg.norm(W * [1, 1, 1, 2, 2, 2], axis=2), k)
    return np.array(G) - np.einsum("wg,wgi,wgij->wj", 1 - scale, W, J)


def report(name, m, q, g, ref):
    """Prints the errors of the qpos gradients g against ref (tangent); whether they are too large."""
    err = [np.linalg.norm(tangent(m, a, np.asarray(b, float)) - c) / np.linalg.norm(c) for a, b, c in zip(q, g, ref)]
    print(f"{name:13s} error median {np.median(err):.1e} max {max(err):.1e}")
    return np.median(err) > 1e-3 or max(err) > 1e-2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worlds", type=int, default=16)
    n = p.parse_args().worlds
    import jax.numpy as jnp
    from nablaengine import engines, jax_ffi, soft_adjoint
    from nablaengine.forest_engine import ccd_coop, precontact
    from nablaengine.params import PhysicsParams
    init = functools.partial(jax_ffi.init, foot_pairs=[], variants=[soft_adjoint.VARIANT])
    m = mujoco.MjModel.from_xml_string(SCENE)
    engines.prefer_forest(m)
    q, v, u = states(m, n)
    f = lambda x: jnp.asarray(x, jnp.float32)
    init(model=m)
    one, com = jnp.ones(n, jnp.float32), jnp.zeros((n, jax_ffi._com_words()), jnp.float32)
    tape = jax_ffi.forward(f(q), f(v), f(0 * v), f(u), one, com, iterations=50, substeps=1, tape=True)[4]
    rng = np.random.default_rng(1)
    wq, wv = rng.normal(size=m.nq), rng.normal(size=m.nv)
    gq, gv = f(np.tile(wq, (n, 1))), f(np.tile(wv, (n, 1)))
    adjoints = {pre: soft_adjoint.SoftAdjoint(m, precontact=pre) for pre in (False, True)}
    row_options = lambda opt: {k: x for k, x in opt.items() if k in SMOOTH or k in PRECONTACT}
    failed, hard = False, None
    for name, opt in OPTIONS.items():
        soft, k = soft_adjoint.softening(**row_options(opt)), opt.get("collision_grad_clip_wrt_med", 0.0)
        g = adjoints["precontact_solimp" in opt].backward(tape, one, com, gq, gv, soft, substeps=1, contact_stop_grad=True,
                                                          collision_grad_clip_wrt_med=k)
        got = [np.concatenate([tangent(m, q[w], np.asarray(g[0][w], float)), g[1][w], g[2][w]]) for w in range(n)]
        refs = [Reference(m, q[w], v[w], u[w], opt) for w in range(n)]
        if k:
            norms = np.array([x.geom_norms(wq, wv) for x in refs])
            for x, scale in zip(refs, clip_scales(norms, k)):
                x.scale_geoms(scale)
        ref = [np.concatenate(x.gradient(wq, wv)) for x in refs]
        hard = hard or ref
        err = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(got, ref)]
        moved = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(ref, hard)]
        failed |= np.median(err) > 1e-3 or max(err) > 1e-2
        by = np.array([x.parameter_gradient(wq, wv) for x in refs])
        on = [i for i, key in enumerate(SMOOTH) if opt.get(key)] + [4 + i for i in range(5) if "precontact_solimp" in opt]
        perr = np.linalg.norm(np.asarray(g[4], float)[:, on] - by, axis=0) / np.linalg.norm(by, axis=0)
        failed |= max(perr, default=0.0) > 1e-2
        print(f"{name:13s} error median {np.median(err):.1e} max {max(err):.1e}   change from the hard rows "
              f"median {np.median(moved):.1e} max {max(moved):.1e}   parameters {max(perr, default=0.0):.1e}")
    k, hard_rows = 0.5, soft_adjoint.softening()
    g = adjoints[False].backward(tape, one, com, gq, gv, hard_rows, substeps=1, collision_grad_clip_wrt_med=k)[0]
    failed |= report("clip_exact", m, q, g, clip_exact(m, q, v, u, wq, wv, k))
    S, soft = 4, soft_adjoint.softening(**SMOOTH, **PRECONTACT)
    tape = jax_ffi.forward(f(q), f(v), f(0 * v), f(u), one, com, iterations=50, substeps=S, tape=True)[4]
    clipped = lambda tape, *g, S: adjoints[True].backward(tape, one, com, *g, soft, substeps=S, collision_grad_clip_wrt_med=k)
    whole, parts, gu, gs = clipped(tape, gq, gv, S=S), (gq, gv), 0.0, 0.0
    for record in jnp.split(tape, S, axis=1)[::-1]:
        *parts, du, _, ds = clipped(record, *parts, S=1)
        gu, gs = gu + du, gs + ds
    err = max(float(abs(a - b).max() / abs(b).max()) for a, b in zip((*whole[:3], whole[4]), (*parts, gu, gs)))
    failed |= err > 1e-5
    print(f"{S} substeps    difference from one by one {err:.1e}")
    m = mujoco.MjModel.from_xml_string(MANY)
    engines.prefer_forest(m)
    init(model=m)
    ahead = lambda x: f(np.pad(x, ((0, 0), (SPARE, 0))))
    com = jnp.zeros((n, jax_ffi._com_words()), jnp.float32)
    tape = jax_ffi.forward(ahead(q), ahead(v), ahead(0 * v), f(u), one, com, iterations=50, substeps=S, tape=True)[4]
    g = soft_adjoint.SoftAdjoint(m, precontact=True).backward(tape, one, com, ahead(gq), ahead(gv), soft, substeps=S,
                                                              collision_grad_clip_wrt_med=k)
    g = (g[0][:, SPARE:], g[1][:, SPARE:], g[2], g[4])
    err = max(float(abs(a - b).max() / abs(b).max()) for a, b in zip(g, (*whole[:3], whole[4])))
    failed |= err > 1e-3
    print(f"{m.nbody} bodies     difference from {m.nbody - SPARE} {err:.1e}")
    m = mujoco.MjModel.from_xml_string(BOXES)
    engines.prefer_forest(m)
    q, v, u = box_states(m, n)
    init(model=m)
    com = jnp.zeros((n, jax_ffi._com_words()), jnp.float32)
    tape = jax_ffi.forward(f(q), f(v), f(0 * v), f(u), one, com, iterations=50, substeps=1, tape=True)[4]
    wq, wv = rng.normal(size=m.nq), rng.normal(size=m.nv)
    gq, gv, adj = f(np.tile(wq, (n, 1))), f(np.tile(wv, (n, 1))), soft_adjoint.SoftAdjoint(m)
    for k in (1e9, 0.5):
        g = adj.backward(tape, one, com, gq, gv, hard_rows, substeps=1, collision_grad_clip_wrt_med=k)[0]
        failed |= report(f"boxes k={k:g}", m, q, g, clip_exact(m, q, v, u, wq, wv, k))
    turned = mujoco.MjModel.from_xml_string(CULLED)
    q2 = lifted(turned, np.tile(turned.qpos0, (n, 1)))
    q2[:, 3:7] += rng.normal(0, 1e-3, (n, 4))
    q2[:, 3:7] /= np.linalg.norm(q2[:, 3:7], axis=1, keepdims=True)
    # (the second box on an edge, 0.4 mm deep: the impedance's second derivative jumps at 0.5, half the solimp's width)
    a = rng.uniform(0.25, 0.35, n)
    q2[:, 9] = 0.05 + 0.05 * np.cos(a) + 0.1 * np.sin(a) - 4e-4
    q2[:, 10], q2[:, 12] = np.cos(a / 2), np.sin(a / 2)
    soft, mass = soft_adjoint.softening(**PRECONTACT), dict(com_body="box", params=PhysicsParams(("torso_mass",)))
    memory = precontact.MEMORY
    for name, m, q, build, cull, culled in (("boxes apart", m, lifted(m, q), mass, {}, ()),
                                            ("8 contacts", turned, q2, {}, dict(max_geom_pairs=1),
                                             (turned.pair("culled").id,))):
        engines.prefer_forest(m)
        precontact.MEMORY = 1 if build else memory  # (1: the worlds are collided one by one)
        v, u = rng.normal(0, 0.05, (n, m.nv)), np.zeros((n, 0))
        layout = init(model=m, **build)["com_layout"]
        com = np.zeros((n, jax_ffi._com_words()), np.float32)
        if build:
            com[:, layout["params.torso_mass"][0]] = m.body("box").mass[0]
        tape = jax_ffi.forward(f(q), f(v), f(0 * v), f(u), one, com, iterations=50, substeps=1, tape=True)[4]
        wq, wv = rng.normal(size=m.nq), rng.normal(size=m.nv)
        g = soft_adjoint.SoftAdjoint(m, precontact=True, params=build.get("params"), **cull).backward(
            tape, one, com, f(np.tile(wq, (n, 1))), f(np.tile(wv, (n, 1))), soft, substeps=1, contact_stop_grad=True)[0]
        refs = [Reference(m, *x, PRECONTACT, culled) for x in zip(q, v, u)]
        failed |= report(name, m, q, g, [r.gradient(wq, wv)[0] for r in refs])
    # (a second free body: the box pairs of a model with one take another routine)
    ball = '<body pos="0 1 0"><freejoint/><geom size="0.1" contype="0"/></body>'
    m = mujoco.MjModel.from_xml_string(
        TURNED.replace('<flag nativeccd="disable"/>', "").replace("</worldbody>", ball + "</worldbody>"))
    engines.prefer_forest(m)
    init(model=m)
    n, com = 1024, jnp.zeros((1024, jax_ffi._com_words()), jnp.float32)
    q, v, one = f(tumbled(m, n)), f(rng.normal(0, 0.05, (n, m.nv))), jnp.ones(n, jnp.float32)
    tape = jax_ffi.forward(q, v, 0 * v, f(np.zeros((n, 0))), one, com, iterations=50, substeps=1, tape=True)[4]
    wq, wv = f(np.tile(rng.normal(size=m.nq), (n, 1))), f(np.tile(rng.normal(size=m.nv), (n, 1)))
    grads = []
    for replay in (False, True):
        ccd_coop.HEAD = "#define DK_CCD_COOP 0\n" * replay + ccd_coop.HEAD
        g = soft_adjoint.SoftAdjoint(m).backward(tape, one, com, wq, wv, soft_adjoint.softening(), substeps=1,
                                                 contact_stop_grad=True)
        grads.append(np.concatenate([np.asarray(x) for x in g[:2]], 1))
    error = np.linalg.norm(grads[0] - grads[1], axis=1) / np.linalg.norm(grads[1], axis=1)
    print(f"tumbled box   difference from every contact replayed: median {np.median(error):.1e} max {error.max():.1e}")
    failed |= np.median(error) > 1e-5 or not error.max() < 1e-2
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())

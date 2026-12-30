"""Whether the forest engine finds the contacts of a box and a mesh with tables up to 40 m long. The geoms lie on them at
any turn, on a corner, an edge or a face, as deep, or as high above them, as their lowest vertex. The search for an
overlap runs in float32, whose rounding grows with the table.

Prints, per table and geom, the contacts missed, those of separated geoms and the largest error of a depth, and exits
with status 1 if there are any, or if a depth is off by more than 0.5 % (MuJoCo's own search stops up to 0.4 % short of
it between almost parallel faces). A gap within the rounding, 1e-6 of the table's half length (of 1 m at least), may be
either.

  python scripts/collision/found_check.py [--worlds 65536]
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

LENGTHS = (0.3, 1, 5, 20)  # m, the tables' half lengths
SHAPES = dict(box='type="box" size="0.05 0.04 0.03"', mesh='type="mesh" mesh="wedge"')


def scene():
    """A table, a box and a mesh per length. The tables overlap, each in the pairs of its own two geoms only."""
    tables = bodies = pairs = ""
    for i, length in enumerate(LENGTHS):
        tables += f'<geom name="table{i}" type="box" size="0.3 {length} 0.05" pos="0 0 -0.05"/>'
        for name, shape in SHAPES.items():
            bodies += f'<body><freejoint/><geom name="{name}{i}" {shape} mass="0.3"/></body>'
            pairs += f'<pair geom1="table{i}" geom2="{name}{i}"/>'
    return f"""<mujoco><default><geom contype="0" conaffinity="0"/></default>
      <asset><mesh name="wedge" vertex="-0.03 -0.02 0.03  0.03 -0.02 0.03  0 0.03 0.03  0.01 0 -0.04"/></asset>
      <worldbody>{tables}{bodies}</worldbody><contact>{pairs}</contact></mujoco>"""


def vertices(m, g):
    """The vertices of a box or mesh geom, in its body's frame."""
    from scipy.spatial.transform import Rotation

    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        return m.geom_size[g] * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    mesh = m.geom_dataid[g]
    x = m.mesh_vert[m.mesh_vertadr[mesh]:][:m.mesh_vertnum[mesh]].astype(float)
    return Rotation.from_quat(m.geom_quat[g][[1, 2, 3, 0]]).apply(x) + m.geom_pos[g]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=1 << 16)
    n = ap.parse_args().worlds
    import jax
    import jax.numpy as jnp
    from nablaengine import engines, jax_ffi, soft_adjoint
    from scipy.spatial.transform import Rotation

    m, rng = mujoco.MjModel.from_xml_string(scene()), np.random.default_rng(0)
    engines.prefer_forest(m)
    info = jax_ffi.init(model=m, foot_pairs=[], variants=[soft_adjoint.VARIANT])  # (one of its 12 gradients)
    q, gap = np.zeros((n, m.npair, 7), np.float32), np.zeros((n, m.npair))
    for i, g in enumerate(m.pair_geom2):
        q[:, i, 3:] = Rotation.random(n, rng).as_quat()[:, [3, 0, 1, 2]]
        turn = Rotation.from_quat(q[:, i, [4, 5, 6, 3]].astype(float))
        low = np.min([turn.apply(x)[:, 2] for x in vertices(m, g)], axis=0)
        q[:, i, :2] = rng.uniform(-0.15, 0.15, (n, 2))
        q[:, i, 2] = 10 ** rng.uniform(-5, -2, n) * np.where(rng.random(n) < 0.2, 1, -1) - low
        gap[:, i] = q[:, i, 2] + low
    f32 = lambda *shape: jnp.zeros((n, *shape), jnp.float32)
    tape = jax_ffi.forward(jnp.asarray(q.reshape(n, m.nq)), f32(m.nv), f32(m.nv), f32(m.nu), f32() + 1,
                           f32(info["com_words"]), iterations=1, substeps=1, tape=True, contacts=True)[4]
    table = jax.tree.map(np.asarray, jax_ffi.contact_table(tape))
    ok = True
    print(f"{n} worlds, 1e-5 to 1e-2 m deep or above")
    for i, g in enumerate(m.pair_geom2):
        dist = np.where(table["valid"] & (table["pair"] == i), table["dist"], np.inf).min(1)
        allowed = 1e-6 * max(m.geom_size[m.pair_geom1[i]][1], 1)
        found, x = np.isfinite(dist), gap[:, i]
        missed, extra = (~found & (x < -allowed)).sum(), (found & (x > allowed)).sum()
        error = np.abs(dist - x)[found]
        good = missed == extra == 0 and (error < allowed + 5e-3 * np.abs(x[found])).all()
        ok &= good
        print(f"table of {2 * LENGTHS[i // 2]:4g} m, {m.geom(g).name[:-1]:5s} missed {missed} of {(x < 0).sum()}"
              f"  separated {extra} of {(x > 0).sum()}  depth error {error.max():.1e} m  {'ok' if good else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

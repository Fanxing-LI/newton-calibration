# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify generic USD parameter normalization, realizable sampling, and optional pxr I/O."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from newton_calibration.world_model import (
    USDParameterSpec,
    export_perturbed_usd,
    extract_usd_spec,
    flatten_base_usd,
    read_usd_physical,
    triangle_ok,
)


def _make_spec() -> USDParameterSpec:
    nb, nj = 3, 2
    return USDParameterSpec(
        bodies=[f"link{i}" for i in range(nb)],
        body_paths=[f"/robot/link{i}" for i in range(nb)],
        joints=[f"joint{i}" for i in range(nj)],
        joint_paths=[f"/robot/joint{i}" for i in range(nj)],
        mass=np.array([1.0, 2.0, 3.0]),
        com=np.array([[0.0, 0.0, 0.05], [0.01, 0.0, 0.1], [0.0, -0.02, 0.15]]),
        diag=np.tile([0.02, 0.03, 0.04], (nb, 1)),
        quat=np.tile([1.0, 0.0, 0.0, 0.0], (nb, 1)),
        armature=np.array([0.05, 0.10]),
        effort=np.array([80.0, 40.0]),
        kd=np.array([4.0, 2.0]),
        r_mass=np.array([0.10, 0.05, 0.05]),
        r_com=np.array([0.02, 0.01, 0.01]),
        r_inertia=0.20,
        r_offset=0.01,
        r_armature=0.20,
        friction_fraction=0.01,
        damping_fraction=0.10,
    )


class TestWorldModelUSD(unittest.TestCase):
    def test_physical_and_normalize_are_exact_inverses(self):
        """Recover normalized parameters from SI physical values across all seven blocks."""
        spec = _make_spec()
        self.assertEqual(spec.dim, 7 * 3 + 4 * 2)
        nominal = spec.physical(spec.nominal_theta())
        np.testing.assert_allclose(nominal["mass"][0], spec.mass)
        np.testing.assert_array_equal(nominal["friction"][0], 0.0)
        np.testing.assert_array_equal(nominal["damping"][0], 0.0)
        np.testing.assert_array_equal(nominal["offset"][0], 0.0)

        draws = spec.sample_valid(16, method="uniform", seed=7)
        self.assertTrue(triangle_ok(spec.physical(draws)["diag"]).all())
        np.testing.assert_allclose(spec.project_valid(draws), draws, rtol=0.0, atol=1e-12)
        for row in draws:
            phys = {k: v[0] for k, v in spec.physical(row).items()}
            recovered = spec.normalize(phys)
            np.testing.assert_allclose(recovered, row, atol=1e-12)

        slender = USDParameterSpec(
            bodies=["b0"],
            body_paths=["/r/b0"],
            joints=["j0"],
            joint_paths=["/r/j0"],
            mass=np.array([1.0]),
            com=np.zeros((1, 3)),
            diag=np.array([[1e-4, 0.05, 0.05]]),
            quat=np.array([[1.0, 0.0, 0.0, 0.0]]),
            armature=np.array([0.1]),
            effort=np.array([50.0]),
            kd=np.array([4.0]),
            r_mass=np.array([0.1]),
            r_com=np.array([0.01]),
            r_inertia=0.2,
            r_offset=0.01,
            r_armature=0.2,
            friction_fraction=0.01,
            damping_fraction=0.1,
        )
        bad = slender.nominal_theta()
        slender.block(bad, "inertia")[:] = [-1.0, -1.0, 1.0]
        self.assertFalse(bool(triangle_ok(slender.physical(bad)["diag"]).all()))
        fixed = slender.project_valid(bad)
        self.assertTrue(bool(np.all(np.abs(fixed) <= 1.0)))
        self.assertTrue(bool(triangle_ok(slender.physical(fixed)["diag"]).all()))

        with tempfile.TemporaryDirectory() as tmp:
            path = spec.save(Path(tmp) / "ideal.json")
            reloaded = USDParameterSpec.load(path)
        self.assertEqual(reloaded.dim, spec.dim)
        np.testing.assert_array_equal(reloaded.mass, spec.mass)
        np.testing.assert_array_equal(reloaded.r_mass, spec.r_mass)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires optional SciPy for Sobol draws")
    def test_sobol_sampling_satisfies_triangle_inequality(self):
        """Produce deterministic, realizable Sobol parameter draws."""
        spec = _make_spec()
        a = spec.sample_valid(32, method="sobol", seed=12)
        b = spec.sample_valid(32, method="sobol", seed=12)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(triangle_ok(spec.physical(a)["diag"]).all())

    @unittest.skipUnless(importlib.util.find_spec("pxr"), "requires optional USD (pxr)")
    def test_usd_export_and_readback_preserve_all_physical_attributes(self):
        """Write and read back mass, CoM, inertia, armature, friction, damping, and offset in USD."""
        from pxr import Gf, Usd, UsdPhysics

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_usd = root / "toy.usda"
            stage = Usd.Stage.CreateNew(str(base_usd))
            robot = stage.DefinePrim("/toy", "Xform")
            stage.SetDefaultPrim(robot)
            link = stage.DefinePrim("/toy/link0", "Xform")
            ma = UsdPhysics.MassAPI.Apply(link)
            ma.CreateMassAttr(2.5)
            ma.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.1))
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(0.02, 0.03, 0.04))
            ma.CreatePrincipalAxesAttr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
            joint = UsdPhysics.RevoluteJoint.Define(stage, "/toy/joint0")
            joint.CreateAxisAttr("Z")
            stage.GetRootLayer().Save()

            error_cfg = {
                "bodies": ["link0"],
                "joints": ["joint0"],
                "mass_rel": 0.1,
                "com_m": 0.01,
                "inertia_rel": 0.2,
                "offset_rad": 0.01,
                "armature_rel": 0.2,
                "friction_effort_frac": 0.01,
                "damping_kd_frac": 0.1,
            }
            spec = extract_usd_spec(
                base_usd,
                error_cfg,
                joint_armature={"joint0": 0.1},
                joint_effort={"joint0": 50.0},
                joint_kd={"joint0": 4.0},
            )
            theta = spec.sample_valid(1, method="uniform", seed=3)[0]
            flat = flatten_base_usd(base_usd)
            out_usd = export_perturbed_usd(flat, spec, theta, root / "toy_0.usd", store_theta=True)
            readback = read_usd_physical(out_usd, spec)
            expected = {k: v[0] for k, v in spec.physical(theta).items()}
            for key in ("mass", "com", "diag", "offset", "armature", "friction", "damping"):
                np.testing.assert_allclose(readback[key], expected[key], rtol=1e-5, atol=1e-6, err_msg=key)
            np.testing.assert_allclose(spec.normalize(readback), theta, rtol=1e-4, atol=1e-5)

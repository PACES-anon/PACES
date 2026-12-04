"""Independent checks of normalization, source kinematics, and fixed inputs."""

import json
from hashlib import sha256
from unittest import TestCase

import numpy as np

from ..cross_task.planner import decrement_bound
from . import design


class DesignTests(TestCase):
    def test_frozen_hcw_and_pole_assignment(self):
        model = design.model()
        for key, value in design._matrices().items():
            np.testing.assert_allclose(model[key], value, rtol=1e-12, atol=1e-13)
        closed = model["A"] + model["B"] @ model["K"]
        np.testing.assert_allclose(
            closed @ closed - 1.1 * closed + 0.3 * np.eye(6), 0, atol=1e-12
        )
        certified = decrement_bound(
            closed, model["W"], model["K"], model["q"], model["r"]
        )
        assert 0 < model["decrement"] <= certified
        assert abs(certified - 0.528364897125009) < 1e-10

    def test_rigid_reference_units_and_derivative(self):
        slots = np.array([0.0, 1.5, 17.0, 32.25])
        ref = design.reference(slots)
        np.testing.assert_allclose(
            np.linalg.norm(ref[:, :3], axis=1) * design.POSITION_SCALE_M, 1.7
        )
        eps = 1e-4
        derivative = (
            design.reference(slots + eps)[:, :3] - design.reference(slots - eps)[:, :3]
        ) / (2 * eps * design.THETA_S)
        np.testing.assert_allclose(derivative, ref[:, 3:], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(
            design.reference(slots + 500 / design.DT_S), ref, atol=1e-16
        )

    def test_cone_rows_equal_equation_24(self):
        rng = np.random.default_rng(10)
        for slot in (0.0, 1.25, 20.0):
            rows, rhs = design.cone(slot)
            phase = (
                design.PHASE_RAD + 2 * np.pi * slot * design.DT_S / design.SPIN_PERIOD_S
            )
            normal = np.array([np.cos(phase), np.sin(phase), 0.0])
            tangent = np.array([-np.sin(phase), np.cos(phase), 0.0])
            transform = np.vstack((normal, tangent, [0, 0, 1]))
            c = np.tan(design.HALF_CONE_RAD) / np.sqrt(2)
            for p in rng.normal(size=(20, 3)) * 0.002:
                projected = p - (p @ normal) * normal
                residual = np.linalg.norm(transform @ projected, np.inf) - c * (
                    p @ normal - design.PORT_RADIUS_M / design.POSITION_SCALE_M
                )
                np.testing.assert_allclose(
                    np.max(rows[:, :3] @ p - rhs), residual, atol=1e-17
                )
            assert np.max(rows @ design.reference(slot) - rhs) < 0

    def test_disturbance_files_are_frozen_and_bounded(self):
        protocol = json.loads((design.INPUTS / "design.json").read_text())
        for filename, expected in protocol["files"].items():
            assert (
                sha256((design.INPUTS / filename).read_bytes()).hexdigest() == expected
            )
        assert len(design.cases()) == 12
        for case in design.cases():
            assert tuple(case.x0) == design.X0
            actual = design.load(case)
            expected = np.random.Generator(np.random.PCG64(case.seed)).uniform(
                -design.W, design.W, size=(design.MAX_SLOTS, 6)
            )
            np.testing.assert_array_equal(actual, expected)
            assert (abs(actual) <= design.W).all()

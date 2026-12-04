"""Motion and domain checks against the unmodified pinned HOP quadrotor."""
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.bounded_quad import bounded_quad as bounded
from reproduction.flight_plant import make_bounded_flight_plant


HOP = Path(os.environ.get("HOP", "upstream_hop")).resolve()


@unittest.skipUnless((HOP/"systems.py").is_file(), "set HOP to the pinned tutorial")
class FlightPlantTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache = TemporaryDirectory()
        cls.addClassCleanup(cache.cleanup)
        cls.build = cache.name
        cls.plant = staticmethod(make_bounded_flight_plant(
            HOP, cls.build, dt=bounded.DT, mixer=bounded.MIX, motor_mid=bounded.MID))
        if cls.plant.backend != "compiled":
            raise unittest.SkipTest("the optional C compiler and NumPy headers are required")
        spec = importlib.util.spec_from_file_location("_flight_oracle", HOP/"systems.py")
        systems = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(systems)
        cls.oracle = staticmethod(systems.make_quadrotor(dt=bounded.DT)[0])

    def expected(self, x, raw):
        return self.oracle(x, bounded.MIX @ bounded.forces(raw))

    def test_random_attitudes_body_rates_and_saturated_controls(self):
        rng = np.random.default_rng(198676)
        for _ in range(512):
            x = rng.uniform(-5., 5., 12)
            raw = rng.uniform(-15., 15., 4)
            np.testing.assert_allclose(self.plant(x,raw), self.expected(x,raw),
                                       rtol=3e-14, atol=2e-14)

    def test_invalid_state_guards_and_raw_command_limits(self):
        cases = []
        for value in (np.nextafter(1e6, 0), 1e6, np.nextafter(1e6, np.inf), 1e7, np.nan, np.inf):
            x = np.zeros(12)
            x[0] = value
            cases.append((x, np.zeros(4)))
        for sign in (1., -1.):
            boundary = np.arccos(sign * 1e-3)
            for pitch in (np.nextafter(boundary,0), boundary, np.nextafter(boundary,np.inf),
                          .5*np.pi, .5*np.pi-2e-3):
                x = np.linspace(-.1,.1,12)
                x[7] = pitch
                cases.append((x, np.full(4,-.4)))
        cases.extend([(np.zeros(12), np.array([np.inf, 0., -np.inf, 1.])),
                      (np.zeros(12), np.array([np.nan, 0., 0., 0.])),
                      (np.linspace(0.,.1,24)[::2], np.zeros(4))])
        for x,raw in cases:
            with self.subTest(x0=x[0], pitch=x[7], raw=raw.tolist()):
                np.testing.assert_allclose(self.plant(x,raw), self.expected(x,raw),
                                           equal_nan=True, rtol=3e-14, atol=2e-14)

    def test_independent_rollout_and_equilibrium(self):
        rng = np.random.default_rng(134)
        old = np.zeros(12)
        old[:3] = [2., -1., 3.]
        np.testing.assert_array_equal(self.plant(old,np.zeros(4)), old)
        new = old.copy()
        for raw in rng.normal(0., .015, size=(160,4)):
            old = self.expected(old,raw)
            new = self.plant(new,raw)
            self.assertTrue(np.all(np.isfinite(old)))
            np.testing.assert_allclose(new,old,rtol=0.,atol=2e-12)

    def test_changed_actuator_and_timestep_are_rejected(self):
        for dt, mix, mid in ((.1,bounded.MIX,bounded.MID),
                             (.05,bounded.MIX[:, ::-1],bounded.MID),
                             (.05,bounded.MIX,bounded.MID*.9)):
            with self.assertRaisesRegex(ValueError, "timestep and motor geometry"):
                make_bounded_flight_plant(HOP,self.build,dt=dt,mixer=mix,motor_mid=mid)

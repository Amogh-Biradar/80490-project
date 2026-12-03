"""Check the planner against an exactly solvable constant-force case."""

import unittest

import numpy as np

from src.models import CoulombReference
from src.planning import select_action


class PlanningTest(unittest.TestCase):
    def test_known_reachable_target(self):
        data = {"position0": np.array([0.0]), "velocity0": np.array([1.0]),
                "mass": np.array([2.0]), "friction": np.array([0.0])}
        cfg = {"steps": 2, "dt": 0.1}
        model = CoulombReference(cfg["dt"], 9.81)
        # Two semi-implicit steps yield x = 0.2 + 0.03 * F / m.
        force, position = select_action(model, data, np.array([0.26]),
                                        np.array([2., 4., 6.]), cfg)
        np.testing.assert_array_equal(force, [4.0])
        np.testing.assert_allclose(position, [0.26], atol=5e-8, rtol=0)

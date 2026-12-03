"""Physics, experimental controls, and entry-point tests (standard-library unittest)."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from scripts.run_experiment import ROOT, configuration
from src.dataset import PAIRED, TESTS, generate, read_split, sampled_inputs
from src.evaluate import intervention_scores, predict, trajectory_scores
from src.models import LEARNED, WorldModel, physical_features
from src.simulation import integrate, simulate
from src.train import load_checkpoint, tensor_data, train_candidate


class PhysicsTest(unittest.TestCase):
    def setUp(self):
        self.cfg = {**configuration(True), "steps": 2}
        self.force = np.array([[8., 8.]])

    def test_force_units_and_updates(self):
        x, v = simulate([0.2], [2.], self.force, [2.], [0.], self.cfg)
        np.testing.assert_allclose(v, [[2., 2.08, 2.16]])
        np.testing.assert_allclose(x, [[0.2, 0.2416, 0.2848]])
        self.assertEqual(integrate(1., 2., 0.5, 0.25), (1.625, 2.5))

    def test_intervention_directions(self):
        def final(mass, friction):
            return simulate([0.], [2.], self.force, [mass], [friction], self.cfg)[1][0, -1]
        self.assertGreater(final(1, 0.2), final(2, 0.2))
        self.assertGreater(final(1, 0.2), final(1, 0.4))
        self.assertGreater(final(1, 0.2), final(2, 0.4))

    def test_invalid_input_and_stopping(self):
        for speed, mass, friction in ((0, 1, 0.2), (-1, 1, 0.2), (1, 0, 0.2),
                                      (1, 1, -0.1), (1, 1, float("nan")), (0.001, 10, 0.9)):
            with self.subTest(speed=speed, mass=mass, friction=friction):
                with self.assertRaises(ValueError):
                    simulate([0.], [speed], self.force, [mass], [friction], self.cfg)
        with self.assertRaises(ValueError):
            simulate([0.], [1.], np.zeros((1, 3)), [1.], [0.2], self.cfg)

    @unittest.skipUnless(importlib.util.find_spec("pybullet"), "Optional PyBullet unavailable")
    def test_headless_bullet_matches_explicit_equations(self):
        cfg = configuration(True)
        inputs = sampled_inputs(np.random.default_rng(109), 12, cfg, "test")
        args = [inputs[key] for key in ("position0", "velocity0", "force", "mass", "friction")]
        np.testing.assert_allclose(simulate(*args, cfg, "pybullet"),
                                   simulate(*args, cfg, "numerical"), atol=1e-12, rtol=0)


class DatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = configuration(True)
        cls.data = generate(cls.cfg)

    def test_reproducible(self):
        for name, data in generate(self.cfg).items():
            for key, values in data.items():
                np.testing.assert_array_equal(values, self.data[name][key])

    def test_split_support_units_and_sliding(self):
        cfg = self.cfg
        seen = set()
        # Identifiers plus exact signatures protect against duplicated experiments with new IDs.
        signatures = set()
        for name, split in self.data.items():
            self.assertTrue(seen.isdisjoint(split["trajectory"]))
            seen.update(split["trajectory"])
            for values in zip(split["position0"], split["velocity0"], split["mass"],
                              split["friction"], map(tuple, split["force"])):
                self.assertNotIn(values, signatures)
                signatures.add(values)
            for key, bounds in (("mass", cfg["mass_ood"] if name in ("mass", "combined")
                                 else cfg["mass"] if name != "sweep_mass" else
                                 [cfg["mass"][0], cfg["mass_ood"][1]]),
                                ("friction", cfg["friction_ood"] if name in ("friction", "combined")
                                 else cfg["friction"] if name != "sweep_friction" else
                                 [cfg["friction"][0], cfg["friction_ood"][1]]),
                                ("force", cfg["force"]), ("velocity0", cfg["velocity"]),
                                ("position0", cfg["position"])):
                self.assertGreaterEqual(split[key].min(), bounds[0])
                self.assertLessEqual(split[key].max(), bounds[1])
            self.assertGreater(split["velocity"].min(), 0)
            np.testing.assert_allclose(np.diff(split["position"], axis=1),
                                       cfg["dt"] * split["velocity"][:, 1:], atol=1e-13)
            force_blocks = split["force"].reshape(len(split["force"]), -1, cfg["force_block"])
            np.testing.assert_array_equal(force_blocks, np.repeat(force_blocks[:, :, :1],
                                                                   cfg["force_block"], axis=2))
            m_cut, mu_cut = cfg["composition_cut"]
            held_out = (split["mass"] >= m_cut) & (split["friction"] >= mu_cut)
            if name == "composition":
                self.assertTrue(held_out.all())
            if name in ("train", "val", "id", "anchor"):
                self.assertFalse(held_out.any())

    def test_paired_controls(self):
        anchor = self.data["anchor"]
        for split in PAIRED:
            data = self.data[split]
            for key in ("position0", "velocity0", "force", "mass", "friction"):
                if split == key or (split == "combined" and key in ("mass", "friction")):
                    self.assertTrue(np.all(data[key] > anchor[key]))
                else:
                    np.testing.assert_array_equal(data[key], anchor[key])
            self.assertTrue(np.all(data["velocity"][:, -1] < anchor["velocity"][:, -1]))


class ModelTest(unittest.TestCase):
    def test_shapes_parameter_counts_and_normalization(self):
        cfg = configuration(True)
        data = generate(cfg)
        train = tensor_data(data["train"], "cpu")
        val = tensor_data(data["val"], "cpu")
        for kind, size in zip(LEARNED, (691, 714, 674)):
            model = WorldModel(kind, cfg["dt"], cfg["gravity"])
            model.fit_normalization(*train)
            self.assertEqual(sum(p.numel() for p in model.parameters()), size)
            self.assertEqual(model(val[0]).shape, val[1].shape)
            self.assertEqual(model(val[0][:24].reshape(2, 12, 4)).shape, (2, 12))
            features = physical_features(train[0], kind).numpy()
            np.testing.assert_allclose(model.input_mean, features.mean(axis=0), rtol=2e-6)
            np.testing.assert_allclose(model.input_std, features.std(axis=0), rtol=2e-6)
            self.assertAlmostEqual(float(model.target_std), np.std(train[1].numpy()), places=7)
            self.assertFalse(np.array_equal(model.input_mean,
                                            physical_features(val[0], kind).mean(0).numpy()))

    def test_scores_and_effect_sign(self):
        data = {"trajectory": ["t"], "mass": [1.], "friction": [0.2],
                "velocity": np.array([[1., 2., 3.]]), "position": np.array([[0., 1., 2.]])}
        pred = {"teacher_velocity": np.array([[3., 1.]]),
                "rollout_position": np.array([[0., 1., 4.]]),
                "rollout_velocity": np.array([[1., 2., -1.]])}
        row = trajectory_scores(data, pred).iloc[0]
        self.assertEqual(row.velocity_ae, 1.5)
        self.assertEqual(row.velocity_se, 2.5)
        self.assertEqual(row.rollout_position_se, 2)
        self.assertEqual(row.terminal_position_se, 4)
        self.assertEqual(row.invalid_rollout, 1)
        slower = {**data, "velocity": np.array([[1., 2., 2.5]])}
        faster_prediction = {**pred, "rollout_velocity": np.array([[1., 2., 0.]])}
        effect = intervention_scores(data, slower, pred, faster_prediction).iloc[0]
        self.assertEqual(effect.effect_velocity_ae, 1.5)
        self.assertEqual(effect.effect_velocity_correct, 0)
        self.assertEqual(effect.effect_position_correct, 1)

    def test_checkpoint_and_repeatability(self):
        torch.set_num_threads(1)
        cfg = configuration(True)
        data = generate(cfg)
        train, val = (tensor_data(data[key], "cpu") for key in ("train", "val"))
        checkpoint, _, _ = train_candidate("structured", 11, 0.001, train, val, cfg, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            torch.save(checkpoint, path)
            first, seed = load_checkpoint(path)
            second, _ = load_checkpoint(path)
            self.assertEqual(seed, 11)
            for key, tensor in first.state_dict().items():
                torch.testing.assert_close(tensor, checkpoint["state_dict"][key], rtol=0, atol=0)
            a = predict(first, data["id"], cfg["dt"], "cpu")
            b = predict(second, data["id"], cfg["dt"], "cpu")
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])


class PipelineTest(unittest.TestCase):
    def test_smoke_entry_point(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            env = {**os.environ, "MPLCONFIGDIR": os.environ.get("MPLCONFIGDIR", directory)}
            run = subprocess.run([sys.executable, str(ROOT / "scripts/run_experiment.py"),
                                  "--smoke", "--output", directory], env=env, cwd=ROOT,
                                 capture_output=True, text=True, timeout=180)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            summary = pd.read_csv(out / "results/metrics/summary.csv")
            self.assertEqual(set(summary.split), set(TESTS))
            self.assertEqual(len(list((out / "checkpoints").glob("*.pt"))), 3)
            self.assertEqual(len(list((out / "results/figures").glob("*.png"))), 10)
            self.assertEqual(len(list((out / "results/figures").glob("*.pdf"))), 10)
            self.assertEqual(read_split(out / "data", "train")["force"].shape, (24, 24))

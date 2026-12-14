#!/usr/bin/env python3
"""CPU-only regression for the raw H3 capture and exported affine formats."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

FITTER = Path(__file__).resolve().parents[1] / "tools" / "fit_h3_mixed.py"


def write_capture(path, coarse, fine):
    # Repeat two distinct layers and two channels to the real H3 dimensions.
    path.mkdir()
    for name, data in (("coarse", coarse), ("fine", fine)):
        bits = (data.astype(np.float32).view(np.uint32) >> 16).astype("<u2")
        np.tile(bits, (25,) + (1,) * (data.ndim - 2) + (3584,)).tofile(path / f"{name}.bf16")


class MixedFitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "key.safetensors"
        layer, row, kind, channel = np.indices((2, 6, 2, 2))
        self.x = (row - 1.) * (1 - channel) + channel * kind + layer
        average = self.x * (2 - 3 * kind) + layer - 2 * channel
        self.y = average[:, :, None] + np.array([-3., -1., 1., 3.])[None, None, :, None, None]
        for i, rows in enumerate((slice(0, 1), slice(1, 4), slice(4, 6))):
            write_capture(self.root / str(i), self.x[:, rows], self.y[:, rows])

    def fit(self, *args):
        return subprocess.run(
            [sys.executable, str(FITTER), "--out", str(self.out), *args],
            cwd=self.root, capture_output=True, text=True, timeout=60,
        )

    def test_ridge_and_held_out_errors(self):
        result = self.fit("--train", "0", "1", "--test", "2", "--ridge", "0.125")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual((report["train_groups"], report["test_groups"]), (4, 2))
        tensors = load_file(str(self.out))
        self.assertEqual(list(tensors), ["affine"])
        key = tensors["affine"]
        self.assertEqual(key.shape, (50, 4, 2, 7168))
        self.assertEqual(key.dtype, np.float32)
        energy = naive = fitted = 0.
        for m, name in enumerate(("k_up", "v_up", "k_down", "v_down")):
            for layer in range(2):
                x, y = self.x[layer, :, m % 2], self.y[layer, :, :, m % 2]
                src, dst = (x, y) if m < 2 else (y.mean(axis=1), x[:, None])
                errs = []
                for ch in range(2):
                    # Explicitly repeat up-input rows and solve a dense augmented least-squares problem.
                    a = np.repeat(src[:4, ch], dst.shape[1])
                    design = np.column_stack((a, np.ones_like(a)))
                    penalty = np.sqrt(len(a) * 0.125)
                    coeff, *_ = np.linalg.lstsq(
                        np.vstack((design, penalty * np.eye(2))),
                        np.r_[dst[:4, :, ch].ravel(), penalty, 0.], rcond=None,
                    )
                    params = key[layer::2, m, :, ch::2]
                    np.testing.assert_allclose(params, np.broadcast_to(coeff[None, :, None], params.shape), atol=1e-7)
                    gain, bias = params[0, :, 0]
                    obs, target = src[4:, ch, None], dst[4:, :, ch]
                    errs.append([np.square(t).sum() for t in (target, obs - target, gain * obs + bias - target)])
                total, base, pred = np.sum(errs, axis=0)
                energy, naive, fitted = energy + total, naive + base, fitted + pred
                for label, error in (("naive", base), ("affine", pred)):
                    mse = report[name][label + "_mse_by_layer"]
                    self.assertEqual(len(mse), 50)
                    np.testing.assert_allclose(mse[layer::2], error / dst[4:].size, atol=1e-10)
        for label, error in (("naive", naive), ("affine", fitted)):
            self.assertAlmostEqual(report["overall"][label + "_rel_l2"], np.sqrt(error / energy))

    def test_invalid_inputs_preserve_output(self):
        self.out.write_bytes(b"old")
        shutil.copytree(self.root / "0", self.root / "copy")
        for test in ("0", "copy"):
            result = self.fit("--train", "0", "--test", test)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("duplicate capture", result.stderr)
        with (self.root / "1/fine.bf16").open("r+b") as f:
            f.write(b"\xc0\x7f")
        self.assertIn("non-finite", self.fit("--train", "0", "--test", "1").stderr)
        (self.root / "2/coarse.bf16").write_bytes(b"bad")
        self.assertIn("sizes", self.fit("--train", "2", "--test", "1").stderr)
        self.assertEqual(self.out.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()

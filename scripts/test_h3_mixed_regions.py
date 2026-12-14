"""Verify cv-tools mask projection and H3 safetensor output on CPU."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import h3_mixed_regions as regions


class RegionMaskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "masks.npz"
        self.dst = self.src.with_suffix(".safetensors")

    def write(self, *args):
        return subprocess.run(
            [sys.executable, "-B", regions.__file__, "--masks", str(self.src), "--out", str(self.dst),
             "--size", "96", "64", "--frames", "22", *args],
            text=True, capture_output=True, timeout=30,
        )

    def test_union_spans_and_file(self):
        face = np.zeros((23, 2, 3), dtype=bool)
        hair = np.zeros_like(face, dtype=np.uint8)
        face[[0, 1, 16, 18], 0, 0] = True
        hair[[0, 4, 17, 21], 1, 2] = 1
        hair[1, 0, 0] = 1
        face[22] = True
        np.savez_compressed(self.src, face=face, hair=hair, masks=np.ones_like(face))
        proc = self.write("--keys", "face", "hair")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        output = load_file(str(self.dst))
        self.assertEqual(list(output), ["mask"])
        self.assertEqual(output["mask"].dtype, np.uint8)
        expected = np.zeros((7, 2, 3), dtype=np.uint8)
        expected[[0, 1, 4, 6], 0, 0] = 1
        expected[[0, 1, 5, 6], 1, 2] = 1
        np.testing.assert_array_equal(output["mask"], expected)
        report = json.loads(proc.stdout)
        self.assertEqual(report["empty_frames"], [2, 3, *range(5, 16), 19, 20])
        self.assertEqual(report["empty_spans"], [2, 3])
        self.assertEqual(report["selected"], 8)
        self.assertEqual(report["mixed_target_rows"], 66)
        self.assertEqual(report["full_target_rows"], 168)
        before = self.dst.read_bytes()
        self.assertNotEqual(self.write().returncode, 0)
        self.assertEqual(before, self.dst.read_bytes())

    def test_focus_preserves_each_span_and_falls_back_to_union(self):
        body = np.zeros((22, 2, 3), dtype=np.uint8)
        face = np.zeros_like(body)
        face[[0, 1], 0, 0] = 1
        face[4, 1, 2] = 1
        body[[0, 5], 1, 2] = 1
        body[1, 1, 1] = 1
        body[17] = 1
        face[17, 1, 0] = 1
        np.savez(self.src, masks=body, face=face)
        args = ["--keys", "masks", "face", "--focus", "face"]
        proc = self.write(*args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        got = load_file(str(self.dst))["mask"]
        union, _ = regions.convert(self.src, ["masks", "face"], 96, 64, 22, "guide")
        reverse, _ = regions.convert(self.src, ["face", "masks"], 96, 64, 22, "guide", focus="face")
        np.testing.assert_array_equal(got, reverse)
        np.testing.assert_array_equal(got.sum(axis=(1, 2)), union.sum(axis=(1, 2)))
        np.testing.assert_array_equal(got[0], [[1, 1, 0], [0, 0, 0]])
        np.testing.assert_array_equal(got[1], [[1, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(got[2:], union[2:])
        report = json.loads(proc.stdout)
        self.assertEqual(report["focus_cells"], 4)
        self.assertEqual(report["focus_empty_spans"], [2, 3, 4, 6])

    def test_focus_must_be_selected(self):
        np.savez(self.src, masks=np.ones((22, 2, 3), dtype=bool))
        self.assertNotEqual(self.write("--focus", "face").returncode, 0)
        self.assertFalse(self.dst.exists())

    def test_equal_radius_uses_raster_order(self):
        face = np.zeros((1, 8, 8), dtype=np.uint8)
        face[0, 7, 7] = 1
        selected = np.zeros_like(face)
        selected.flat[-44:] = 1
        regions.concentrate(selected, face)
        y, x = np.indices((8, 8))
        expected = (7 - y) ** 2 + (7 - x) ** 2 < 49
        expected[0, 7] = True
        np.testing.assert_array_equal(selected[0], expected)

    def test_lost_track_stays_empty(self):
        np.savez(self.src, masks=np.zeros((22, 1, 1), dtype=bool))
        proc = self.write()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(load_file(str(self.dst))["mask"].any())
        report = json.loads(proc.stdout)
        self.assertEqual(report["empty_frames"], list(range(22)))
        self.assertEqual(report["empty_spans"], list(range(7)))

    def test_guide_frame_rate(self):
        src = np.zeros((70, 1, 1), dtype=bool)
        src[[1, 69]] = True
        np.savez(self.src, masks=src)
        result, report = regions.convert(self.src, ["masks"], 32, 32, 56, "guide", 30)
        self.assertEqual(report["source_indices"][:9], [0, 2, 3, 4, 5, 7, 8, 9, 10])
        self.assertEqual(report["source_indices"][-1], 69)
        self.assertEqual(np.flatnonzero(result).tolist(), [16])
        for fps in [0, float("inf"), float("nan"), -1, 60]:
            with self.assertRaises(ValueError):
                regions.convert(self.src, ["masks"], 32, 32, 56, "guide", fps)
        np.savez(self.src, masks=src[:3])
        result, report = regions.convert(self.src, ["masks"], 32, 32, 5, "guide", 12)
        self.assertEqual(report["source_indices"], [0, 1, 1, 2, 2])
        self.assertEqual(report["empty_frames"], [0, 3, 4])
        self.assertEqual(np.flatnonzero(result).tolist(), [1])

    def test_fractional_boundaries(self):
        # A single foreground pixel touches both rows and the first two columns.
        src = np.zeros((1, 3, 5), dtype=bool)
        src[0, 1, 1] = True
        np.savez(self.src, masks=src)
        result, _ = regions.convert(self.src, ["masks"], 96, 64, 1, "guide")
        np.testing.assert_array_equal(result, [[[1, 1, 0], [1, 1, 0]]])

    def test_guide_and_cover(self):
        src = np.zeros((5, 4, 10), dtype=bool)
        src[0, 0, 0] = src[1, 3, 6] = True
        np.savez(self.src, masks=src)
        guide, _ = regions.convert(self.src, ["masks"], 64, 64, 5, "guide")
        cover, report = regions.convert(self.src, ["masks"], 64, 64, 5, "cover")
        np.testing.assert_array_equal(guide, [[[1, 0], [0, 0]], [[0, 0], [0, 1]]])
        np.testing.assert_array_equal(cover, [[[0, 0], [0, 0]], [[0, 0], [0, 1]]])
        self.assertEqual(report["crop_xywh"], [3, 0, 4, 4])
        self.assertEqual(report["empty_frames"], [0, 2, 3, 4])
        self.assertEqual(regions.margins(720, 1280, 736, 1312), (1, 0))
        self.assertEqual(regions.margins(9, 4, 64, 64), (2, 0))
        self.assertEqual(regions.margins(4, 11, 64, 64), (0, 4))

    def test_thin_crops(self):
        for h, w, width, height, crop in [(1, 101, 32, 320, [50, 0, 1, 1]), (100, 2, 320, 32, [0, 49, 2, 2])]:
            with self.subTest(crop=crop):
                src = np.zeros((1, h, w), dtype=bool)
                x, y, cw, ch = crop
                src[:, y:y + ch, x:x + cw] = True
                np.savez(self.src, masks=src)
                result, report = regions.convert(self.src, ["masks"], width, height, 1, "cover")
                self.assertEqual(report["crop_xywh"], crop)
                self.assertEqual(result.shape, (1, height // 32, width // 32))
                self.assertTrue(result.all())

    def test_invalid_inputs(self):
        good = np.zeros((5, 2, 2), dtype=bool)
        np.savez(self.src, masks=good, short=good[:4], wrong=good[:, :, :1], flat=good[0],
                 empty=good[:, :0], float32=good.astype(np.float32), bad=np.full_like(good, 2, dtype=np.uint8))
        for keys in [[], ["masks", "masks"], ["missing"], ["short"], ["masks", "wrong"],
                     ["flat"], ["empty"], ["float32"], ["bad"]]:
            with self.subTest(keys=keys), self.assertRaises(ValueError):
                regions.convert(self.src, keys, 64, 64, 5, "guide")
        for dims in [(0, 64, 1), (64, 65, 1), (64, 64, 0), (64, 64, 9), (2**32, 32, 1), (2**20, 2**20, 5)]:
            with self.subTest(dims=dims), self.assertRaises(ValueError):
                regions.convert(self.src, ["masks"], *dims, "guide")
        self.assertNotEqual(self.write().returncode, 0)
        self.assertFalse(self.dst.exists())


if __name__ == "__main__":
    unittest.main()

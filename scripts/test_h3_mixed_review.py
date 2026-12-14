"""Exercise the CPU review CLI using lossless videos with known feature contrast."""

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

TOOL = Path(__file__).resolve().parents[1] / "tools/h3_mixed_review.py"


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mesh = self.root / "mesh.npy"
        self.output = self.root / "features.tsv"
        self.points = np.zeros((5, 468, 2))
        self.frames = np.full((5, 144, 160), 180, np.uint8)
        for x, y, left, right in [(40, 36, 33, 133), (120, 36, 362, 263), (80, 108, 61, 291)]:
            self.points[:, left] = x - 16, y
            self.points[:, right] = x + 16, y
            self.frames[:, y - 8:y + 8, x - 8:x + 8] = 40
        self.points[:, 13] = 80, 102
        self.points[:, 14] = 80, 114
        np.save(self.mesh, self.points)
        self.ref = self.clip("reference", self.frames)

    def clip(self, name, frames, fps=24):
        path = self.root / f"{name}.avi"
        size = frames.shape[2], frames.shape[1]
        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"FFV1"), fps, size, False)
        self.assertTrue(writer.isOpened(), "OpenCV needs the FFmpeg FFV1 encoder")
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        return path

    def review(self, *videos, crop=(), output=None, failure=None):
        args = ["--crop", *map(str, crop)] if crop else []
        proc = subprocess.run(
            [sys.executable, "-B", TOOL, "--mesh", self.mesh, "--out", output or self.output, *args, self.ref, *videos],
            capture_output=True, timeout=30, text=True,
        )
        if failure:
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(failure, proc.stderr)
            self.assertFalse(proc.stdout)
            self.assertFalse(self.output.exists())
            return
        self.assertEqual(proc.returncode, 0, proc.stderr)
        with self.output.open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(len(rows), len(videos) * 5 * 3)
        return list(csv.DictReader(proc.stdout.splitlines(), delimiter="\t")), rows

    def test_identity_and_translation(self):
        shifted = np.roll(self.frames, (3, -4), axis=(1, 2))
        np.save(self.mesh, self.points - [4, 4])
        summary, rows = self.review(self.ref, self.clip("shift", shifted), crop=(4, 4, 152, 136))
        self.assertEqual([s["status"] for s in summary], ["no_trigger", "no_trigger"])
        for i, row in enumerate(rows):
            self.assertEqual(float(row["residual"]), 0)
            self.assertEqual(float(row["energy_ratio"]), 1)
            self.assertEqual((int(row["dx"]), int(row["dy"])), (0, 0) if i < 15 else (-4, 3))

    def test_isolated_blink_and_repeated_distortion(self):
        blink, repeated = self.frames.copy(), self.frames.copy()
        blink[2, 12:60, 8:72] = 0
        repeated[1:4, 84:132, 48:112] = 0
        summary, rows = self.review(self.clip("blink", blink), self.clip("repeated", repeated))
        self.assertEqual([s["status"] for s in summary], ["ISOLATED", "REVIEW"])
        self.assertEqual([s["longest_same_feature"] for s in summary], ["1", "3"])
        self.assertEqual([s["flagged_frames"] for s in summary], ["1/5", "3/5"])
        self.assertEqual(summary[0]["dark_frame_pp"], "-")
        self.assertEqual([(r["frame"], r["feature"]) for r in rows if r["flag"] == "1"],
                         [("2", "eye0"), ("1", "mouth"), ("2", "mouth"), ("3", "mouth")])

    def test_bilateral_darkening(self):
        dark = self.frames.copy()
        dark[1:4, 12:60] = 0
        summary, rows = self.review(self.clip("dark", dark))
        # The dark reference square covers 16*16 of 48*32 pixels. Both eyes become entirely dark.
        self.assertEqual(summary[0]["dark_frame_pp"], "2/+83.3")
        self.assertEqual(summary[0]["flagged_frames"], "3/5")
        for row in rows:
            if row["flag"] == "1":
                self.assertEqual(float(row["dark_excess"]), 1 - 256 / 1536)
                self.assertEqual(float(row["energy_ratio"]), 0)
                self.assertEqual(float(row["residual"]), 1)

    def test_missing_landmarks_break_streak(self):
        self.points[1, 13] = np.nan
        self.points[4] = np.nan
        np.save(self.mesh, self.points)
        blank = self.frames.copy()
        blank[:, 84:132, 48:112] = 0
        summary, rows = self.review(self.clip("blank", blank))
        self.assertEqual(summary[0]["status"], "MISSING")
        self.assertEqual(summary[0]["missing_frames"], "2")
        self.assertEqual(summary[0]["longest_same_feature"], "2")
        self.assertEqual([(r["frame"], r["feature"]) for r in rows if r["flag"] == "missing"],
                         [("1", "mouth"), ("4", "eye0"), ("4", "eye1"), ("4", "mouth")])

    def test_missing_eye_does_not_hide_repeated_mouth_damage(self):
        self.points[1, 33] = np.nan
        np.save(self.mesh, self.points)
        repeated = self.frames.copy()
        repeated[1:4, 84:132, 48:112] = 0
        summary, _ = self.review(self.clip("damaged", repeated))
        self.assertEqual(summary[0]["status"], "REVIEW")
        self.assertEqual(summary[0]["longest_same_feature"], "3")
        self.assertEqual(summary[0]["missing_frames"], "1")

    def test_invalid_mesh(self):
        for points, reason in [(self.points[:-1], "numeric"), (self.points.astype(bool), "numeric")]:
            np.save(self.mesh, points)
            self.review(self.ref, failure=reason)
        for value in (np.nan, np.inf):
            self.points[1, 14, 0] = value
            np.save(self.mesh, self.points)
            self.review(self.ref, failure="finite pairs")

    def test_mismatch_and_late_error_leave_no_output(self):
        self.review(self.ref, crop=(1, 0, 160, 144), failure="crop outside")
        self.review(self.ref, self.clip("short", self.frames[:3]), failure="mismatch")
        self.review(self.clip("narrow", self.frames[:, :, :144]), failure="mismatch")
        self.review(self.clip("fast", self.frames, 30), failure="24 fps")
        self.review(self.root / "missing.avi", failure="cannot decode")

    def test_no_overwrite(self):
        existing = self.root / "existing.tsv"
        existing.write_text("keep")
        for target in (self.ref, self.mesh, existing):
            before = target.read_bytes()
            self.review(self.ref, output=target, failure="already exists")
            self.assertEqual(target.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()

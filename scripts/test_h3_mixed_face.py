"""Verify mask geometry, the 17-frame H3 cycle and input failures on CPU."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import h3_mixed_face as face


class FaceMaskTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.mask = Path(tmp.name) / "face.safetensors"

    def write(self, frames, *args):
        return subprocess.run(
            [sys.executable, face.__file__, "--out", str(self.mask), "--frames", str(frames),
             "--size", "128", "96", "--margin", "0", *args],
            capture_output=True, text=True, timeout=30,
        )

    def test_frame_groups_and_motion(self):
        self.assertEqual(list(face.spans(22)), [(0, 1), (1, 5), (5, 9), (9, 13), (13, 17), (17, 18), (18, 22)])
        self.assertEqual(len(list(face.spans(73))), 22)
        track = np.tile([0, 32, 32, 32], (22, 1))
        track[17:, 0] = 96
        mask = face.masks(track, 128, 96, 0)
        np.testing.assert_array_equal(mask[:, 1, :], [[1, 0, 0, 0]] * 4 + [[1, 1, 1, 1]] * 2 + [[0, 0, 0, 1]])

    def test_guide_frame_rate(self):
        # Encode source indices as luma and let only the face detector read them as x positions.
        path = self.mask.with_suffix(".avi")
        for fps, count, expected in [(30, 70, [(5 * i + 3) // 4 for i in range(56)]),
                                     (24, 5, [0, 1, 2, 3, 4]), (12, 3, [0, 1, 1, 2, 2])]:
            with self.subTest(fps=fps):
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (128, 96), False)
                self.assertTrue(writer.isOpened(), "OpenCV needs the FFmpeg FFV1 encoder")
                try:
                    for i in range(count):
                        writer.write(np.full((96, 128), i, np.uint8))
                finally:
                    writer.release()
                with patch.object(cv2, "CascadeClassifier") as cascade:
                    detector = cascade.return_value
                    detector.empty.return_value = False
                    detector.detectMultiScale.side_effect = lambda gray, *a, **kw: [(int(gray[0, 0]), 0, 40, 40)]
                    track, found = face.detect(path, len(expected), 128, 96)
                    self.assertEqual(found, len(expected))
                    self.assertEqual(detector.detectMultiScale.call_count, len(set(expected)))
                    np.testing.assert_array_equal(track[:, 0], expected)
                    with self.assertRaises(ValueError):
                        face.detect(path, len(expected) + 1, 128, 96)

    def test_file_shape_and_no_overwrite(self):
        box = ["--box", "-4", "0", "36", "32"]
        result = self.write(22, *box)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = load_file(str(self.mask))["mask"]
        self.assertEqual(data.dtype, np.uint8)
        self.assertEqual(data.shape, (7, 3, 4))
        self.assertEqual(data.sum(), 7)
        self.assertTrue(data[:, 0, 0].all())
        before = self.mask.read_bytes()
        self.assertNotEqual(self.write(5, *box).returncode, 0)
        self.assertEqual(self.mask.read_bytes(), before)

    def test_invalid_inputs(self):
        for frames, args in [(9, ["--box", "0", "0", "1", "1"]),
                             (5, ["--box", "128", "96", "5", "5"]),
                             (5, ["--guide", str(self.mask.with_suffix(".missing.mp4"))])]:
            with self.subTest(frames=frames, args=args):
                self.assertNotEqual(self.write(frames, *args).returncode, 0)
                self.assertFalse(self.mask.exists())


if __name__ == "__main__":
    unittest.main()

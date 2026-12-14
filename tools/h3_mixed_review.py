#!/usr/bin/env python3
"""Rank eye and mouth changes against a synchronized full-grid H3 render on CPU.

    python tools/h3_mixed_review.py full.mp4 mixed.mp4 --out features.tsv

Use matching 24 fps clips from the same GPU. Crop to one face if needed.
Supply reference landmarks with --mesh or install MediaPipe with FaceMesh
(tested with 0.10.21). Coordinates are in pixels relative to the crop.

A flag means the local edge energy fell below half or rose above twice the
reference, or the gradient difference exceeded half the reference energy.
REVIEW marks three consecutive flags on one feature. Inspect ISOLATED hits,
MISSING features and the darkest three-frame window too. dark_frame_pp gives
the center frame and bilateral dark-area increase in percentage points.
Frames are zero-based. A no_trigger result still requires visual inspection.
"""

import argparse
import csv
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np

FEATURES = {"eye0": [33, 133], "eye1": [362, 263], "mouth": [61, 291, 13, 14]}
# Normalize corner distance to 32 pixels and search +/-8 around a 48x32 template.
PAD = 8
WINDOW = (64, 48)
CORNERS = np.array([[0, 0, 63, 63], [0, 47, 0, 47], [1, 1, 1, 1]])


@contextmanager
def video(path, crop, expected=None):
    cap = cv.VideoCapture(str(path), cv.CAP_FFMPEG, [cv.CAP_PROP_N_THREADS, 2])
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot decode {path}")
        properties = (cv.CAP_PROP_FRAME_WIDTH, cv.CAP_PROP_FRAME_HEIGHT, cv.CAP_PROP_FRAME_COUNT)
        width, height, count = (int(cap.get(k)) for k in properties)
        size = width, height, count
        if not 1 <= count <= 4096 or cap.get(cv.CAP_PROP_FPS) != 24:
            raise ValueError(f"{path} requires 1 to 4096 frames at 24 fps")
        if expected and size != expected:
            raise ValueError(f"{path} size or frame count mismatch, got {size}, expected {expected}")
        x, y, w, h = crop or (0, 0, width, height)
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
            raise ValueError(f"crop outside {path}")

        def frames():
            for i in range(count):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (height, width):
                    raise ValueError(f"invalid frame {i} of {path}")
                yield image[y:y + h, x:x + w]
            if cap.read()[0]:
                raise ValueError(f"unexpected extra frame in {path}")

        yield size, frames()
    finally:
        cap.release()


def tracked(frames, count, mesh):
    if mesh:
        points = np.load(mesh, allow_pickle=False, mmap_mode="r")
        if not isinstance(points, np.ndarray) or points.shape != (count, 468, 2) or points.dtype.kind not in "fiu":
            raise ValueError(f"expected a numeric .npy mesh [{count},468,2]")
        # A pair of NaNs denotes a missing landmark. Never pass partial points to warpAffine.
        if np.isinf(points).any() or np.any(np.isnan(points[..., 0]) != np.isnan(points[..., 1])):
            raise ValueError("mesh coordinates must be finite pairs or pairs of NaNs")
        yield from zip(frames, points, strict=True)
        return

    try:
        import mediapipe as mp
        face_mesh = mp.solutions.face_mesh
    except (ImportError, AttributeError) as error:
        raise ValueError("supply --mesh or install mediapipe==0.10.21 with FaceMesh") from error
    with face_mesh.FaceMesh(static_image_mode=True, max_num_faces=2) as model:
        for image in frames:
            h, w = image.shape[:2]
            size = min(640, w), max(1, round(h * min(640, w) / w))
            small = cv.resize(image, size, interpolation=cv.INTER_AREA)
            faces = model.process(cv.cvtColor(small, cv.COLOR_BGR2RGB)).multi_face_landmarks
            points = None
            if faces and len(faces) == 1:
                points = np.array([(p.x * w, p.y * h) for p in faces[0].landmark])
            yield image, points


def patch(image, transform):
    bgr = cv.warpAffine(image, transform, WINDOW, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP)
    return cv.cvtColor(bgr, cv.COLOR_BGR2GRAY).astype(np.float32)


def templates(image, points):
    features = {}
    if points is None:
        return features
    for name, indices in FEATURES.items():
        xy = points[indices].astype(np.float64)
        if not np.isfinite(xy).all() or np.linalg.norm(xy[1] - xy[0]) < 8:
            continue
        dx, dy = (xy[1] - xy[0]) / 32
        transform = np.array([[dx, -dy, 0], [dy, dx, 0]])
        transform[:, 2] = xy.mean(axis=0) - transform[:, :2] @ (np.array(WINDOW) / 2)
        x, y = transform @ CORNERS
        if min(x.min(), y.min()) < 0 or x.max() >= image.shape[1] - 1 or y.max() >= image.shape[0] - 1:
            continue
        reference = patch(image, transform)[PAD:-PAD, PAD:-PAD]
        if reference.std() > 1:
            features[name] = transform, reference.copy()
    return features


def gradients(gray):
    smooth = cv.GaussianBlur(gray, (7, 7), 1.0)
    return np.stack((cv.Sobel(smooth, cv.CV_32F, 1, 0), cv.Sobel(smooth, cv.CV_32F, 0, 1)))


def measure(reference, window):
    scores = cv.matchTemplate(window, reference, cv.TM_CCOEFF_NORMED)
    _, ncc, _, (x, y) = cv.minMaxLoc(scores)
    h, w = reference.shape
    candidate = window[y:y + h, x:x + w]
    a, b = gradients(reference), gradients(candidate)
    energy = float((a ** 2).sum())
    if energy <= 0:
        raise ValueError("flat reference feature")
    residual = float(((a - b) ** 2).sum()) / energy
    ratio = float((b ** 2).sum()) / energy
    threshold = np.percentile(reference, 10)
    dark = float((candidate <= threshold).mean() - (reference <= threshold).mean())
    severity = max(2 * residual, 0.5 / max(1e-8, ratio), ratio / 2)
    return severity, residual, ratio, dark, ncc, x - PAD, y - PAD


def darkest(eyes):
    if len(eyes) < 3:
        return "-"
    # Use the smaller of the two increases so one dark eyebrow cannot dominate.
    means = np.convolve(eyes.min(axis=1), np.ones(3) / 3, "valid")
    if not np.isfinite(means).any() or np.nanmax(means) <= 0:
        return "-"
    return f"{np.nanargmax(means) + 1}/+{100 * np.nanmax(means):.1f}"


def compare(path, frames, reference, writer):
    hits, boundary = set(), set()
    missing = longest = 0
    streak = dict.fromkeys(FEATURES, 0)
    ranked = []
    eyes = np.full((len(reference), 2), np.nan)
    for i, (frame, features) in enumerate(zip(frames, reference, strict=True)):
        missing += len(features) != len(FEATURES)
        for index, name in enumerate(FEATURES):
            if name not in features:
                streak[name] = 0
                writer.writerow([path, i, name, "missing"] + ["nan"] * 7)
                continue
            transform, region = features[name]
            values = measure(region, patch(frame, transform))
            severity, _, _, dark, _, dx, dy = values
            if name != "mouth":
                eyes[i, index] = dark
            if max(abs(dx), abs(dy)) == PAD:
                boundary.add(i)
            flag = severity > 1
            if flag:
                hits.add(i)
            streak[name] = streak[name] + 1 if flag else 0
            longest = max(longest, streak[name])
            ranked.append((severity, i, name))
            writer.writerow([path, i, name, int(flag), *values])

    worst = []
    for score, index, name in sorted(ranked, reverse=True):
        if score > 0.5 and all(abs(index - other) >= 3 for other, _ in worst):
            worst.append((index, name))
        if len(worst) == 3:
            break
    peaks = ",".join(f"{i}/{name}" for i, name in worst)
    status = "ISOLATED" if hits else "no_trigger"
    if missing:
        status = "MISSING"
    elif longest >= 3:
        status = "REVIEW"
    return path, status, f"{len(hits)}/{len(reference)}", longest, missing, peaks, darkest(eyes), len(boundary)


def run(args):
    if args.out.exists():
        raise FileExistsError(f"output already exists, choose another path: {args.out}")
    with video(args.reference, args.crop) as (size, frames):
        reference = [templates(image, pts) for image, pts in tracked(frames, size[2], args.mesh)]
    summaries = []
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", newline="") as table:
        writer = csv.writer(table, delimiter="\t")
        writer.writerow(["path", "frame", "feature", "flag", "severity", "residual", "energy_ratio",
                         "dark_excess", "ncc", "dx", "dy"])
        for path in args.candidates:
            with video(path, args.crop, size) as (_, frames):
                summaries.append(compare(path, frames, reference, writer))
        table.seek(0)
        with args.out.open("x", encoding="utf-8", newline="") as out:
            shutil.copyfileobj(table, out)
    summary = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    summary.writerow(["candidate", "status", "flagged_frames", "longest_same_feature", "missing_frames",
                      "worst_frame_feature", "dark_frame_pp", "shift_limit_frames"])
    summary.writerows(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument("--mesh", type=Path, help="FaceMesh .npy [frames,468,2], paired NaNs for missing points")
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--out", type=Path, required=True, help="new per-feature TSV file")
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    try:
        run(parser.parse_args())
    except (OSError, EOFError, ValueError, OverflowError, cv.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

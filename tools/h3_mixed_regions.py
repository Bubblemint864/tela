#!/usr/bin/env python3
r"""Convert aligned cv-tools motion_guide or SAM 3.1 masks into an H3 mixed-resolution mask.

Use the coarse render size. Pass the guide frame rate if it differs from 24 fps.
By default, any selected pixel makes its entire cell fine during that latent span.
With --focus, assign the same number of fine cells nearest to one of the selected
tracks in each span. If that track is missing, keep the original union.
Empty spans stay coarse. Input frames beyond --frames are ignored.
The JSON report lists zero-based empty frames and spans after cropping and union.

    python tools/h3_mixed_regions.py --masks masks.npz --keys face hair \
        --size 736 1312 --frames 56 --source-fps 30 --out regions.safetensors
"""

import argparse
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
from safetensors.numpy import save

from h3_mixed_face import spans


def margins(w, h, width, height):
    """Match native/src/models/common/fit.cpp cover_margins, including ties and thin inputs."""
    src, dst = w / h, width / height
    x = round((w - w * (dst / src)) / 2) if src > dst else 0
    y = round((h - h * (src / dst)) / 2) if src < dst else 0
    return min(x, (w - 1) // 2), min(y, (h - 1) // 2)


def intervals(pixels, cells):
    edges = np.arange(cells + 1, dtype=np.int64) * pixels
    return edges[:-1] // cells, (edges[1:] + cells - 1) // cells


def source_indices(count, fps, frames):
    """Mirror engine/media.cpp pick_frames, including its rounding at frame boundaries."""
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(1 / fps):
        raise ValueError("source fps must be finite and positive")
    if fps == 24:
        if count < frames:
            raise ValueError("source mask is shorter than the render")
        return np.arange(frames)
    step = 1 / 24
    clock = step
    picked = []
    for i in range(count):
        while clock >= step:
            picked.append(i)
            if len(picked) == frames:
                return np.array(picked)
            clock -= step
        clock += 1 / fps
    raise ValueError("source mask is shorter than the render after frame rate conversion")


def concentrate(union, focus):
    """Keep the per-span budget. Equal distances favor the first cell in raster order."""
    for selected, target in zip(union, focus, strict=True):
        count = int(selected.sum())
        if not target.any() or count == target.sum() or count == selected.size:
            continue
        distance = cv2.distanceTransform(1 - target, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # Grid distances squared are integers. OpenCV can return 7 and 7.0000005 for a tie.
        squared = np.rint(distance.ravel().astype(np.float64) ** 2)
        nearest = np.argsort(squared, kind="stable")[:count]
        selected.fill(0)
        selected.flat[nearest] = 1


def convert(path, keys, width, height, frames, fit, source_fps=24, focus=None):
    if frames != 1 and (frames < 5 or (frames - 5) % 17):
        raise ValueError("use the rendered H3 frame count, 1 or 5 + 17k")
    if min(width, height) < 1 or width % 32 or height % 32 or max(width, height) > np.iinfo(np.int32).max // 2:
        raise ValueError("coarse size must be positive multiples of 32 with 2x dimensions fitting int32")
    if not keys or len(set(keys)) != len(keys) or fit not in ("guide", "cover"):
        raise ValueError("choose distinct mask keys and guide or cover geometry")
    if focus is not None and focus not in keys:
        raise ValueError("--focus must name one of the selected --keys")
    rows, cols = height // 32, width // 32
    source_shape = None
    with np.load(path, allow_pickle=False) as archive:
        for key in keys:
            if archive.files.count(key) != 1:
                raise ValueError(f"expected exactly one {key!r} array, available keys {archive.files}")
            track = archive[key]
            if track.ndim != 3 or min(track.shape) < 1:
                raise ValueError(f"{key} must have shape [frames, height, width]")
            if track.dtype not in (np.bool_, np.uint8):
                raise ValueError(f"{key} must contain boolean or binary U8 masks")
            if source_shape is None:
                source_shape = track.shape
                _, h, w = source_shape
                indices = source_indices(len(track), source_fps, frames)
                groups = tuple(spans(frames))
                if 4 * len(groups) * rows * cols > np.iinfo(np.int32).max:
                    raise ValueError("fine target grid exceeds the H3 row limit")
                x, y = margins(w, h, width, height) if fit == "cover" else (0, 0)
                left, right = intervals(w - 2 * x, cols)
                top, bottom = (a[:, None] for a in intervals(h - 2 * y, rows))
                result = np.zeros((len(groups), rows, cols), dtype=np.uint8)
                target = np.zeros_like(result) if focus is not None else None
                present = np.zeros(frames, dtype=bool)
            elif track.shape != source_shape:
                raise ValueError(f"{key} has shape {track.shape}, expected {source_shape}")
            use = slice(0, frames) if source_fps == 24 else indices
            aligned = track[use]
            if aligned.dtype == np.uint8 and aligned.max() > 1:
                raise ValueError(f"{key} must contain binary U8 masks")
            cropped = aligned[:, y:h - y, x:w - x]
            present |= cropped.any(axis=(1, 2))
            for step, (start, end) in enumerate(groups):
                pixels = cropped[start:end].any(axis=0)
                # Integer interval bounds retain a single pixel even at a fractional cell boundary.
                area = cv2.integral(pixels.astype(np.uint8), sdepth=cv2.CV_64F)
                cells = area[bottom, right] + area[top, left] > area[bottom, left] + area[top, right]
                result[step] |= cells
                if key == focus:
                    target[step] = cells
            del cropped, aligned, track
    selected = int(result.sum())
    report = dict(keys=keys, source_shape=source_shape, frames=frames, fit=fit, crop_xywh=[x, y, w - 2 * x, h - 2 * y],
                  shape=result.shape, selected=selected, empty_frames=np.flatnonzero(~present).tolist(),
                  empty_spans=np.flatnonzero(~result.any(axis=(1, 2))).tolist(),
                  mixed_target_rows=result.size + 3 * selected, full_target_rows=4 * result.size)
    if source_fps != 24:
        report.update(source_fps=source_fps, source_indices=indices.tolist())
    if target is not None:
        concentrate(result, target)
        report.update(focus=focus, focus_cells=int(target.sum()),
                      focus_empty_spans=np.flatnonzero(~target.any(axis=(1, 2))).tolist())
    return result, report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", type=Path, required=True, help="cv-tools masks.npz")
    parser.add_argument("--keys", nargs="+", default=["masks"], help="array names to union (default: masks)")
    parser.add_argument("--focus", help="spend the same number of fine cells nearest this selected track")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--source-fps", type=float, default=24, help="input mask frame rate, sampled at 24 fps")
    parser.add_argument("--fit", choices=("guide", "cover"), default="guide",
                        help="guide uses the full extent. cover center-crops for remake and keyframes")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        mask, report = convert(args.masks, args.keys, *args.size, args.frames, args.fit, args.source_fps, args.focus)
        payload = save({"mask": mask})
        with args.out.open("xb") as file:
            file.write(payload)
    except (OSError, ValueError, BadZipFile, TypeError, EOFError) as error:
        parser.error(str(error))
    print(json.dumps(report))


if __name__ == "__main__":
    main()

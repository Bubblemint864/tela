#!/usr/bin/env python3
"""Make a per-latent-frame binary H3 mask using a guide clip or a manually marked face box."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from safetensors.numpy import save


def spans(frames):
    start = index = 0
    while start < frames:
        end = start + (1 if index % 5 == 0 else 4)
        if end > frames:
            raise ValueError("use a complete H3 frame group")
        yield start, end
        start, index = end, index + 1


def source_indices(count, fps, frames):
    """Mirror engine/media.cpp pick_frames, including its rounding at frame boundaries."""
    if not math.isfinite(fps) or fps <= 0 or not math.isfinite(1 / fps):
        raise ValueError("source fps must be finite and positive")
    if count is None:
        # Match read_clip's decode limit. Container frame counts can be missing or inaccurate.
        count = math.ceil(frames * fps / 24) + 2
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
    raise ValueError("source is shorter than the render after frame rate conversion")


def detect(path, frames, width, height):
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise ValueError("OpenCV frontal face cascade unavailable")
    stream = cv2.VideoCapture(str(path))
    found = []
    try:
        if not stream.isOpened():
            raise ValueError(f"cannot decode {path}")
        indices = source_indices(None, stream.get(cv2.CAP_PROP_FPS), frames)
        i = 0
        for current in range(indices[-1] + 1):
            ok, image = stream.read()
            if not ok:
                raise ValueError(f"guide missing source frame {current}")
            if current != indices[i]:
                continue
            if image.shape[0] * width != image.shape[1] * height:
                raise ValueError("guide aspect ratio differs from coarse render")
            size = min(width, 480)
            gray = cv2.cvtColor(cv2.resize(image, (size, round(height * size / width)),
                                          interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(cv2.equalizeHist(gray), 1.08, 5, minSize=(40, 40))
            while i < frames and current == indices[i]:
                if len(faces):
                    found.append([i, *(np.array(max(faces, key=lambda a: a[2])) * width / size)])
                i += 1
    finally:
        stream.release()
    if not found:
        raise ValueError("no face found, specify --box in coarse pixels")
    points = np.array(found)
    track = np.stack([np.interp(np.arange(frames), points[:, 0], v) for v in points[:, 1:].T], axis=1)
    return track, len(found)


def masks(track, width, height, margin):
    result = []
    for start, end in spans(len(track)):
        poses = track[max(0, start - 1):end + 1]
        xy, size = poses[:, :2], poses[:, 2:]
        left, top = np.floor((xy - margin * size).min(axis=0) / 32).astype(int)
        right, bottom = np.ceil((xy + (1 + margin) * size).max(axis=0) / 32).astype(int)
        mask = np.zeros((height // 32, width // 32), np.uint8)
        mask[max(0, top):max(0, bottom), max(0, left):max(0, right)] = 1
        if not mask.any():
            raise ValueError("face box lies outside the coarse image")
        result.append(mask)
    return np.stack(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--guide", type=Path)
    source.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--size", type=int, nargs=2, required=True, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--margin", type=float, default=0.15)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    w, h = args.size
    if args.frames != 1 and (args.frames < 5 or (args.frames - 5) % 17):
        parser.error("use the rendered H3 frame count, 1 or 5 + 17k")
    if min(w, h, args.frames) < 1 or w % 32 or h % 32 or not 0 <= args.margin <= 2:
        parser.error("require positive dimensions divisible by 32, positive frames, and margin in [0,2]")
    if args.box:
        if min(args.box[2:]) <= 0:
            parser.error("box must have positive width and height")
        track, found = np.tile(args.box, (args.frames, 1)), None
    else:
        track, found = detect(args.guide, args.frames, w, h)
    mask = masks(track, w, h, args.margin)
    with args.out.open("xb") as file:
        file.write(save({"mask": mask}))
    print(json.dumps(dict(detections=found, frames=args.frames, shape=mask.shape, selected=int(mask.sum()),
                          mixed_target_rows=int(mask.size + 3 * mask.sum()), full_target_rows=4 * mask.size)))


if __name__ == "__main__":
    main()

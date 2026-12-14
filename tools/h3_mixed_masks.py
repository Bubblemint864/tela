#!/usr/bin/env python3
"""Check H3 packing against Roblox MPEG-Diffusion on every DAVIS 2017 TrainVal mask.

Use the semi-supervised 480p TrainVal ZIP from https://davischallenge.org/davis2017/code.html
and https://github.com/Roblox/MPEG-Diffusion at 43850c915dc409601eb9988656b6958dbcbdca68.
Run from the Tela root with NumPy, Pillow and PyTorch installed.

    python tools/h3_mixed_masks.py --davis DAVIS-2017-trainval-480p.zip --mpeg work/MPEG-Diffusion

Each block covers up to 64x64 source pixels (four H3 tokens). Any annotated pixel
selects the block. The right and bottom partial blocks include background padding.
Test every frame separately in time, then pool frames 1-4, 5-8, etc., retaining
frame 0 and the last partial group. This exercises indexing only, without inference.
"""

import argparse
import hashlib
import io
import json
import runpy
import struct
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image


def read_labels(archive, paths):
    frames = []
    for index, path in enumerate(sorted(paths)):
        if not path.endswith(f"/{index:05d}.png"):
            raise ValueError(f"Nonconsecutive DAVIS frames near {path}")
        with Image.open(io.BytesIO(archive.read(path))) as frame:
            if frame.mode != "P":
                raise ValueError(f"Expected palette-indexed mask in {path}")
            frames.append(np.asarray(frame))
    labels = np.stack(frames)
    labels[labels == 255] = 0  # DAVIS void pixels
    return labels


def tracks(labels):
    _, h, w = labels.shape
    masks = {}
    for obj in range(1, int(labels.max()) + 1):
        horizontal = np.maximum.reduceat(labels == obj, np.arange(0, w, 64), axis=2)
        mask = np.maximum.reduceat(horizontal, np.arange(0, h, 64), axis=1)
        if mask.any():
            masks[obj] = mask
    if not masks:
        raise ValueError("DAVIS sequence contains no objects")
    yield "union", np.logical_or.reduce(list(masks.values()))
    if len(masks) > 1:
        yield from masks.items()


def dataset(archive):
    paths = defaultdict(list)
    for name in archive.namelist():
        if name.startswith("DAVIS/Annotations/480p/") and name.endswith(".png"):
            paths[name.split("/")[-2]].append(name)
    for split, videos, frames in (("train", 60, 4209), ("val", 30, 1999)):
        names = archive.read(f"DAVIS/ImageSets/2017/{split}.txt").decode().split()
        if len(set(names)) != videos or sum(len(paths[n]) for n in names) != frames:
            raise ValueError(f"Incomplete DAVIS 2017 {split} split")
        for name in names:
            yield split, name, read_labels(archive, paths.pop(name))


def cases(archive, stats):
    result = {}
    distinct = set()
    for split, name, labels in dataset(archive):
        stats[f"{split}_videos"] += 1
        stats[f"{split}_frames"] += len(labels)
        for obj, mask in tracks(labels):
            if obj == "union":
                stats["selected_blocks"] += int(mask.sum())
                stats["total_blocks"] += mask.size
                distinct.update((frame.shape, frame.astype(np.uint8).tobytes()) for frame in mask)
            else:
                stats["multi_object_tracks"] += 1
            stats["frame_masks_including_tracks"] += len(mask)
            counts = mask.sum(axis=(1, 2))
            changed = np.any(mask[1:] != mask[:-1], axis=(1, 2))
            stats["changed_same_count_pairs"] += int((changed & (counts[1:] == counts[:-1])).sum())
            stats["empty_frame_masks"] += int((counts == 0).sum())
            stats["bottom_or_right_edge_masks"] += int((mask[:, -1, :].any(1) | mask[:, :, -1].any(1)).sum())
            result[f"{name}/{obj}/frames"] = mask
            starts = np.r_[0, np.arange(1, len(mask), 4)]
            result[f"{name}/{obj}/pooled"] = np.maximum.reduceat(mask, starts, axis=0)
    stats["unique_union_frame_masks"] = len(distinct)
    return result


def reference(state_from_mask, mask):
    t, h, w = mask.shape
    # Wan uses 32 pixels per block. Keep the token grid identical for both packers.
    layout = state_from_mask(mask, h * 32, w * 32, (t - 1) * 4 + 1, "cpu")
    steps = np.where(mask.ravel(), 4, 1)
    offsets = np.r_[0, steps.cumsum()]
    np.testing.assert_array_equal(np.repeat(mask.ravel(), steps), layout.packed_hr_positions.numpy())
    fine = layout.hr_block_major_index.numpy()
    np.testing.assert_array_equal(np.sort(fine), np.flatnonzero(layout.hr_grid_mask.numpy()))
    return offsets, fine


def check(items, state_from_mask, probe):
    packet = bytearray()
    for mask in items.values():
        packet.extend(struct.pack("<iii", *mask.shape))
        packet.extend(mask.astype(np.uint8).tobytes())
    proc = subprocess.run([probe, "--probe"], input=packet, stdout=subprocess.PIPE, check=True, timeout=120)
    output = np.frombuffer(proc.stdout, dtype="<i4")
    start = 0
    for name, mask in items.items():
        for field, expected in zip(("offsets", "fine_indices"), reference(state_from_mask, mask)):
            end = start + expected.size
            np.testing.assert_array_equal(output[start:end], expected, err_msg=f"{name} {field}")
            start = end
    if start != output.size:
        raise ValueError(f"Trailing probe output of {output.size - start} integers")
    return {
        "input_sha256": hashlib.sha256(packet).hexdigest(),
        "output_sha256": hashlib.sha256(proc.stdout).hexdigest(),
        "compared_ints": start,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--davis", type=Path, required=True)
    parser.add_argument("--mpeg", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=Path("build/test_h3_mixed_masks"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.mpeg / "mpeg_diffusion/wan/layout.py"
    state_from_mask = runpy.run_path(str(source))["state_from_mask"]
    stats = Counter()
    with ZipFile(args.davis) as archive:
        items = cases(archive, stats)
    checked = check(items, state_from_mask, args.probe.resolve())
    report = {**stats, "cases": len(items), **checked, "layout_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

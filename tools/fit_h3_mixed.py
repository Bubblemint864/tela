#!/usr/bin/env python3
"""Fit H3's experimental diagonal K/V maps on CPU and print held-out errors as JSON.

Each scene directory holds little-endian BF16 coarse.bf16 [50,N,2,7168] and
fine.bf16 [50,N,4,2,7168]. Pairs are aligned after key RMS normalization and
before RoPE, with raw values. Children are ordered TL, TR, BL, BR.

Each channel minimizes mean((gain*x + bias - y)**2) + ridge*((gain-1)**2 + bias**2).
The up map shares one prediction across all four children. Down uses their mean.
Evaluation uses the exported FP32 coefficients with FP64 arithmetic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

LAYERS, WIDTH = 50, 7168
MAPS = ("k_up", "v_up", "k_down", "v_down")
BATCH = 32


def group_count(directory: Path) -> int:
    size = (directory / "coarse.bf16").stat().st_size
    groups, rem = divmod(size, LAYERS * 2 * WIDTH * 2)
    if not groups or rem or (directory / "fine.bf16").stat().st_size != 4 * size:
        raise ValueError(f"{directory}: invalid or mismatched coarse/fine BF16 sizes")
    return groups


def read_bf16(stream, shape, digest) -> np.ndarray:
    data = stream.read(2 * math.prod(shape))
    digest.update(data)
    bits = np.frombuffer(data, dtype="<u2").reshape(shape).astype(np.uint32)
    values = (bits << 16).view(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{stream.name}: non-finite BF16 input")
    return values.astype(np.float64)


def batches(scenes: dict[Path, int], seen: dict[bytes, Path]):
    for directory, groups in scenes.items():
        print(f"{directory} ({groups} groups)", file=sys.stderr, flush=True)
        digest = hashlib.sha256()
        with (directory / "coarse.bf16").open("rb") as coarse, (directory / "fine.bf16").open("rb") as fine:
            for layer in range(LAYERS):
                for start in range(0, groups, BATCH):
                    count = min(groups - start, BATCH)
                    x = read_bf16(coarse, (count, 2, WIDTH), digest)
                    y = read_bf16(fine, (count, 4, 2, WIDTH), digest)
                    yield layer, x, y
        key = digest.digest()
        if key in seen:
            raise ValueError(f"duplicate capture in {directory} and {seen[key]}")
        seen[key] = directory


def fit(scenes, seen, ridge: float) -> np.ndarray:
    moments = np.zeros((5, LAYERS, 2, WIDTH), dtype=np.float64)
    sx, sy, sxx, syy, sxy = moments
    for layer, x, children in batches(scenes, seen):
        # Child variance is constant in the shared up-map objective. It still counts in evaluation.
        y = children.mean(axis=1)
        sx[layer] += x.sum(axis=0)
        sy[layer] += y.sum(axis=0)
        sxx[layer] += (x * x).sum(axis=0)
        syy[layer] += (y * y).sum(axis=0)
        sxy[layer] += (x * y).sum(axis=0)
    moments /= sum(scenes.values())

    def solve(mx, my, xx):
        # Eliminate the bias in the two regularized normal equations.
        center = mx / (1 + ridge)
        gain = (sxy - center * my + ridge) / (xx - center * mx + ridge)
        bias = (my - gain * mx) / (1 + ridge)
        return np.stack((gain, bias), axis=2)

    affine = np.concatenate((solve(sx, sy, sxx), solve(sy, sx, syy)), axis=1).astype(np.float32)
    if not np.isfinite(affine).all():
        raise ValueError("non-finite affine coefficients")
    return affine


def evaluate(scenes, seen, affine: np.ndarray) -> dict:
    # Sum errors before dividing so a partial batch and a small scene have the right weight.
    totals = np.zeros((LAYERS, len(MAPS), 3), dtype=np.float64)
    for layer, coarse, fine in batches(scenes, seen):
        for offset, x, target in ((0, coarse[:, None], fine), (2, fine.mean(axis=1), coarse)):
            pair = slice(offset, offset + 2)
            gain, bias = affine[layer, pair, 0], affine[layer, pair, 1]
            axes = tuple(range(target.ndim - 2)) + (-1,)
            for i, diff in enumerate((target, x - target, x * gain + bias - target)):
                totals[layer, pair, i] += np.square(diff).sum(axis=axes)

    def summary(sums, count):
        energy, naive, fitted = sums
        return {
            "naive_rel_l2": math.sqrt(naive / energy) if energy else None,
            "affine_rel_l2": math.sqrt(fitted / energy) if energy else None,
            "naive_mse": naive / count,
            "affine_mse": fitted / count,
        }

    counts = np.array([4, 4, 1, 1]) * sum(scenes.values()) * WIDTH
    report = {"overall": summary(totals.sum(axis=(0, 1)), LAYERS * counts.sum())}
    for name, count, rows in zip(MAPS, counts, totals.transpose(1, 0, 2)):
        report[name] = summary(rows.sum(axis=0), LAYERS * count)
        report[name]["naive_mse_by_layer"] = (rows[:, 1] / count).tolist()
        report[name]["affine_mse_by_layer"] = (rows[:, 2] / count).tolist()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, nargs="+", required=True, metavar="DIR")
    parser.add_argument("--test", type=Path, nargs="+", required=True, metavar="DIR")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ridge", type=float, default=1e-3, help="Positive prior strength (default 0.001)")
    args = parser.parse_args(argv)
    if not math.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be finite and positive")
    paths = args.train + args.test
    if len({d.resolve() for d in paths}) != len(paths):
        parser.error("duplicate capture directory")
    if args.out.suffix != ".safetensors":
        parser.error("--out must be a .safetensors path")
    try:
        train = {d: group_count(d) for d in args.train}
        test = {d: group_count(d) for d in args.test}
        seen = {}
        affine = fit(train, seen, args.ridge)
        report = evaluate(test, seen, affine)
        report.update(train_groups=sum(train.values()), test_groups=sum(test.values()), ridge=args.ridge)
        metrics = json.dumps(report, allow_nan=False)
        metadata = {"maps": ",".join(MAPS), "parameters": "gain,bias", "ridge": str(args.ridge)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            path = Path(tmp) / args.out.name
            save_file({"affine": affine}, str(path), metadata=metadata)
            path.replace(args.out)
        print(metrics)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

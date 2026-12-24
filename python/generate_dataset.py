#!/usr/bin/env python3
"""Generate low-spp / high-spp training pairs with the CPU or CUDA path tracer."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path


TRAIN_SCENES = ["cornell", "spheres", "random"]
HELDOUT_SCENES = ["studio"]


def run_render(
    binary: Path,
    scene: str,
    eye,
    width: int,
    height: int,
    spp: int,
    seed: int,
    variant_seed: int,
    out: Path,
) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(binary),
        "--scene",
        scene,
        "--width",
        str(width),
        "--height",
        str(height),
        "--spp",
        str(spp),
        "--seed-offset",
        str(seed),
        "--variant-seed",
        str(variant_seed),
        "--out",
        str(out),
    ]
    if eye is not None:
        cmd.extend(["--eye", str(eye[0]), str(eye[1]), str(eye[2])])
    subprocess.check_call(cmd)


def sample_eye(scene: str, rng: random.Random):
    if scene == "cornell":
        return (
            rng.uniform(-0.45, 0.45),
            rng.uniform(0.85, 1.25),
            rng.uniform(3.15, 3.70),
        )
    if scene == "spheres":
        return (
            rng.uniform(-0.70, 0.70),
            rng.uniform(1.10, 1.60),
            rng.uniform(3.80, 4.60),
        )
    if scene == "studio":
        return (
            rng.uniform(-0.55, 0.65),
            rng.uniform(0.95, 1.40),
            rng.uniform(3.35, 3.90),
        )
    # random scene builds its own camera from variant seed
    return None


def add_pairs_for_scene(
    binary: Path,
    root: Path,
    scene: str,
    split: str,
    n_views: int,
    noise_seeds: int,
    width: int,
    height: int,
    low_spp: int,
    high_spp: int,
    rng: random.Random,
    pairs: list,
    idx: int,
) -> int:
    for vi in range(n_views):
        variant = rng.randint(1, 1_000_000)
        eye = sample_eye(scene, rng)
        ref_prefix = root / f"{scene}_{split}_{vi}_ref"
        run_render(binary, scene, eye, width, height, high_spp, 0, variant, ref_prefix)
        for s in range(noise_seeds):
            noisy_prefix = root / f"{scene}_{split}_{vi}_n{s}_noisy"
            run_render(binary, scene, eye, width, height, low_spp, 1000 + idx, variant, noisy_prefix)
            pairs.append(
                {
                    "id": idx,
                    "scene": scene,
                    "view": vi,
                    "seed": s,
                    "variant_seed": variant,
                    "split": split,
                    "noisy": noisy_prefix.name,
                    "reference": ref_prefix.name,
                    "low_spp": low_spp,
                    "high_spp": high_spp,
                    "width": width,
                    "height": height,
                }
            )
            idx += 1
    return idx


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--binary", default="build/pt_cpu")
    p.add_argument("--out", default="data/dataset")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--low-spp", type=int, default=4)
    p.add_argument("--high-spp", type=int, default=64)
    p.add_argument("--views-per-scene", type=int, default=8)
    p.add_argument("--noise-seeds", type=int, default=2)
    p.add_argument("--pairs", type=int, default=0, help="if >0, override views to reach this many train+val pairs")
    p.add_argument("--heldout-views", type=int, default=0)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--gpu-scale", action="store_true", help="400 pairs at the requested resolution, studio held out")
    args = p.parse_args()

    binary = Path(args.binary)
    if not binary.exists():
        print(f"missing renderer binary: {binary}", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    pairs: list = []
    idx = 0

    if args.gpu_scale:
        # ~400 train/val pairs: 3 train scenes, 2 noise seeds.
        # 3 * views * 2 ~= 400 => views ~= 67
        views = max(1, math.ceil(400 / (len(TRAIN_SCENES) * max(args.noise_seeds, 1))))
        if args.pairs > 0:
            views = max(1, math.ceil(args.pairs / (len(TRAIN_SCENES) * max(args.noise_seeds, 1))))
        heldout_views = args.heldout_views if args.heldout_views > 0 else 16
        for scene in TRAIN_SCENES:
            # last 10% of views become validation
            n_val = max(1, views // 10)
            n_train = views - n_val
            idx = add_pairs_for_scene(
                binary, root, scene, "train", n_train, args.noise_seeds, args.width, args.height,
                args.low_spp, args.high_spp, rng, pairs, idx,
            )
            idx = add_pairs_for_scene(
                binary, root, scene, "val", n_val, args.noise_seeds, args.width, args.height,
                args.low_spp, args.high_spp, rng, pairs, idx,
            )
        for scene in HELDOUT_SCENES:
            idx = add_pairs_for_scene(
                binary, root, scene, "heldout", heldout_views, args.noise_seeds, args.width, args.height,
                args.low_spp, args.high_spp, rng, pairs, idx,
            )
    else:
        scenes = TRAIN_SCENES + HELDOUT_SCENES
        for scene in scenes:
            n_val = 1 if args.views_per_scene > 1 else 0
            n_train = args.views_per_scene - n_val
            split_held = scene in HELDOUT_SCENES
            if split_held:
                idx = add_pairs_for_scene(
                    binary, root, scene, "heldout", args.views_per_scene, args.noise_seeds, args.width, args.height,
                    args.low_spp, args.high_spp, rng, pairs, idx,
                )
            else:
                idx = add_pairs_for_scene(
                    binary, root, scene, "train", n_train, args.noise_seeds, args.width, args.height,
                    args.low_spp, args.high_spp, rng, pairs, idx,
                )
                if n_val:
                    idx = add_pairs_for_scene(
                        binary, root, scene, "val", n_val, args.noise_seeds, args.width, args.height,
                        args.low_spp, args.high_spp, rng, pairs, idx,
                    )

    manifest = {
        "low_spp": args.low_spp,
        "high_spp": args.high_spp,
        "width": args.width,
        "height": args.height,
        "binary": str(binary),
        "pairs": pairs,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(pairs)} pairs to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

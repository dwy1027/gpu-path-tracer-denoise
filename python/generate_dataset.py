#!/usr/bin/env python3
"""Generate low-spp / high-spp training pairs with the CPU path tracer."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


SCENES = [
    {
        "name": "cornell",
        "eyes": [
            (0.00, 1.00, 3.40),
            (0.25, 1.05, 3.30),
            (-0.30, 0.95, 3.50),
            (0.15, 1.20, 3.20),
            (-0.20, 0.85, 3.55),
            (0.35, 1.10, 3.45),
            (-0.40, 1.15, 3.25),
            (0.05, 0.90, 3.60),
        ],
    },
    {
        "name": "spheres",
        "eyes": [
            (0.00, 1.30, 4.20),
            (0.40, 1.40, 4.00),
            (-0.50, 1.20, 4.30),
            (0.20, 1.55, 3.90),
            (-0.25, 1.10, 4.40),
            (0.55, 1.25, 4.10),
            (-0.60, 1.45, 4.00),
            (0.10, 1.35, 4.50),
        ],
    },
    {
        "name": "studio",
        "eyes": [
            (0.20, 1.15, 3.60),
            (-0.30, 1.25, 3.50),
            (0.50, 1.05, 3.70),
            (0.00, 1.35, 3.40),
            (-0.45, 1.10, 3.80),
            (0.35, 1.30, 3.45),
            (-0.15, 0.95, 3.75),
            (0.60, 1.20, 3.55),
        ],
    },
]


def run_render(binary: Path, scene: str, eye, width: int, height: int, spp: int, seed: int, out: Path) -> None:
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
        "--eye",
        str(eye[0]),
        str(eye[1]),
        str(eye[2]),
        "--out",
        str(out),
    ]
    subprocess.check_call(cmd)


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
    args = p.parse_args()

    binary = Path(args.binary)
    if not binary.exists():
        print(f"missing renderer binary: {binary}", file=sys.stderr)
        return 1

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    pairs = []
    idx = 0
    for scene in SCENES:
        eyes = scene["eyes"][: args.views_per_scene]
        for vi, eye in enumerate(eyes):
            split = "val" if vi == len(eyes) - 1 else "train"
            ref_prefix = root / f"{scene['name']}_{vi}_ref"
            run_render(binary, scene["name"], eye, args.width, args.height, args.high_spp, 0, ref_prefix)
            for s in range(args.noise_seeds):
                noisy_prefix = root / f"{scene['name']}_{vi}_n{s}_noisy"
                run_render(
                    binary,
                    scene["name"],
                    eye,
                    args.width,
                    args.height,
                    args.low_spp,
                    1000 + idx,
                    noisy_prefix,
                )
                pairs.append(
                    {
                        "id": idx,
                        "scene": scene["name"],
                        "view": vi,
                        "seed": s,
                        "split": split,
                        "noisy": noisy_prefix.name,
                        "reference": ref_prefix.name,
                        "low_spp": args.low_spp,
                        "high_spp": args.high_spp,
                        "width": args.width,
                        "height": args.height,
                    }
                )
                idx += 1

    manifest = {
        "low_spp": args.low_spp,
        "high_spp": args.high_spp,
        "width": args.width,
        "height": args.height,
        "pairs": pairs,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(pairs)} pairs to {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

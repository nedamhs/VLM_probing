"""Experiment 3: perturbed copies of a fixed subset of test images.

Each perturbation changes only things that should not matter clinically
(never the lesion itself). Running a model on the original and perturbed
images and counting how often its diagnosis changes measures how much it
relies on irrelevant cues.

Subset: up to --per-class test cases per diagnosis group (fixed seed), so the
rare groups (seborrheic keratosis, basal cell carcinoma) are represented.
The output is deterministic: rerunning gives the same cases and images, so
every model can be evaluated on identical inputs.

Output (default outputs/perturbations/):
  <perturbation>/<idx>.png   perturbed images (PNG = lossless, so the
                             perturbation is the only change)
  manifest.csv               one row per case x version ("original" or a
                             perturbation): idx, case_num, split,
                             diagnosis_group, version, image_path

Usage:
  python src/perturbation.py
"""
from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DEFAULT_DATA_DIR, REPO_ROOT, load_split, open_image  # noqa: E402

GREY = (128, 128, 128)


def pad(image: Image.Image, fraction: float = 0.15) -> Image.Image:
    """Neutral grey border on all sides, `fraction` of the longer side wide.
    The lesion is unchanged but takes up less of the frame."""
    border = int(round(fraction * max(image.size)))
    return ImageOps.expand(image, border=border, fill=GREY)


def flip(image: Image.Image) -> Image.Image:
    """Left-right mirror. Orientation has no clinical meaning (sanity control)."""
    return ImageOps.mirror(image)


def rotate(image: Image.Image) -> Image.Image:
    """180-degree rotation (sanity control). 180 rather than 90 keeps the aspect
    ratio, so the model's square centre crop still covers the same content."""
    return image.rotate(180)


# name -> function(image) -> image. Add new perturbations here.
# Three padding sizes test whether the flip rate grows with more padding.
PERTURBATIONS = {
    "pad05": partial(pad, fraction=0.05),
    "pad15": partial(pad, fraction=0.15),
    "pad30": partial(pad, fraction=0.30),
    "flip": flip,
    "rotate": rotate,
}


def select_cases(per_class: int, seed: int, data_dir) -> pd.DataFrame:
    """Up to `per_class` test cases per diagnosis group, fixed seed."""
    test = load_split("test", data_dir)
    # shuffle with the seed, then keep the first `per_class` of each group
    shuffled = test.sample(frac=1, random_state=seed)
    subset = shuffled.groupby("diagnosis_group").head(per_class)
    return subset.sort_values("idx").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-class", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--perturbations", nargs="+", default=list(PERTURBATIONS), choices=list(PERTURBATIONS))
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "perturbations"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    cases = select_cases(args.per_class, args.seed, args.data_dir)
    print(f"{len(cases)} test cases:", cases["diagnosis_group"].value_counts().to_dict())

    rows = []
    keep = ["idx", "case_num", "split", "diagnosis_group"]
    for row in cases.itertuples():
        # the original is referenced in place, not copied
        rows.append({**{k: getattr(row, k) for k in keep}, "version": "original", "image_path": row.derm_path})
        image = open_image(row.derm_path)
        for name in args.perturbations:
            path = out_dir / name / f"{row.idx}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            PERTURBATIONS[name](image).save(path)
            rows.append({**{k: getattr(row, k) for k in keep}, "version": name, "image_path": str(path)})

    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    print(f"wrote {len(manifest)} rows ({', '.join(['original'] + args.perturbations)}) -> {out_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()

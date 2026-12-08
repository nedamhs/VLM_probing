"""Score a perturbation run: how often does each answer change?

Reads the .jsonl from `clip_zero_shot.py --manifest ...` (one line per
case x version x task) and compares every perturbed version against the
original image of the same case.

Per perturbation x key (7 criteria + diagnosis):
  flip_rate          share of cases whose answer changed
  acc_original       accuracy on the original images
  acc_perturbed      accuracy on the perturbed images
  balacc_original    balanced accuracy on the original images
  balacc_perturbed   balanced accuracy on the perturbed images

Output: <results stem>_flips.csv

Usage: python src/evaluate_perturbation.py outputs/perturbations/<model>_perturbations_v1.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CRITERIA, DEFAULT_DATA_DIR, load_meta  # noqa: E402

KEYS = ["diagnosis"] + CRITERIA


def load_answers(path: Path) -> pd.DataFrame:
    """One row per (idx, version), one column per key."""
    rows: dict[tuple[int, str], dict] = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows.setdefault((r["idx"], r["version"]), {"idx": r["idx"], "version": r["version"]}).update(r["labels"])
    # Qwen gives None for an answer it could not parse; count it as its own answer
    return pd.DataFrame(rows.values()).fillna("unparsed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", type=Path)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = p.parse_args()

    answers = load_answers(args.results)
    truth = load_meta(args.data_dir).set_index("idx")
    original = answers[answers["version"] == "original"].set_index("idx")

    rows = []
    for version in sorted(set(answers["version"]) - {"original"}):
        pert = answers[answers["version"] == version].set_index("idx").loc[original.index]
        for key in KEYS:
            gt = truth.loc[original.index, f"{key}_group"]
            rows.append({
                "perturbation": version, "key": key, "n": len(original),
                "flip_rate": (original[key] != pert[key]).mean(),
                "acc_original": (original[key] == gt).mean(),
                "acc_perturbed": (pert[key] == gt).mean(),
                "balacc_original": balanced_accuracy_score(gt, original[key]),
                "balacc_perturbed": balanced_accuracy_score(gt, pert[key]),
            })
        # where do diagnosis answers move to?
        print(f"\n[{version}] diagnosis: original answer (rows) -> perturbed answer (columns)")
        print(pd.crosstab(original["diagnosis"], pert["diagnosis"]).to_string())

    res = pd.DataFrame(rows)
    out = args.results.with_name(args.results.stem + "_flips.csv")
    res.to_csv(out, index=False)
    print("\n" + res.round(3).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()

"""Pack a small (<5 MB) sample of results for the submission notebook (CPU, seconds).

Run on HPC3 from the repo root, after zero_shot.py, probe.py and the
perturbation runs, then copy the output folder back:

  python src/export_sample.py                       # -> outputs/project_data/
  scp -r hpc3:~/VLM_probing/outputs/project_data project/data

What it writes (fixed names, so project.ipynb does not depend on run names):
  meta/                     Derm7pt metadata + official split indexes (labels only, no images)
  features_test.npz         image_mean hidden states of a sample of test cases, float16,
                            at layer 0 and at each target's best layer
  probes.npz                the linear probes at layer 0 and at the best layer for every
                            target, refit on train with the C chosen by probe.py
                            (scaler mean/scale + logistic-regression coef/intercept/classes)
  zero_shot_sample.jsonl    the model's own answers (raw text + parsed labels) for the sample
  probe_results.csv, best_layers.csv, references.csv, comparisons.csv   (from probe.py)
  zero_shot_metrics.csv     (criteria_metrics.csv from evaluate_zero_shot.py)
  flips_<model>.csv         (from evaluate_perturbation.py, one per model found)
  clip_probe_results.csv    (if a CLIP probe run exists)

Usage:
  python src/export_sample.py [--rep-dir ...] [--n-test 150] [--out outputs/project_data]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DEFAULT_DATA_DIR, REPO_ROOT, load_meta  # noqa: E402
from prompts import PROMPT_VERSION  # noqa: E402
from zero_shot import DEFAULT_MODEL  # noqa: E402

MODEL_SHORT = DEFAULT_MODEL.rstrip("/").split("/")[-1]
POOLING = "image_mean"


def fit_probe(X, y, C):
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X, y)
    return clf


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out_root = REPO_ROOT / "outputs"
    p.add_argument("--rep-dir", type=Path, default=out_root / "representations" / f"{MODEL_SHORT}_derm_neutral")
    p.add_argument("--zero-shot", type=Path,
                   default=out_root / "zero_shot" / f"{MODEL_SHORT}_test_derm_{PROMPT_VERSION}.jsonl")
    p.add_argument("--zero-shot-metrics", type=Path,
                   default=out_root / "zero_shot" / f"{MODEL_SHORT}_test_derm_{PROMPT_VERSION}_metrics")
    p.add_argument("--perturbations", type=Path, default=out_root / "perturbations")
    p.add_argument("--clip-probes", type=Path, default=None,
                   help="a CLIP representations/<run>/probes folder (default: first one found)")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    p.add_argument("--n-test", type=int, default=150,
                   help="test cases to include features for (fewer if needed to fit --feature-mb)")
    p.add_argument("--feature-mb", type=float, default=3.5, help="size budget for features_test.npz")
    p.add_argument("--out", type=Path, default=out_root / "project_data")
    args = p.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    probes_dir = args.rep_dir / "probes"

    # --- labels (metadata only; the images may not be redistributed)
    shutil.copytree(args.data_dir / "meta", out / "meta", dirs_exist_ok=True)

    # --- summary tables
    for name in ("probe_results", "best_layers", "references", "comparisons"):
        shutil.copy(probes_dir / f"{name}.csv", out / f"{name}.csv")
    if (args.zero_shot_metrics / "criteria_metrics.csv").exists():
        shutil.copy(args.zero_shot_metrics / "criteria_metrics.csv", out / "zero_shot_metrics.csv")
    else:
        print(f"  no zero-shot metrics at {args.zero_shot_metrics}; skipped")
    for f in sorted(args.perturbations.glob("*_flips.csv")):
        model = f.name.split("_perturbations")[0]
        shutil.copy(f, out / f"flips_{model}.csv")
        print(f"  perturbation flips: {f.name} -> flips_{model}.csv")
    clip_probes = args.clip_probes or next(
        (d / "probes" for d in sorted((out_root / "representations").glob("*clip*"))
         if (d / "probes" / "probe_results.csv").exists()), None)
    if clip_probes:
        shutil.copy(clip_probes / "probe_results.csv", out / "clip_probe_results.csv")
        print(f"  CLIP probes: {clip_probes}")

    # --- probes at layer 0 and best layer, refit on train with the chosen C
    index = pd.read_csv(args.rep_dir / "index.csv")
    meta = load_meta(args.data_dir).set_index("idx").loc[index["idx"]]
    splits = meta["split"].to_numpy()
    tr, te = splits == "train", splits == "test"
    reps = np.load(args.rep_dir / f"{POOLING}.npy", mmap_mode="r")  # [N, L+1, D]

    res = pd.read_csv(probes_dir / "probe_results.csv")
    res = res[res["pooling"] == POOLING]
    best = pd.read_csv(probes_dir / "best_layers.csv")
    best = best[best["pooling"] == POOLING].set_index("target")

    probes: dict[str, np.ndarray] = {}
    layers_needed = {0}
    for target, b in best.iterrows():
        y = meta[f"{target}_group"].to_numpy()
        for tag, layer in (("layer0", 0), ("best", int(b["layer"]))):
            C = float(res[(res.layer == layer) & (res.target == target)]["C"].iloc[0])
            X = np.asarray(reps[:, layer], dtype=np.float32)
            scaler = StandardScaler().fit(X[tr])
            clf = fit_probe(scaler.transform(X[tr]), y[tr], C)
            key = f"{target}__{tag}"
            probes[f"{key}__layer"] = np.array(layer)
            probes[f"{key}__mean"] = scaler.mean_.astype(np.float32)
            probes[f"{key}__scale"] = scaler.scale_.astype(np.float32)
            probes[f"{key}__coef"] = clf.coef_.astype(np.float32)
            probes[f"{key}__intercept"] = clf.intercept_.astype(np.float32)
            probes[f"{key}__classes"] = clf.classes_.astype(str)
            layers_needed.add(layer)
        print(f"  {target:22s} best layer {int(b['layer']):2d}")
    np.savez_compressed(out / "probes.npz", **probes)

    # --- features for a stratified sample of test cases
    test_meta = meta[te].reset_index()
    bytes_per_case = reps.shape[2] * 2 * len(layers_needed)  # float16
    n = min(args.n_test, len(test_meta), int(args.feature_mb * 1e6 // bytes_per_case))
    # stratified by diagnosis group so the rare groups appear
    sample = pd.concat([g.sample(n=max(1, round(n * len(g) / len(test_meta))), random_state=0)
                        for _, g in test_meta.groupby("diagnosis_group")]).sort_values("idx")
    rows = np.flatnonzero(index["idx"].isin(sample["idx"]).to_numpy())
    feats = {f"layer_{l}": np.asarray(reps[rows, l], dtype=np.float16) for l in sorted(layers_needed)}
    np.savez_compressed(out / "features_test.npz", idx=index["idx"].to_numpy()[rows], **feats)

    # --- zero-shot answers for the same cases
    keep = set(int(i) for i in index["idx"].to_numpy()[rows])
    n_zs = 0
    if args.zero_shot.exists():
        with args.zero_shot.open() as f, (out / "zero_shot_sample.jsonl").open("w") as g:
            for line in f:
                if line.strip() and json.loads(line)["idx"] in keep:
                    g.write(line)
                    n_zs += 1
    else:
        print(f"  no zero-shot answers at {args.zero_shot}; skipped")

    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"\n{len(rows)} test cases, layers {sorted(layers_needed)}, {n_zs} zero-shot records")
    print(f"wrote {out}  ({total / 1e6:.2f} MB)")
    if total > 5e6:
        print("  over 5 MB: rerun with a smaller --n-test")


if __name__ == "__main__":
    main()

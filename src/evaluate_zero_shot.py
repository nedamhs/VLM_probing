"""Score zero-shot outputs against Derm7pt annotations.

Writes to <results stem>_metrics/:
  criteria_metrics.csv     per-criterion coverage, accuracy, macro-F1 (+ diagnosis)
  per_class.csv            per-class precision / recall / F1
  melanoma_binary.json     melanoma-vs-rest from the diagnosis prompt and from the
                           7-point score of the predicted criteria
  feature_vs_diagnosis.csv diagnosis accuracy when each criterion is recognised
                           correctly vs incorrectly (Fisher exact test)
  n_correct_vs_diagnosis.csv  diagnosis accuracy by number of criteria correct
  merged.csv               one row per case with GT and predictions

Unparsed answers count as wrong in `accuracy_strict`; `accuracy` and the F1
scores are computed over parsed answers only (see `coverage`).

Usage: python src/evaluate_zero_shot.py outputs/zero_shot/<file>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (CRITERIA, CRITERIA_LABELS, DEFAULT_DATA_DIR, DIAGNOSIS_LABELS,  # noqa: E402
                  SEVEN_POINT_THRESHOLD, load_meta, seven_point_score)

LABELS = {**CRITERIA_LABELS, "diagnosis": DIAGNOSIS_LABELS}


def load_predictions(path: Path) -> pd.DataFrame:
    """One row per case, columns pred_<key>. Later rows win if a pair was rerun."""
    rows = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[(r["idx"], r["task"])] = r
    per_case: dict[int, dict] = {}
    for (idx, _task), r in rows.items():
        entry = per_case.setdefault(idx, {"idx": idx})
        for key, label in r["labels"].items():
            entry[f"pred_{key}"] = label
    return pd.DataFrame(per_case.values())


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {
        "n": len(y_true), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": tp / (tp + fn) if tp + fn else None,
        "specificity": tn / (tn + fp) if tn + fp else None,
        "accuracy": (tp + tn) / len(y_true) if len(y_true) else None,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    args = p.parse_args()

    out_dir = args.results.with_name(args.results.stem + "_metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    preds = load_predictions(args.results)
    meta = load_meta(args.data_dir)
    df = meta.merge(preds, on="idx", how="inner")
    keys = [k for k in CRITERIA + ["diagnosis"] if f"pred_{k}" in df]
    print(f"{len(df)} cases, keys: {keys}\n")

    # --- per-key metrics ------------------------------------------------------
    summary, per_class = [], []
    for key in keys:
        gt = df[f"{key}_group"]
        pred = df[f"pred_{key}"]
        ok = pred.notna()
        labels = LABELS[key]
        row = {
            "key": key, "n": len(df), "coverage": ok.mean(),
            "accuracy_strict": (pred == gt).mean(),
            "accuracy": accuracy_score(gt[ok], pred[ok]) if ok.any() else np.nan,
            "macro_f1": f1_score(gt[ok], pred[ok], labels=labels, average="macro", zero_division=0) if ok.any() else np.nan,
            "majority_baseline": gt.value_counts(normalize=True).iloc[0],
        }
        summary.append(row)
        if ok.any():
            prec, rec, f1, sup = precision_recall_fscore_support(
                gt[ok], pred[ok], labels=labels, zero_division=0)
            n_pred = pred[ok].value_counts()
            for lab, pr, rc, f, s in zip(labels, prec, rec, f1, sup):
                per_class.append({"key": key, "label": lab, "precision": pr, "recall": rc,
                                  "f1": f, "support": int(s), "n_predicted": int(n_pred.get(lab, 0))})
    summary = pd.DataFrame(summary)
    summary.to_csv(out_dir / "criteria_metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(out_dir / "per_class.csv", index=False)
    print(summary.round(3).to_string(index=False), "\n")

    # --- melanoma vs rest -----------------------------------------------------
    melanoma = {}
    y_mel = (df["diagnosis_group"] == "melanoma").astype(int).to_numpy()
    if "pred_diagnosis" in df:
        ok = df["pred_diagnosis"].notna().to_numpy()
        y_hat = (df["pred_diagnosis"] == "melanoma").astype(int).to_numpy()
        melanoma["diagnosis_prompt"] = binary_metrics(y_mel[ok], y_hat[ok])
    if all(f"pred_{c}" in df for c in CRITERIA):
        df["pred_7pt_score"] = [seven_point_score({c: r[f"pred_{c}"] for c in CRITERIA})
                                for _, r in df.iterrows()]
        df["gt_7pt_score"] = [seven_point_score({c: r[f"{c}_group"] for c in CRITERIA})
                              for _, r in df.iterrows()]
        ok = df["pred_7pt_score"].notna().to_numpy()
        y_hat = (df["pred_7pt_score"] >= SEVEN_POINT_THRESHOLD).astype(int).to_numpy()
        y_gt7 = (df["gt_7pt_score"] >= SEVEN_POINT_THRESHOLD).astype(int).to_numpy()
        melanoma["predicted_criteria_7pt"] = binary_metrics(y_mel[ok], y_hat[ok])
        melanoma["ground_truth_criteria_7pt (upper bound)"] = binary_metrics(y_mel, y_gt7)
    (out_dir / "melanoma_binary.json").write_text(json.dumps(melanoma, indent=2))
    for name, m in melanoma.items():
        print(f"melanoma vs rest [{name}]: sens={m['sensitivity']}, spec={m['specificity']}, n={m['n']}")

    # --- does recognising criteria go with correct diagnosis? -----------------
    if "pred_diagnosis" in df and any(f"pred_{c}" in df for c in CRITERIA):
        crits = [c for c in CRITERIA if f"pred_{c}" in df]
        sub = df[df["pred_diagnosis"].notna()].copy()
        sub["diag_correct"] = sub["pred_diagnosis"] == sub["diagnosis_group"]
        rows = []
        for c in crits:
            s = sub[sub[f"pred_{c}"].notna()]
            correct = s[f"pred_{c}"] == s[f"{c}_group"]
            a = s.loc[correct, "diag_correct"]
            b = s.loc[~correct, "diag_correct"]
            table = [[a.sum(), (~a).sum()], [b.sum(), (~b).sum()]]
            odds, pval = fisher_exact(table) if len(a) and len(b) else (np.nan, np.nan)
            rows.append({"criterion": c, "n_feature_correct": len(a), "n_feature_wrong": len(b),
                         "diag_acc_if_feature_correct": a.mean() if len(a) else np.nan,
                         "diag_acc_if_feature_wrong": b.mean() if len(b) else np.nan,
                         "odds_ratio": odds, "fisher_p": pval})
        fvd = pd.DataFrame(rows)
        fvd.to_csv(out_dir / "feature_vs_diagnosis.csv", index=False)
        print("\n" + fvd.round(3).to_string(index=False))

        complete = sub.dropna(subset=[f"pred_{c}" for c in crits]).copy()
        complete["n_criteria_correct"] = sum(
            (complete[f"pred_{c}"] == complete[f"{c}_group"]).astype(int) for c in crits)
        by_n = (complete.groupby("n_criteria_correct")["diag_correct"]
                .agg(n="size", diag_accuracy="mean").reset_index())
        by_n.to_csv(out_dir / "n_correct_vs_diagnosis.csv", index=False)
        print("\n" + by_n.round(3).to_string(index=False))

    df.to_csv(out_dir / "merged.csv", index=False)
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()

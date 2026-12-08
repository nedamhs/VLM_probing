"""Score zero-shot outputs against Derm7pt annotations.

Writes to <results stem>_metrics/:
  criteria_metrics.csv     per-criterion coverage, accuracy, macro-F1 (+ diagnosis)
  per_class.csv            per-class precision / recall / F1
  melanoma_binary.json     melanoma-vs-rest from the diagnosis prompt and from the
                           7-point score of the predicted criteria
  feature_vs_diagnosis.csv diagnosis accuracy when each criterion is recognised
                           correctly vs incorrectly (Fisher exact test)
  feature_vs_diagnosis_stratified.csv  the same, split by whether the structure is
                           truly present, using detection (absent vs present) correctness;
                           removes the confound from a model that mostly answers "absent"
  feature_vs_diagnosis_cmh.csv  strata pooled with a Cochran-Mantel-Haenszel test
  feature_calls_vs_melanoma.csv  does each feature answer track the model's own
                           melanoma prediction or the true diagnosis? (odds ratios + CI)
  n_correct_vs_diagnosis.csv  diagnosis accuracy by number of criteria correct
  merged.csv               one row per case with GT and predictions

Unparsed answers count as wrong in `accuracy_strict`; `accuracy`,
`balanced_accuracy` (mean per-class recall; chance = 1 / n_classes) and the F1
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
from scipy.stats import chi2, fisher_exact
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             precision_recall_fscore_support)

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


def cmh_test(tables: list[np.ndarray]) -> tuple[float, float]:
    """Cochran-Mantel-Haenszel test over 2x2 tables [[a, b], [c, d]].

    Returns (Mantel-Haenszel common odds ratio, p-value with continuity correction).
    Strata with fewer than 2 cases or an empty margin carry no information and are skipped.
    """
    num = den = obs_minus_exp = var = 0.0
    for t in tables:
        (a, b), (c, d) = np.asarray(t, dtype=float)
        n = a + b + c + d
        if n < 2:
            continue
        num += a * d / n
        den += b * c / n
        obs_minus_exp += a - (a + b) * (a + c) / n
        var += (a + b) * (c + d) * (a + c) * (b + d) / (n ** 2 * (n - 1))
    if var == 0:
        return np.nan, np.nan
    stat = (abs(obs_minus_exp) - 0.5) ** 2 / var
    odds = num / den if den else np.inf
    return odds, float(chi2.sf(stat, df=1))


def stratified_feature_vs_diagnosis(sub: pd.DataFrame, crits: list[str]):
    """Feature recognition vs diagnosis, stratified by the true presence of the structure.

    The unstratified comparison is confounded when the model nearly always answers
    "absent": then "feature correct" mostly means "feature truly absent", and those
    lesions are mostly benign nevi that the model also defaults to. Within each stratum
    (structure truly absent / truly present), compare diagnostic accuracy when the model
    detected the structure correctly (absent vs any non-absent label) vs not, and pool
    the strata with a CMH test.
    """
    strata_rows, cmh_rows = [], []
    for c in crits:
        s = sub[sub[f"pred_{c}"].notna()]
        truly_present = s[f"{c}_group"] != "absent"
        detected_ok = (s[f"pred_{c}"] != "absent") == truly_present
        tables = []
        for stratum, mask in (("truly_absent", ~truly_present), ("truly_present", truly_present)):
            ok = s.loc[mask & detected_ok, "diag_correct"]
            bad = s.loc[mask & ~detected_ok, "diag_correct"]
            table = np.array([[ok.sum(), (~ok).sum()], [bad.sum(), (~bad).sum()]])
            tables.append(table)
            odds, p = fisher_exact(table) if len(ok) and len(bad) else (np.nan, np.nan)
            strata_rows.append({
                "criterion": c, "stratum": stratum, "n": int(mask.sum()),
                "n_detected_ok": len(ok), "n_detected_wrong": len(bad),
                "diag_acc_if_detected_ok": ok.mean() if len(ok) else np.nan,
                "diag_acc_if_detected_wrong": bad.mean() if len(bad) else np.nan,
                "odds_ratio": odds, "fisher_p": p,
            })
        odds, p = cmh_test(tables)
        cmh_rows.append({"criterion": c, "mh_odds_ratio": odds, "cmh_p": p})
    return pd.DataFrame(strata_rows), pd.DataFrame(cmh_rows)


def odds_ratio_ci(x: pd.Series, y: pd.Series) -> dict:
    """Odds ratio of binary y given binary x, Woolf 95% CI, Fisher p.

    Adds 0.5 to every cell when any cell is zero (Haldane). Returns NaN when x or y
    is constant, since there is then nothing to compare.
    """
    x, y = x.astype(bool), y.astype(bool)
    if x.nunique() < 2 or y.nunique() < 2:
        return {"or": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}
    a, b = int((x & y).sum()), int((x & ~y).sum())
    c, d = int((~x & y).sum()), int((~x & ~y).sum())
    _, p = fisher_exact([[a, b], [c, d]])
    if 0 in (a, b, c, d):
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {"or": float(np.exp(log_or)), "ci_low": float(np.exp(log_or - 1.96 * se)),
            "ci_high": float(np.exp(log_or + 1.96 * se)), "p": float(p)}


def feature_calls_vs_melanoma(sub: pd.DataFrame, crits: list[str]) -> pd.DataFrame:
    """Does the model's feature answer track its OWN diagnosis or the TRUE diagnosis?

    For each criterion, "said present" = any non-absent answer. Odds ratios of melanoma
    given "said present", against the model's predicted melanoma and against true
    melanoma. The reference column is the same odds ratio for the TRUE feature, i.e. how
    strongly the real structure goes with melanoma in this data.

    The features and diagnosis prompts are separate conversations, so a much stronger
    link to the predicted than to the true diagnosis means both answers come from a
    shared internal judgement, not from one answer conditioning the other.
    """
    rows = []
    pred_mel = sub["pred_diagnosis"] == "melanoma"
    true_mel = sub["diagnosis_group"] == "melanoma"
    for c in crits:
        ok = sub[f"pred_{c}"].notna()
        said = sub.loc[ok, f"pred_{c}"] != "absent"
        truly = sub.loc[ok, f"{c}_group"] != "absent"
        vs_pred = odds_ratio_ci(said, pred_mel[ok])
        vs_true = odds_ratio_ci(said, true_mel[ok])
        ref = odds_ratio_ci(truly, true_mel[ok])
        rows.append({
            "criterion": c, "n": int(ok.sum()),
            "n_said_present": int(said.sum()), "n_truly_present": int(truly.sum()),
            "pct_pred_mel_if_said_present": pred_mel[ok][said].mean() if said.any() else np.nan,
            "pct_pred_mel_if_said_absent": pred_mel[ok][~said].mean() if (~said).any() else np.nan,
            "pct_true_mel_if_said_present": true_mel[ok][said].mean() if said.any() else np.nan,
            "pct_true_mel_if_said_absent": true_mel[ok][~said].mean() if (~said).any() else np.nan,
            **{f"or_vs_pred_mel{k}": v for k, v in
               (("", vs_pred["or"]), ("_ci_low", vs_pred["ci_low"]),
                ("_ci_high", vs_pred["ci_high"]), ("_p", vs_pred["p"]))},
            **{f"or_vs_true_mel{k}": v for k, v in
               (("", vs_true["or"]), ("_ci_low", vs_true["ci_low"]),
                ("_ci_high", vs_true["ci_high"]), ("_p", vs_true["p"]))},
            "ref_or_true_feature_vs_true_mel": ref["or"],
        })
    return pd.DataFrame(rows)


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
            "balanced_accuracy": balanced_accuracy_score(gt[ok], pred[ok]) if ok.any() else np.nan,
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

        strata, cmh = stratified_feature_vs_diagnosis(sub, crits)
        strata.to_csv(out_dir / "feature_vs_diagnosis_stratified.csv", index=False)
        cmh.to_csv(out_dir / "feature_vs_diagnosis_cmh.csv", index=False)
        print("\nStratified by whether the structure is truly present "
              "(correct = detected present/absent correctly):")
        print(strata.round(3).to_string(index=False))
        print("\nPooled over strata (Cochran-Mantel-Haenszel):")
        print(cmh.round(3).to_string(index=False))

        calls = feature_calls_vs_melanoma(sub, crits)
        calls.to_csv(out_dir / "feature_calls_vs_melanoma.csv", index=False)
        print("\nFeature answer ('said present') vs the model's own vs the true melanoma diagnosis "
              "(odds ratios, 95% CI):")
        show = calls[["criterion", "n_said_present"]].copy()
        for which in ("pred", "true"):
            show[f"OR_vs_{which}_mel"] = calls.apply(
                lambda r: f"{r[f'or_vs_{which}_mel']:.2f} "
                          f"[{r[f'or_vs_{which}_mel_ci_low']:.2f}, {r[f'or_vs_{which}_mel_ci_high']:.2f}]"
                if pd.notna(r[f"or_vs_{which}_mel"]) else "n/a", axis=1)
            show[f"p_{which}"] = calls[f"or_vs_{which}_mel_p"].round(4)
        show["ref_OR_true_feature"] = calls["ref_or_true_feature_vs_true_mel"].round(2)
        print(show.to_string(index=False))

    df.to_csv(out_dir / "merged.csv", index=False)
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()

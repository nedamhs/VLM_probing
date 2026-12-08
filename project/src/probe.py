"""Train linear probes on extracted representations (CPU only).

For every pooling x layer x target (the 7 criteria + 5-class diagnosis):
  1. standardise features (fit on train)
  2. logistic regression with class_weight="balanced"; choose C on the VALID
     split by macro-F1
  3. report valid and test metrics for the chosen C
  4. control: the same probe trained on shuffled train labels (chance level
     for this layer/target, which accounts for class imbalance)

Reference points on the same test cases:
  diagnosis-only baseline  logistic regression predicting each criterion from the
                           TRUE fine-grained diagnosis (20 classes) alone. A probe
                           that does not beat it may only be reading "what kind of
                           lesion is this", not the criterion itself.
  representation + dx      the representation and the one-hot diagnosis together
                           (C chosen on valid). Beating the diagnosis-only baseline
                           means the layer carries criterion information beyond
                           the diagnosis.
  zero-shot                the model's own answers (from zero_shot.py on test),
                           found automatically or passed with --zero-shot.
                           Unparsed answers count as wrong.

Uncertainty: 1,000 bootstrap resamples of the test cases give 95% CIs for every
test macro-F1, and paired CIs for differences (e.g. layer 0 vs best layer, probe
vs baseline, probe vs zero-shot). The best layer is chosen on valid; its CI covers
test sampling only, not the layer selection.

Output (<rep dir>/probes/):
  probe_results.csv   one row per pooling x layer x target, with test CIs
  best_layers.csv     best layer per pooling x target (chosen on valid)
  references.csv      diagnosis-only baseline and zero-shot macro-F1 per target, with CIs
  comparisons.csv     paired differences with CIs and bootstrap p-values
  probe_curves.png    test macro-F1 vs layer with CI bands and reference lines

Usage: python src/probe.py outputs/representations/Qwen3-VL-4B-Instruct_derm_neutral
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CRITERIA, DEFAULT_DATA_DIR, REPO_ROOT, load_meta  # noqa: E402
from prompts import PROMPT_VERSION  # noqa: E402

TARGETS = CRITERIA + ["diagnosis"]
C_GRID = (1e-3, 1e-2, 1e-1, 1.0)
POOLINGS = ("image_mean", "last_token")
N_BOOT = 1000


# --- probes -----------------------------------------------------------------

def _fit(X, y, C, seed=0):
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X, y)
    return clf


def _scores(y, pred) -> dict:
    return {"macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(y, pred)}


def probe_layer(pooling: str, layer: int, X: np.ndarray, labels: dict, splits: np.ndarray):
    """Returns (result rows, {target: test predictions})."""
    tr, va, te = (splits == "train"), (splits == "valid"), (splits == "test")
    scaler = StandardScaler().fit(X[tr])
    Xs = scaler.transform(X).astype(np.float32)
    rng = np.random.default_rng(layer)
    rows, preds = [], {}
    for target, y in labels.items():
        best = None
        for C in C_GRID:
            clf = _fit(Xs[tr], y[tr], C)
            v = _scores(y[va], clf.predict(Xs[va]))
            if best is None or v["macro_f1"] > best[1]["macro_f1"]:
                best = (C, v, clf)
        C, v, clf = best
        preds[target] = clf.predict(Xs[te])
        t = _scores(y[te], preds[target])
        shuffled = _fit(Xs[tr], rng.permutation(y[tr]), C)
        ts = _scores(y[te], shuffled.predict(Xs[te]))
        rows.append({
            "pooling": pooling, "layer": layer, "target": target, "C": C,
            "valid_macro_f1": v["macro_f1"], "valid_balanced_acc": v["balanced_acc"],
            "test_macro_f1": t["macro_f1"], "test_balanced_acc": t["balanced_acc"],
            "test_macro_f1_shuffled": ts["macro_f1"],
        })
    return rows, preds


def diagnosis_only_baseline(meta: pd.DataFrame, labels: dict, splits: np.ndarray) -> dict:
    """Test predictions of each criterion from the one-hot true fine-grained diagnosis."""
    X = pd.get_dummies(meta["diagnosis"]).to_numpy(dtype=np.float32)
    tr, te = splits == "train", splits == "test"
    return {t: _fit(X[tr], y[tr], C=1.0).predict(X[te])
            for t, y in labels.items() if t != "diagnosis"}


def probe_plus_dx(X: np.ndarray, meta: pd.DataFrame, y: np.ndarray, splits: np.ndarray):
    """Test predictions from [representation, one-hot true diagnosis] together.

    Compared with the diagnosis-only baseline on the same cases, this asks whether
    the representation carries information about the criterion BEYOND the lesion's
    diagnosis, which a probe that merely recognises "melanoma-like" lesions would not.
    C is chosen on valid for this combined model.
    """
    tr, va, te = splits == "train", splits == "valid", splits == "test"
    dx = pd.get_dummies(meta["diagnosis"]).to_numpy(dtype=np.float32)
    Z = np.concatenate([X, dx], axis=1)
    Zs = StandardScaler().fit(Z[tr]).transform(Z).astype(np.float32)
    best = max((_fit(Zs[tr], y[tr], C) for C in C_GRID),
               key=lambda clf: f1_score(y[va], clf.predict(Zs[va]), average="macro", zero_division=0))
    return best.predict(Zs[te])


def load_zero_shot(path: Path, idx_test: np.ndarray, targets: list[str]) -> dict:
    """{target: test predictions in idx_test order}; missing/unparsed -> None."""
    by_idx: dict[int, dict] = {}
    with path.open() as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_idx.setdefault(r["idx"], {}).update(r["labels"])
    return {t: np.array([by_idx.get(int(i), {}).get(t) for i in idx_test], dtype=object)
            for t in targets}


# --- bootstrap ---------------------------------------------------------------

def _codes(y, classes: list) -> np.ndarray:
    """Class codes 0..k-1; anything not in classes (e.g. an unparsed answer) -> k."""
    lookup = {c: i for i, c in enumerate(classes)}
    return np.array([lookup.get(v, len(classes)) for v in y], dtype=np.int64)


def boot_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int, idx: np.ndarray) -> np.ndarray:
    """Macro-F1 over the k classes for each row of idx ([B, n] resample indices).

    y_true/y_pred are codes; y_pred == k means "invalid" (wrong for every class).
    """
    B, kk = idx.shape[0], k + 1
    flat = (y_true[idx] * kk + y_pred[idx]) + (np.arange(B)[:, None] * kk * kk)
    cm = np.bincount(flat.ravel(), minlength=B * kk * kk).reshape(B, kk, kk)[:, :k, :]
    tp = cm[:, np.arange(k), np.arange(k)]
    fp = cm[:, :, :k].sum(axis=1) - tp
    fn = cm.sum(axis=2) - tp
    denom = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
    return f1.mean(axis=1)


class Bootstrapper:
    def __init__(self, n: int, n_boot: int = N_BOOT, seed: int = 0):
        self.idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        self.full = np.arange(n)[None, :]

    def score(self, y_true, y_pred, classes) -> tuple[float, np.ndarray]:
        t, p = _codes(y_true, classes), _codes(y_pred, classes)
        k = len(classes)
        return float(boot_macro_f1(t, p, k, self.full)[0]), boot_macro_f1(t, p, k, self.idx)


def ci(samples: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def boot_p(diff_samples: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'difference = 0'."""
    p = 2 * min((diff_samples <= 0).mean(), (diff_samples >= 0).mean())
    return float(min(1.0, max(p, 1 / len(diff_samples))))


# --- plot --------------------------------------------------------------------

def plot_curves(res: pd.DataFrame, refs: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # reference categorical palette, slots 1-2; references in neutral inks
    colors = {"image_mean": "#2a78d6", "last_token": "#eb6834"}
    muted, ink, grid = "#8a8984", "#3d3d3a", "#e6e5e0"
    targets = [t for t in TARGETS if t in set(res["target"])]
    ncols = 4
    nrows = int(np.ceil(len(targets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.7 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    refs = refs.set_index("target")
    for ax, target in zip(axes.flat, targets):
        sub = res[res["target"] == target]
        for pooling, g in sub.groupby("pooling"):
            g = g.sort_values("layer")
            col = colors.get(pooling, ink)
            ax.fill_between(g["layer"], g["test_macro_f1_ci_low"], g["test_macro_f1_ci_high"],
                            color=col, alpha=0.15, lw=0)
            ax.plot(g["layer"], g["test_macro_f1"], lw=2, color=col)
        shuffled = sub[sub["pooling"] == sub["pooling"].iloc[0]].sort_values("layer")
        ax.plot(shuffled["layer"], shuffled["test_macro_f1_shuffled"], lw=1, ls="--", color=muted)
        if target in refs.index:
            r = refs.loc[target]
            if pd.notna(r.get("dx_baseline_macro_f1")):
                ax.axhline(r["dx_baseline_macro_f1"], lw=1.2, ls=":", color=ink)
            if pd.notna(r.get("zero_shot_macro_f1")):
                ax.axhline(r["zero_shot_macro_f1"], lw=1.2, ls="-.", color=muted)
        ax.set_title(target.replace("_", " "), fontsize=10, color=ink, loc="left")
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=ink, labelsize=8)
    for ax in axes.flat[len(targets):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("layer (0 = vision output)", fontsize=9, color=ink)
    for ax in axes[:, 0]:
        ax.set_ylabel("test macro-F1", fontsize=9, color=ink)
    handles = [Line2D([], [], color=colors[p], lw=2, label=f"probe: {p} (95% CI)")
               for p in POOLINGS if p in set(res["pooling"])]
    handles += [Line2D([], [], color=muted, lw=1, ls="--", label="shuffled-label control"),
                Line2D([], [], color=ink, lw=1.2, ls=":", label="diagnosis-only baseline"),
                Line2D([], [], color=muted, lw=1.2, ls="-.", label="model's zero-shot answer")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- main --------------------------------------------------------------------

def find_zero_shot(rep_dir: Path) -> Path | None:
    info_path = rep_dir / "info.json"
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text())
    model_short = info["model"].rstrip("/").split("/")[-1]
    path = REPO_ROOT / "outputs" / "zero_shot" / f"{model_short}_test_{info['image_type']}_{PROMPT_VERSION}.jsonl"
    return path if path.exists() else None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rep_dir", type=Path)
    p.add_argument("--poolings", nargs="+", default=list(POOLINGS))
    p.add_argument("--layers", type=int, nargs="+", default=None, help="subset of layers (default all)")
    p.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    p.add_argument("--zero-shot", type=Path, default=None,
                   help="zero-shot test .jsonl to compare against (default: found from info.json)")
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--n-jobs", type=int, default=-1)
    args = p.parse_args()

    index = pd.read_csv(args.rep_dir / "index.csv")
    meta = load_meta(args.data_dir).set_index("idx").loc[index["idx"]]
    splits = meta["split"].to_numpy()
    missing = {"train", "valid", "test"} - set(splits)
    if missing:
        sys.exit(f"representations have no {missing} cases; extract with --split all")
    labels = {t: meta[f"{t}_group"].to_numpy() for t in args.targets}
    classes = {t: sorted(set(y)) for t, y in labels.items()}
    te = splits == "test"
    y_test = {t: y[te] for t, y in labels.items()}

    # --- probes
    jobs = []
    for pooling in args.poolings:
        reps = np.load(args.rep_dir / f"{pooling}.npy", mmap_mode="r")  # [N, L+1, D]
        layers = args.layers if args.layers is not None else range(reps.shape[1])
        jobs += [(pooling, layer, np.asarray(reps[:, layer], dtype=np.float32)) for layer in layers]
    print(f"{len(jobs)} pooling-layer combinations x {len(labels)} targets x {len(C_GRID)} C values")
    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(probe_layer)(pooling, layer, X, labels, splits) for pooling, layer, X in jobs)
    res = pd.DataFrame([r for rows, _ in results for r in rows])
    preds = {(pooling, layer): pr for (pooling, layer, _), (_, pr) in zip(jobs, results)}

    # --- references
    boot = Bootstrapper(int(te.sum()))
    dx_preds = diagnosis_only_baseline(meta, labels, splits)
    zs_path = args.zero_shot or find_zero_shot(args.rep_dir)
    zs_preds = load_zero_shot(zs_path, meta.index[te].to_numpy(), args.targets) if zs_path else {}
    print(f"zero-shot comparison: {zs_path or 'none found (pass --zero-shot)'}")

    # --- bootstrap CIs for every probe
    samples: dict = {}
    points: dict = {}
    lows, highs = [], []
    for r in res.itertuples():
        point, s = boot.score(y_test[r.target], preds[(r.pooling, r.layer)][r.target], classes[r.target])
        samples[(r.pooling, r.layer, r.target)] = s
        points[(r.pooling, r.layer, r.target)] = point
        lo, hi = ci(s)
        lows.append(lo)
        highs.append(hi)
    res["test_macro_f1_ci_low"], res["test_macro_f1_ci_high"] = lows, highs

    ref_rows, ref_samples, ref_points = [], {}, {}
    for t in args.targets:
        row = {"target": t}
        for name, source in (("dx_baseline", dx_preds), ("zero_shot", zs_preds)):
            if t in source:
                point, s = boot.score(y_test[t], source[t], classes[t])
                ref_samples[(name, t)] = s
                ref_points[(name, t)] = point
                row[f"{name}_macro_f1"] = point
                row[f"{name}_ci_low"], row[f"{name}_ci_high"] = ci(s)
        ref_rows.append(row)
    refs = pd.DataFrame(ref_rows)

    # --- representation + diagnosis, at layer 0 and the best layer (criteria only)
    best = res.loc[res.groupby(["pooling", "target"])["valid_macro_f1"].idxmax()]
    plus_jobs = []
    for b in best.itertuples():
        if b.target == "diagnosis":
            continue
        for layer in sorted({0, int(b.layer)}):
            if (b.pooling, layer, b.target) in samples:
                plus_jobs.append((b.pooling, layer, b.target))
    reps_cache = {p: np.load(args.rep_dir / f"{p}.npy", mmap_mode="r") for p in args.poolings}
    print(f"{len(plus_jobs)} representation+diagnosis models")
    plus_preds = Parallel(n_jobs=args.n_jobs)(
        delayed(probe_plus_dx)(np.asarray(reps_cache[p][:, layer], dtype=np.float32), meta,
                               labels[t], splits)
        for p, layer, t in plus_jobs)
    plus_samples, plus_points = {}, {}
    for (p, layer, t), pr in zip(plus_jobs, plus_preds):
        plus_points[(p, layer, t)], plus_samples[(p, layer, t)] = boot.score(y_test[t], pr, classes[t])

    # --- paired comparisons (same bootstrap resamples, so differences are paired)
    comp_rows = []
    for b in best.itertuples():
        # each entry: (label, key into samples/points) for the probe side and reference side
        best_key = ("probe", (b.pooling, b.layer, b.target))
        l0_key = ("probe", (b.pooling, 0, b.target))
        has_l0 = l0_key[1] in samples
        pairs = []
        if has_l0:
            pairs.append((f"best layer (L{b.layer}) - layer 0", best_key, l0_key))
        for ref in ("dx_baseline", "zero_shot"):
            if (ref, b.target) in ref_samples:
                ref_key = ("ref", (ref, b.target))
                if has_l0:
                    pairs.append((f"layer 0 - {ref}", l0_key, ref_key))
                pairs.append((f"best layer - {ref}", best_key, ref_key))
        if ("dx_baseline", b.target) in ref_samples:
            for layer, lname in ((0, "layer 0"), (int(b.layer), "best layer")):
                if (b.pooling, layer, b.target) in plus_samples:
                    pairs.append((f"{lname} + dx - dx_baseline", ("plus", (b.pooling, layer, b.target)),
                                  ("ref", ("dx_baseline", b.target))))

        def get(key):
            kind, k = key
            if kind == "probe":
                return samples[k], points[k]
            if kind == "plus":
                return plus_samples[k], plus_points[k]
            return ref_samples[k], ref_points[k]

        for name, ka, kc in pairs:
            (sa, pa), (sc, pc) = get(ka), get(kc)
            d = sa - sc
            lo, hi = ci(d)
            comp_rows.append({"pooling": b.pooling, "target": b.target, "comparison": name,
                              "diff": pa - pc, "ci_low": lo, "ci_high": hi, "boot_p": boot_p(d)})
    comps = pd.DataFrame(comp_rows)

    # --- save
    out_dir = args.rep_dir / "probes"
    out_dir.mkdir(exist_ok=True)
    res.to_csv(out_dir / "probe_results.csv", index=False)
    best = res.loc[res.groupby(["pooling", "target"])["valid_macro_f1"].idxmax()]
    best.to_csv(out_dir / "best_layers.csv", index=False)
    refs.to_csv(out_dir / "references.csv", index=False)
    comps.to_csv(out_dir / "comparisons.csv", index=False)
    plot_curves(res, refs, out_dir / "probe_curves.png")

    # --- print summary for the first pooling (image_mean by default)
    pool = args.poolings[0]
    fmt = lambda v, lo, hi: f"{v:.2f} [{lo:.2f},{hi:.2f}]" if pd.notna(v) else "n/a"  # noqa: E731
    l0 = res[(res.pooling == pool) & (res.layer == 0)].set_index("target")
    bp = best[best.pooling == pool].set_index("target")
    rf = refs.set_index("target")
    summary = pd.DataFrame({
        "layer 0": [fmt(l0.loc[t, "test_macro_f1"], l0.loc[t, "test_macro_f1_ci_low"],
                        l0.loc[t, "test_macro_f1_ci_high"]) if t in l0.index else "n/a" for t in args.targets],
        "best layer": [f"L{int(bp.loc[t, 'layer'])}: " + fmt(bp.loc[t, "test_macro_f1"], bp.loc[t, "test_macro_f1_ci_low"],
                                                           bp.loc[t, "test_macro_f1_ci_high"]) for t in args.targets],
        "shuffled": [round(bp.loc[t, "test_macro_f1_shuffled"], 2) for t in args.targets],
        "dx-only baseline": [fmt(rf.loc[t].get("dx_baseline_macro_f1", np.nan), rf.loc[t].get("dx_baseline_ci_low", np.nan),
                                 rf.loc[t].get("dx_baseline_ci_high", np.nan)) for t in args.targets],
        "zero-shot": [fmt(rf.loc[t].get("zero_shot_macro_f1", np.nan), rf.loc[t].get("zero_shot_ci_low", np.nan),
                          rf.loc[t].get("zero_shot_ci_high", np.nan)) for t in args.targets],
    }, index=args.targets)
    print(f"\nTest macro-F1 [95% bootstrap CI], pooling={pool}:")
    print(summary.to_string())
    print(f"\nPaired differences, pooling={pool}:")
    c = comps[comps.pooling == pool].copy()
    c["diff [95% CI]"] = c.apply(lambda r: f"{r['diff']:+.3f} [{r.ci_low:+.3f},{r.ci_high:+.3f}]", axis=1)
    print(c[["target", "comparison", "diff [95% CI]", "boot_p"]].round(3).to_string(index=False))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()

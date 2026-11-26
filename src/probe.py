"""Train linear probes on extracted representations (CPU only).

For every pooling x layer x target (the 7 criteria + 5-class diagnosis):
  1. standardise features (fit on train)
  2. logistic regression with class_weight="balanced"; choose C on the VALID
     split by macro-F1
  3. report valid and test metrics for the chosen C
  4. control: the same probe trained on shuffled train labels (chance level
     for this layer/target, which accounts for class imbalance)

Pick the best layer per target using valid scores; test scores across all
layers are for the layer-wise curves.

Output (<rep dir>/probes/):
  probe_results.csv   one row per pooling x layer x target
  best_layers.csv     best layer per pooling x target (chosen on valid)
  probe_curves.png    test macro-F1 vs layer, one panel per target

Usage: python src/probe.py outputs/representations/Qwen3-VL-4B-Instruct_derm_neutral
"""
from __future__ import annotations

import argparse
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

from data import CRITERIA, DEFAULT_DATA_DIR, load_meta  # noqa: E402

TARGETS = CRITERIA + ["diagnosis"]
C_GRID = (1e-3, 1e-2, 1e-1, 1.0)
POOLINGS = ("image_mean", "last_token")


def _fit(X, y, C, seed=0):
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(X, y)
    return clf


def _scores(clf, X, y) -> dict:
    pred = clf.predict(X)
    return {"macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "balanced_acc": balanced_accuracy_score(y, pred)}


def probe_layer(pooling: str, layer: int, X: np.ndarray, labels: dict, splits: np.ndarray) -> list[dict]:
    tr, va, te = (splits == "train"), (splits == "valid"), (splits == "test")
    scaler = StandardScaler().fit(X[tr])
    Xs = scaler.transform(X).astype(np.float32)
    rng = np.random.default_rng(layer)
    rows = []
    for target, y in labels.items():
        best = None
        for C in C_GRID:
            clf = _fit(Xs[tr], y[tr], C)
            v = _scores(clf, Xs[va], y[va])
            if best is None or v["macro_f1"] > best[1]["macro_f1"]:
                best = (C, v, clf)
        C, v, clf = best
        t = _scores(clf, Xs[te], y[te])
        shuffled = _fit(Xs[tr], rng.permutation(y[tr]), C)
        ts = _scores(shuffled, Xs[te], y[te])
        rows.append({
            "pooling": pooling, "layer": layer, "target": target, "C": C,
            "valid_macro_f1": v["macro_f1"], "valid_balanced_acc": v["balanced_acc"],
            "test_macro_f1": t["macro_f1"], "test_balanced_acc": t["balanced_acc"],
            "test_macro_f1_shuffled": ts["macro_f1"],
        })
    return rows


def plot_curves(res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # reference categorical palette, slots 1-2; control in muted ink
    colors = {"image_mean": "#2a78d6", "last_token": "#eb6834"}
    muted, ink, grid = "#8a8984", "#3d3d3a", "#e6e5e0"
    targets = [t for t in TARGETS if t in set(res["target"])]
    ncols = 4
    nrows = int(np.ceil(len(targets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.6 * nrows),
                             sharex=True, sharey=True, squeeze=False)
    for ax, target in zip(axes.flat, targets):
        sub = res[res["target"] == target]
        for pooling, g in sub.groupby("pooling"):
            g = g.sort_values("layer")
            ax.plot(g["layer"], g["test_macro_f1"], lw=2, color=colors.get(pooling, ink), label=pooling)
            ax.plot(g["layer"], g["test_macro_f1_shuffled"], lw=1, ls="--", color=muted,
                    label="shuffled-label control" if pooling == POOLINGS[0] else None)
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
    handles, lbls = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=len(lbls), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rep_dir", type=Path)
    p.add_argument("--poolings", nargs="+", default=list(POOLINGS))
    p.add_argument("--layers", type=int, nargs="+", default=None, help="subset of layers (default all)")
    p.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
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

    jobs = []
    for pooling in args.poolings:
        reps = np.load(args.rep_dir / f"{pooling}.npy", mmap_mode="r")  # [N, L+1, D]
        layers = args.layers if args.layers is not None else range(reps.shape[1])
        jobs += [(pooling, layer, np.asarray(reps[:, layer], dtype=np.float32)) for layer in layers]
    print(f"{len(jobs)} pooling-layer combinations x {len(labels)} targets x {len(C_GRID)} C values")

    results = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(probe_layer)(pooling, layer, X, labels, splits) for pooling, layer, X in jobs)
    res = pd.DataFrame([r for rows in results for r in rows])

    out_dir = args.rep_dir / "probes"
    out_dir.mkdir(exist_ok=True)
    res.to_csv(out_dir / "probe_results.csv", index=False)
    best = res.loc[res.groupby(["pooling", "target"])["valid_macro_f1"].idxmax()]
    best.to_csv(out_dir / "best_layers.csv", index=False)
    plot_curves(res, out_dir / "probe_curves.png")
    print(best[["pooling", "target", "layer", "valid_macro_f1", "test_macro_f1",
                "test_macro_f1_shuffled"]].round(3).to_string(index=False))
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()

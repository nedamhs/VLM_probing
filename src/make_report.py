"""Report figures and tables from the zero-shot and probing outputs (CPU, seconds).

Reads
  <zero-shot metrics dir>   written by evaluate_zero_shot.py on the TEST split
  <probes dir>              written by probe.py
Writes (default outputs/report/)
  figures/*.png + *.pdf     (PDF for LaTeX)
  tables/*.csv, *.md, *.tex

Figures
  fig1_absent_bias          % of cases the model answered "absent" vs truly absent
  fig2_macro_f1             zero-shot vs probe (layer 0) vs diagnosis-only vs chance
  fig3_layer_curves         probe macro-F1 across layers with 95% CI bands
  fig4_feature_calls_or     feature answer vs the model's own vs the true melanoma
  fig5_beyond_diagnosis     what the representation adds beyond the true diagnosis
Tables
  table1_zero_shot_criteria, table2_melanoma, table3_diagnosis_per_class,
  table4_feature_vs_diagnosis, table5_probing

Usage
  python src/make_report.py                       # defaults for the 4B test run
  python src/make_report.py --zero-shot-metrics <dir> --probes <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import CRITERIA, REPO_ROOT  # noqa: E402

NAMES = {
    "pigment_network": "Pigment network",
    "blue_whitish_veil": "Blue-whitish veil",
    "vascular_structures": "Vascular structures",
    "pigmentation": "Pigmentation",
    "streaks": "Streaks",
    "dots_and_globules": "Dots & globules",
    "regression_structures": "Regression structures",
    "diagnosis": "Diagnosis (5-class)",
}
# reference palette: probe = slot 1 (blue), model's own answer = slot 2 (orange),
# diagnosis-only baseline = slot 3 (aqua); chance / reference marks in neutral inks
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#3d3d3a", "#8a8984", "#e6e5e0"
DEFAULT_MODEL = "Qwen3-VL-4B-Instruct"


# --- helpers -----------------------------------------------------------------

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42,
    })
    return plt


def _save(fig, out: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"  figures/{name}.png/.pdf")


def _ci(v, lo, hi, digits=2) -> str:
    if pd.isna(v):
        return "n/a"
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _p(p) -> str:
    if pd.isna(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _tex_escape(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("<", r"$<$"), (">", r"$>$"), ("Δ", r"$\Delta$"), ("−", "-")):
        s = s.replace(a, b)
    return s


def write_table(df: pd.DataFrame, out: Path, name: str, caption: str) -> None:
    df = df.astype(str)
    df.to_csv(out / f"{name}.csv", index=False)
    cols = list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in df.itertuples(index=False)]
    (out / f"{name}.md").write_text(f"**{caption}**\n\n" + "\n".join(md) + "\n")
    # needs \usepackage{booktabs,graphicx}; wide tables are scaled to the text width
    tex = [r"\begin{table*}[t]", r"\centering\small",
           rf"\caption{{{_tex_escape(caption)}}}", rf"\label{{tab:{name}}}",
           r"\resizebox{\linewidth}{!}{%",
           r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}", r"\toprule",
           " & ".join(_tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    tex += [" & ".join(_tex_escape(v) for v in r) + r" \\" for r in df.itertuples(index=False)]
    tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    (out / f"{name}.tex").write_text("\n".join(tex) + "\n")
    print(f"  tables/{name}.csv/.md/.tex")


# --- zero-shot ---------------------------------------------------------------

def absent_rates(per_class: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in CRITERIA:
        g = per_class[per_class["key"] == c].set_index("label")
        rows.append({"criterion": c,
                     "truly_absent": g.loc["absent", "support"] / g["support"].sum(),
                     "said_absent": g.loc["absent", "n_predicted"] / g["n_predicted"].sum()})
    return pd.DataFrame(rows)


def fig_absent_bias(rates: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    y = np.arange(len(rates))[::-1]
    for yi, r in zip(y, rates.itertuples()):
        ax.plot([r.truly_absent * 100, r.said_absent * 100], [yi, yi], color=GRID, lw=2, zorder=1)
    ax.scatter(rates["truly_absent"] * 100, y, s=45, color=INK, marker="o", zorder=2,
               label="truly absent (annotation)")
    ax.scatter(rates["said_absent"] * 100, y, s=55, color=ORANGE, marker="D", zorder=3,
               edgecolor="white", linewidth=1, label='model answered "absent"')
    ax.set_yticks(y, [NAMES[c] for c in rates["criterion"]])
    ax.set_xlim(-3, 103)
    ax.set_xlabel("% of test cases")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    _save(fig, out, "fig1_absent_bias")
    plt.close(fig)


def zero_shot_tables(zs_dir: Path, out: Path) -> pd.DataFrame:
    cm = pd.read_csv(zs_dir / "criteria_metrics.csv").set_index("key")
    pc = pd.read_csv(zs_dir / "per_class.csv")
    rates = absent_rates(pc).set_index("criterion")
    has_bal = "balanced_accuracy" in cm.columns
    rows = []
    for k in CRITERIA + ["diagnosis"]:
        r = cm.loc[k]
        row = {"Target": NAMES[k], "Accuracy": f"{r['accuracy_strict']:.2f}"}
        if has_bal:
            row["Balanced acc."] = f"{r['balanced_accuracy']:.2f}"
        row.update({"Macro-F1": f"{r['macro_f1']:.2f}", "Majority baseline": f"{r['majority_baseline']:.2f}",
                    "Said absent": f"{rates.loc[k, 'said_absent'] * 100:.0f}%" if k in rates.index else "",
                    "Truly absent": f"{rates.loc[k, 'truly_absent'] * 100:.0f}%" if k in rates.index else ""})
        rows.append(row)
    if not has_bal:
        print("  (no balanced_accuracy column: rerun evaluate_zero_shot.py to add it)")
    write_table(pd.DataFrame(rows), out, "table1_zero_shot_criteria",
                "Zero-shot recognition of the 7-point criteria and diagnosis on the test set "
                "(accuracy counts unparsed answers as wrong)")

    mel = json.loads((zs_dir / "melanoma_binary.json").read_text())
    names = {"diagnosis_prompt": "Diagnosis prompt",
             "predicted_criteria_7pt": "7-point score from the model's criteria",
             "ground_truth_criteria_7pt (upper bound)": "7-point score from true criteria (upper bound)"}
    write_table(pd.DataFrame([{"Melanoma detected from": names.get(k, k),
                               "Sensitivity": f"{v['sensitivity']:.2f}",
                               "Specificity": f"{v['specificity']:.2f}", "n": v["n"]}
                              for k, v in mel.items()]),
                out, "table2_melanoma", "Melanoma vs rest on the test set (7-point threshold >= 3)")

    d = pc[pc["key"] == "diagnosis"]
    write_table(pd.DataFrame({"Diagnosis": d["label"].str.capitalize(), "Cases": d["support"],
                              "Predicted": d["n_predicted"], "Precision": d["precision"].map("{:.2f}".format),
                              "Recall": d["recall"].map("{:.2f}".format), "F1": d["f1"].map("{:.2f}".format)}),
                out, "table3_diagnosis_per_class", "Zero-shot diagnosis per class on the test set")
    return rates.reset_index()


def feature_tables(zs_dir: Path, out: Path) -> pd.DataFrame | None:
    calls_path, cmh_path = zs_dir / "feature_calls_vs_melanoma.csv", zs_dir / "feature_vs_diagnosis_cmh.csv"
    if not calls_path.exists() or not cmh_path.exists():
        print("  (feature analyses missing: rerun evaluate_zero_shot.py)")
        return None
    calls = pd.read_csv(calls_path).set_index("criterion")
    cmh = pd.read_csv(cmh_path).set_index("criterion")
    rows = []
    for c in CRITERIA:
        k = calls.loc[c]
        rows.append({
            "Criterion": NAMES[c],
            "Recognition vs diagnosis: MH OR": "n/a" if pd.isna(cmh.loc[c, "mh_odds_ratio"])
            else f"{cmh.loc[c, 'mh_odds_ratio']:.2f}",
            "CMH p": _p(cmh.loc[c, "cmh_p"]),
            "Said present": int(k["n_said_present"]),
            "OR vs predicted melanoma": _ci(k["or_vs_pred_mel"], k["or_vs_pred_mel_ci_low"], k["or_vs_pred_mel_ci_high"]),
            "OR vs true melanoma": _ci(k["or_vs_true_mel"], k["or_vs_true_mel_ci_low"], k["or_vs_true_mel_ci_high"]),
            "OR, true feature vs true melanoma": f"{k['ref_or_true_feature_vs_true_mel']:.2f}",
        })
    write_table(pd.DataFrame(rows), out, "table4_feature_vs_diagnosis",
                "Feature recognition and diagnosis on the test set. MH OR / CMH p: correct detection vs "
                "correct diagnosis, stratified by true presence. OR [95% CI]: model answering 'present' "
                "vs its own and the true melanoma diagnosis")
    return calls.reset_index()


def fig_feature_calls(calls: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    c = calls[calls["or_vs_pred_mel"].notna()].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(5.8, 0.45 * len(c) + 1.2))
    y = np.arange(len(c))[::-1]
    off = 0.14
    for which, col, mk, dy, lab in (("pred", ORANGE, "D", off, "vs the model's own melanoma prediction"),
                                    ("true", INK, "o", -off, "vs true melanoma")):
        v = c[f"or_vs_{which}_mel"]
        lo, hi = c[f"or_vs_{which}_mel_ci_low"], c[f"or_vs_{which}_mel_ci_high"]
        ax.errorbar(v, y + dy, xerr=[v - lo, hi - v], fmt=mk, color=col, ms=6.5, lw=1.5,
                    capsize=0, mec="white", mew=0.8, label=lab)
    ax.scatter(c["ref_or_true_feature_vs_true_mel"], y, marker="|", s=140, color=MUTED, lw=2,
               label="true feature vs true melanoma (reference)", zorder=3)
    ax.axvline(1, color=MUTED, lw=1, ls="--")
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator
    lo_all = np.nanmin(c[["or_vs_pred_mel_ci_low", "or_vs_true_mel_ci_low"]].to_numpy())
    hi_all = np.nanmax(c[["or_vs_pred_mel_ci_high", "or_vs_true_mel_ci_high"]].to_numpy())
    ticks = [t for t in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if lo_all / 1.5 <= t <= hi_all * 1.5]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_yticks(y, [NAMES[k] for k in c["criterion"]])
    ax.set_xlabel('odds ratio of melanoma when the model says "present"\n(log scale, 95% CI)')
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(l) for l in ("vs the model's own melanoma prediction", "vs true melanoma",
                                       "true feature vs true melanoma (reference)")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, fontsize=8)
    _save(fig, out, "fig4_feature_calls_or")
    plt.close(fig)


# --- probing -----------------------------------------------------------------

def probing(probes_dir: Path, out_fig: Path, out_tab: Path, pooling: str) -> None:
    res = pd.read_csv(probes_dir / "probe_results.csv")
    refs = pd.read_csv(probes_dir / "references.csv").set_index("target")
    comps = pd.read_csv(probes_dir / "comparisons.csv")
    best = pd.read_csv(probes_dir / "best_layers.csv")
    res = res[res["pooling"] == pooling]
    best = best[best["pooling"] == pooling].set_index("target")
    comps = comps[comps["pooling"] == pooling]
    targets = [t for t in CRITERIA + ["diagnosis"] if t in set(res["target"])]
    l0 = res[res["layer"] == 0].set_index("target")
    plus = comps[comps["comparison"] == "layer 0 + dx - dx_baseline"].set_index("target")
    # each layer's shuffled control is a single permutation, so it is noisy; the mean
    # over all layers is a steadier chance estimate
    chance = res.groupby("target")["test_macro_f1_shuffled"].mean()
    plt = _plt()

    # fig2: macro-F1 comparison
    fig, ax = plt.subplots(figsize=(6.2, 0.42 * len(targets) + 1.2))
    y = np.arange(len(targets))[::-1]
    series = [
        ("model's zero-shot answer", ORANGE, "D", 0.2,
         [refs.loc[t].get("zero_shot_macro_f1", np.nan) for t in targets],
         [refs.loc[t].get("zero_shot_ci_low", np.nan) for t in targets],
         [refs.loc[t].get("zero_shot_ci_high", np.nan) for t in targets]),
        ("diagnosis-only baseline", AQUA, "s", 0.0,
         [refs.loc[t].get("dx_baseline_macro_f1", np.nan) for t in targets],
         [refs.loc[t].get("dx_baseline_ci_low", np.nan) for t in targets],
         [refs.loc[t].get("dx_baseline_ci_high", np.nan) for t in targets]),
        ("linear probe, layer 0", BLUE, "o", -0.2,
         [l0.loc[t, "test_macro_f1"] for t in targets],
         [l0.loc[t, "test_macro_f1_ci_low"] for t in targets],
         [l0.loc[t, "test_macro_f1_ci_high"] for t in targets]),
    ]
    for lab, col, mk, dy, v, lo, hi in series:
        v, lo, hi = map(np.asarray, (v, lo, hi))
        ok = ~np.isnan(v)
        ax.errorbar(v[ok], (y + dy)[ok], xerr=[(v - lo)[ok], (hi - v)[ok]], fmt=mk, color=col,
                    ms=6, lw=1.5, capsize=0, mec="white", mew=0.8, label=lab)
    ax.scatter([chance[t] for t in targets], y, marker="|", s=120,
               color=MUTED, lw=2, label="shuffled-label control (mean over layers)", zorder=3)
    ax.set_yticks(y, [NAMES[t] for t in targets])
    ax.set_xlabel("test macro-F1 (95% bootstrap CI)")
    ax.set_xlim(0.1, 0.9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(l) for l in ("linear probe, layer 0", "diagnosis-only baseline",
                                       "model's zero-shot answer", "shuffled-label control (mean over layers)")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=8)
    _save(fig, out_fig, "fig2_macro_f1")
    plt.close(fig)

    # fig3: layer curves
    ncols = 4
    nrows = int(np.ceil(len(targets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.5, 2.3 * nrows + 0.5), sharex=True, sharey=True,
                             squeeze=False)
    for ax, t in zip(axes.flat, targets):
        g = res[res["target"] == t].sort_values("layer")
        ax.fill_between(g["layer"], g["test_macro_f1_ci_low"], g["test_macro_f1_ci_high"],
                        color=BLUE, alpha=0.15, lw=0)
        ax.plot(g["layer"], g["test_macro_f1"], color=BLUE, lw=2)
        ax.axhline(chance[t], color=MUTED, lw=1, ls="--")
        r = refs.loc[t]
        if pd.notna(r.get("dx_baseline_macro_f1", np.nan)):
            ax.axhline(r["dx_baseline_macro_f1"], color=AQUA, lw=1.5, ls=":")
        if pd.notna(r.get("zero_shot_macro_f1", np.nan)):
            ax.axhline(r["zero_shot_macro_f1"], color=ORANGE, lw=1.5, ls="-.")
        ax.set_title(NAMES[t], fontsize=9, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    for ax in axes.flat[len(targets):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("layer (0 = vision encoder output)")
    for ax in axes[:, 0]:
        ax.set_ylabel("test macro-F1")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, lw=2, label="linear probe (95% CI)"),
               Line2D([], [], color=MUTED, lw=1, ls="--", label="shuffled-label control (mean over layers)"),
               Line2D([], [], color=AQUA, lw=1.5, ls=":", label="diagnosis-only baseline"),
               Line2D([], [], color=ORANGE, lw=1.5, ls="-.", label="model's zero-shot answer")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out_fig, "fig3_layer_curves")
    plt.close(fig)

    # fig5: beyond diagnosis
    crit = [t for t in CRITERIA if t in plus.index]
    fig, ax = plt.subplots(figsize=(5.4, 0.42 * len(crit) + 1.0))
    y = np.arange(len(crit))[::-1]
    d = plus.loc[crit]
    sig = ((d["ci_low"] > 0) | (d["ci_high"] < 0)).to_numpy()
    ax.errorbar(d["diff"], y, xerr=[d["diff"] - d["ci_low"], d["ci_high"] - d["diff"]], fmt="none",
                ecolor=BLUE, lw=1.5)
    ax.scatter(d["diff"][sig], y[sig], color=BLUE, s=45, zorder=3, label="CI excludes 0")
    ax.scatter(d["diff"][~sig], y[~sig], facecolor="white", edgecolor=BLUE, s=45, lw=1.5, zorder=3,
               label="CI includes 0")
    from matplotlib.transforms import blended_transform_factory
    right = blended_transform_factory(ax.transAxes, ax.transData)
    for yi, p in zip(y, d["boot_p"].to_numpy()):
        ax.text(1.02, yi, f"p = {_p(p)}" if p >= 0.001 else "p < 0.001", va="center",
                fontsize=7.5, color=MUTED, transform=right)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(y, [NAMES[t] for t in crit])
    ax.set_xlabel("Δ test macro-F1: (layer-0 representation + diagnosis) − diagnosis only")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    _save(fig, out_fig, "fig5_beyond_diagnosis")
    plt.close(fig)

    # table5
    rows = []
    for t in targets:
        r, b = refs.loc[t], best.loc[t]
        p_row = plus.loc[t] if t in plus.index else None
        rows.append({
            "Target": NAMES[t],
            "Probe, layer 0": _ci(l0.loc[t, "test_macro_f1"], l0.loc[t, "test_macro_f1_ci_low"],
                                  l0.loc[t, "test_macro_f1_ci_high"]),
            "Probe, best layer": f"L{int(b['layer'])}: " + _ci(b["test_macro_f1"], b["test_macro_f1_ci_low"],
                                                             b["test_macro_f1_ci_high"]),
            "Shuffled (mean)": f"{chance[t]:.2f}",
            "Diagnosis only": _ci(r.get("dx_baseline_macro_f1", np.nan), r.get("dx_baseline_ci_low", np.nan),
                                  r.get("dx_baseline_ci_high", np.nan)),
            "Zero-shot": _ci(r.get("zero_shot_macro_f1", np.nan), r.get("zero_shot_ci_low", np.nan),
                             r.get("zero_shot_ci_high", np.nan)),
            "Δ (rep + dx) − dx": "n/a" if p_row is None else
            f"{p_row['diff']:+.2f} [{p_row['ci_low']:+.2f}, {p_row['ci_high']:+.2f}]",
            "p": "n/a" if p_row is None else _p(p_row["boot_p"]),
        })
    write_table(pd.DataFrame(rows), out_tab, "table5_probing",
                f"Linear probes ({pooling} pooling) vs references, test macro-F1 [95% bootstrap CI]. "
                "Best layer chosen on valid. Shuffled: mean of the shuffled-label control over all layers. Δ: layer-0 representation plus true diagnosis vs "
                "diagnosis alone (paired bootstrap)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--zero-shot-metrics", type=Path,
                   default=REPO_ROOT / "outputs" / "zero_shot" / f"{DEFAULT_MODEL}_test_derm_v1_metrics")
    p.add_argument("--probes", type=Path,
                   default=REPO_ROOT / "outputs" / "representations" / f"{DEFAULT_MODEL}_derm_neutral" / "probes")
    p.add_argument("--pooling", default="image_mean")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "report")
    args = p.parse_args()

    out_fig, out_tab = args.out / "figures", args.out / "tables"
    out_fig.mkdir(parents=True, exist_ok=True)
    out_tab.mkdir(parents=True, exist_ok=True)
    print(f"zero-shot: {args.zero_shot_metrics}\nprobes:    {args.probes}\n-> {args.out}")

    if args.zero_shot_metrics.exists():
        rates = zero_shot_tables(args.zero_shot_metrics, out_tab)
        fig_absent_bias(rates, out_fig)
        calls = feature_tables(args.zero_shot_metrics, out_tab)
        if calls is not None:
            fig_feature_calls(calls, out_fig)
    else:
        print("  zero-shot metrics not found; skipping (run evaluate_zero_shot.py on test)")
    if (args.probes / "references.csv").exists():
        probing(args.probes, out_fig, out_tab, args.pooling)
    else:
        print("  probe outputs with references.csv not found; skipping (rerun probe.py)")


if __name__ == "__main__":
    main()

# project/

Probing Qwen3-VL-4B-Instruct for the 7-point dermoscopy checklist on Derm7pt.

## Top level
- `README.md` — this file: a one-line description of each file in project/.
- `project.ipynb` — demo notebook (CPU, under a minute): loads the sample data and the trained probes, compares the probes with the model's own zero-shot answers, and shows examples where they succeed and fail.
- `project.html` — the same notebook exported with all cell outputs.

## data/ (about 5 MB; produced by `src/export_sample.py`)
- `data/meta/meta.csv` — Derm7pt labels per case (7 criteria, diagnosis, metadata); no images, which may not be redistributed.
- `data/meta/train_indexes.csv` — official training-split row indexes.
- `data/meta/valid_indexes.csv` — official validation-split row indexes.
- `data/meta/test_indexes.csv` — official test-split row indexes.
- `data/features_test.npz` — Qwen3-VL hidden states (mean over image tokens) of a stratified sample of test cases, at layer 0 and each target's best layer.
- `data/probes.npz` — trained linear probes (standardiser + logistic regression) at layer 0 and the best layer for each target.
- `data/zero_shot_sample.jsonl` — Qwen3-VL's raw and parsed zero-shot answers for the sampled test cases.
- `data/probe_results.csv` — test macro-F1 with 95% bootstrap CIs for every pooling × layer × target (full test set).
- `data/best_layers.csv` — best layer per pooling × target, chosen on the validation split.
- `data/references.csv` — diagnosis-only baseline and zero-shot macro-F1 per target, with CIs.
- `data/comparisons.csv` — paired bootstrap differences (best layer vs layer 0, probe vs baselines).
- `data/zero_shot_metrics.csv` — zero-shot coverage, accuracy, balanced accuracy and macro-F1 per target.
- `data/flips_<model>.csv` — per-perturbation answer flip rates and accuracies for each model.
- `data/clip_probe_results.csv` — layer-wise probe results for the CLIP image encoder (comparison).

## src/ (all code we wrote; most of it needs a GPU and the full dataset)
- `src/data.py` — loads Derm7pt metadata and splits, and groups raw labels into the criterion and diagnosis classes.
- `src/prompts.py` — zero-shot prompts for Qwen3-VL and parsing of its JSON answers.
- `src/zero_shot.py` — runs Qwen3-VL zero-shot on the criteria and diagnosis prompts (GPU) and writes a .jsonl of answers.
- `src/evaluate_zero_shot.py` — scores zero-shot answers against the annotations (metrics, per-class, feature-vs-diagnosis analyses).
- `src/extract.py` — extracts layer-wise pooled hidden states from frozen Qwen3-VL for every case (GPU).
- `src/probe.py` — trains linear probes per layer and target with controls, baselines and bootstrap CIs (CPU).
- `src/clip_prompts.py` — text prompts for CLIP zero-shot classification.
- `src/clip_zero_shot.py` — zero-shot CLIP classification of the criteria and diagnosis.
- `src/clip_extract.py` — extracts layer-wise image representations from a frozen CLIP model for probing.
- `src/perturbation.py` — makes padded, mirrored and rotated copies of a fixed subset of test images.
- `src/evaluate_perturbation.py` — measures how often answers flip between original and perturbed images.
- `src/clip_gradcam.py` — Grad-CAM maps showing where CLIP/MONET look on original vs perturbed images.
- `src/make_report.py` — produces the report's figures and tables from the zero-shot and probing outputs.
- `src/export_sample.py` — packs the small data sample and trained probes in data/ for this notebook.

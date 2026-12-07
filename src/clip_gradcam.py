"""Grad-CAM for CLIP-type models (CLIP, MONET) on original vs perturbed images.

Experiment 3 showed that padding often changes CLIP's and MONET's diagnosis.
This script shows WHERE the model looks in each version of the image, to see
whether its focus stays on the lesion or moves (e.g. to the grey border).

How a map is made (one image, one task):
  1. run the image through the vision encoder and keep the patch tokens of
     one late layer (default: the input to the last layer, see --layer)
  2. score = similarity to the predicted label's sentence minus the mean
     similarity to the other labels' sentences ("why this label, not the others")
  3. gradient of the score with respect to those patch tokens
  4. Grad-CAM: weight each feature channel by its mean gradient, sum over
     channels, keep the positive part -> one value per patch
  5. reshape to the patch grid (14x14 for CLIP B/16, 16x16 for MONET L/14)
     and upscale to the 224x224 image the model actually saw

Cases: by default the first --n-flipped cases whose answer changed between the
original and the perturbed image, plus --n-stable cases whose answer did not,
read from the perturbation run of the same model. Use --cases to choose your own
(e.g. the same cases for CLIP and MONET).

Output: outputs/gradcam/<model>_<perturbation>_<task>.png
  one row per case: original + map | perturbed + map, titled with the predictions

--measure (padding only): instead of a figure, run every case in the manifest
and measure how much of the map on the padded image falls on the grey border.
  border_area    share of the image the border covers (what an evenly spread map gets)
  border_share   share of the map's total weight that lies on the border
Compares cases whose answer flipped with cases whose answer did not.
Output: outputs/gradcam/<model>_<perturbation>_<task>_border.csv

Usage:
  python src/clip_gradcam.py                                  # CLIP, pad30, diagnosis
  python src/clip_gradcam.py --model suinleelab/monet
  python src/clip_gradcam.py --perturbation flip --cases 3 57 120
  python src/clip_gradcam.py --measure                        # all cases, border share
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clip_prompts import CLIP_PROMPT_VERSION  # noqa: E402
from clip_zero_shot import DEFAULT_MODEL, encode_prompts, load_clip  # noqa: E402
from data import REPO_ROOT, open_image  # noqa: E402
from perturbation import PERTURBATIONS  # noqa: E402

PERT_DIR = REPO_ROOT / "outputs" / "perturbations"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--perturbation", default="pad30",
                   help="a version in manifest.csv: pad05, pad15, pad30, flip, rotate")
    p.add_argument("--task", default="diagnosis",
                   help="'diagnosis' or one of the 7 criteria, e.g. blue_whitish_veil")
    p.add_argument("--cases", nargs="+", type=int, default=None,
                   help="idx values to show (default: picked from the perturbation run)")
    p.add_argument("--n-flipped", type=int, default=4)
    p.add_argument("--n-stable", type=int, default=2)
    p.add_argument("--layer", type=int, default=-2,
                   help="hidden_states index to explain. -2 = input to the last layer. "
                        "Not -1: the last layer's patch outputs never reach the CLS token.")
    p.add_argument("--all", action="store_true",
                   help="draw every case in the manifest, 8 per page, into <name>_all/page_XX.png")
    p.add_argument("--measure", action="store_true",
                   help="measure border share over all cases instead of drawing a figure (padding only)")
    p.add_argument("--out", default=None)
    return p.parse_args()


# --- step 1: pick the cases ---------------------------------------------------

def spread(idxs: list[int], group: dict[int, str], n: int) -> list[int]:
    """Up to n cases, taking one per diagnosis group in turn, so the figure
    is not all one diagnosis (cases are sorted by diagnosis)."""
    by_group: dict[str, list[int]] = {}
    for i in idxs:
        by_group.setdefault(group[i], []).append(i)
    picked = []
    while len(picked) < n and any(by_group.values()):
        for g in sorted(by_group):
            if by_group[g] and len(picked) < n:
                picked.append(by_group[g].pop(0))
    return picked


def pick_cases(model_id: str, perturbation: str, task: str, n_flipped: int, n_stable: int,
               group: dict[int, str]) -> list[int]:
    """Cases whose answer changed (flipped) and did not (stable) in the saved
    perturbation run of this model, spread over the diagnosis groups."""
    model_short = model_id.rstrip("/").split("/")[-1]
    path = PERT_DIR / f"{model_short}_perturbations_{CLIP_PROMPT_VERSION}.jsonl"
    if not path.exists():
        sys.exit(f"no perturbation run at {path}; run clip_zero_shot.py --manifest first, or pass --cases")
    task_group = "diagnosis" if task == "diagnosis" else "features"
    answers: dict[tuple[int, str], str] = {}
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            if r["task"] == task_group:
                answers[(r["idx"], r["version"])] = r["labels"][task]
    idxs = sorted({i for i, _ in answers})
    flipped = [i for i in idxs if answers[(i, "original")] != answers.get((i, perturbation))]
    stable = [i for i in idxs if answers[(i, "original")] == answers.get((i, perturbation))]
    print(f"{len(flipped)}/{len(idxs)} cases flipped under {perturbation} ({task})")
    return spread(flipped, group, n_flipped) + spread(stable, group, n_stable)


# --- step 3: the Grad-CAM map ---------------------------------------------------

def gradcam(model, pixels: torch.Tensor, label_embs: torch.Tensor, layer: int) -> tuple[np.ndarray, int]:
    """Grad-CAM map for one preprocessed image ([1, 3, 224, 224]).

    Returns (map [224, 224] scaled to 0..1, index of the predicted label).
    """
    out = model.vision_model(pixel_values=pixels, output_hidden_states=True)
    acts = out.hidden_states[layer]                       # [1, 1 + n_patches, hidden]

    # image embedding exactly as in zero-shot: CLS -> projection -> unit length
    emb = model.visual_projection(out.pooler_output)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    sims = (emb @ label_embs.T)[0]                        # [n_labels] cosine similarities
    pred = int(sims.argmax())

    # explain "why the predicted label rather than the others"
    others = torch.cat([sims[:pred], sims[pred + 1:]])
    score = sims[pred] - others.mean()
    grads = torch.autograd.grad(score, acts)[0]           # same shape as acts

    a, g = acts[0, 1:], grads[0, 1:]                      # drop CLS -> patch tokens only
    weights = g.mean(dim=0)                               # one weight per feature channel
    cam = F.relu(a @ weights)                             # one value per patch

    side = int(round(cam.numel() ** 0.5))                 # 14 (CLIP B/16) or 16 (MONET L/14)
    cam = cam.reshape(1, 1, side, side)
    cam = F.interpolate(cam, size=pixels.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / cam.max() if cam.max() > 0 else cam
    return cam.detach().cpu().numpy(), pred


def model_view(pixels: torch.Tensor, processor) -> np.ndarray:
    """Undo the colour normalisation: the 224x224 crop the model actually saw."""
    mean = torch.tensor(processor.image_processor.image_mean).view(3, 1, 1)
    std = torch.tensor(processor.image_processor.image_std).view(3, 1, 1)
    img = pixels[0].detach().cpu() * std + mean
    return img.permute(1, 2, 0).clamp(0, 1).numpy()


# --- --measure: border share over all cases -----------------------------------

def border_mask(image, perturbation: str, processor) -> np.ndarray:
    """Where the grey border lands in the 224x224 view the model sees.

    Pads an all-black image of the same size with the same function as
    perturbation.py, then sends it through the model's own preprocessing,
    so the mask matches the resize + centre crop exactly.
    """
    from PIL import Image
    black = Image.new("RGB", image.size, (0, 0, 0))
    padded = PERTURBATIONS[perturbation](black)            # border grey (128), inside black
    pixels = processor(images=padded, return_tensors="pt")["pixel_values"]
    return model_view(pixels, processor).mean(axis=2) > 0.25   # True on the border


def measure(args, manifest: pd.DataFrame, model, processor, device, labels, label_embs) -> None:
    rows = []
    cases = sorted(manifest["idx"].unique())
    for n, idx in enumerate(cases, 1):
        case = manifest[manifest["idx"] == idx].set_index("version")
        original = open_image(case.loc["original", "image_path"])
        preds = {}
        for version in ["original", args.perturbation]:
            image = open_image(case.loc[version, "image_path"])
            pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
            cam, preds[version] = gradcam(model, pixels, label_embs, args.layer)
        mask = border_mask(original, args.perturbation, processor)   # cam = map of the padded image
        rows.append({
            "idx": idx,
            "diagnosis_group": case["diagnosis_group"].iloc[0],
            "pred_original": labels[preds["original"]],
            "pred_perturbed": labels[preds[args.perturbation]],
            "flipped": preds["original"] != preds[args.perturbation],
            "border_area": mask.mean(),
            "border_share": cam[mask].sum() / cam.sum() if cam.sum() > 0 else np.nan,
        })
        if n % 10 == 0:
            print(f"{n}/{len(cases)} cases", flush=True)

    df = pd.DataFrame(rows)
    model_short = args.model.rstrip("/").split("/")[-1]
    out = Path(args.out) if args.out else (
        REPO_ROOT / "outputs" / "gradcam" / f"{model_short}_{args.perturbation}_{args.task}_border.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    from scipy.stats import mannwhitneyu
    flipped, stable = df[df["flipped"]], df[~df["flipped"]]
    print(f"\n{model_short} | {args.perturbation} | {args.task}")
    print(f"border covers {df['border_area'].mean():.0%} of the image "
          f"(share an evenly spread map would put there)")
    print(f"  flipped ({len(flipped):2d} cases): median border share {flipped['border_share'].median():.0%}")
    print(f"  stable  ({len(stable):2d} cases): median border share {stable['border_share'].median():.0%}")
    if len(flipped) and len(stable):
        p = mannwhitneyu(flipped["border_share"], stable["border_share"]).pvalue
        print(f"  flipped vs stable: Mann-Whitney p = {p:.3g}")
    print(f"saved {out}")


# --- main: steps 2, 4, 5 --------------------------------------------------------

def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(PERT_DIR / "manifest.csv")
    if args.perturbation not in set(manifest["version"]):
        sys.exit(f"--perturbation must be one of {sorted(set(manifest['version']) - {'original'})}")

    if args.measure:
        if not args.perturbation.startswith("pad"):
            sys.exit("--measure needs a padding perturbation (pad05, pad15, pad30)")
        model, processor, device = load_clip(args.model)
        labels, label_embs = encode_prompts(model, processor, device)[args.task]
        measure(args, manifest, model, processor, device, labels, label_embs.to(device))
        return

    group = dict(zip(manifest["idx"], manifest["diagnosis_group"]))
    if args.all:
        args.cases = sorted(manifest["idx"].unique().tolist())
    cases = args.cases or pick_cases(args.model, args.perturbation, args.task,
                                     args.n_flipped, args.n_stable, group)
    if not cases:
        sys.exit("no cases to show")

    # step 2: model + one embedding per label (reused from the zero-shot script)
    model, processor, device = load_clip(args.model)
    labels, label_embs = encode_prompts(model, processor, device)[args.task]
    label_embs = label_embs.to(device)

    model_short = args.model.rstrip("/").split("/")[-1]
    name = f"{model_short}_{args.perturbation}_{args.task}"
    if args.all:  # every case, PAGE_SIZE rows per page
        out_dir = REPO_ROOT / "outputs" / "gradcam" / f"{name}_all"
        pages = [cases[i:i + PAGE_SIZE] for i in range(0, len(cases), PAGE_SIZE)]
        for p, page in enumerate(pages, 1):
            draw(page, out_dir / f"page_{p:02d}.png", f"{model_short} | page {p}/{len(pages)}",
                 args, manifest, model, processor, device, labels, label_embs)
    else:
        out = Path(args.out) if args.out else REPO_ROOT / "outputs" / "gradcam" / f"{name}.png"
        draw(cases, out, f"{model_short} | Grad-CAM for the predicted {args.task}",
             args, manifest, model, processor, device, labels, label_embs)


PAGE_SIZE = 8


def draw(cases, out: Path, title: str, args, manifest, model, processor, device, labels, label_embs) -> None:
    """Steps 4 + 5: one row per case, original + map | perturbed + map."""
    versions = ["original", args.perturbation]
    fig, axes = plt.subplots(len(cases), 2, figsize=(6.4, 3.3 * len(cases)), squeeze=False)
    for row, idx in enumerate(cases):
        rows = manifest[manifest["idx"] == idx].set_index("version")
        if rows.empty:
            sys.exit(f"case idx={idx} is not in the perturbation manifest")
        truth = rows["diagnosis_group"].iloc[0]
        preds = []
        for col, version in enumerate(versions):
            image = open_image(rows.loc[version, "image_path"])
            pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
            cam, pred = gradcam(model, pixels, label_embs, args.layer)
            preds.append(pred)

            ax = axes[row, col]
            ax.imshow(model_view(pixels, processor))
            ax.imshow(cam, cmap="jet", alpha=0.45)
            ax.set_title(f"{version}: {labels[pred]}", fontsize=9)
            ax.set_xticks([]), ax.set_yticks([])
        status = "CHANGED" if preds[0] != preds[1] else "same"
        axes[row, 0].set_ylabel(f"idx {idx} | {status}\ntrue: {truth}", fontsize=8,
                                color="red" if status == "CHANGED" else "black")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.98))  # leave room for the main title
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()

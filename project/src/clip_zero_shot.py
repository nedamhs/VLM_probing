"""Zero-shot CLIP on Derm7pt: the 7-point criteria + 5-class diagnosis.

For every image, CLIP scores each sentence in clip_prompts.py and picks the
label whose sentences match best. Predictions are written in the same .jsonl
format as zero_shot.py, so evaluate_zero_shot.py scores them unchanged.

Usage:
  python src/clip_zero_shot.py --split valid --limit 10   # quick test
  python src/clip_zero_shot.py --split valid
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clip_prompts import CLIP_PROMPT_VERSION, CLIP_PROMPTS, check_prompts  # noqa: E402
from data import CRITERIA, DEFAULT_DATA_DIR, REPO_ROOT, load_split  # noqa: E402

DEFAULT_MODEL = "openai/clip-vit-base-patch16"
# Any CLIP-format model on Hugging Face works via --model, e.g. the dermatology CLIP:
# DEFAULT_MODEL = "suinleelab/monet"   
# # MONET: python src/clip_zero_shot.py --model suinleelab/monet


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="valid", choices=["train", "valid", "test", "all"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--limit", type=int, default=None,
                   help="random sample of N cases, fixed seed (meta.csv is sorted by diagnosis, "
                        "so the first N would all be one or two diagnoses)")
    p.add_argument("--out", default=None, help="output .jsonl (default: outputs/zero_shot/<auto>.jsonl)")
    p.add_argument("--manifest", default=None,
                   help="run on the images listed in a perturbation manifest.csv (from perturbation.py) "
                        "instead of a split; each output line also records the image version")
    return p.parse_args()


def default_out_path(args) -> Path:
    """Same naming as zero_shot.py: <model>_<split>_derm_<prompt version>.jsonl"""
    model_short = args.model.rstrip("/").split("/")[-1]
    if args.manifest:  # perturbation runs go next to their manifest
        return Path(args.manifest).parent / f"{model_short}_perturbations_{CLIP_PROMPT_VERSION}.jsonl"
    name = f"{model_short}_{args.split}_derm_{CLIP_PROMPT_VERSION}"
    if args.limit:
        name += f"_limit{args.limit}"  # quick tests never overwrite a full run
    return REPO_ROOT / "outputs" / "zero_shot" / f"{name}.jsonl"


def load_clip(model_id: str):
    """CLIP model + processor on the best available device (GPU if any, else CPU)."""
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():  # Apple Silicon GPU
        device = "mps"
    else:
        device = "cpu"
    print(f"Loading {model_id} on {device} ...", flush=True)
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    return model, processor, device


@torch.no_grad()
def encode_images(model, processor, device, paths: list[str], batch_size: int = 16) -> torch.Tensor:
    """One CLIP embedding per image, normalised to length 1. Shape [n_images, 512]."""
    chunks = []
    for start in tqdm(range(0, len(paths), batch_size), desc="images"):
        images = [Image.open(p).convert("RGB") for p in paths[start:start + batch_size]]
        # the processor resizes to 224x224 and normalises colours the way CLIP was trained
        inputs = processor(images=images, return_tensors="pt").to(device)
        emb = model.get_image_features(**inputs)
        chunks.append(emb / emb.norm(dim=-1, keepdim=True))
    return torch.cat(chunks).cpu()


@torch.no_grad()
def encode_prompts(model, processor, device) -> dict[str, tuple[list[str], torch.Tensor]]:
    """For each target: (labels, one embedding per label). Shape [n_labels, 512].

    A label with several sentences gets the average of their embeddings
    ("prompt ensembling"), re-normalised to length 1.
    """
    out = {}
    for target, by_label in CLIP_PROMPTS.items():
        labels, label_embs = [], []
        for label, sentences in by_label.items():
            inputs = processor(text=sentences, return_tensors="pt", padding=True).to(device)
            emb = model.get_text_features(**inputs)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            mean = emb.mean(dim=0)
            labels.append(label)
            label_embs.append(mean / mean.norm())
        out[target] = (labels, torch.stack(label_embs).cpu())
    return out


def predict(image_emb: torch.Tensor, prompt_embs: dict) -> dict[str, list[str]]:
    """For each target, the label whose embedding is closest to each image."""
    preds = {}
    for target, (labels, label_emb) in prompt_embs.items():
        scores = image_emb @ label_emb.T          # [n_images, n_labels] cosine similarities
        best = scores.argmax(dim=1).tolist()      # index of the highest score per image
        preds[target] = [labels[i] for i in best]
    return preds


def main() -> None:
    args = parse_args()

    # --- 4a: load the data ---------------------------------------------------
    if args.manifest:
        df = pd.read_csv(args.manifest)   # one row per case x version
        path_col = "image_path"
        source = f"manifest {args.manifest}"
    else:
        df = load_split(args.split, args.data_dir)
        path_col = "derm_path"
        source = f"split={args.split!r}"
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=0).sort_values("idx")

    missing = [p for p in df[path_col] if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[:3]}")

    print(f"{len(df)} images from {source}")

    # --- 4b: images -> CLIP embeddings ---------------------------------------
    model, processor, device = load_clip(args.model)
    t0 = time.time()
    image_emb = encode_images(model, processor, device, df[path_col].tolist())
    print(f"image embeddings: {tuple(image_emb.shape)} in {time.time() - t0:.1f}s")

    # --- 4c: pick the best sentence per target -------------------------------
    check_prompts()
    prompt_embs = encode_prompts(model, processor, device)
    preds = predict(image_emb, prompt_embs)

    for target, labels in preds.items():
        counts = {lab: labels.count(lab) for lab in prompt_embs[target][0]}
        print(f"  {target:24s} predicted: {counts}")

    # --- 4d: save in the same .jsonl format as zero_shot.py ------------------
    # two lines per image, like Qwen: task "features" (all 7 criteria) and
    # task "diagnosis". evaluate_zero_shot.py only needs idx, task and labels.
    tasks = {"features": CRITERIA, "diagnosis": ["diagnosis"]}
    out_path = (Path(args.out) if args.out else default_out_path(args)).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with out_path.open("w") as f:  # overwrite: a full run takes ~1-2 min
        for i, row in enumerate(df.itertuples()):
            for task, keys in tasks.items():
                record = {
                    "idx": int(row.idx),
                    "case_num": int(row.case_num),
                    "split": row.split,
                    "task": task,
                    "image_type": "derm",
                    "image": getattr(row, path_col) if args.manifest else row.derm,
                    **({"version": row.version} if args.manifest else {}),
                    "model": args.model,
                    "prompt_version": CLIP_PROMPT_VERSION,
                    "labels": {k: preds[k][i] for k in keys},
                    "parse_ok": True,  # CLIP always picks one of the labels
                    "timestamp": timestamp,
                }
                f.write(json.dumps(record) + "\n")
    print(f"wrote {2 * len(df)} lines -> {out_path}")
    if not args.manifest:  # perturbation runs are compared version vs version, not scored here
        print(f"score with: python src/evaluate_zero_shot.py {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

"""Extract layer-wise image representations from a frozen CLIP-type model
(CLIP, MONET, ...) for every Derm7pt case, in the format probe.py reads.

One forward pass of the image encoder per image (no text). Each layer outputs
1 CLS token + one token per 16x16 patch. Saved poolings:
  cls          CLS token at every layer                 [n_cases, n_layers + 1, hidden]
  image_mean   mean over all tokens at every layer      [n_cases, n_layers + 1, hidden]
  projected    the final image embedding used for zero-shot (clip_zero_shot.py),
               as a single "layer"                       [n_cases, 1, embed_dim]
Layer 0 is the patch embeddings (input to the first transformer layer).

Output (default outputs/representations/<model>_derm/):
  cls.npy, image_mean.npy, projected.npy   float16
  index.csv                                row order (idx, case_num, split)
  info.json                                model, shapes

Usage:
  python src/clip_extract.py                            # CLIP, all 1,011 cases
  python src/clip_extract.py --model suinleelab/monet
  python src/probe.py outputs/representations/<model>_derm --poolings cls image_mean projected
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clip_zero_shot import DEFAULT_MODEL, load_clip  # noqa: E402
from data import DEFAULT_DATA_DIR, REPO_ROOT, load_split, open_image  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="all", choices=["train", "valid", "test", "all"],
                   help="probe.py needs all three splits, so keep 'all' except for tests")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None, help="random sample of N cases (smoke tests)")
    p.add_argument("--batch-size", type=int, default=16)
    return p.parse_args()


@torch.no_grad()
def encode_layers(model, processor, device, paths: list[str], batch_size: int) -> dict[str, np.ndarray]:
    pooled = {"cls": [], "image_mean": [], "projected": []}
    for start in tqdm(range(0, len(paths), batch_size), desc="images"):
        images = [open_image(p) for p in paths[start:start + batch_size]]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        out = model.vision_model(pixel_values=pixels, output_hidden_states=True)
        hs = torch.stack(out.hidden_states, dim=1)            # [batch, layers+1, tokens, hidden]
        pooled["cls"].append(hs[:, :, 0].float().cpu().numpy().astype(np.float16))
        pooled["image_mean"].append(hs.mean(dim=2).float().cpu().numpy().astype(np.float16))
        # same embedding clip_zero_shot.py uses: projection of the pooled CLS token
        proj = model.visual_projection(out.pooler_output)     # [batch, embed_dim]
        pooled["projected"].append(proj[:, None].float().cpu().numpy().astype(np.float16))
    return {k: np.concatenate(v) for k, v in pooled.items()}


def main() -> None:
    args = parse_args()
    df = load_split(args.split, args.data_dir)
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=0).sort_values("idx")
    missing = [p for p in df["derm_path"] if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[:3]}")

    model_short = args.model.rstrip("/").split("/")[-1]
    out_dir = Path(args.out) if args.out else REPO_ROOT / "outputs" / "representations" / f"{model_short}_derm"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, processor, device = load_clip(args.model)
    print(f"{len(df)} cases -> {out_dir}")
    pooled = encode_layers(model, processor, device, df["derm_path"].tolist(), args.batch_size)

    for name, arr in pooled.items():
        np.save(out_dir / f"{name}.npy", arr)
        print(f"  {name}.npy  {arr.shape}")
    df[["idx", "case_num", "split"]].to_csv(out_dir / "index.csv", index=False)
    info = {"model": args.model, "image_type": "derm", "split": args.split,
            "shapes": {k: list(v.shape) for k, v in pooled.items()},
            "layer_0": "patch embeddings (input to the first transformer layer)"}
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()

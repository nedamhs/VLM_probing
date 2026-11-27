"""Extract pooled hidden states from a frozen Qwen3-VL for every Derm7pt case.

One forward pass per image (no generation). Forward hooks capture:
  layer 0      input to the first language-model layer. At image-token
               positions this is the vision encoder + merger output, projected
               into the LM space ("vision encoder output" stage).
  layer i>=1   output of language-model decoder layer i.

Two pooling strategies, saved separately:
  image_mean   mean over image-token positions. The image comes before the
               text in the prompt, so with causal attention this does not
               depend on the prompt text.
  last_token   the final prompt position (where the answer would start), which
               does depend on the prompt.


Output (default outputs/representations/<model>_<prompt>/):
  image_mean.npy, last_token.npy   float16, shape [n_cases, n_layers + 1, hidden]
  index.csv                        row order (idx, case_num, split)
  info.json                        model, prompt, shapes

Usage:
  python src/extract.py                         # all 1,011 cases, neutral prompt
  python src/extract.py --limit 5 --out /tmp/x  # smoke test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DEFAULT_DATA_DIR, REPO_ROOT, load_split, open_image  # noqa: E402
from prompts import PROMPTS  # noqa: E402
from zero_shot import DEFAULT_MODEL, load_model  # noqa: E402

EXTRACT_PROMPTS = {
    "neutral": "Describe this dermoscopic image.",
    "diagnosis": PROMPTS["diagnosis"],
    "features": PROMPTS["features"],
}
POOLINGS = ("image_mean", "last_token")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="all", choices=["train", "valid", "test", "all"])
    p.add_argument("--prompt", default="neutral", choices=list(EXTRACT_PROMPTS))
    p.add_argument("--image-type", default="derm", choices=["derm", "clinic"])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def find_decoder_layers(model):
    """The language model's ModuleList of decoder layers."""
    for name, module in model.named_modules():
        if name.endswith("language_model.layers"):
            return name, module
    raise RuntimeError("could not find '*language_model.layers' in the model; "
                       "inspect model.named_modules() and update find_decoder_layers")


class HiddenStateRecorder:
    """Captures the input to layer 0 and the output of every decoder layer."""

    def __init__(self, layers):
        self.states: list = [None] * (len(layers) + 1)
        self.handles = [layers[0].register_forward_pre_hook(self._pre_hook, with_kwargs=True)]
        for i, layer in enumerate(layers, start=1):
            self.handles.append(layer.register_forward_hook(self._make_hook(i)))

    def _pre_hook(self, module, args, kwargs):
        self.states[0] = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]

    def _make_hook(self, i):
        def hook(module, args, output):
            self.states[i] = output[0] if isinstance(output, tuple) else output
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def main() -> None:
    args = parse_args()
    df = load_split(args.split, args.data_dir)
    if args.limit:
        df = df.head(args.limit)
    missing = [p for p in df[f"{args.image_type}_path"] if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[:3]}. "
                 "Restore them with `git checkout -- release_v0` before extracting.")
    model_short = args.model.rstrip("/").split("/")[-1]
    out_dir = Path(args.out) if args.out else (
        REPO_ROOT / "outputs" / "representations" / f"{model_short}_{args.image_type}_{args.prompt}")
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from PIL import Image
    from tqdm import tqdm

    model, processor = load_model(args.model)
    layer_name, layers = find_decoder_layers(model)
    recorder = HiddenStateRecorder(layers)
    image_token_id = model.config.image_token_id
    prompt = EXTRACT_PROMPTS[args.prompt]
    print(f"hooks on {layer_name} ({len(layers)} layers); prompt={args.prompt!r}; {len(df)} cases -> {out_dir}")

    pooled = {k: [] for k in POOLINGS}
    n_image_tokens = []
    for row in tqdm(df.itertuples(), total=len(df), mininterval=10):
        image = open_image(getattr(row, f"{args.image_type}_path"))
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            model(**inputs, use_cache=False)

        assert all(s is not None for s in recorder.states), "a hook did not fire"
        hs = torch.stack([s[0] for s in recorder.states])  # [L+1, seq, hidden]
        image_mask = inputs["input_ids"][0] == image_token_id
        assert image_mask.any(), "no image tokens found in input_ids"
        n_image_tokens.append(int(image_mask.sum()))
        pooled["image_mean"].append(hs[:, image_mask].float().mean(1).cpu().numpy().astype(np.float16))
        pooled["last_token"].append(hs[:, -1].float().cpu().numpy().astype(np.float16))
        recorder.states = [None] * len(recorder.states)
    recorder.remove()

    for name, arrs in pooled.items():
        np.save(out_dir / f"{name}.npy", np.stack(arrs))
    df[["idx", "case_num", "split"]].to_csv(out_dir / "index.csv", index=False)
    shape = list(np.stack(pooled["image_mean"]).shape)
    info = {
        "model": args.model, "prompt_name": args.prompt, "prompt": prompt,
        "image_type": args.image_type, "split": args.split, "shape": shape,
        "layer_0": "input to first LM layer (vision encoder+merger output at image positions)",
        "n_image_tokens": {"min": min(n_image_tokens), "max": max(n_image_tokens)},
    }
    (out_dir / "info.json").write_text(json.dumps(info, indent=2))
    print(f"saved {shape} per pooling to {out_dir}")


if __name__ == "__main__":
    main()

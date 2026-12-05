from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import DEFAULT_DATA_DIR, REPO_ROOT, load_split, open_image  # noqa: E402
from prompts import PROMPT_VERSION, PROMPTS, parse_output  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test", choices=["train", "valid", "test", "all"])
    p.add_argument("--tasks", nargs="+", default=["features", "diagnosis"], choices=list(PROMPTS))
    p.add_argument("--image-type", default="derm", choices=["derm", "clinic"],
                   help="dermoscopic (default) or clinical image")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out", default=None, help="output .jsonl (default: outputs/zero_shot/<auto>.jsonl)")
    p.add_argument("--limit", type=int, default=None,
                   help="random sample of N cases, fixed seed (meta.csv is sorted by diagnosis, "
                        "so the first N would all be one or two diagnoses)")
    p.add_argument("--manifest", default=None,
                   help="run on the images in a perturbation manifest.csv (from perturbation.py) "
                        "instead of a split; each output line also records the image version")
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--dry-run", action="store_true", help="check data and print prompts; no model")
    return p.parse_args()


def default_out_path(args) -> Path:
    model_short = args.model.rstrip("/").split("/")[-1]
    if args.manifest:  # perturbation runs go next to their manifest, same naming as clip_zero_shot.py
        return Path(args.manifest).resolve().parent / f"{model_short}_perturbations_{PROMPT_VERSION}.jsonl"
    name = f"{model_short}_{args.split}_{args.image_type}_{PROMPT_VERSION}.jsonl"
    return REPO_ROOT / "outputs" / "zero_shot" / name


def load_done(path: Path) -> set[tuple]:
    """(idx, version, task) of finished lines; version is None for split runs."""
    done = set()
    if path.exists():
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:  # partial line from a killed job
                    continue
                done.add((row["idx"], row.get("version"), row["task"]))
    return done


def load_model(model_id: str):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    # bf16 needs compute capability >= 8 (A30/A100/L40S/H100). torch.cuda.is_bf16_supported()
    # also returns True on V100, where bf16 is emulated and ~10x slower, so check directly.
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        dtype = torch.bfloat16
    elif torch.cuda.is_available():
        dtype = torch.float16
        print("WARNING: pre-Ampere GPU (e.g. V100), using fp16. Results may differ slightly "
              "from bf16 runs; use the same GPU type for all experiments.", flush=True)
    else:
        dtype = torch.float32
    # put the whole model on one GPU; "auto" can silently offload layers to CPU,
    # which makes generation 10-20x slower
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device != "cpu" else "none"
    print(f"Loading {model_id} ({dtype}) on {device} [GPU: {gpu}] ...", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype, device_map=device)
    model.eval()
    devices = {str(p.device) for p in model.parameters()}
    print(f"parameters on: {sorted(devices)}", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor


def generate(model, processor, image, prompt: str, max_new_tokens: int) -> str:
    import torch

    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new_tokens = out[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()


def main() -> None:
    args = parse_args()
    if args.manifest:
        df = pd.read_csv(args.manifest)  # one row per case x version
        path_col = "image_path"
        if args.image_type != "derm":
            sys.exit("--manifest uses the dermoscopic images listed in the manifest; drop --image-type")
    else:
        df = load_split(args.split, args.data_dir)
        df["version"] = None
        path_col = f"{args.image_type}_path"
    if args.limit:
        df = df.sample(n=min(args.limit, len(df)), random_state=0).sort_values("idx")

    missing = [p for p in df[path_col] if not Path(p).exists()]
    if missing:
        sys.exit(f"{len(missing)} images missing, e.g. {missing[:3]}")

    out_path = Path(args.out) if args.out else default_out_path(args)
    done = load_done(out_path)
    todo = [(row, task) for row in df.itertuples() for task in args.tasks
            if (row.idx, row.version, task) not in done]
    print(f"{len(df)} cases x {len(args.tasks)} tasks; {len(done)} done, {len(todo)} to run -> {out_path}")

    if args.dry_run:
        for task in args.tasks:
            print(f"\n===== {task} prompt ({PROMPT_VERSION}) =====\n{PROMPTS[task]}")
        print("\nfirst images:", df[path_col].head(3).tolist())
        return
    if not todo:
        return

    from PIL import Image
    from tqdm import tqdm

    model, processor = load_model(args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_fail = 0
    with out_path.open("a") as f:
        for row, task in tqdm(todo, mininterval=10):
            image = open_image(getattr(row, path_col))
            t0 = time.time()
            text = generate(model, processor, image, PROMPTS[task], args.max_new_tokens)
            parsed = parse_output(task, text)
            n_fail += not parsed["parse_ok"]
            record = {
                "idx": int(row.idx),
                "case_num": int(row.case_num),
                "split": row.split,
                "task": task,
                "image_type": args.image_type,
                "image": getattr(row, path_col) if args.manifest else getattr(row, args.image_type),
                **({"version": row.version} if args.manifest else {}),
                "model": args.model,
                "dtype": str(model.dtype),
                "prompt_version": PROMPT_VERSION,
                "raw_output": text,
                **parsed,
                "gen_seconds": round(time.time() - t0, 3),
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
    print(f"Done. {n_fail}/{len(todo)} generations could not be fully parsed (parse_ok=false).")


if __name__ == "__main__":
    main()

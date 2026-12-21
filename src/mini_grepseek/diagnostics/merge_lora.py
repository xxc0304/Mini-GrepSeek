#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into a base model and verify save/reload logits fidelity.

Verification protocol:
  1. Load base + adapter, run fixed token sequence -> ``peft`` logits.
  2. ``merge_and_unload()`` in memory, run again -> ``merged`` logits.
  3. ``save_pretrained()`` to ``--output``, free memory.
  4. Reload ``--output`` from disk, run same input -> ``reloaded`` logits.
  5. Record max/mean abs diff and top-1 agreement for both ``peft vs merged``
     and ``merged vs reloaded``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

ADAPTER_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _step_of(path: str) -> int:
    m = re.search(r"global_step_(\d+)", path.replace("\\", "/"))
    return int(m.group(1)) if m else -1


def resolve_adapter(path: str, step: int | None = None) -> tuple[str, int]:
    """Locate (adapter_dir, step) from an adapter file, adapter dir, or checkpoint root."""
    abs_path = os.path.abspath(path)
    if os.path.isfile(abs_path):
        if os.path.basename(abs_path) in ADAPTER_WEIGHTS:
            return os.path.dirname(abs_path), _step_of(abs_path)
        raise SystemExit(f"Not an adapter weight file: {abs_path}")
    if not os.path.isdir(abs_path):
        raise SystemExit(f"Adapter path does not exist: {abs_path}")

    for cand in (abs_path, os.path.join(abs_path, "adapter")):
        if any(os.path.isfile(os.path.join(cand, n)) for n in ADAPTER_WEIGHTS):
            return cand, _step_of(cand)

    found: list[tuple[int, str]] = []
    for root, dirs, files in os.walk(abs_path):
        depth = root[len(abs_path) :].count(os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        if any(n in files for n in ADAPTER_WEIGHTS):
            found.append((_step_of(root), root))
    if not found:
        raise SystemExit(f"No adapter weights found under {abs_path}")
    if step is not None:
        found = [x for x in found if x[0] == int(step)]
        if not found:
            raise SystemExit(f"No adapter found for step={step}")
    found.sort(key=lambda x: (x[0], x[1]))
    return found[-1][1], found[-1][0]


def copy_aux_files(base: str, output: str) -> list[str]:
    copied = []
    for name in (
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "generation_config.json",
    ):
        src = os.path.join(base, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(output, name))
            copied.append(name)
    return copied


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Merge PEFT LoRA adapter with logits fidelity verification.")
    ap.add_argument("--base", required=True, help="Base model directory.")
    ap.add_argument("--adapter", required=True, help="Adapter dir or checkpoint root.")
    ap.add_argument("--step", type=int, default=None, help="Specific global_step to select.")
    ap.add_argument("--output", default="", help="Merged model output dir.")
    ap.add_argument("--report", default="", help="JSON report output path.")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-shard-size", default="4GB")
    ap.add_argument("--check-only", action="store_true", help="Inspect adapter metadata without loading model.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    adapter_dir, step = resolve_adapter(args.adapter, args.step)
    cfg_path = os.path.join(adapter_dir, "adapter_config.json")
    if not os.path.isfile(cfg_path):
        raise SystemExit(f"Missing adapter_config.json in {adapter_dir}")
    adapter_cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))

    weight_file = next(
        os.path.join(adapter_dir, n)
        for n in ADAPTER_WEIGHTS
        if os.path.isfile(os.path.join(adapter_dir, n))
    )
    report: dict[str, Any] = {
        "adapter_dir": adapter_dir,
        "step": step,
        "adapter_weight_sha256": sha256_file(weight_file),
        "r": adapter_cfg.get("r"),
        "lora_alpha": adapter_cfg.get("lora_alpha"),
        "target_modules": adapter_cfg.get("target_modules"),
    }
    if args.check_only:
        print(json.dumps(report, indent=2))
        return

    if not args.output:
        raise SystemExit("--output is required unless --check-only is specified.")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    probe_text = "Question: Which city hosted the 1996 Summer Olympics?\n<think>\nLet me search."
    ids = tok(probe_text, add_special_tokens=False, return_tensors="pt")["input_ids"][:, : args.max_tokens]
    ids = ids.to(args.device)

    def get_logits(m: Any) -> Any:
        with torch.no_grad():
            return m(input_ids=ids, use_cache=False).logits.float().cpu()

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=dtype, attn_implementation="sdpa", trust_remote_code=True
    ).to(args.device)
    base_model.eval()

    peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
    peft_model.eval()
    logits_peft = get_logits(peft_model)

    merged_model = peft_model.merge_and_unload()
    merged_model.eval()
    logits_merged = get_logits(merged_model)

    os.makedirs(args.output, exist_ok=True)
    merged_model.save_pretrained(args.output, max_shard_size=args.max_shard_size)
    tok.save_pretrained(args.output)
    report["copied_aux_files"] = copy_aux_files(args.base, args.output)

    del merged_model, peft_model, base_model
    if args.device == "cuda":
        torch.cuda.empty_cache()

    reloaded = AutoModelForCausalLM.from_pretrained(
        args.output, torch_dtype=dtype, attn_implementation="sdpa", trust_remote_code=True
    ).to(args.device)
    reloaded.eval()
    logits_reloaded = get_logits(reloaded)

    def compare(a: Any, b: Any) -> dict[str, float]:
        diff = (a - b).abs()
        top1 = (a.argmax(dim=-1) == b.argmax(dim=-1)).float().mean()
        return {
            "max_abs": float(diff.max()),
            "mean_abs": float(diff.mean()),
            "top1_agree": float(top1),
        }

    report["peft_vs_merged"] = compare(logits_peft, logits_merged)
    report["merged_vs_reloaded"] = compare(logits_merged, logits_reloaded)
    report["elapsed_s"] = round(time.time() - t0, 2)

    report_path = args.report or os.path.join(args.output, "merge_report.json")
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

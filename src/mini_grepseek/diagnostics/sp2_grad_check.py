#!/usr/bin/env python3
"""Compare final-branch cross-entropy and lm_head gradients under full vs suffix context.

Verifies whether the final ``<answer>`` branch token receives valid supervision gradients
while exhibiting near-zero loss on suffix-only ``[L//2 : L]`` (Rank-1 SP=2 regime) and
high loss on full ``[0 : L]`` (inference regime).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Check full vs suffix gradients at final answer branch.")
    ap.add_argument("--base-model", required=True, help="Path or HF ID of tokenizer.")
    ap.add_argument("--model-path", required=True, help="Path to merged checkpoint.")
    ap.add_argument("--parquet", required=True, help="SFT training parquet.")
    ap.add_argument("--sample-id", required=True, help="Training sample ID.")
    ap.add_argument("--output", required=True, help="Output JSON path.")
    ap.add_argument("--device", default="cuda")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    df = pd.read_parquet(args.parquet, columns=["id", "messages"]).set_index("id")
    msgs = list(df.loc[args.sample_id, "messages"])
    ids = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False, enable_thinking=True, return_dict=False
    )
    L = len(ids)
    start = L // 2

    answer_open = tok.encode("<answer>", add_special_tokens=False)[0]
    think_close = tok.encode("</think>", add_special_tokens=False)[-1]
    branch = None
    for i in range(L - 1, 1, -1):
        if ids[i] == answer_open and ids[i - 2] == think_close:
            branch = i
            break
    if branch is None:
        raise RuntimeError(f"Could not locate final <answer> branch token in sample {args.sample_id}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if args.device.startswith("cuda") else torch.float32,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

    res = {}
    for tag, seq, pos in [("full", ids, branch), ("suffix", ids[start:], branch - start)]:
        t = torch.tensor([seq], device=args.device)
        logits = model(input_ids=t, use_cache=False).logits
        loss = torch.nn.functional.cross_entropy(
            logits[0, pos - 1].float().unsqueeze(0),
            torch.tensor([seq[pos]], device=args.device),
        )
        g = torch.autograd.grad(loss, model.lm_head.weight, retain_graph=False)[0]
        res[tag] = {
            "len": len(seq),
            "pos": pos,
            "loss": float(loss),
            "lm_head_grad_norm": float(g.norm()),
            "lm_head_grad_absmax": float(g.abs().max()),
            "nonzero_frac": float((g != 0).float().mean()),
        }
        del logits, loss, g, t
        model.zero_grad(set_to_none=True)
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Wrote gradient check report to {out_path}")


if __name__ == "__main__":
    main()

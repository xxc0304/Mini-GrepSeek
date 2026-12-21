#!/usr/bin/env python3
"""Diagnose Qwen3.5-4B SP=2 + SDPA + GatedDeltaNet train/eval branch mismatch.

Compares teacher-forced answer-branch probabilities and NLL on:
1. Full context ``[0 : L]`` (inference regime), vs.
2. Suffix-only context ``[L//2 : L]`` (simulated Rank-1 input under Ulysses SP=2
   when SDPA has no cross-rank all_to_all and GatedDeltaNet has no recurrent-state sync).

Requires GPU + ``torch``, ``transformers``, ``pandas``, ``pyarrow``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Scan full vs suffix branch probabilities for SP=2 diagnosis.")
    ap.add_argument("--base-model", required=True, help="Path or HF ID of Qwen3.5-4B tokenizer/base.")
    ap.add_argument("--model-path", required=True, help="Path to merged checkpoint to inspect.")
    ap.add_argument("--parquet", required=True, help="SFT training parquet containing id and messages columns.")
    ap.add_argument("--sample-ids", nargs="+", required=True, help="List of training sample IDs (litmus probes).")
    ap.add_argument("--output", required=True, help="Output JSON path.")
    ap.add_argument("--device", default="cuda", help="Device (cuda or cpu).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    df = pd.read_parquet(args.parquet, columns=["id", "messages"]).set_index("id")
    tc_ids = tok.encode("</think>", add_special_tokens=False)
    a_ids = tok.encode("<answer>", add_special_tokens=False)
    t_ids = tok.encode("<tool_call>", add_special_tokens=False)

    def render(msgs: list[dict[str, Any]]) -> list[int]:
        return tok.apply_chat_template(
            msgs,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=True,
            return_dict=False,
        )

    def build(msgs: list[dict[str, Any]]) -> tuple[list[int], list[tuple[int, int]]]:
        full = render(msgs)
        spans: list[tuple[int, int]] = []
        for k, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prev = render(msgs[:k])
            cur = render(msgs[: k + 1])
            assert cur[: len(prev)] == prev
            spans.append((len(prev), len(cur)))
        return full, spans

    samples = []
    for sid in args.sample_ids:
        msgs = list(df.loc[sid, "messages"])
        ids, spans = build(msgs)
        turns = []
        for ti, (a, b) in enumerate(spans):
            tc = None
            for i in range(b - 1, a, -1):
                if ids[i : i + len(tc_ids)] == tc_ids:
                    tc = i + len(tc_ids)
                    break
            if tc is None:
                continue
            j = tc
            while j < b and ids[j] in (198, 271):
                j += 1
            turns.append({"kind": "final" if ti == len(spans) - 1 else "mid", "pos": j, "tok": int(ids[j])})
        samples.append({"id": sid, "ids": ids, "turns": turns})

    def branch_metrics(logits: Any, ids: list[int], pos: int) -> dict[str, float]:
        lp = torch.log_softmax(logits[0, pos - 1].float(), dim=-1)
        p = torch.softmax(logits[0, pos - 1].float(), dim=-1)
        return {
            "nll": float(-lp[int(ids[pos])]),
            "p_answer": float(p[a_ids[0]]),
            "p_tool": float(p[t_ids[0]]),
        }

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16 if args.device.startswith("cuda") else torch.float32,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()
    out: dict[str, Any] = {
        "model_path": args.model_path,
        "attn_impl": str(getattr(model.config, "_attn_implementation", "unknown")),
        "samples": [],
    }

    for s in samples:
        ids = s["ids"]
        L = len(ids)
        start = L // 2
        t = torch.tensor([ids], device=args.device)
        with torch.no_grad():
            logits = model(input_ids=t, use_cache=False).logits
        rec: dict[str, Any] = {"id": s["id"], "len": L, "half": start, "branches": []}
        for br in s["turns"]:
            item = {"kind": br["kind"], "pos": br["pos"], "tok": br["tok"]}
            item.update(branch_metrics(logits, ids, br["pos"]))
            if br["pos"] >= start:
                sub = ids[start:]
                t_sub = torch.tensor([sub], device=args.device)
                pos_global = torch.arange(start, L, device=args.device).unsqueeze(0)
                with torch.no_grad():
                    la = model(input_ids=t_sub, position_ids=pos_global, use_cache=False).logits
                    lb = model(input_ids=t_sub, use_cache=False).logits
                item["suffix_global"] = branch_metrics(la, sub, br["pos"] - start)
                item["suffix_local"] = branch_metrics(lb, sub, br["pos"] - start)
                del la, lb, t_sub
            rec["branches"].append(item)
        out["samples"].append(rec)
        del logits, t
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote SP=2 branch scan report to {out_path}")


if __name__ == "__main__":
    main()

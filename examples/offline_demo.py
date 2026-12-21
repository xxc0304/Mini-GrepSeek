#!/usr/bin/env python3
"""Pure-CPU offline demonstration of Mini-GrepSeek's core post-training utilities.

Demonstrates three components without requiring GPUs, model weights, or APIs:
1. Evidence-gated reward vs. v2d reward on a GRPO group containing a grounded
   target trajectory and an ungrounded guess (showing how evidence gating breaks
   reward ties and prevents ungrounded natural-answer inflation).
2. Multi-stage On-policy RFT hard-filtering funnel and per-qid deduplication.
3. Paired bootstrap significance test (10,000 resamples) on synthetic paired scores.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mini_grepseek.bootstrap import paired_bootstrap_diff
from mini_grepseek.reward import (
    compute_evidence_gated_reward,
    compute_v2d_reward,
    evaluate_group_ranking,
)
from mini_grepseek.rft_filter import filter_rft_trajectories


def demo_evidence_gated_reward() -> None:
    print("=== 1. Evidence-Gated Reward vs. v2d (Offline Group Ranking) ===")
    # Synthetic GRPO group (G=4) illustrating the tie observed in Phase 5b audit:
    # idx 0: grounded + natural + correct (target)
    # idx 1: ungrounded guess + natural + correct (no visible evidence!)
    # idx 2: grounded + natural + correct, but issued duplicate rg query
    # idx 3: wrong answer
    group = [
        {
            "id": "r0_target",
            "f1": 1.0,
            "format_pass": True,
            "natural_final": True,
            "visible_payloads": ["Richard Bong was an American fighter ace with 40 victories."],
            "golden_answers": ["Richard Bong"],
            "commands": ["rg -i 'fighter ace' wiki_corpus.jsonl"],
            "is_target": True,
        },
        {
            "id": "r1_ungrounded_guess",
            "f1": 1.0,
            "format_pass": True,
            "natural_final": True,
            "visible_payloads": ["No matching passages found."],
            "golden_answers": ["Richard Bong"],
            "commands": ["rg -i 'wrong query' wiki_corpus.jsonl"],
            "is_target": False,
        },
        {
            "id": "r2_dup_rg",
            "f1": 1.0,
            "format_pass": True,
            "natural_final": True,
            "visible_payloads": ["Richard Bong was an American fighter ace."],
            "golden_answers": ["Richard Bong"],
            "commands": [
                "rg -i 'fighter ace' wiki_corpus.jsonl",
                "rg -i 'fighter ace' wiki_corpus.jsonl",
            ],
            "is_target": False,
        },
        {
            "id": "r3_wrong",
            "f1": 0.0,
            "format_pass": True,
            "natural_final": True,
            "visible_payloads": ["Unrelated text."],
            "golden_answers": ["Richard Bong"],
            "commands": ["rg -i 'pilot' wiki_corpus.jsonl"],
            "is_target": False,
        },
    ]

    v2d_fn = lambda r: compute_v2d_reward(
        f1=r["f1"], format_pass=r["format_pass"], natural_final=r["natural_final"]
    )
    ev_fn = lambda r: compute_evidence_gated_reward(
        f1=r["f1"],
        format_pass=r["format_pass"],
        natural_final=r["natural_final"],
        visible_payloads=r["visible_payloads"],
        golden_answers=r["golden_answers"],
        commands=r["commands"],
    )["score"]

    for r in group:
        print(f"  {r['id']:22s} | v2d={v2d_fn(r):.3f} | ev_gated={ev_fn(r):.3f} | target={r['is_target']}")

    print("  Ranking under v2d      :", evaluate_group_ranking([group], v2d_fn))
    print("  Ranking under ev_gated :", evaluate_group_ranking([group], ev_fn))
    print()


def demo_rft_funnel() -> None:
    print("=== 2. On-Policy RFT Hard-Filtering Funnel (Synthetic Sample) ===")
    trajectories = [
        {
            "qid": "q1",
            "golden_answers": ["Vito Corleone"],
            "format_ok": True,
            "natural_final": True,
            "final_answer": "Vito Corleone",
            "commands": ["rg -i 'Godfather' wiki_corpus.jsonl"],
            "n_tokens": 1800,
            "visible_payloads": ["Marlon Brando portrayed Vito Corleone in The Godfather."],
        },
        {
            "qid": "q1",
            "golden_answers": ["Vito Corleone"],
            "format_ok": True,
            "natural_final": True,
            "final_answer": "Vito Corleone",
            "commands": ["rg -i 'Godfather' wiki_corpus.jsonl", "rg -i 'Brando' wiki_corpus.jsonl"],
            "n_tokens": 2400,
            "visible_payloads": ["Vito Corleone is a fictional character."],
        },
        {
            "qid": "q2",
            "golden_answers": ["Paris"],
            "format_ok": True,
            "natural_final": False,  # forced answer-only -> rejected
            "final_answer": "Paris",
            "commands": ["rg -i 'France capital' wiki_corpus.jsonl"],
            "n_tokens": 2100,
            "visible_payloads": ["Paris is the capital of France."],
        },
        {
            "qid": "q3",
            "golden_answers": ["Berlin"],
            "format_ok": True,
            "natural_final": True,
            "final_answer": "Berlin",
            "commands": ["rg -i 'Germany' wiki_corpus.jsonl"],
            "n_tokens": 1500,
            "visible_payloads": ["Germany is in Central Europe."],  # no evidence -> rejected
        },
    ]
    selected, stats = filter_rft_trajectories(trajectories)
    print("  Funnel stats:", json.dumps(stats.to_dict(), ensure_ascii=False))
    print("  Selected qids & token counts:", [(r["qid"], r["n_tokens"]) for r in selected])
    print()


def demo_paired_bootstrap() -> None:
    print("=== 3. Paired Bootstrap Test (10,000 resamples, Synthetic Paired Example) ===")
    # Synthetic example mirroring a +10pp paired gain over 40 questions
    baseline = [1 if i < 12 else 0 for i in range(40)]
    improved = [1 if i < 16 else 0 for i in range(40)]
    res = paired_bootstrap_diff(improved, baseline, n_resamples=10_000, seed=42)
    print("  Result:", json.dumps({k: round(v, 4) for k, v in res.items()}))


if __name__ == "__main__":
    demo_evidence_gated_reward()
    demo_rft_funnel()
    demo_paired_bootstrap()

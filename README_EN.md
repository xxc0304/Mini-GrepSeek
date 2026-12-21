# Mini-GrepSeek

Post-training a multi-turn retrieval agent (**Qwen3.5-4B**) over a 14GB static Wikipedia corpus (`wiki_corpus.jsonl`) with SFT, On-policy RFT, and GRPO, focusing on distributed training stability, evidence-grounded rewards, and SHA-256 locked blind evaluation.

[中文主文档](README.md) | [Methodology (ZH)](docs/methodology.md) | [Experiments (ZH)](docs/experiments.md) | [Reproduction (ZH)](docs/reproduction.md) | [Limitations (ZH)](docs/limitations.md)

---

## Highlights

1. **Root-caused silent `SP=2 + SDPA + GatedDeltaNet` train/eval mismatch**: Under `ULYSSES_SP_SIZE=2` with `sdpa`, `verl` sliced inputs to `[L/2:L)` on Rank 1 without cross-rank `all_to_all` or linear-attention recurrent-state sync. Final-branch `p(<answer>)` collapsed to `2.2%` on full context while reaching `99.99%` on suffix-only context. Switching to `SP=1` restored natural termination on `final_holdout_v2` (N=200) from `0.5%–6.5%` to **58.0%** (format **99.0%**).
2. **Evidence-gated reward & offline ranking verification**: Unified strict visible-context word-boundary evidence checks, removed the natural-answer bonus for ungrounded guesses, and added lightweight duplicate-`rg` penalization with offline zero-inversion group checks.
3. **On-policy RFT + KL-constrained GRPO**: After observing near-zero gain from running GRPO directly on SFT (`53 vs 54` primary hits on `final_holdout_v2`), we self-sampled 500 disjoint questions × 4 seeds (2,000 rollouts), hard-filtered 215 unique clean trajectories, and trained RFT (`1:1` SFT replay) followed by KL-constrained (`low_var_kl=0.01`) evidence-gated GRPO.
4. **Transparent blind evaluation (`final_holdout_v3`, N=200, 10,000× paired bootstrap)**:
   - **On-policy RFT vs SFT**: Evidence-grounded accuracy (`ev+hc`) improved from **28.5% → 38.0%** (**+9.5pp, $p=0.011$**).
   - **RFT + GRPO vs RFT**: Natural termination jumped **50.0% → 65.0%** (+15.0pp), format reached **100%**, and HotpotQA multi-hop `primary_hit` reached **32.0%** (+10.0pp vs SFT, $p=0.035$), while overall `ev+hc` dipped slightly vs RFT (**38.0% → 34.0%**, $p=0.30$) due to earlier stopping on single-hop NQ.

## Quick Start (Pure CPU, Standard Library Only)

```bash
git clone https://github.com/xxc0304/Mini-GrepSeek.git
cd Mini-GrepSeek
PYTHONPATH=src python -m unittest discover -s tests -v
python examples/offline_demo.py
```

## License & Attribution

Original code and documentation are licensed under **Apache-2.0**. Built upon upstream open-source ecosystems including `veRL` (Apache-2.0), `GrepSeek` (Apache-2.0), `Qwen3.5-4B` (Apache-2.0), `vLLM`, and `ripgrep`. Sealed holdout questions, model weights, and third-party source trees are intentionally excluded.

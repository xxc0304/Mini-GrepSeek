#!/usr/bin/env bash
# Parameterized launcher for Qwen3.5-4B GRPO via upstream GrepSeek + veRL + vLLM.
set -euo pipefail

: "${GREPSEEK_REPO:?Set GREPSEEK_REPO to the upstream grepseek repository root}"
: "${GREPSEEK_MODEL_PATH:?Set GREPSEEK_MODEL_PATH to merged SFT/RFT checkpoint}"
: "${GREPSEEK_TRAIN_FILES:?Set GREPSEEK_TRAIN_FILES to RL train JSONL}"
: "${GREPSEEK_VAL_FILES:?Set GREPSEEK_VAL_FILES to RL dev JSONL}"
: "${GREPSEEK_CORPUS_ROOT:?Set GREPSEEK_CORPUS_ROOT to directory holding wiki_corpus.jsonl}"

export NPROC="${NPROC:-2}"
export ULYSSES_SP="${ULYSSES_SP:-1}"
export GREPSEEK_OUTPUT_DIR="${GREPSEEK_OUTPUT_DIR:-./outputs/grpo}"

# Ensure ripgrep (rg) is available on PATH for Ray tool workers
if ! command -v rg >/dev/null 2>&1; then
  echo "ERROR: ripgrep (rg) not found on PATH. Install ripgrep before starting GRPO." >&2
  exit 1
fi

# Do NOT set expandable_segments for vLLM hybrid engine (incompatible with CuMemAllocator)
unset PYTORCH_CUDA_ALLOC_CONF || true

cd "${GREPSEEK_REPO}"
bash rl/run_rl.sh \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.n=4 \
  data.train_batch_size=8 \
  "$@"

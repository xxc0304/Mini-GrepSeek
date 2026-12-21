#!/usr/bin/env bash
# Parameterized launcher for Qwen3.5-4B SFT (SP=1) via upstream GrepSeek + veRL.
# Requires: upstream grepseek repo, vendored verl, Qwen3.5-4B weights, and SFT parquet.
set -euo pipefail

: "${GREPSEEK_REPO:?Set GREPSEEK_REPO to the upstream grepseek repository root}"
: "${GREPSEEK_MODEL_PATH:?Set GREPSEEK_MODEL_PATH to Qwen3.5-4B base directory}"
: "${GREPSEEK_TRAIN_FILES:?Set GREPSEEK_TRAIN_FILES to SFT parquet path}"

export NPROC="${NPROC:-2}"
export ULYSSES_SP_SIZE="${ULYSSES_SP_SIZE:-1}"   # Keep SP=1 with SDPA on Qwen3.5-4B
export ATTN_IMPL="${ATTN_IMPL:-sdpa}"
export USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-true}"
export MAX_LENGTH="${MAX_LENGTH:-8192}"
export TOTAL_STEPS="${TOTAL_STEPS:-150}"
export SAVE_FREQ="${SAVE_FREQ:-50}"
export GREPSEEK_OUTPUT_DIR="${GREPSEEK_OUTPUT_DIR:-./outputs/sft_sp1}"

if [[ "${ULYSSES_SP_SIZE}" != "1" && "${ATTN_IMPL}" == "sdpa" ]]; then
  echo "ERROR: ULYSSES_SP_SIZE=${ULYSSES_SP_SIZE} with ATTN_IMPL=sdpa causes train/eval branch mismatch on Qwen3.5-4B." >&2
  echo "       See docs/engineering-notes/01-sp2-sdpa-gateddeltanet-mismatch.md" >&2
  exit 1
fi

cd "${GREPSEEK_REPO}"
bash sft/run_sft.sh \
  model.partial_pretrain="${GREPSEEK_MODEL_PATH}" \
  model.enable_gradient_checkpointing=true \
  model.enable_activation_offload=false \
  model.lora_rank=16 \
  model.lora_alpha=32 \
  data.train_files="${GREPSEEK_TRAIN_FILES}" \
  data.max_length="${MAX_LENGTH}" \
  data.truncation=error \
  data.train_batch_size=8 \
  data.micro_batch_size_per_gpu=1 \
  ulysses_sequence_parallel_size="${ULYSSES_SP_SIZE}" \
  use_remove_padding="${USE_REMOVE_PADDING}" \
  optim.lr=1e-4 \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.default_local_dir="${GREPSEEK_OUTPUT_DIR}" \
  "$@"

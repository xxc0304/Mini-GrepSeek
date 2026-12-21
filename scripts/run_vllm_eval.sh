#!/usr/bin/env bash
# Parameterized launcher for frozen vLLM multi-turn evaluation (single GPU).
set -euo pipefail

: "${GREPSEEK_REPO:?Set GREPSEEK_REPO to the upstream grepseek repository root}"
: "${GREPSEEK_MODEL_PATH:?Set GREPSEEK_MODEL_PATH to merged checkpoint}"
: "${GREPSEEK_EVAL_FILE:?Set GREPSEEK_EVAL_FILE to evaluation JSONL}"
: "${GREPSEEK_CORPUS_ROOT:?Set GREPSEEK_CORPUS_ROOT to directory holding wiki_corpus.jsonl}"

export SEED="${SEED:-101}"
export RESPONSE_LEN="${RESPONSE_LEN:-3072}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
export FIT_CAP_TOKENS="${FIT_CAP_TOKENS:-768}"
export VAL_BS="${VAL_BS:-2}"
export GPU_MEM="${GPU_MEM:-0.45}"
export VERL_TOOL_CORPUS_ROOT="${GREPSEEK_CORPUS_ROOT}"
export VERL_ANSWER_LOOP=1
export VERL_ANSWER_LOOP_CONSTRAIN=1
export VERL_ANSWER_LOOP_MIN_TOKENS=256

echo "Running frozen vLLM eval: model=${GREPSEEK_MODEL_PATH}, eval=${GREPSEEK_EVAL_FILE}, seed=${SEED}"
cd "${GREPSEEK_REPO}"
python -m verl.trainer.main_generation \
  model.path="${GREPSEEK_MODEL_PATH}" \
  data.path="${GREPSEEK_EVAL_FILE}" \
  rollout.response_length="${RESPONSE_LEN}" \
  rollout.max_model_len="${MAX_MODEL_LEN}" \
  rollout.gpu_memory_utilization="${GPU_MEM}" \
  "$@"

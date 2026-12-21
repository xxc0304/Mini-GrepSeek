# 复现指南（Reproduction Guide）

本文档严格区分 **纯 CPU 离线验证** 与 **多卡 GPU 完整训练/评测** 两类步骤，避免混淆环境需求。

## 1. 纯 CPU 快速验证（无需 GPU、权重或 API）

本仓库的核心算法与统计验证模块（奖励函数、轨迹解析与词边界证据校验、RFT 过滤漏斗、配对 Bootstrap）仅依赖 Python 3.10+ 标准库。

```bash
git clone https://github.com/xxc0304/Mini-GrepSeek.git
cd Mini-GrepSeek

# 运行全部单元测试
PYTHONPATH=src python -m unittest discover -s tests -v

# 运行端到端离线演示（证据门控排序 + RFT 漏斗 + 配对 Bootstrap）
python examples/offline_demo.py
```

## 2. 完整训练与评测环境依赖（需多卡 GPU）

完整训练与推理基于以下上游开源组件（本仓库不直接拷贝第三方完整源码树）：

| 组件 | 许可证 | 用途 |
|---|---|---|
| `Qwen/Qwen3.5-4B` | Apache-2.0 | 底座模型 |
| [veRL](https://github.com/volcengine/verl) | Apache-2.0 | FSDP SFT 与 GRPO 分布式训练引擎 |
| GrepSeek（上游多轮 `rg` 检索框架） | Apache-2.0 | 多轮 agent loop 与 `wiki_corpus.jsonl` 语料工具 |
| `vLLM` + `Ray` | Apache-2.0 | 异步多轮 rollout 与评测推理引擎 |
| `ripgrep` (`rg`) | MIT / Unlicense | 14GB 静态语料检索工具（必须位于 Ray worker 的 `PATH` 中） |

安装可选 GPU 依赖：

```bash
pip install -e ".[gpu]"
```

配置环境变量（从 `.env.example` 复制后填入本地路径）：

```bash
cp .env.example .env
```

## 3. 数据与语料准备

1. **14GB 维基百科检索语料**（`wiki_corpus.jsonl`）：通过上游 GrepSeek 的 `sft/data_generation/download_corpus.py` 下载并放置于 `${GREPSEEK_CORPUS_ROOT}/wiki_corpus.jsonl`。
2. **SFT 训练集**：过滤长度 `<=8192` token 的多轮检索轨迹 parquet（原实验为 9,984 条）。
3. **RL 题池与评测集**：Natural Questions (NQ) 与 HotpotQA 官方数据按 `qid` 严格隔离切分，确保 `train`、`dev`、`holdout` 之间 `qid` 交集为 0。本仓库不分发封存评测题原文。

## 4. 训练与评测顺序

### 硬件参考（真实实验环境）

- **SFT / RFT / GRPO 训练**：2× NVIDIA L40S 48GB（`SP=1`, `bf16`, `LoRA r=16/alpha=32`, 8192 长度峰值显存约 35.2 GB；SFT 300 步约 2h44m，推荐停在 `step100`）。
- **LoRA 合并、诊断扫描与 vLLM 评测**：单卡 24GB 显存（如 RTX 3090，`gpu_memory_utilization=0.45`, `max_model_len=4096`；200 题单档推理约 32–47 分钟）。

### Step 1：Cold-start SFT（`SP=1`）

```bash
export GREPSEEK_REPO=/path/to/upstream/grepseek
export GREPSEEK_MODEL_PATH=/path/to/Qwen3.5-4B
export GREPSEEK_TRAIN_FILES=/path/to/sft_train_le8192.parquet
bash scripts/run_sft_sp1.sh
```

> **重要**：切勿在 `ATTN_IMPL=sdpa` 下将 `ULYSSES_SP_SIZE` 设为 `2`，否则会触发 Qwen3.5-4B 终答分支失配（见 `docs/engineering-notes/01-sp2-sdpa-gateddeltanet-mismatch.md`）。

### Step 2：LoRA 合并与数值一致性校验

```bash
python -m mini_grepseek.diagnostics.merge_lora \
  --base /path/to/Qwen3.5-4B \
  --adapter ./outputs/sft_sp1 \
  --step 100 \
  --output ./outputs/merged_sft_step100
```

确认输出报告中 `merged_vs_reloaded.max_abs == 0.0` 且 `top1_agree == 1.0`。

### Step 3：On-policy 自采样与 RFT 过滤

使用 `scripts/run_vllm_eval.sh` 在 500 题训练池上以 4 个 seed 采样 2,000 条轨迹，随后调用 `mini_grepseek.rft_filter.filter_rft_trajectories` 过滤出唯一干净轨迹，与原 SFT 数据按 1:1 混合后重跑 Step 1 得到 `merged_rft_step100`。

### Step 4：GRPO 训练（KL 约束 + 证据门控）

```bash
export GREPSEEK_MODEL_PATH=./outputs/merged_rft_step100
export GREPSEEK_TRAIN_FILES=/path/to/rl_train.jsonl
export GREPSEEK_VAL_FILES=/path/to/rl_dev.jsonl
export GREPSEEK_CORPUS_ROOT=/path/to/wiki_18_corpus
bash scripts/run_grpo.sh
```

### Step 5：冻结评测与匿名盲评解盲

```bash
export GREPSEEK_EVAL_FILE=/path/to/your_eval_200.jsonl
bash scripts/run_vllm_eval.sh
```

盲评标签锁定后，通过 `mini_grepseek.bootstrap.unseal_blind_evaluation` 与 `paired_bootstrap_diff` 计算配对置信区间与 p 值。

## 5. 复现 SP=2 分支失配诊断（可选，单卡 GPU）

```bash
python -m mini_grepseek.diagnostics.sp2_branch_scan \
  --base-model /path/to/Qwen3.5-4B \
  --model-path /path/to/sp2_checkpoint \
  --parquet /path/to/sft_train_le8192.parquet \
  --sample-ids nq_train_7364 train_26550 train_13948 train_22439 train_35136 \
  --output ./outputs/sp2_scan.json
```

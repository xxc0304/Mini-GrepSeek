# Mini-GrepSeek

面向 14GB 静态语料多轮检索问答的 **Qwen3.5-4B** 后训练（SFT → On-policy RFT → GRPO）实践、分布式训练异常诊断与双盲评测工具库。

[English README](README_EN.md) | [方法与公式](docs/methodology.md) | [完整实验结果](docs/experiments.md) | [复现指南](docs/reproduction.md) | [局限性分析](docs/limitations.md)

---

## 项目简介

小参数模型（4B）在面对 14GB 维基百科静态语料（`wiki_corpus.jsonl`）进行多轮 `ripgrep` (`rg`) 检索问答时，面临三个核心难题：
1. **分布式长序列训练的静默失配**：在 `veRL + FSDP` 上启用 `Ulysses SP=2 + SDPA` 训练 `Qwen3.5-4B`（含 24 层 `GatedDeltaNet` 线性注意力）时，训练 loss 正常下降，但推理态终答分支几乎完全崩溃。
2. **小批量在线 RL 的稀疏信号与奖励失真**：直接从 SFT 启动小 batch GRPO 时，近半数组内无方差、无证据猜对与有证据答对同分打平，且无 KL 约束下易发生策略漂移与奖励-人工背离。
3. **评测口径混用与统计不可信**：依赖自动 EM/F1 或无词边界子串证据匹配容易掩盖真实能力变化。

本项目在 GrepSeek 与 veRL（Apache-2.0）基础上，系统完成了 **SP=2 跨卡失配源码/数值定位与修复**、**证据门控奖励与离线排序校验**、**On-policy RFT 硬过滤自采样**、**KL 约束 GRPO**，以及两套独立 200 题封存集（`final_holdout_v2` / `final_holdout_v3`）上的 **SHA-256 锁盘匿名盲评与 10,000 次配对 Bootstrap 统计校验**。

---

## 核心工作

1. **定位并实锤 `Qwen3.5-4B` 在 `SP=2 + SDPA` 下的静默 Train/Eval 失配**：通过源码核查与单卡 `full [0:L]` vs `suffix [L/2:L]` 前向/梯度探针，证明 Rank 1 在无 `all_to_all` 且 24 层 `GatedDeltaNet` 零状态截断下监督终答分支（suffix `p(answer)=99.99%` vs full `2.2%`）。切回 `SP=1` 重训后，`final_holdout_v2` 自然终答率由 `0.5%–6.5%` 升至 **58.0%**，格式通过率 **99.0%**。
2. **消除证据口径假象并构建证据门控奖励**：统一裁剪后可见上下文 + 词边界匹配口径，纠正旧子串匹配造成的假提升；设计取消无证据自然终答加成并抑制重复 `rg` 的证据门控奖励及离线组内排序校验工具。
3. **针对直接 GRPO 零增益的负结果引入 On-policy RFT**：在 500 题零重叠题池上 4-seed 自采样 2,000 条轨迹，经 6 级硬过滤与去重筛选出 **215 条**高质量轨迹并与原 SFT 1:1 混合。在 `final_holdout_v3`（N=200）匿名盲评中，RFT 将「有证据正确率（`ev+hc`）」从 SFT 基线的 **28.5% 提至 38.0%（+9.5pp, $p=0.011$）**。
4. **诚实剖析 RFT 之上叠加 GRPO 的真实增量与代价**：在 RFT 上叠加 KL 约束 + 证据门控 GRPO 后，模型自然终答率大幅提升至 **65.0%**（+15.0pp vs RFT）、格式 **100%**、HotpotQA 多跳 `primary_hit` 达 **32.0%**（+10.0pp vs SFT, $p=0.035$）；但同口径下含强制作答的总体 `ev+hc` 相对 RFT 回落 4.0pp（38.0% → 34.0%, $p=0.30$），主要源于单跳 NQ 过早收口。

---

## 方法与架构

```mermaid
flowchart TB
    subgraph S1["Stage 1: Cold-start SFT & SP=2 Diagnosis"]
        Base["Qwen3.5-4B Base"] --> SFT["FSDP SFT (SP=1, 8192, LoRA r16/a32)"]
        Diag["sp2_branch_scan / sp2_grad_check"] -.->|"fixes SP=2+SDPA mismatch"| SFT
    end

    subgraph S2["Stage 2: On-policy RFT"]
        SFT --> Sample["4-seed Self-Sampling (500 qids -> 2,000 rollouts)"]
        Sample --> Funnel["6-Stage Hard Filter (format, natural, EM=1, no dup rg, wb evidence)"]
        Funnel --> Mix["215 Clean Trajectories + 1:1 SFT Replay -> RFT step100"]
    end

    subgraph S3["Stage 3: KL-Constrained Evidence-Gated GRPO"]
        Mix --> GRPO["veRL + vLLM GRPO (batch=8, G=4, low_var_kl=0.01)"]
        Rew["Evidence-Gated Reward + Offline Ranking Audit"] --> GRPO
    end

    subgraph S4["Stage 4: Frozen Blind Evaluation"]
        GRPO --> Eval["vLLM Rollout (final_holdout_v3, N=200)"]
        Mix --> Eval
        SFT --> Eval
        Eval --> Blind["SHA-256 Locked Blind Judging + 10,000x Paired Bootstrap"]
    end
```

---

## 主要实验结果

以下数据均来自本地原始评测记录与锁盘解盲复算（详见 [docs/experiments.md](docs/experiments.md)），严格区分两套独立的 200 题封存评测集。

### 1. 封存集一：`final_holdout_v2`（N=200：120 NQ + 80 HotpotQA，验证 SP=1 修复与直接 GRPO）

| 模型 | 阶段 | 自然终答 | 格式通过率 | 自动 `v2d` | 严格证据 | 盲评 `primary_hit` (主对照) |
|---|---|---:|---:|---:|---:|---:|
| `M_base` | 原始底座 (`Qwen3.5-4B`) | 1/200 (0.5%) | 149/200 (74.5%) | .1760 | 56 | — |
| `M_sp2_s300` | 历史故障参照 (`SP=2 + SDPA`) | 13/200 (6.5%) | 164/200 (82.0%) | .2424 | 58 | — |
| `M_sp1_s100` | SFT (`SP=1 step100`) | **116/200 (58.0%)** | 198/200 (99.0%) | .3537 | **73** | 54 |
| `M_grpo_s50` | SFT 直接 GRPO（无 RFT，50 步） | 98/200 (49.0%) | **200/200 (100%)** | .3599 | 66 | 53 |

> 结论：`SP=1` 彻底修复了终答崩溃；但直接从 SFT 启动小批量 GRPO 在盲评主指标上几乎零增益（54 vs 53），促成 On-policy RFT 阶段。

### 2. 封存集二：`final_holdout_v3`（全新 200 题：100 NQ + 100 HotpotQA，匿名盲评解盲 + 10,000 次配对 Bootstrap）

| 模型 | 阶段 | 格式 | 自然终答 | 人工正确 | **`ev+hc`（有证据正确）** | **`primary_hit`（有证据自然答对）** | HotpotQA `primary_hit` |
|---|---|---:|---:|---:|---:|---:|---:|
| `M_sp1_s100` | SFT 基线 | 99.0% | 45.5% (91) | 33.0% (66) | 28.5% (57) | 23.5% (47) | 22.0% (22/100) |
| **`M_rft_s100`** | On-policy RFT | 99.5% | 50.0% (100) | **42.5% (85)** | **38.0% (76)** (+9.5pp, $p=0.011$) | 29.5% (59) (+6.0pp, $p=0.092$) | 29.0% (29/100) |
| **`M_grpo_v5_s40`** | RFT + GRPO | **100%** | **65.0% (130)** | 37.5% (75) | 34.0% (68) (-4.0pp vs RFT, $p=0.30$) | **30.0% (60)** (+6.5pp vs SFT, $p=0.055$) | **32.0% (32/100)** (+10.0pp vs SFT, $p=0.035$) |

---

## 快速开始

### 纯 CPU 离线验证（无需 GPU、权重或 API）

本仓库的核心模块（奖励、评分、词边界证据校验、RFT 过滤漏斗、配对 Bootstrap）仅依赖 Python 3.10+ 标准库：

```bash
git clone https://github.com/xxc0304/Mini-GrepSeek.git
cd Mini-GrepSeek

# 1. 运行全部单元测试
PYTHONPATH=src python -m unittest discover -s tests -v

# 2. 运行端到端离线演示（合成样例展示证据门控排序、RFT 漏斗与配对 Bootstrap）
python examples/offline_demo.py
```

### 完整多卡训练与评测（需 GPU 与上游依赖）

完整训练需 2× 48GB GPU（实测 L40S）、单卡 24GB GPU 评测（实测 RTX 3090）、`Qwen3.5-4B` 权重、14GB `wiki_corpus.jsonl` 及上游 `GrepSeek` / `veRL` / `vLLM`。详细步骤见 [docs/reproduction.md](docs/reproduction.md)。

---

## 工程复盘文档（Engineering Notes）

- [01 · Qwen3.5-4B 在 SP=2 + SDPA 下的静默训练/推理失配](docs/engineering-notes/01-sp2-sdpa-gateddeltanet-mismatch.md)
- [02 · 证据口径假象与证据门控奖励设计](docs/engineering-notes/02-evidence-gated-reward-and-ranking.md)
- [03 · 小 Batch GRPO 的零方差、策略漂移与 KL 稳定性](docs/engineering-notes/03-grpo-variance-and-kl-stability.md)
- [04 · 为什么引入 On-policy RFT，以及 RFT 与 GRPO 的真实增量对比](docs/engineering-notes/04-on-policy-rft-vs-grpo.md)

---

## 局限性与未来工作

简要总结（详见 [docs/limitations.md](docs/limitations.md)）：
- **GRPO 相对 RFT 的增量边界**：小 batch（`8×G4`）下 GRPO 大幅提升了自然收口率与多跳表现，但在单跳 NQ 上存在过早收口代价，总体 `ev+hc` 未超过 RFT。
- **规则证据门控的盲区**：词边界匹配无法覆盖所有语义别名（如 `6` vs `six`）与跨句推导型 yes/no 证据。
- **统计功效与泛化边界**：N=200 单 seed 评测对 <5pp 差异功效有限；实验限于静态 14GB 文本语料 + `rg` 检索。
- **`SP=1` 仅为规避方案**：尚未在 `Qwen3_5GatedDeltaNet` 上实现跨 rank recurrent state 传递。

---

## 致谢与许可证

- 本项目原创代码与文档采用 **Apache-2.0** 许可证（见 [LICENSE](LICENSE)）。
- 本项目基于并致谢开源框架 [veRL](https://github.com/volcengine/verl)（Apache-2.0）、GrepSeek 检索范式（Apache-2.0）、`Qwen3.5-4B`（Apache-2.0）、`vLLM`、`ripgrep`，以及 Natural Questions 与 HotpotQA 数据集。
- 为保护封存评测集与遵守再分发规范，本仓库不包含原始封存测试题答案、模型权重及第三方完整源码树。

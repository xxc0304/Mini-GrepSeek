# 方法与训练路线（Methodology）

本文档说明 Mini-GrepSeek 面向 14GB 静态语料（`wiki_corpus.jsonl`）多轮检索问答的完整后训练链路、奖励公式与评估协议。

## 1. 整体训练链路

```mermaid
flowchart LR
    A["Qwen3.5-4B Base"] --> B["Cold-start SFT (SP=1, 2x L40S, step100)"]
    B --> C["On-policy Self-Sampling (500 qids x 4 seeds = 2,000 rollouts)"]
    C --> D["Hard Quality Funnel (format, natural, EM=1, no dup rg, visible evidence)"]
    D --> E["215 Unique Clean Trajectories + 1:1 SFT Replay"]
    E --> F["On-policy RFT (step100)"]
    F --> G["GRPO (8xG4, low_var_kl=0.01, Evidence-Gated Reward)"]
    G --> H["Frozen Blind Eval (final_holdout_v3, N=200, SHA-256 Lock + Bootstrap)"]
```

各阶段的核心定位：

1. **Cold-start SFT（`SP=1`）**：基于 9,984 条 `<=8192` token 的多轮检索轨迹，在 2× L40S 48GB 上使用 `veRL + FSDP + LoRA (r=16, alpha=32)` 训练。在修复 `SP=2 + SDPA` 导致的终答分支失配后（详见 [Engineering Note 01](engineering-notes/01-sp2-sdpa-gateddeltanet-mismatch.md)），模型首次在完整上下文下学会自然收口。在 `dev16` 上 `step100` 达最佳交付点（继续训至 `step200/300` 出现检索/收口退化）。
2. **On-policy RFT**：在 `final_holdout_v2` 上验证直接从 SFT 启动 GRPO 增益有限后，我们在 500 道与开发/留出集零重叠的题池（250 NQ + 250 HotpotQA）上用 `SP=1 step100` 做 4-seed 自采样（共 2,000 条轨迹），经六级硬过滤漏斗与逐题去重得到 **215 条唯一高质量轨迹**，与原 SFT 轨迹按 1:1 回放混合训练 RFT。
3. **KL 约束 + 证据门控 GRPO**：在 RFT 模型上叠加 `veRL + vLLM` 分布式 GRPO（`batch=8, G=4, low_var_kl=0.01`），采用离线排序验证过的证据门控奖励，防止小批量无 KL 条件下的策略漂移、无证据猜对与重复 `rg` 死循环。

## 2. 奖励函数设计

### 2.1 冻结自动评分基线（`v2d`）

在评测和早期 GRPO 对照中使用的冻结自动奖励 `v2d` 定义为：

$$
R_{\text{v2d}}(\tau) =
\begin{cases}
0, & \text{if } \neg \text{FormatPass}(\tau) \text{ or } \text{F1}(\tau) < 0.5 \\
\text{F1}(\tau) \cdot \big(1 + 0.1 \cdot \mathbb{I}[\text{NaturalFinal}(\tau)]\big), & \text{otherwise}
\end{cases}
$$

其中：
- `FormatPass` 由严格状态机检查 `<think>/<reason>`、`<tool_call>`、`<tool_response>` 与闭合 `<answer>...</answer>` 的嵌套合法性（实现见 [`is_valid_sequence`](../src/mini_grepseek/reward.py)），并仅在模型生成段（`model_text`）中抽取答案，防止 harness 提示词或工具返回内容泄漏到答案抽取边界。
- `NaturalFinal` 表示模型在搜索循环中主动输出 `<answer>` 收口，而非触及上下文/轮数上限后由 answer-only 强制作答兜底。

### 2.2 证据门控奖励（Evidence-Gated Reward）

Phase 5b 对 30 个 GRPO 方差组的抽审暴露出 `v2d` 的两类核心缺陷：
1. **无证据猜对与有证据自然答对同分打平**：只要 `F1=1.0` 且自然终答，即使裁剪后进入上下文的工具返回中根本没有证据，也拿满分 `1.1`（典型如 yes/no 题与参数记忆猜对）。
2. **重复检索未被抑制**：小批量 GRPO 中策略容易在同一条 `rg` 查询上反复循环。

因此我们设计了证据门控奖励（实现见 [`compute_evidence_gated_reward`](../src/mini_grepseek/reward.py)）：

$$
R_{\text{ev}}(\tau) =
\begin{cases}
0, & \text{if } \neg \text{FormatPass}(\tau) \text{ or } \text{F1}(\tau) < 0.5 \\
\max\Big(0,\; \text{F1}(\tau) \cdot \big(1 + 0.1 \cdot \mathbb{I}[\text{NaturalFinal}(\tau) \land \text{HasEvidence}(\tau)]\big) - \lambda_{\text{dup}} \cdot \mathbb{I}[\text{DupRg}(\tau)]\Big), & \text{otherwise}
\end{cases}
$$

其中：
- $\text{HasEvidence}(\tau)$ 要求标准答案以**词边界正则** `(?<!\w)gold(?!\w)` 出现在**裁剪后实际进入模型上下文**的工具返回文本中，杜绝无词边界子串匹配对 `"no"`、`"6"` 等短答案的误命中。
- $\lambda_{\text{dup}} = 0.05$ 对同一轨迹中出现归一化后完全相同的重复 `rg` 命令施加轻量惩罚。
- 离线验证工具 [`evaluate_group_ranking`](../src/mini_grepseek/reward.py) 用于在上线训练前核验 GRPO 组内排序，确保目标轨迹（有证据 + 自然终答 + 正确）严格高于无证据猜对或重复检索轨迹。

## 3. On-policy RFT 硬过滤漏斗

实现见 [`filter_rft_trajectories`](../src/mini_grepseek/rft_filter.py)。对 500 题 × 4 seed（2,000 条）自采样轨迹依次执行 6 级硬门控：

1. `format_ok`：标签嵌套与闭合完全合规；
2. `natural_final`：排除 answer-only 强制作答；
3. `EM == 1`：归一化精确匹配；
4. `no_duplicate_rg`：无重复检索命令；
5. `n_tokens <= 8192`：不超训练长度上限；
6. `evidence_passed`：非 yes/no 题必须通过裁剪后可见上下文词边界证据校验（yes/no 题单独标记并放行）。

对同一 `qid` 保留多条轨迹时，按总 token 数最少（次序按检索步数最少）去重，得到每题唯一干净轨迹。

## 4. 匿名盲评与配对 Bootstrap 协议

为避免自动指标（EM 别名误杀、yes/no 无证据满分）误导模型选择，终局评测采用**双阶段冻结协议**：

1. **先锁协议与哈希**：评测前固化评测集、模型分片、语料与评分脚本的 SHA-256。
2. **匿名盲评包**：剔除模型名、奖励分与路径，仅保留 `blind_id, qid, question, golden_answers, in_context_tool_payloads, final_answer, term_type, natural_final`，并将 `blind_key` 单独封存。
3. **判分与锁盘解盲**：在看不到模型身份的前提下逐条判定 `human_correct` 与 `sufficient_evidence`，组合得到主指标 `primary_hit = human_correct AND sufficient_evidence AND natural_final`；锁定标签文件哈希后再解盲。
4. **配对 Bootstrap**：以 `qid` 为统计单位做 10,000 次有放回重采样（实现见 [`paired_bootstrap_diff`](../src/mini_grepseek/bootstrap.py)），报告均值差、95% 百分位置信区间与双侧 p 值。

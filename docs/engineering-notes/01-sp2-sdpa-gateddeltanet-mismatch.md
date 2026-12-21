# Engineering Note 01：Qwen3.5-4B 在 SP=2 + SDPA 下的静默训练/推理失配

## 1. 背景

在 2× L40S 48GB 上对 `Qwen3.5-4B` 进行 8192 长度多轮检索 SFT 时，为了降低单卡激活显存，沿用了 `veRL` 的 Ulysses Sequence Parallel（`ULYSSES_SP_SIZE=2`）与 PyTorch `sdpa` 注意力实现。训练 loss 正常下降、无任何报错或 NaN。

## 2. 实际现象

训练越久，模型在推理态的自主收口能力反而单调崩溃：
- 在 5 条训练集内 litmus 样本的终答分支位（`</think>\n\n` 后紧跟 `<answer>` 还是 `<tool_call>`），完整上下文下 `p(<answer>)` 从 `step60` 的 `99.1%` 跌至 `step100` 的 `6.6%`、`step200` 的 `2.2%`、`step300` 的 `2.2%`。
- 在 `final_holdout_v2`（200 题）上，`SP=2 step300` 自然终答仅 **13/200（6.5%）**，且出现 **36 条 answer-only 缺闭合**，其余几乎全部持续输出 `<tool_call>` 直至触及预算上限。

## 3. 排查过程

1. **排除数据与 loss 掩码问题**：在 `verl/workers/utils/losses.py` 中核查 `loss_mask_flatten = torch.roll(loss_mask, -1)` 与 `gather_outputs_and_unpad(log_probs)`，确认终答分支 token（`<` = 27）的 `loss_mask=1` 且移位对齐。
2. **源码逐层核查 Ulysses SP 路径**：
   - `verl/models/transformers/monkey_patch.py`（`patch_vlm_for_ulysses_input_slicing`）在 TextModel 入口将 `inputs_embeds` 按 `L/2` 切分，Rank 0 拿 `[0:L/2)`，Rank 1 拿 `[L/2:L)`。
   - `verl` 实现跨卡 `all_to_all` 的 `_ulysses_flash_attention_forward` 仅挂在 `flash_attention` 分派路径；而 `attn_implementation="sdpa"` 走 `sdpa_attention_forward`，**全程没有任何跨卡 `all_to_all` 通信**。
   - `Qwen3.5-4B` 包含 24 层线性注意力 `Qwen3_5GatedDeltaNet`（`modeling_qwen3_5.py`），其 `chunk_gated_delta_rule(..., initial_state=None)` 同样没有任何 SP 跨卡状态传递补丁——Rank 1 的 24 层线性注意力全部从零状态开始处理 `[L/2:L)`。
3. **单卡数值实锤**（工具见 [`sp2_branch_scan.py`](../../src/mini_grepseek/diagnostics/sp2_branch_scan.py) 与 [`sp2_grad_check.py`](../../src/mini_grepseek/diagnostics/sp2_grad_check.py)）：
   - 在单卡上分别向 `SP=2 v2b step300` 喂入完整上下文 `[0:L]` 与后半段上下文 `[L/2:L]`（模拟无通信 Rank 1）。

## 4. 原因分析

| 上下文（`v2b step300`, 5 条 litmus） | `p(<answer>)` | Branch NLL | `nq_train_7364` `lm_head` grad norm |
|---|---:|---:|---:|
| 完整上下文 `[0:L]`（推理态） | **0.46%–4.21%**（均值 2.2%） | 3.17–5.38 | **276.0**（CE = 3.168） |
| 后半段 `[L/2:L]`（训练态 Rank 1） | **99.99%（5/5）** | **≈0.0001** | **0.0062**（CE = 2.4e-5） |

机制完全闭环：
- **Rank 0** 始终看到真实前缀并监督中间轮，学到「存在前文/检索语境 → 输出 `<tool_call>`」；
- **Rank 1** 只看到截断的后半段 `[L/2:L)` 并监督终答轮，学到「无前文/零线性状态 → 输出 `<answer>`」；
- 推理时完整上下文同时包含前缀信号，训练越久前缀偏置越强，终答分支彻底被推向 `<tool_call>`。

## 5. 解决思路

采用最小、最确定的规避方案：保持 FSDP 2 卡数据并行，将 `ULYSSES_SP_SIZE` 从 `2` 改为 `1`（`ATTN_IMPL=sdpa`, `use_remove_padding=true`），并在开训前执行三项门禁校验（trainer 前向 vs HF 参考 CE 差 0.41%、DP=2 全局 token 归约对齐、8192 满长峰值显存 35.21 GB）。

## 6. 实验验证

仅将 `SP=2` 改为 `SP=1` 重训同一 9,984 条原始 SFT 数据后：
- 5 条 litmus 完整上下文 `p(<answer>)` 从 `2.2%` 恢复至 **100.0%（min 1.0）**，`final NLL` 从 `0.54` 降至 `0.3146`；
- `dev16` 自然终答从 `0/16` 升至 **11/16**，`v2d` 从 `0.0938` 升至 **0.4163**；
- `final_holdout_v2`（200 题）自然终答从 `0.5%–6.5%` 跃升至 **58.0%（116/200）**，格式通过率达 **99.0%（198/200）**。

## 7. 剩余问题

`SP=1` 是显存可承受范围内的工程规避，而非为 `Qwen3_5GatedDeltaNet` 补齐 SP 通信。若未来扩展至 16k+ 序列或更大模型，需要同时启用 `flash_attention_2` 并为 `GatedDeltaNet` 实现跨 rank 的 recurrent state 传递。

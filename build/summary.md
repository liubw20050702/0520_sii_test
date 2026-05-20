# 个人成果贡献总结

本阶段围绕 Qwen3-VL 在符号回归任务上的 SFT、RLHF/RLVR、在线评测和 checkpoint 转换，完成了一套从问题定位到实验验证、脚本落地和结果分析的完整工作。核心贡献不是单个分数提升，而是把“模型为什么低分、为什么训练无效、为什么评测慢、数据和 prompt 应该如何对齐”这些关键问题逐步拆清楚，并沉淀为可继续迭代的工程流程。

## 1. 明确了任务核心矛盾

最初实验中，模型在 SFT 和 GRPO 后经常出现分数下降、`null` 比例高、`truncated` 比例高的问题。通过对训练数据、eval prompt、tool-call 模板和模型输出日志的系统分析，明确了当前任务的核心矛盾：

- 不是模型完全不会做符号回归；
- 不是简单增加 CoT 就能提升；
- 真正瓶颈是模型最后一步经常不能稳定输出可解析的 `submit_expression` tool call；
- Thinking 模型容易把大量 token 花在推理过程上，最后在产生合法 tool call 前被截断。

因此，将优化目标从“让模型写更长的推理”调整为“保留 Thinking，同时保证最后一跳必须可解析”。这个判断成为后续所有数据、prompt、reward 和训练脚本调整的基础。

## 2. 完成了数据和 Prompt 对齐分析

系统比较了多类数据和 prompt：

- `data_indomain_cot/sft_train.jsonl`
- `ind_v3/sft_rl/rl_train.jsonl`
- `ind_v5/sft_rl/rl_train.jsonl`
- 工业级 `<think>...</think><answer>...</answer>` 样例
- `Qwen3-VL-8B-Instruct/prompt.txt`
- `Qwen3-VL-8B-Thinking/prompt_v5_minimal.txt`

主要结论：

- 数据是否带 CoT 不是最关键因素；
- assistant 的最终监督目标必须是合法 `submit_expression` tool call；
- eval 使用的 prompt 必须和训练阶段输入风格一致；
- 当前 v5 minimal prompt 更符合“Thinking + tool call”目标。

这部分工作明确了后续训练数据应如何构造：保留必要输入信息，但 assistant 目标需要以工具调用为最终落点。

## 3. 完成了多轮 SFT 实验分析

围绕 Qwen3-VL-8B-Instruct 和 Qwen3-VL-8B-Thinking，分析并调整了多组 SFT 实验：

- 100 step SFT
- 20 step SFT
- 300 step SFT
- 不同 global batch size 设置
- cot 数据和非 cot 数据对比
- 不同 prompt 对齐方案

关键发现：

- 使用 cot 数据直接 SFT 并不必然提升 eval；
- 如果 assistant 目标不是严格 tool call，模型会更倾向于生成长推理文本，但不一定能被评测解析；
- 20 step 也可能快速破坏格式；
- 100/300 step 只有在目标格式正确时才有意义。

这部分贡献在于避免继续盲目扩大 SFT 步数，而是把问题重新定位到目标格式和训练评估一致性上。

## 4. 完成了 GRPO / DAPO / GSPO / OPD 方案探索

围绕 RL 训练路径，设计和分析了多种实验方案。

### GRPO

完成了多轮 GRPO 设置与日志分析：

- 4 step / 20 step / 100 step 配置讨论和脚本调整；
- 从已有 checkpoint 续训；
- 修改 KL 系数；
- 修改 rollout batch size、global batch size、`n_samples_per_prompt`；
- 分析 `zero_std/count_0.0`、`pg_loss`、`kl_loss`、`truncated_ratio` 等指标。

核心判断：

- 原始 GRPO 很容易因为组内 reward 无方差而训练信号极弱；
- 如果 reward 大多为 0，训练主要变成 KL 约束；
- 需要更密集的格式奖励和准确率奖励。

### DAPO / GSPO

讨论并落地过 DAPO/GSPO 方向：

- format reward 和 accuracy reward 组合；
- truncated 样本置 0 或大幅扣分；
- 尝试提高 `n_samples_per_prompt`；
- 减小 rollout 长度；
- 加 stop token。

主要收获：

- 仅靠算法切换不够；
- reward 必须能区分半正确格式和完全不可解析输出；
- 过长 Thinking 仍然是主要吞吐和有效信号瓶颈。

### OPD

探索了 Thinking 蒸馏 Thinking 的 OPD 思路：

- student 使用 Qwen3-VL-8B-Thinking；
- teacher 讨论过原始 8B Thinking 和 30B A3B Thinking FP8；
- 分析了 teacher/student GPU 分配；
- 识别出 OPD 也需要控制长输出和格式对齐。

这部分贡献在于验证了 RL/蒸馏方向的可行性边界，并明确下一步不应只换算法，而应先解决 reward 和输出终止。

## 5. 设计并实现了更适配任务的 Reward

在 `symreg/reward.py` 中沉淀了更适合当前任务的 reward 逻辑，包括：

- `score_format`
- `score_format_acc`
- `score_format_acc_dapo`
- `score_strict_format_shaped`
- `symreg_strict_format_shaped_rm`

新的 reward 设计包含：

- 格式分层奖励；
- 合法 tool call 奖励；
- 表达式可 eval 奖励；
- R2 dense shaping；
- `R2 >= 0.99` 的准确率奖励；
- 长度惩罚；
- truncated 样本奖励乘 `0.2`。

这个 reward 的价值在于，它不再只给“全对/全错”的稀疏信号，而是能区分：

- 完全没有 expression；
- 有 JSON fallback 但不是合法 tool call；
- 有 `<tool_call>` 但字段不规范；
- 合法 `submit_expression` 但表达式不可 eval；
- 合法 tool call 且表达式正确。

这让 GRPO/DAPO 更可能获得有效梯度，而不是长期停留在 reward 全 0 或无方差状态。

## 6. 完成了训练脚本工程化调整

围绕 `symreg_experiments/scripts`，完成了多项脚本调整和实验配置沉淀：

- `run_gpu_rl_grpo_eval20_mix.sh`
- `run_gpu_rl_dapo_eval20_mix.sh`
- `run_gpu_rl_gspo_eval20_mix.sh`
- `run_gpu_rl_opd_eval10_thinking.sh`
- `convert_latest_to_hf.sh`
- `convert_all_iters_to_hf.sh`

当前最重要的 GRPO 脚本已经调整为：

- 从 2-step smoke checkpoint 继续训练；
- 使用 `Qwen3-VL-8B-Thinking`；
- 使用 v5 数据；
- 使用 `prompt_v5_minimal.txt`；
- `NUM_ROLLOUT=100`；
- `SAVE_INTERVAL=1`；
- `EVAL_INTERVAL=100`；
- `ROLLOUT_MAX_RESPONSE_LEN=16384`；
- `CUSTOM_RM_PATH=symreg.reward.symreg_strict_format_shaped_rm`。

这让后续可以稳定复现实验，而不是每次手动拼命令。

## 7. 完成了在线评测问题定位

对 2-step GRPO smoke 的在线 eval 做了日志分析，确认：

- eval 不是 1 卡，而是 4 卡 SGLang rollout engine；
- eval 慢的原因是 `eval_max_response_len=16384`；
- 300 条 dev 样本评估耗时约 25 分 55 秒；
- `null_ratio=0.78` 和 `truncated_ratio=0.78` 高度一致；
- 说明大部分失败样本都是长 Thinking 到截断，最后没有输出可解析 tool call。

这个定位非常关键，因为它说明瓶颈不是 GPU 数量，而是输出长度和停止条件。

## 8. 完成了 HF Checkpoint 转换流程

围绕 Megatron checkpoint 到 HF checkpoint 的转换，完成了脚本化处理：

- 使用 `convert_latest_to_hf.sh` 完成单 checkpoint 转换；
- 新增 `convert_all_iters_to_hf.sh`；
- 根据需求将其收窄为只转换 `iter_0000007`；
- 定位并解释了转换慢的原因；
- 定位了 `megatron.bridge` 环境问题。

关键结论：

- 转换慢是正常的，因为 8B 模型需要完整加载 Megatron 分片并重新导出 HF safetensors；
- conda `python3.13` 环境缺少 `megatron.bridge`；
- 可用的 bridge 包位于系统 Python 3.12 环境；
- 转换脚本需要正确设置 `PYTHONPATH` 和 Python 环境。

这部分工作保证了后续训练出的 Megatron checkpoint 能进入标准 HF/vLLM 评测链路。

## 9. 形成的关键实验结果

当前最明确的实验结果：

- 使用 `Qwen3-VL-8B-Thinking + prompt_v5_minimal.txt + 2-step GRPO smoke`，在线 eval 达到 `21.33%`。
- 该结果同时伴随 `78% null` 和 `78% truncated`。
- 说明 base Thinking 模型配合新 prompt 已经具备一定解题能力，但稳定输出格式仍然是主要瓶颈。

因此，这个 21.33% 的意义不是“训练已经成功”，而是证明：

- prompt 方向有效；
- Thinking 模型本身有潜力；
- 下一步应集中解决最后 tool call 和截断问题。

## 10. 个人贡献概括

本阶段个人主要贡献可以概括为五点：

1. 定位了低分核心原因：格式不可解析和长输出截断，而不是单纯模型能力不足。
2. 梳理了 SFT、GRPO、DAPO、GSPO、OPD 多条路线的适用边界。
3. 设计并实现了更符合任务目标的 format + accuracy + length + truncation reward。
4. 完成了可复用训练、续训、评估和 HF 转换脚本。
5. 通过日志和结果分析，明确了下一阶段优化方向：保留 Thinking，但强制最后一跳稳定落到 `submit_expression`。

## 11. 后续建议

后续最应该优先做的事情：

- 降低 eval 和 rollout 的无效长输出；
- 给 eval 也补齐 stop 条件；
- 强化“早输出合法 tool call”的 reward；
- 继续用 v5 minimal prompt 作为主要评估 prompt；
- 对比 `iter_0000007`、`iter_0000020`、`iter_0000100` 等 checkpoint 的 HF eval；
- 检查不同 checkpoint 的 `null_ratio`、`truncated_ratio`、`median_r2`，不要只看 `acc@0.99`。

最终目标应该是把 `21.33%` 中的少量成功样本扩展到更多样本，同时显著降低 `null` 和 `truncated`。

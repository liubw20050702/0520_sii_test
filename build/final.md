# 最终总结

本文档总结这段时间在 `symreg_experiments` 上做过的全部主要实验、数据格式、prompt 对齐、奖励设计、训练脚本调整、HF 转换和已确认的问题。

## 1. 目标

目标不是单纯提升 CoT 质量，而是让 Qwen3-VL 系列模型在符号回归任务上满足以下约束：

1. 保持 Thinking 行为，不要把模型训练成短平快的非思考输出。
2. 最后一跳必须能稳定输出 `submit_expression` 的合法 tool call。
3. 训练数据、训练 prompt、评估 prompt、评估解析器尽量一致。
4. 减少 `null`、`truncated` 和不可解析输出，尤其是 eval 阶段。

最终更接近的目标是 `build/rule.md` 中的要求，也就是“推理轨迹可以保留，但最终结果必须可解析并可评估”。

## 2. 数据与 Prompt 的结论

### 2.1 v3 / v5 / cot 数据的关系

我们反复比对了几类数据：

- `.../data_indomain_cot/sft_train.jsonl`
- `.../0518_dataBuilder_liubw/in_domain/output/ind_v3/sft_rl/rl_train.jsonl`
- `.../0518_dataBuilder_liubw/in_domain/output/ind_v5/sft_rl/rl_train.jsonl`
- 工业级样例数据（例如带 `<think>`、`<answer>` 的格式）

最后的结论是：

- 训练数据本身并不是“是否有 CoT”这么简单。
- 真正关键的是最后一步是否写成了 **可解析的 submit_expression tool call**。
- 如果数据里最后答案只是普通文本，即使前面有很强的推理，也会导致 RL/SFT 的最终输出格式和评测目标不一致。

### 2.2 prompt 对齐

确认过以下 prompt 是当前在线 eval 的核心 prompt：

- `.../0518_test_liubw/models/Qwen3-VL-8B-Thinking/prompt_v5_minimal.txt`

这个 prompt 的关键特点是：

- 模板中直接要求调用 `submit_expression`
- 明确要求只输出 tool call
- `eval_online.py` 会通过 `SYMREG_EVAL_PROMPT_FILE` 读取这个 prompt

日志里也确认过，在线评估渲染出来的 prompt 确实与 `prompt_v5_minimal.txt` 一致。

### 2.3 结论

对于当前任务，最重要的不是“有没有 CoT”，而是：

1. 训练时的输入 prompt 是否和 eval prompt 一致。
2. 训练目标是否把最后答案约束成 `submit_expression`。
3. 数据是否在格式上允许模型学会“最后一跳可解析”。

因此，`prompt_v5_minimal.txt` 是目前最符合当前目标的一版 prompt。

## 3. SFT 实验总结

### 3.1 早期 SFT

最早尝试过用：

- `Qwen3-VL-8B-Instruct`
- `data_indomain_cot/sft_train.jsonl`
- 100 step 左右的 SFT

但效果明显下降。

主要原因不是“训练不动”，而是：

- 数据格式和目标不完全对齐；
- 训练后更容易输出长 CoT，但最后答案仍然不可解析；
- 评测时 `null` 和 `truncated` 比例上升；
- 说明模型学到的是思考表象，不是最后的 tool call 落点。

### 3.2 20 step / 100 step / 300 step 的变化

我们做过多轮长度实验：

- 20 step SFT
- 100 step SFT
- 300 step SFT

观察到：

- 20 step 往往最差，说明很快就把格式带偏。
- 100 step 会稍微有提升，但如果 prompt / data 不严格对齐，容易进一步把 `null` 和 `truncated` 拉高。
- 300 step 在某些设置下会更稳定，但如果目标不对，模型会“更会写推理”，不一定“更会输出合法 tool call”。

### 3.3 关键结论

SFT 阶段最重要的不是把模型训得更会想，而是：

- 让 assistant 目标只保留一个合法 `submit_expression` tool call；
- `content` 置空；
- 最后一跳必须可解析。

这比单纯保留长 CoT 更重要。

## 4. GRPO / DAPO / GSPO / OPD 实验总结

### 4.1 GRPO 的基本情况

我们在 Thinking 模型上做过多轮 GRPO：

- `run_gpu_rl_grpo_eval20_mix.sh`
- 2 step smoke
- 20 step 版本
- 从 iter19 续训版本
- 100 step 计划版本

核心观察：

- 如果 reward 几乎全是 0 或者组内无方差，`pg_loss` 会贴近 0。
- 很多 rollouts 的 `zero_std/count_0.0` 很高，说明 group 内奖励没有足够方差。
- 这样训练主要变成了 KL 正则，而不是有效学习任务。

### 4.2 长输出问题

GRPO 训练和 eval 都遇到了同一个核心问题：

- Thinking 模型很容易把响应写满。
- `rollout_max_response_len` 设成 8192 或 16384 后，很多样本直接跑到上限。
- `truncated_ratio` 很高，`null_ratio` 也高。

典型现象：

- 8192 时，训练/评估更快，但截断严重。
- 16384 时，截断会下降一些，但速度变慢很多。

最后确认：

- 速度变慢不是 1 卡 eval，而是 4 卡在线引擎在跑超长 decode。
- 真正慢的是长尾样本不断生成到最大长度。

### 4.3 DAPO 尝试

我们把 GRPO 思路改成过 DAPO 风格：

- `rollout-batch-size=16`
- `n-samples-per-prompt=4` 或 `8`
- `global-batch-size=64`
- `rollout-max-response-len=4096`
- truncated 直接扣分或置 0
- rollout 加 stop

目的：

- 降低长输出带来的算力浪费；
- 让可解析输出尽快结束；
- 让 truncated 样本不再主导 reward。

但 DAPO 也暴露出新问题：

- rollout 依然可能很慢；
- 如果 stopping 不够干净，依然会在长文本上消耗很多 token；
- 如果奖励密度不足，仍然会出现 group 内无方差。

### 4.4 GSPO 尝试

我们也讨论过 GSPO，核心思路是：

- 用 format reward + acc reward 的组合；
- 尝试把格式与准确性一起作为奖励信号；
- 让模型更容易学到“输出格式正确且表达式正确”。

但最终发现：

- 仅靠 reward 组合不够；
- 只要最终格式不稳，null 和 truncated 依然会很高。

### 4.5 OPD 尝试

也尝试过 OPD 思路，主要是蒸馏 Thinking 模型的行为。

关键实验包括：

- Thinking student
- Thinking teacher
- 以及用 30B teacher 的场景

主要收获：

- Teacher / student 之间需要格式严格对齐；
- teacher 用原始 Thinking 模型更合理，不要用自己训坏的模型；
- OPD 的有效性也依赖长输出控制，不然 teacher 也会被截断拖慢。

### 4.6 最终共识

当前最合理的方向不是继续盲目加大 CoT，而是：

1. 用 GRPO / DAPO 的 reward 只强化“格式正确 + 最终可解析”。
2. 保留 Thinking 轨迹，不强行压掉思考。
3. 让最后 tool call 能稳定落地。

## 5. Reward 设计总结

### 5.1 旧 reward 问题

早期 reward 的问题是：

- 格式奖励太弱；
- 最后答案不可解析时，奖励经常接近 0；
- 组内方差太小；
- truncated 样本没有被足够惩罚。

这导致：

- `train/pg_loss` 很小；
- KL loss 主导训练；
- 模型学不到真正有用的策略。

### 5.2 现有 reward

最终保留/增强了以下 reward 结构：

- `score_format`
- `score_format_acc`
- `score_format_acc_dapo`
- `score_strict_format_shaped`

其中 `score_strict_format_shaped` 的核心是：

- format ladder
- R2 shaping
- exact bonus
- length penalty
- truncated discount

其中实现上已经确认：

- `truncated` 时奖励会乘 `0.2`
- 长度超过阈值后会有轻微惩罚
- 最终 reward 会 clip 到 `[0, 1]`

### 5.3 设计意图

这个 reward 的目标不是压制 Thinking，而是：

- 让模型在保留思考轨迹的同时，
- 更倾向于尽早输出合法 `submit_expression`
- 不要把 budget 全耗在无效 CoT 上

## 6. 训练脚本改动总结

### 6.1 GRPO 2-step smoke

先跑了一个 2-step smoke：

- 模型：`Qwen3-VL-8B-Thinking`
- 数据：`ind_v5/sft_rl/rl_train_slime.jsonl`
- prompt：`prompt_v5_minimal.txt`
- `NUM_ROLLOUT=2`
- `SAVE_INTERVAL=2`
- `EVAL_INTERVAL=2`
- `ROLLOUT_MAX_RESPONSE_LEN=16384`

结果：

- `eval/symreg_dev = 0.21333333333333335`
- `null_ratio = 0.78`
- `truncated_ratio = 0.78`

这说明：

- 少量样本已经能解析并得分；
- 但大部分样本仍然失败。

### 6.2 GRPO resume 100 step

后来把脚本改成从 smoke checkpoint 继续训练：

- `RESUME_FROM=.../rl_grpo_eval2_v5_from_scratch_Qwen3-VL-8B-Thinking`
- `INIT_LOAD=${RESUME_FROM}`
- `NUM_ROLLOUT=100`
- `SAVE_INTERVAL=1`
- `EVAL_INTERVAL=100`
- `SAVE_ROOT=.../rl_grpo_resume100_v5_from_iter1_Qwen3-VL-8B-Thinking`

意图：

- 每一步都存 ckpt；
- 只在第 100 步评估一次；
- 继续从已有 checkpoint 接着训。

### 6.3 当前脚本状态

现在的 `run_gpu_rl_grpo_eval20_mix.sh` 实际上已经不再只是 eval20 smoke，而是变成了：

- 从 2-step smoke 输出目录续训
- 跑 100 rollout step
- 保存间隔 1
- eval 间隔 100

文件里还有一行尾部的 `INPUT_ROOT=... bash ...convert_all_iters_to_hf.sh`，但它位于 `exec bash ...run_gpu_rl.sh` 后面，实际上不可达，属于历史残留。

## 7. 评估结果和速度问题

### 7.1 在线 eval 的结果

在 2-step smoke 之后，在线 eval 的结果是：

- `eval/symreg_dev = 0.21333333333333335`
- `total = 300`
- `null = 234`
- `null_ratio = 0.78`
- `mean_r2 = -6.4209`
- `median_r2 = 1.0`
- `truncated_ratio = 0.78`

含义：

- 少部分样本正确；
- 大多数样本超长并截断；
- 说明 prompt 方向对了，但输出长度和解析稳定性还没解决。

### 7.2 为什么 eval 很慢

确认不是 1 卡 eval，而是：

- 4 卡 SGLang 引擎在线评估
- `eval_max_response_len=16384`
- `n_samples_per_eval_prompt=1`
- Thinking 输出很长
- 大多数样本一直生成到截断

因此 300 条 eval 要花接近 26 分钟。

### 7.3 结论

当前速度瓶颈不是模型初始化，而是：

- 长 decode
- 高 truncation
- 低解析率

## 8. HF 转换

### 8.1 现有转换脚本

先尝试了：

- `.../symreg_experiments/scripts/convert_latest_to_hf.sh`
- `.../symreg_experiments/scripts/convert_all_iters_to_hf.sh`

### 8.2 批量转换脚本

后来创建了批量转换脚本：

- `.../symreg_experiments/scripts/convert_all_iters_to_hf.sh`

默认输出：

- `.../outputs/rl_grpo_resume100_v5_from_iter1_Qwen3-VL-8B-Thinking/hf_iters/...`

### 8.3 环境问题

最初转换失败的原因不是 checkpoint 坏了，而是 Python 环境不对：

- conda 的 `python3.13` 环境缺少 `megatron.bridge`
- 真正可用的是系统环境里带 `megatron.bridge` 的 Python 包

后面确认：

- `megatron.bridge.training.model_load_save` 实际存在于 `/usr/local/lib/python3.12/dist-packages/...`

### 8.4 当前状态

最终把批量转换脚本改成了只转换：

- `iter_0000007`

也就是只把第 7 个迭代 checkpoint 转成 HF。

## 9. 当前关键路径

### 9.1 训练输出

- `.../outputs/rl_grpo_resume100_v5_from_iter1_Qwen3-VL-8B-Thinking`

### 9.2 TensorBoard

- `.../outputs/rl_grpo_resume100_v5_from_iter1_Qwen3-VL-8B-Thinking/tensorboard`

### 9.3 最新 smoke checkpoint

- `.../outputs/rl_grpo_eval2_v5_from_scratch_Qwen3-VL-8B-Thinking/iter_0000001`

### 9.4 当前转换目标

- `.../outputs/rl_grpo_resume100_v5_from_iter1_Qwen3-VL-8B-Thinking/iter_0000007`

## 10. 最终判断

综合所有实验，当前最清楚的结论是：

1. 模型并不是完全不会做题，而是大规模样本会在 Thinking 阶段耗尽长度预算。
2. prompt 已经基本对齐到 eval 目标。
3. 真正的瓶颈在于最后一步 tool call 不稳定、输出过长、truncated 太多。
4. 最有效的优化方向不是继续扩大 CoT，而是：
   - 保留 Thinking
   - 但更强地强化格式和最后可解析性
   - 降低 truncated
   - 缩短无效长输出

换句话说：

- 不是让模型“少想”
- 而是让它“想完之后，最后一步一定落到 `submit_expression`”


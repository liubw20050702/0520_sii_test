# 0520_rej_test — Offline RAFT/RFT framework

verl 主仓库**没有现成的 reward-based 拒绝采样训练循环**：
- `algorithm.filter_groups` 只有 dataclass，没有 trainer 消费
- `algorithm.rollout_correction` 是 IS-based 拒绝，依据是重要性比值，不是 reward

这里搭的是经典 **RAFT (Reward-rAnked Fine-Tuning)** —— 完全离线、字面意义上的拒绝采样：
对当前模型采样 N 条 → reward 打分 → 取 top-K → 喂给 SFT。

```
rl_train.jsonl
   ↓ build_prompts.py
prompts.parquet
   ↓ Stage A: verl.trainer.main_generation_server (vLLM, n=N)
gen.parquet
   ↓ Stage B: reward/score.py + reward/reward_fn.py (STUB)
scored.parquet
   ↓ Stage C: select/topk_to_sft.py
raft_train.parquet
   ↓ Stage D: scripts/run_sft.sh -> 0519_sft_test/run_sft_qwen3vl_8b.sh
checkpoints/
```

## 现状
- 框架完整可执行；
- **`reward/reward_fn.py` 是 stub**，固定 `compute_reward(prompt, response, metadata, tools, ...)` 签名，永远返回 `0.0`，等后续实现；
- 不动 `0519_sft_test/` 任何文件，Stage D 通过环境变量复用其 SFT 脚本。

## 使用

整体跑：
```bash
bash run_pipeline.sh
```

只跑某一段：
```bash
STAGE=A_pre bash run_pipeline.sh   # 只生成 prompts.parquet
STAGE=A     bash run_pipeline.sh   # 跑 vLLM 采样
STAGE=B     bash run_pipeline.sh   # 打分
STAGE=C     bash run_pipeline.sh   # 选 top-K + 转 SFT 格式
STAGE=D     bash run_pipeline.sh   # SFT
```

Smoke 试跑（4 条 prompt × 2 个 sample）：
```bash
MAX_SAMPLES=4 N_SAMPLES=2 RESPONSE_LENGTH=512 STAGE=A_pre bash run_pipeline.sh
MAX_SAMPLES=4 N_SAMPLES=2 RESPONSE_LENGTH=512 STAGE=A     bash run_pipeline.sh
STAGE=B bash run_pipeline.sh
TOP_K=1 STAGE=C bash run_pipeline.sh
```

## 关键依赖

| 用途 | 路径 |
|---|---|
| Stage A 入口 | `verl/trainer/main_generation_server.py` |
| 多模态 chat template | `verl/workers/rollout/schemas.py` |
| SFT 目标 schema | `verl/utils/dataset/multiturn_sft_dataset.py` |
| SFT 启动脚本（被复用） | `0519_sft_test/run_sft_qwen3vl_8b.sh` |
| 模型 | `0518_test_liubw/models/Qwen3-VL-8B-Thinking` |
| RL 原始数据 | `0518_dataBuilder_liubw/.../sft_rl/rl_train.jsonl` |

## 设计要点

- **图像如何进 vLLM？** verl 的 `main_generation_server` 直接把 `prompt` 列里的 OpenAI 格式 messages 转给 vLLM 的 chat completions 接口 —— 我们把每张图编成 `data:image/png;base64,...` URL 塞进 multimodal content block。Stage C 再从 `image_paths` 重新读字节进 SFT parquet。
- **tools 怎么走？** `main_generation_server` 不读 `tools` 列；`tools` 的 JSON schema 当作文本前缀拼进 user turn。模型是 Qwen3-VL-Thinking，训练时见过 `<tool_call>{...}</tool_call>` 输出格式，会自然产出。
- **怎么把模型输出还原成结构化 tool_calls？** Stage C 用正则提 `<tool_call>` 块 → `json.loads` → 构造 OpenAI tool_call dict（`arguments` 强制成字符串，与 `0519_sft_test/data/convert_to_parquet.py` 一致）。解析失败的样本直接丢。
- **SFT schema 完全和 0519_sft_test 一致**，所以可以直接复用其 dataset 加载 + chat template 验证路径。

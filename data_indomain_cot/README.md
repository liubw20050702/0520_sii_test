# data_indomain_cot CoT 增强接口

该接口把当前 SFT 格式的 `sft_train.jsonl` 增强为带 `<think>...</think>` 的 SFT 数据，输出仍符合当前 Slime SFT 训练脚本要求：

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "<think>...</think><tool_call>...</tool_call>"}
  ],
  "images": ["..."],
  "tools": [...],
  "metadata": {...}
}
```

## 输入接口

```bash
bash 26210880/data_indomain_cot/run_local_cot.sh
```

默认使用确定性的本地模板逻辑生成 CoT，不加载模型。该逻辑从表达式、参考点和采样点直接生成四句推理，顺序为：

```text
曲线形状 -> 函数族 -> 截距/极值/参考点 -> 表达式
```

输出仍保留训练要求的：

```text
<think>reasoning text</think><tool_call>...</tool_call>
```

如需让本地模型对确定性草稿做可选润色，可设置 `BACKEND=local_vllm`。模型输出会经过污染词和语言校验；一旦出现元指令、JSON/metadata/draft 泄漏或格式异常，会自动回退到确定性 CoT。输出总长度由 `--max-tokens` 控制。

本地模型默认路径：

```bash
/inspire/qb-ilm2/project/26summer-camp-21/26210880/ours_public/Qwen3.6-35B-A3B-FP8
```

可用环境变量覆盖本地推理配置：

```bash
BACKEND=local_vllm MODEL_PATH=/path/to/Qwen3.6-35B-A3B-FP8 TP_SIZE=4 MAX_MODEL_LEN=32768 MAX_TOKENS=16384 GPU_MEMORY_UTILIZATION=0.7 \
bash 26210880/data_indomain_cot/run_local_cot.sh
```

如果启动时遇到 vLLM 的显存 profiling 断言，可以额外指定固定 KV cache：

```bash
KV_CACHE_MEMORY_BYTES=$((24 * 1024 * 1024 * 1024)) \
BACKEND=local_vllm MODEL_PATH=/path/to/Qwen3.6-35B-A3B-FP8 TP_SIZE=4 \
bash 26210880/data_indomain_cot/run_local_cot.sh
```

`KV_CACHE_MEMORY_BYTES` 是按单卡计算的字节数，设定后 vLLM 会跳过这次 profiling。

入口脚本会优先使用 `public/conda/eval/bin/python`，该环境包含 vLLM/torch/transformers；也可以用 `PYTHON=/path/to/python` 覆盖。

也可以直接调用 Python 接口：

```bash
python 26210880/data_indomain_cot/add_cot_sft.py \
  --input 26210880/0518_dataBuilder_liubw/in_domain/output/ind_v4/sft_rl/sft_train.jsonl \
  --out-dir 26210880/data_indomain_cot \
  --backend template \
  --model-path 26210880/ours_public/Qwen3.6-35B-A3B-FP8 \
  --tensor-parallel-size 4 \
  --max-tokens 16384 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.7
```

输出文件：

- `26210880/data_indomain_cot/sft_train.jsonl`
- `26210880/data_indomain_cot/rl_train.jsonl`
- `26210880/data_indomain_cot/prompt_preview.txt`
- `26210880/data_indomain_cot/cot_generation_config.json`

## 常用参数

- `--input`: 输入的现有 SFT JSONL。
- `--out-dir`: 输出目录，默认 `26210880/data_indomain_cot`。
- `--backend template`: 默认值；不加载模型，用数据驱动逻辑生成干净、稳定、可训练的 CoT。
- `--backend local_vllm`: 调本地 vLLM 加载 Qwen3.6 模型润色 CoT；校验失败会回退到 template。
- `--model-path`: 本地模型目录，默认 `26210880/ours_public/Qwen3.6-35B-A3B-FP8`。
- `--tensor-parallel-size`: vLLM tensor parallel size，默认 `8`。
- `--enforce-eager`: 传给 vLLM 的 eager 模式开关。
- `--max-model-len`: vLLM 最大上下文长度，默认 `32768`，与 `eval.py` 对齐。
- `--max-tokens`: local_vllM 完整输出最大 token 数，默认 `16384`，与 `eval.py` 的 `MAX_NEW_TOKENS` 对齐。
- `--gpu-memory-utilization`: vLLM 可用显存比例，默认 `0.7`，共享机器上可继续调低。
- `--limit N`: 只处理前 N 条。
- `--sleep`: 每条样本生成后的等待秒数。

格式检查：

```bash
LIMIT=1 bash 26210880/data_indomain_cot/run_local_cot.sh --dry-run
```

## 训练使用

生成后可直接把训练脚本的数据路径指向：

```bash
DATA_PATH=/inspire/qb-ilm2/project/26summer-camp-21/26210880/data_indomain_cot/sft_train.jsonl \
bash 26210880/symreg_experiments/scripts/run_gpu_sft.sh
```

# out_of_domain OOD 数据接口

该目录用于构造 symbolic-regression 的 out-of-domain 数据，并把
`samples.jsonl` 转成当前 Slime SFT/RL 训练脚本可直接读取的格式。

SFT 输出格式：

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "", "tool_calls": [...]}
  ],
  "images": ["..."],
  "tools": [...],
  "metadata": {...}
}
```

RL 输出格式和 SFT 相同，但 `messages` 只保留 user prompt，不包含标准答案
tool call。

## 输入接口

完整生成 OOD 样本、图片和 SFT/RL 数据：

```bash
python 26210880/out_of_domain/generate_ood.py \
  --n 5000 \
  --seed 20260519 \
  --out 26210880/out_of_domain/output/ood_v2
```

如果已经有 `output/ood_v2/samples.jsonl` 和 `images/`，只想根据现有
`prompt.txt` 重新生成 SFT/RL JSONL，运行：

```bash
bash 26210880/out_of_domain/run_build_ood_v2_sft_rl.sh
```

可用环境变量覆盖路径：

```bash
ROOT_DIR=/inspire/qb-ilm2/project/26summer-camp-21 \
OOD_VERSION=ood_v2 \
SAMPLES=/inspire/qb-ilm2/project/26summer-camp-21/26210880/out_of_domain/output/ood_v2/samples.jsonl \
PROMPT=/inspire/qb-ilm2/project/26summer-camp-21/26210880/out_of_domain/output/ood_v2/sft_rl/prompt.txt \
OUT_DIR=/inspire/qb-ilm2/project/26summer-camp-21/26210880/out_of_domain/output/ood_v2/sft_rl \
bash 26210880/out_of_domain/run_build_ood_v2_sft_rl.sh
```

也可以直接调用 Python 接口：

```bash
python 26210880/out_of_domain/build_sft_rl_from_prompt.py \
  --samples 26210880/out_of_domain/output/ood_v2/samples.jsonl \
  --prompt 26210880/out_of_domain/output/ood_v2/sft_rl/prompt.txt \
  --out-dir 26210880/out_of_domain/output/ood_v2/sft_rl
```

## prompt 模板

固定 prompt 模板文件：

```text
26210880/out_of_domain/output/ood_v2/sft_rl/prompt.txt
```

该模板目前支持两个占位符：

- `{function_hints}`: 由每条 sample 的 `function_hints` 渲染，例如 `np.sin, np.sqrt`。
- `{reference_points}`: 由每条 sample 的 `data_points_text` 渲染成四位小数参考点。

更多说明见：

```text
26210880/out_of_domain/output/ood_v2/sft_rl/PROMPT.md
```

## 输出文件

完整 OOD 数据输出：

- `26210880/out_of_domain/output/ood_v2/samples.jsonl`
- `26210880/out_of_domain/output/ood_v2/images/`
- `26210880/out_of_domain/output/ood_v2/manifest.json`

训练数据输出：

- `26210880/out_of_domain/output/ood_v2/sft_rl/sft_train.jsonl`
- `26210880/out_of_domain/output/ood_v2/sft_rl/rl_train.jsonl`
- `26210880/out_of_domain/output/ood_v2/sft_rl/prompt.txt`
- `26210880/out_of_domain/output/ood_v2/sft_rl/prompt_preview.txt`

`prompt_preview.txt` 是第一条样本按 `prompt.txt` 渲染后的结果，用于快速检查
模板效果；它不是训练数据的模板源。

## 常用参数

`generate_ood.py`:

- `--n`: 生成总样本数，默认 `300`。
- `--counts`: 按难度指定数量，例如 `easy=1000,medium=1000,hard=1000,expert=1000,extreme=1000`。
- `--seed`: 随机种子，默认 `20260519`。
- `--out`: 输出目录。
- `--no-sft-rl`: 只生成 `samples.jsonl` 和图片，不生成 SFT/RL JSONL。

`build_sft_rl_from_prompt.py`:

- `--samples`: 输入的 `samples.jsonl`。
- `--prompt`: 用于渲染 user prompt 的 `prompt.txt`。
- `--out-dir`: 输出 `sft_train.jsonl`、`rl_train.jsonl` 和 `prompt_preview.txt` 的目录。
- `--image-root`: `image_path` 的相对根目录；默认是 `samples.jsonl` 所在目录。

## 格式检查

```bash
python - <<'PY'
import json
from pathlib import Path

base = Path("26210880/out_of_domain/output/ood_v2/sft_rl")
for name in ["sft_train.jsonl", "rl_train.jsonl"]:
    n = 0
    with (base / name).open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            assert obj["messages"]
            assert obj["images"]
            assert obj["tools"]
            assert obj["metadata"]
            n += 1
    print(name, n)
PY
```

## 训练使用

SFT 训练时直接把数据路径指向 OOD v2 的 SFT JSONL：

```bash
DATA_PATH=/inspire/qb-ilm2/project/26summer-camp-21/26210880/out_of_domain/output/ood_v2/sft_rl/sft_train.jsonl \
SAVE_ROOT=/inspire/qb-ilm2/project/26summer-camp-21/26210880/symreg_experiments/outputs/sft_ood_v2_Qwen3-VL-8B-Thinking \
bash 26210880/symreg_experiments/scripts/run_gpu_sft.sh
```

指定 GPU 卡训练示例：

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 \
NUM_GPUS=4 \
TP=4 \
DATA_PATH=/inspire/qb-ilm2/project/26summer-camp-21/26210880/out_of_domain/output/ood_v2/sft_rl/sft_train.jsonl \
SAVE_ROOT=/inspire/qb-ilm2/project/26summer-camp-21/26210880/symreg_experiments/outputs/sft_ood_v2_Qwen3-VL-8B-Thinking_gpu4567 \
bash 26210880/symreg_experiments/scripts/run_gpu_sft.sh
```

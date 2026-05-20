"""Online Slime evaluation for symbolic regression.

This module adapts the standalone vLLM-style eval into Slime's online eval
mechanism. It uses the already-running SGLang rollout server, so evaluation
scores the current training weights without launching a second model server.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from slime.rollout.base_types import RolloutFnEvalOutput
from slime.rollout.sglang_rollout import GenerateState
from slime.rollout.sglang_rollout import generate as sglang_generate
from slime.rollout.sglang_rollout import generate_rollout as default_generate_rollout
from slime.utils import logging_utils
from slime.utils.async_utils import run
from slime.utils.data import Dataset
from slime.utils.data import read_file
from slime.utils.metric_utils import compute_rollout_step
from slime.utils.processing_utils import load_processor, load_tokenizer, process_vision_info
from slime.utils.types import Sample

from symreg.reward import extract_expression, score_expression

logger = logging.getLogger(__name__)

R2_THRESHOLDS = [0.99, 0.95, 0.90, 0.80]
_EVAL_PROMPT_DATASET: dict[tuple[Any, ...], Dataset] = {}
_EVAL_SAMPLE_CACHE: dict[tuple[Any, ...], list[Sample]] = {}

TOOL_SUBMIT = {
    "type": "function",
    "function": {
        "name": "submit_expression",
        "description": "Submit the inferred numpy expression for f(x).",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Numpy expression for f(x), e.g. '2 * np.sin(3 * x + 1)'",
                }
            },
            "required": ["expression"],
        },
    },
}

DEFAULT_PROMPT = """\
You are a symbolic regression expert. Given a function curve plot and reference \
information, call submit_expression with the inferred numpy expression.

{function_hints}{data_points}{axis_note}
You may reason inside <think>...</think> before calling the tool.
Use only numpy (np.) functions; the variable must be named x."""


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    """Slime rollout entry point.

    Training rollout is delegated to Slime's default implementation. Evaluation
    uses SGLang generation only, then scores expressions locally with R2.
    """
    if not evaluation:
        return default_generate_rollout(args, rollout_id, data_source, evaluation=False)

    if args is None:
        sample = Sample(index=0, response="", reward=0.0, status=Sample.Status.COMPLETED)
        return RolloutFnEvalOutput(data={"symreg_contract": {"rewards": [0.0], "truncated": [False], "samples": [sample]}})

    return run(_eval_rollout(args, rollout_id))


async def _eval_rollout(args, rollout_id: int) -> RolloutFnEvalOutput:
    datasets = getattr(args, "eval_datasets", []) or []
    if not datasets:
        return RolloutFnEvalOutput(data={}, metrics={})

    results_list = await asyncio.gather(*[_eval_single_dataset(args, rollout_id, cfg) for cfg in datasets])
    data: dict[str, dict[str, Any]] = {}
    metrics: dict[str, Any] = {}
    for dataset_data, dataset_metrics in results_list:
        data.update(dataset_data)
        metrics.update(dataset_metrics)

    GenerateState(args).reset()
    return RolloutFnEvalOutput(data=data, metrics=metrics)


async def _eval_single_dataset(args, rollout_id: int, dataset_cfg) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    prompt_samples = _get_eval_samples(args, dataset_cfg)
    base_sampling_params = {
        "temperature": dataset_cfg.temperature,
        "top_p": dataset_cfg.top_p,
        "top_k": dataset_cfg.top_k,
        "max_new_tokens": dataset_cfg.max_response_len,
        "stop": args.rollout_stop,
        "stop_token_ids": args.rollout_stop_token_ids,
        "skip_special_tokens": args.rollout_skip_special_tokens,
        "no_stop_trim": True,
        "spaces_between_special_tokens": False,
    }

    tasks = []
    sample_index = 0
    for prompt_sample in prompt_samples:
        for sample_i in range(dataset_cfg.n_samples_per_eval_prompt):
            sample = copy.deepcopy(prompt_sample)
            sample.index = sample_index
            sample_index += 1
            sample.metadata = dataset_cfg.inject_metadata(getattr(sample, "metadata", None))
            sample.generate_function_path = getattr(dataset_cfg, "custom_generate_function_path", None)

            sampling_params = base_sampling_params.copy()
            if getattr(args, "sglang_enable_deterministic_inference", False):
                sampling_params["sampling_seed"] = args.rollout_seed + sample_i

            tasks.append(asyncio.create_task(_generate_and_score(args, sample, sampling_params)))

    samples = []
    pbar = tqdm(total=len(tasks), desc=f"Eval {dataset_cfg.name}")
    for task in asyncio.as_completed(tasks):
        sample = await task
        samples.append(sample)
        pbar.update(1)
    pbar.close()

    samples.sort(key=lambda sample: sample.index)
    rewards = [float(sample.reward or 0.0) for sample in samples]
    truncated = [sample.status == Sample.Status.TRUNCATED for sample in samples]
    metrics = _summary_metrics(dataset_cfg.name, samples)

    if samples:
        first = samples[0]
        logger.info(
            "symreg online eval example: "
            f"{[str(first.prompt) + first.response]} "
            f"reward={first.reward} r2={first.metadata.get('eval_r2')}"
        )

    return {dataset_cfg.name: {"rewards": rewards, "truncated": truncated, "samples": samples}}, metrics


def _get_eval_samples(args, dataset_cfg) -> list[Sample]:
    cache_key = dataset_cfg.cache_key + (args.hf_checkpoint, args.apply_chat_template, "symreg_eval")
    if cache_key in _EVAL_SAMPLE_CACHE:
        return _EVAL_SAMPLE_CACHE[cache_key]

    path = Path(dataset_cfg.path)
    if path.is_dir():
        raw_rows = _load_raw_samples_from_dir(path)
        samples = _build_raw_samples(args, path, raw_rows)
    else:
        rows = list(read_file(str(path)))
        if rows and _looks_like_raw_eval_sample(rows[0]):
            samples = _build_raw_samples(args, path.parent, rows)
        else:
            dataset = _get_dataset(args, dataset_cfg)
            samples = dataset.samples

    _EVAL_SAMPLE_CACHE[cache_key] = samples
    return samples


def _load_raw_samples_from_dir(data_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for samples_path in sorted(data_dir.rglob("samples.jsonl")):
        for row in read_file(str(samples_path)):
            row = dict(row)
            row["_data_dir"] = str(samples_path.parent)
            rows.append(row)
    return rows


def _looks_like_raw_eval_sample(row: dict[str, Any]) -> bool:
    return "image_path" in row and "expression_numpy" in row and "test_points" in row


def _build_raw_samples(args, base_dir: Path, rows: list[dict[str, Any]]) -> list[Sample]:
    tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
    template = _load_prompt_template()

    samples = []
    for row in rows:
        row_base_dir = Path(row.get("_data_dir") or base_dir)
        image_path = str((row_base_dir / row["image_path"]).resolve())
        messages = _build_raw_messages(row, template, image_path)
        prompt = tokenizer.apply_chat_template(
            messages,
            tools=[TOOL_SUBMIT],
            tokenize=False,
            add_generation_prompt=True,
            **(args.apply_chat_template_kwargs or {}),
        )
        multimodal_inputs = process_vision_info(messages, processor) if processor else None
        samples.append(
            Sample(
                prompt=prompt,
                metadata={
                    "id": row.get("id"),
                    "split": row.get("split"),
                    "difficulty": Path(row["image_path"]).name.split("_")[1],
                    "expression_numpy": row.get("expression_numpy"),
                    "function_hints": row.get("function_hints", []),
                    "test_points": row.get("test_points", []),
                    "tools": [TOOL_SUBMIT],
                },
                multimodal_inputs=multimodal_inputs,
            )
        )
    return samples


def _build_raw_messages(row: dict[str, Any], template: str, image_path: str) -> list[dict[str, Any]]:
    hints = row.get("function_hints", [])
    function_hints = ("Available functions: " + ", ".join(hints) + "\n") if hints else ""
    pts = row.get("data_points_text", [])
    data_points = "Reference points: " + "  ".join(f"({x:.4f}, {y:.4f})" for x, y in pts) + "\n" if pts else ""
    text = template.format(function_hints=function_hints, data_points=data_points, axis_note="")
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": text},
            ],
        }
    ]


def _load_prompt_template() -> str:
    prompt_file = os.environ.get("SYMREG_EVAL_PROMPT_FILE")
    if prompt_file and Path(prompt_file).is_file():
        return Path(prompt_file).read_text(encoding="utf-8").strip()
    return DEFAULT_PROMPT


def _get_dataset(args, dataset_cfg) -> Dataset:
    cache_key = dataset_cfg.cache_key + (args.hf_checkpoint, args.apply_chat_template)
    if cache_key not in _EVAL_PROMPT_DATASET:
        tokenizer = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
        processor = load_processor(args.hf_checkpoint, trust_remote_code=True)
        _EVAL_PROMPT_DATASET[cache_key] = Dataset(
            path=dataset_cfg.path,
            tokenizer=tokenizer,
            processor=processor,
            max_length=args.eval_max_prompt_len,
            prompt_key=dataset_cfg.input_key,
            label_key=dataset_cfg.label_key,
            multimodal_keys=args.multimodal_keys,
            metadata_key=dataset_cfg.metadata_key,
            tool_key=dataset_cfg.tool_key,
            apply_chat_template=args.apply_chat_template,
            apply_chat_template_kwargs=args.apply_chat_template_kwargs,
        )
    return _EVAL_PROMPT_DATASET[cache_key]


async def _generate_and_score(args, sample: Sample, sampling_params: dict[str, Any]) -> Sample:
    state = GenerateState(args)
    async with state.semaphore:
        sample = await sglang_generate(args, sample, sampling_params)

    metadata = dict(sample.metadata or {})
    expr = extract_expression(sample.response)
    score = score_expression(expr, metadata.get("test_points") or [])
    metadata["predicted_expression"] = expr
    metadata["eval_r2"] = score["r2"]
    metadata["eval_valid"] = score["valid"]
    sample.metadata = metadata
    sample.reward = score["score"]
    return sample


def log_eval_rollout_data(rollout_id, args, data, extra_metrics) -> bool:
    """Log Slime eval data with symreg-specific R2 summaries and JSON outputs."""
    log_dict = dict(extra_metrics or {})
    output_dir = _eval_output_dir(args, rollout_id)
    output_dir.mkdir(parents=True, exist_ok=True)

    for dataset_name, dataset_data in data.items():
        samples = dataset_data.get("samples") or []
        summary = _summary_metrics(dataset_name, samples)
        log_dict.update(summary)
        _write_eval_files(output_dir, dataset_name, samples, summary)

    step = compute_rollout_step(args, rollout_id)
    log_dict["eval/step"] = step
    logger.info(f"symreg eval {rollout_id}: {log_dict}")
    # Old behavior kept for reference: TensorBoard crashes if a metric is None.
    # logging_utils.log(args, log_dict, step_key="eval/step")
    logging_utils.log(args, _filter_numeric_metrics(log_dict), step_key="eval/step")
    return True


def _filter_numeric_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep JSON summaries lossless while only logging finite scalars to trackers."""
    filtered = {}
    for key, value in metrics.items():
        if key == "eval/step":
            filtered[key] = value
            continue
        if isinstance(value, (int, float, np.integer, np.floating)):
            value = float(value)
            if not np.isfinite(value):
                continue
            filtered[key] = value
    return filtered


def _summary_metrics(dataset_name: str, samples: list[Sample]) -> dict[str, Any]:
    total = len(samples)
    r2s = [_sample_r2(sample) for sample in samples]
    valid_r2s = [r2 for r2 in r2s if r2 is not None and np.isfinite(r2)]
    null_count = total - len(valid_r2s)

    metrics: dict[str, Any] = {
        f"eval/{dataset_name}": _safe_mean([float(sample.reward or 0.0) for sample in samples]),
        f"eval/{dataset_name}/total": total,
        f"eval/{dataset_name}/null": null_count,
        f"eval/{dataset_name}/null_ratio": null_count / max(total, 1),
        f"eval/{dataset_name}/mean_r2": _safe_mean(valid_r2s),
        f"eval/{dataset_name}/median_r2": float(np.median(valid_r2s)) if valid_r2s else None,
        f"eval/{dataset_name}/truncated_ratio": _safe_mean(
            [1.0 if sample.status == Sample.Status.TRUNCATED else 0.0 for sample in samples]
        ),
    }
    for threshold in R2_THRESHOLDS:
        passed = sum(1 for r2 in r2s if r2 is not None and r2 >= threshold)
        metrics[f"eval/{dataset_name}/acc@{threshold}"] = passed / max(total, 1)
    return metrics


def _write_eval_files(output_dir: Path, dataset_name: str, samples: list[Sample], summary: dict[str, Any]) -> None:
    results_path = output_dir / f"{dataset_name}_results.jsonl"
    summary_path = output_dir / f"{dataset_name}_summary.json"

    with results_path.open("w", encoding="utf-8") as results_f:
        for sample in samples:
            metadata = sample.metadata or {}
            record = {
                "id": metadata.get("id"),
                "split": metadata.get("split"),
                "difficulty": metadata.get("difficulty"),
                "true_expr": metadata.get("expression_numpy"),
                "predicted_expr": metadata.get("predicted_expression"),
                "r2": metadata.get("eval_r2"),
                "reward": sample.reward,
                "status": sample.status.value,
                "response_length": sample.response_length,
                "raw_output": sample.response,
            }
            results_f.write(json.dumps(record, ensure_ascii=False) + "\n")

    with summary_path.open("w", encoding="utf-8") as summary_f:
        json.dump(summary, summary_f, indent=2, ensure_ascii=False)


def _eval_output_dir(args, rollout_id: int) -> Path:
    root = os.environ.get("SYMREG_EVAL_OUTPUT_DIR")
    if root is None:
        save_root = getattr(args, "save", None) or os.getcwd()
        root = str(Path(save_root) / "eval_outputs")
    return Path(root) / f"rollout_{rollout_id:07d}"


def _sample_r2(sample: Sample) -> float | None:
    r2 = (sample.metadata or {}).get("eval_r2")
    if r2 is None:
        return None
    try:
        return float(r2)
    except (TypeError, ValueError):
        return None


def _safe_mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None

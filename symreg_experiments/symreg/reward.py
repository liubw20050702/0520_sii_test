"""Reward functions for Slime symbolic-regression rollouts.

The training prompt asks the model to call submit_expression with a NumPy
expression. This module extracts that expression, evaluates it on held-out
points stored in sample metadata, and returns an R2-derived reward.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import warnings
from typing import Any

import numpy as np


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_EXPRESSION_RE = re.compile(r'\{[^{}]*"expression"\s*:\s*"([^"]+)"[^{}]*\}')
_LENGTH_PENALTY_START = 8192
_LENGTH_PENALTY_MAX = 0.2


def extract_expression(raw_text: str | None) -> str | None:
    """Extract the submitted expression from model output text."""
    if not raw_text:
        return None

    content = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    match = _TOOL_CALL_RE.search(content)
    if match:
        expr = _expr_from_json(match.group(1))
        if expr:
            return expr

    for match in _EXPRESSION_RE.finditer(content):
        expr = match.group(1).strip()
        if expr:
            return expr

    return None


def _tool_call_format_info(raw_text: str | None) -> dict[str, Any]:
    """Score final-answer parsability with a stricter tool-call ladder."""
    if not raw_text:
        return {"score": 0.0, "expr": None, "kind": "none", "valid_eval": 0.0}

    content = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fallback_expr = None
    for match in _EXPRESSION_RE.finditer(content):
        fallback_expr = match.group(1).strip()
        if fallback_expr:
            break

    match = _TOOL_CALL_RE.search(content)
    if not match:
        if fallback_expr:
            return {"score": 0.2, "expr": fallback_expr, "kind": "json_fallback", "valid_eval": 0.0}
        return {"score": 0.0, "expr": None, "kind": "none", "valid_eval": 0.0}

    try:
        data = json.loads(match.group(1))
    except (json.JSONDecodeError, ValueError):
        return {"score": 0.4, "expr": fallback_expr, "kind": "bad_tool_json", "valid_eval": 0.0}

    name_ok = data.get("name") == "submit_expression"
    args = data.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (json.JSONDecodeError, ValueError):
            args = {}
    expr = args.get("expression") if isinstance(args, dict) else None
    if not expr:
        expr = data.get("expression")
    expr = str(expr).strip() if expr else None

    if not name_ok or not isinstance(args, dict) or not expr:
        return {"score": 0.4, "expr": expr or fallback_expr, "kind": "malformed_tool", "valid_eval": 0.0}

    if score_format(expr)["score"] >= 1.0:
        return {"score": 1.0, "expr": expr, "kind": "valid_tool_eval", "valid_eval": 1.0}
    return {"score": 0.6, "expr": expr, "kind": "valid_tool", "valid_eval": 0.0}


def _expr_from_json(json_str: str) -> str | None:
    try:
        data = json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        return None

    args = data.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (json.JSONDecodeError, ValueError):
            args = {}
    if isinstance(args, dict):
        expr = args.get("expression")
        if expr:
            return str(expr).strip()

    expr = data.get("expression")
    if expr:
        return str(expr).strip()

    return None


def compute_r2(expr: str | None, test_points: list[list[float]], max_points: int = 50) -> float | None:
    """Safely evaluate a vectorized NumPy expression and return R2."""
    if not expr or not test_points:
        return None

    x = np.array([p[0] for p in test_points[:max_points]], dtype=float)
    y = np.array([p[1] for p in test_points[:max_points]], dtype=float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            y_pred = eval(expr, {"x": x, "np": np, "__builtins__": {}})
        y_pred = np.asarray(y_pred, dtype=float)
        if y_pred.shape == ():
            y_pred = np.full_like(x, float(y_pred))
        if y_pred.shape != x.shape or not np.all(np.isfinite(y_pred)):
            return None
    except Exception:
        return None

    ss_res = float(np.sum((y_pred - y) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot < 1e-12:
        return 1.0 if ss_res < 1e-8 else -1.0
    return 1.0 - ss_res / ss_tot


def score_expression(expr: str | None, test_points: list[list[float]]) -> dict[str, Any]:
    r2 = compute_r2(expr, test_points)
    if r2 is None or not math.isfinite(r2):
        return {"score": 0.0, "r2": None, "valid": 0.0}
    return {
        "score": 1.0 if r2 >= 0.99 else 0.0,
        "r2": float(r2),
        "valid": 1.0,
    }


def score_format(expr: str | None) -> dict[str, Any]:
    """Return a format-only reward signal for RL warmup."""
    if not expr:
        return {"score": 0.0, "valid": 0.0}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probe = eval(expr, {"x": np.array([1.0], dtype=float), "np": np, "__builtins__": {}})
        probe = np.asarray(probe, dtype=float)
        if probe.shape not in [(), (1,)] or not np.all(np.isfinite(probe)):
            return {"score": 0.5, "valid": 0.5}
    except Exception:
        return {"score": 0.0, "valid": 0.0}
    return {"score": 1.0, "valid": 1.0}


def score_format_acc(expr: str | None, test_points: list[list[float]]) -> dict[str, Any]:
    """Return a 1:1 mixed format and accuracy reward."""
    format_info = score_format(expr)
    acc_info = score_expression(expr, test_points)
    return {
        "score": 0.5 * float(format_info["score"]) + 0.5 * float(acc_info["score"]),
        "format_score": float(format_info["score"]),
        "format_valid": float(format_info["valid"]),
        "acc_score": float(acc_info["score"]),
        "acc_valid": float(acc_info["valid"]),
        "r2": acc_info["r2"],
    }


def score_format_acc_dapo(expr: str | None, test_points: list[list[float]], truncated: bool = False) -> dict[str, Any]:
    """DAPO variant that suppresses truncated samples."""
    if truncated:
        return {
            "score": 0.0,
            "format_score": 0.0,
            "format_valid": 0.0,
            "acc_score": 0.0,
            "acc_valid": 0.0,
            "r2": None,
        }
    return score_format_acc(expr, test_points)


def score_strict_format_shaped(
    raw_text: str | None,
    test_points: list[list[float]],
    response_len: int = 0,
    truncated: bool = False,
) -> dict[str, Any]:
    """Dense reward for GRPO: strict format ladder + shaped R2 + mild length cost."""
    format_info = _tool_call_format_info(raw_text)
    expr = format_info["expr"]
    r2 = compute_r2(expr, test_points)
    if r2 is None or not math.isfinite(r2):
        dense_acc = 0.0
        exact_acc = 0.0
    else:
        dense_acc = float(np.clip((float(r2) + 1.0) / 2.0, 0.0, 1.0))
        exact_acc = 1.0 if r2 >= 0.99 else 0.0

    length_over = max(0, int(response_len or 0) - _LENGTH_PENALTY_START)
    length_penalty = min(_LENGTH_PENALTY_MAX, length_over / _LENGTH_PENALTY_START * _LENGTH_PENALTY_MAX)
    score = 0.35 * float(format_info["score"]) + 0.45 * dense_acc + 0.20 * exact_acc - length_penalty
    if truncated:
        score *= 0.2
    score = float(np.clip(score, 0.0, 1.0))
    return {
        "score": score,
        "format_score": float(format_info["score"]),
        "format_kind": format_info["kind"],
        "format_valid": float(format_info["valid_eval"]),
        "dense_acc": dense_acc,
        "acc_score": exact_acc,
        "r2": None if r2 is None else float(r2),
        "length_penalty": float(length_penalty),
        "truncated": 1.0 if truncated else 0.0,
        "expr": expr,
    }


async def symreg_format_rm(args, sample, **kwargs):
    """Format-only reward for preserving Thinking while enforcing tool-call parsing."""
    if isinstance(sample, list):
        return [await _score_format_sample(s) for s in sample]
    return await _score_format_sample(sample)


async def _score_format_sample(sample):
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    expr = extract_expression(getattr(sample, "response", ""))
    info = score_format(expr)
    metadata["predicted_expression"] = expr
    metadata["reward_valid"] = info["valid"]
    sample.metadata = metadata
    await asyncio.sleep(0)
    return info["score"]


async def symreg_format_acc_rm(args, sample, **kwargs):
    """1:1 mixed reward: format parsability plus R2>=0.99 accuracy."""
    if isinstance(sample, list):
        return [await _score_format_acc_sample(s) for s in sample]
    return await _score_format_acc_sample(sample)


async def _score_format_acc_sample(sample):
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    test_points = metadata.get("test_points") or []
    expr = extract_expression(getattr(sample, "response", ""))
    info = score_format_acc(expr, test_points)
    metadata["predicted_expression"] = expr
    metadata["reward_format"] = info["format_score"]
    metadata["reward_acc"] = info["acc_score"]
    metadata["reward_r2"] = info["r2"]
    metadata["reward_valid"] = info["format_valid"]
    sample.metadata = metadata
    await asyncio.sleep(0)
    return info["score"]


async def symreg_format_acc_dapo_rm(args, sample, **kwargs):
    """DAPO reward for format+accuracy with truncated samples forced to zero."""
    if isinstance(sample, list):
        return [await _score_format_acc_dapo_sample(s) for s in sample]
    return await _score_format_acc_dapo_sample(sample)


async def _score_format_acc_dapo_sample(sample):
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    test_points = metadata.get("test_points") or []
    expr = extract_expression(getattr(sample, "response", ""))
    truncated = bool(getattr(sample, "status", None) and getattr(sample.status, "value", "") == "truncated")
    info = score_format_acc_dapo(expr, test_points, truncated=truncated)
    metadata["predicted_expression"] = expr
    metadata["reward_format"] = info["format_score"]
    metadata["reward_acc"] = info["acc_score"]
    metadata["reward_r2"] = info["r2"]
    metadata["reward_valid"] = info["format_valid"]
    metadata["reward_truncated"] = 1.0 if truncated else 0.0
    sample.metadata = metadata
    await asyncio.sleep(0)
    return info["score"]


async def symreg_strict_format_shaped_rm(args, sample, **kwargs):
    """Strict tool-call reward with dense accuracy, truncation discount, and length penalty."""
    if isinstance(sample, list):
        return [await _score_strict_format_shaped_sample(s) for s in sample]
    return await _score_strict_format_shaped_sample(sample)


async def _score_strict_format_shaped_sample(sample):
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    test_points = metadata.get("test_points") or []
    response = getattr(sample, "response", "")
    response_len = int(getattr(sample, "response_length", 0) or 0)
    truncated = bool(getattr(sample, "status", None) and getattr(sample.status, "value", "") == "truncated")
    info = score_strict_format_shaped(response, test_points, response_len=response_len, truncated=truncated)
    metadata["predicted_expression"] = info["expr"]
    metadata["reward_format"] = info["format_score"]
    metadata["reward_format_kind"] = info["format_kind"]
    metadata["reward_acc"] = info["acc_score"]
    metadata["reward_dense_acc"] = info["dense_acc"]
    metadata["reward_r2"] = info["r2"]
    metadata["reward_valid"] = info["format_valid"]
    metadata["reward_length_penalty"] = info["length_penalty"]
    metadata["reward_truncated"] = info["truncated"]
    sample.metadata = metadata
    await asyncio.sleep(0)
    return info["score"]


async def symreg_rm(args, sample, **kwargs):
    """Slime custom reward model.

    Supports both single-sample and batched calls because Slime calls
    --custom-rm-path from async_rm and batched_async_rm.
    """
    if isinstance(sample, list):
        return [await _score_sample(s) for s in sample]
    return await _score_sample(sample)


async def _score_sample(sample):
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    test_points = metadata.get("test_points") or []
    expr = extract_expression(getattr(sample, "response", ""))
    info = score_expression(expr, test_points)
    metadata["predicted_expression"] = expr
    metadata["reward_r2"] = info["r2"]
    metadata["reward_valid"] = info["valid"]
    sample.metadata = metadata
    await asyncio.sleep(0)
    return info["score"]

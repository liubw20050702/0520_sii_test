"""Reward functions v2 for symbolic regression with fine-grained R2 scoring.

Key improvements:
1. Fine-grained R2 rewards: 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99
2. Short CoT bonus (small weight)
3. Format extraction strictly follows eval.py logic with parsers
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import warnings
from typing import Any, Optional

import numpy as np


# R2 thresholds matching eval.py, plus additional fine-grained ones
R2_THRESHOLDS_FINE = [0.99, 0.95, 0.90, 0.80, 0.70, 0.60, 0.50]

# Regex patterns for fallback extraction
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_EXPRESSION_RE = re.compile(r'\{[^{}]*"expression"\s*:\s*"([^"]+)"[^{}]*\}')
_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)

# CoT length thresholds (in characters)
_COT_SHORT_THRESHOLD = 500  # CoT shorter than this gets bonus
_COT_MEDIUM_THRESHOLD = 2000  # CoT between short and medium
_COT_BONUS_WEIGHT = 0.05  # Small weight for CoT bonus


class _MockRequest:
    """Minimal stand-in for ChatCompletionRequest expected by vLLM parsers."""
    def __init__(self):
        self.tools = None


_MOCK_REQUEST = _MockRequest()


def extract_expression_with_parsers(
    raw_text: str,
    reasoning_parser=None,
    tool_call_parser=None
) -> Optional[str]:
    """Extract expression using the exact logic from eval.py.

    This follows the three-step process:
    1. Strip reasoning/thinking with parser or regex
    2. Extract tool call with parser or regex
    3. Regex fallback for expression
    """
    if not raw_text:
        return None

    # --- Step 1: strip reasoning / thinking ---
    content = raw_text
    if reasoning_parser is not None:
        extract_fn = getattr(
            reasoning_parser,
            "extract_reasoning_content",
            getattr(reasoning_parser, "extract_reasoning", None)
        )
        if extract_fn:
            try:
                _, content = extract_fn(raw_text, request=_MOCK_REQUEST)
                if content is None:
                    content = raw_text
            except Exception:
                content = raw_text

    # --- Step 2: extract tool call ---
    if tool_call_parser is not None:
        try:
            info = tool_call_parser.extract_tool_calls(content, request=_MOCK_REQUEST)
            if info.tools_called:
                for tc in info.tool_calls:
                    args = json.loads(tc.function.arguments)
                    expr = args.get("expression", "").strip()
                    if expr:
                        return expr
        except Exception:
            pass

    # --- Step 3: regex fallback ---
    if reasoning_parser is None:
        content = _THINK_RE.sub('', content).strip()

    if tool_call_parser is None:
        m = _TOOL_CALL_RE.search(content)
        if m:
            expr = _expr_from_json(m.group(1))
            if expr:
                return expr

    for m in _EXPRESSION_RE.finditer(content):
        expr = m.group(1).strip()
        if expr:
            return expr

    return None


def extract_expression(raw_text: str | None) -> str | None:
    """Extract expression without parsers (fallback mode)."""
    return extract_expression_with_parsers(raw_text, None, None)


def _expr_from_json(json_str: str) -> Optional[str]:
    """Extract expression from JSON string, matching eval.py logic."""
    try:
        data = json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        return None

    if isinstance(data.get("arguments"), dict):
        expr = data["arguments"].get("expression", "").strip()
        if expr:
            return expr

    if "expression" in data:
        expr = str(data["expression"]).strip()
        if expr:
            return expr

    return None


def compute_r2(expr: str | None, test_points: list[list[float]], max_points: int = 50) -> float | None:
    """Safely evaluate a vectorized NumPy expression and return R2.

    Matches eval.py compute_metrics logic exactly.
    """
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


def compute_fine_grained_r2_score(r2: float | None) -> float:
    """Compute fine-grained R2 score with multiple thresholds.

    Scoring scheme:
    - R2 >= 0.99: 1.0
    - R2 >= 0.95: 0.9
    - R2 >= 0.90: 0.8
    - R2 >= 0.80: 0.7
    - R2 >= 0.70: 0.6
    - R2 >= 0.60: 0.55
    - R2 >= 0.50: 0.5
    - R2 < 0.50: 0.0
    """
    if r2 is None or not math.isfinite(r2):
        return 0.0

    if r2 >= 0.99:
        return 1.0
    elif r2 >= 0.95:
        return 0.9
    elif r2 >= 0.90:
        return 0.8
    elif r2 >= 0.80:
        return 0.7
    elif r2 >= 0.70:
        return 0.6
    elif r2 >= 0.60:
        return 0.55
    elif r2 >= 0.50:
        return 0.5
    else:
        return 0.0


def compute_cot_bonus(raw_text: str | None) -> float:
    """Compute bonus for short CoT (chain of thought).

    Returns a small bonus (0.0 to 1.0) for shorter reasoning.
    """
    if not raw_text:
        return 0.0

    # Extract thinking/reasoning content
    think_match = _THINK_RE.search(raw_text)
    if not think_match:
        return 1.0  # No CoT means very short, max bonus

    cot_text = think_match.group(0)
    cot_length = len(cot_text)

    if cot_length < _COT_SHORT_THRESHOLD:
        return 1.0  # Short CoT, full bonus
    elif cot_length < _COT_MEDIUM_THRESHOLD:
        # Linear decay from 1.0 to 0.5
        ratio = (cot_length - _COT_SHORT_THRESHOLD) / (_COT_MEDIUM_THRESHOLD - _COT_SHORT_THRESHOLD)
        return 1.0 - 0.5 * ratio
    else:
        return 0.5  # Long CoT, minimal bonus


def score_format_fine_grained(expr: str | None) -> dict[str, Any]:
    """Fine-grained format scoring.

    Returns partial credit for expressions that parse but may not evaluate correctly.
    """
    if not expr:
        return {"score": 0.0, "valid": 0.0, "parseable": 0.0}

    # Check if expression is parseable
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probe = eval(expr, {"x": np.array([1.0], dtype=float), "np": np, "__builtins__": {}})
        probe = np.asarray(probe, dtype=float)
        if probe.shape not in [(), (1,)] or not np.all(np.isfinite(probe)):
            return {"score": 0.5, "valid": 0.5, "parseable": 1.0}
    except Exception:
        return {"score": 0.0, "valid": 0.0, "parseable": 0.0}

    return {"score": 1.0, "valid": 1.0, "parseable": 1.0}


def _tool_call_format_info_fine(raw_text: str | None) -> dict[str, Any]:
    """Fine-grained tool call format scoring.

    Provides partial credit for different levels of format correctness:
    - 1.0: Valid tool call with evaluable expression
    - 0.8: Valid tool call structure with expression
    - 0.6: Tool call with malformed structure but extractable expression
    - 0.4: Bad JSON but has tool_call tags
    - 0.2: Expression found via fallback regex
    - 0.0: No expression found
    """
    if not raw_text:
        return {"score": 0.0, "expr": None, "kind": "none", "valid_eval": 0.0}

    content = _THINK_RE.sub("", raw_text).strip()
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
        return {"score": 0.6, "expr": expr or fallback_expr, "kind": "malformed_tool", "valid_eval": 0.0}

    format_check = score_format_fine_grained(expr)
    if format_check["valid"] >= 1.0:
        return {"score": 1.0, "expr": expr, "kind": "valid_tool_eval", "valid_eval": 1.0}
    return {"score": 0.8, "expr": expr, "kind": "valid_tool", "valid_eval": 0.0}


def score_fine_grained_v2(
    raw_text: str | None,
    test_points: list[list[float]],
    response_len: int = 0,
    truncated: bool = False,
) -> dict[str, Any]:
    """Fine-grained reward function v2.

    Components:
    - Format score (0.3 weight): Fine-grained tool call format
    - R2 score (0.65 weight): Fine-grained R2 thresholds
    - CoT bonus (0.05 weight): Small bonus for short reasoning

    Total score is clipped to [0, 1].
    """
    # Extract expression and compute format score
    format_info = _tool_call_format_info_fine(raw_text)
    expr = format_info["expr"]

    # Compute R2 and fine-grained accuracy score
    r2 = compute_r2(expr, test_points)
    r2_score = compute_fine_grained_r2_score(r2)

    # Compute CoT bonus
    cot_bonus = compute_cot_bonus(raw_text)

    # Weighted combination
    score = (
        0.30 * float(format_info["score"]) +
        0.65 * r2_score +
        0.05 * cot_bonus
    )

    # Apply truncation penalty
    if truncated:
        score *= 0.2

    score = float(np.clip(score, 0.0, 1.0))

    return {
        "score": score,
        "format_score": float(format_info["score"]),
        "format_kind": format_info["kind"],
        "format_valid": float(format_info["valid_eval"]),
        "r2_score": r2_score,
        "r2": None if r2 is None else float(r2),
        "cot_bonus": cot_bonus,
        "cot_length": len(_THINK_RE.search(raw_text).group(0)) if raw_text and _THINK_RE.search(raw_text) else 0,
        "truncated": 1.0 if truncated else 0.0,
        "expr": expr,
    }


async def symreg_fine_grained_v2_rm(args, sample, **kwargs):
    """Fine-grained reward model v2 for symbolic regression.

    Features:
    - Fine-grained R2 scoring (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    - Short CoT bonus with small weight
    - Format extraction strictly following eval.py logic
    """
    if isinstance(sample, list):
        return [await _score_fine_grained_v2_sample(s) for s in sample]
    return await _score_fine_grained_v2_sample(sample)


async def _score_fine_grained_v2_sample(sample):
    metadata = sample.metadata if isinstance(sample.metadata, dict) else {}
    test_points = metadata.get("test_points") or []
    response = getattr(sample, "response", "")
    response_len = int(getattr(sample, "response_length", 0) or 0)
    truncated = bool(getattr(sample, "status", None) and getattr(sample.status, "value", "") == "truncated")

    info = score_fine_grained_v2(response, test_points, response_len=response_len, truncated=truncated)

    metadata["predicted_expression"] = info["expr"]
    metadata["reward_format"] = info["format_score"]
    metadata["reward_format_kind"] = info["format_kind"]
    metadata["reward_r2_score"] = info["r2_score"]
    metadata["reward_r2"] = info["r2"]
    metadata["reward_cot_bonus"] = info["cot_bonus"]
    metadata["reward_cot_length"] = info["cot_length"]
    metadata["reward_valid"] = info["format_valid"]
    metadata["reward_truncated"] = info["truncated"]
    sample.metadata = metadata

    await asyncio.sleep(0)
    return info["score"]


# Backward compatibility: export original functions
from symreg.reward import (
    extract_expression as extract_expression_legacy,
    compute_r2 as compute_r2_legacy,
    score_expression,
    score_format,
    score_format_acc,
    score_format_acc_dapo,
    score_strict_format_shaped,
    symreg_format_rm,
    symreg_format_acc_rm,
    symreg_format_acc_dapo_rm,
    symreg_strict_format_shaped_rm,
    symreg_rm,
)

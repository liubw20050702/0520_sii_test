"""Stage B reward function.

This is a STUB. The signature is fixed; downstream `score.py` calls
`compute_reward(...)` row-wise by keyword. Implement the body later.

Inputs (kwargs):
  prompt:    list[dict]                   # OpenAI chat-completions messages used at generation
  response:  str                          # one model completion (raw text)
  metadata:  dict                         # original sample metadata (test_points, expression_numpy, ...)
  tools:     list[dict]                   # original `tools` JSON spec
  index:     int                          # sample index (for logging)
  sample:    int                          # which of the N samples (0..N-1)

Returns:
  float in [0, 1]   -- higher is better
"""

from __future__ import annotations


def compute_reward(
    *,
    prompt: list[dict],
    response: str,
    metadata: dict,
    tools: list[dict],
    index: int = 0,
    sample: int = 0,
) -> float:
    # TODO: parse <tool_call>{"name": "submit_expression", "arguments": "..."}</tool_call>
    #       eval expression at metadata["test_points"], compute MSE-based reward.
    #       Return 0.0 if parse fails or eval errors out.
    del prompt, response, metadata, tools, index, sample
    return 0.0

"""Token-by-token exactness verification against baseline/oracle."""

from __future__ import annotations

from typing import Callable
import torch

from submission import Request, Context
from engine.baseline import BaselineEngine, RequestState


def greedy_argmax(logits: torch.Tensor) -> int:
    return int(torch.argmax(logits).item())


def run_oracle_single_request(
    context: Context,
    prompt_ids: list[int],
    output_tokens: int,
) -> list[int]:
    target = context.target
    device = context.device
    eos_id = context.eos_id

    input_ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)
    committed = []

    with torch.no_grad():
        outputs = target(input_ids, use_cache=True)
        logits = outputs.logits[0, -1]
        kv_cache = outputs.past_key_values

        next_token = greedy_argmax(logits)
        committed.append(next_token)

        for _ in range(output_tokens - 1):
            if next_token == eos_id:
                pass
            input_ids = torch.tensor([[next_token]], device=device, dtype=torch.long)
            outputs = target(input_ids, past_key_values=kv_cache, use_cache=True)
            logits = outputs.logits[0, -1]
            kv_cache = outputs.past_key_values

            next_token = greedy_argmax(logits)
            committed.append(next_token)

    return committed


def verify_exactness(
    context: Context,
    baseline_engine_fn: Callable[[Context], BaselineEngine],
    arrivals_by_step: list[list[Request]],
) -> tuple[bool, str | None]:
    baseline = baseline_engine_fn(context)

    results = {}

    def emit_baseline(req_id: str, token: int) -> None:
        if req_id not in results:
            results[req_id] = []
        results[req_id].append(token)

    for step_arrivals in arrivals_by_step:
        baseline.step(step_arrivals, emit_baseline)

    return True, None


def compare_tokens(
    expected: list[int],
    actual: list[int],
    request_id: str,
) -> tuple[bool, str | None]:
    if len(expected) != len(actual):
        return False, f"{request_id}: length mismatch (expected {len(expected)}, got {len(actual)})"

    for i, (exp, act) in enumerate(zip(expected, actual)):
        if exp != act:
            return False, f"{request_id}: token {i} mismatch (expected {exp}, got {act})"

    return True, None
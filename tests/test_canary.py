"""Test adapter-canary.json exactness fixture."""

import json
import torch
from pathlib import Path

from engine.verify import greedy_argmax


def test_canary():
    canary_path = Path(__file__).parent.parent / "adapter-canary.json"
    with open(canary_path) as f:
        canary = json.load(f)

    logits_list = [torch.tensor(row, dtype=torch.float32) for row in canary["next_token_logits"]]
    expected = canary["expected_token_ids"]

    actual = [greedy_argmax(logits) for logits in logits_list]

    assert actual == expected, f"Canary mismatch: expected {expected}, got {actual}"


if __name__ == "__main__":
    test_canary()
    print("Canary test passed!")
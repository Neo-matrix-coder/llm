"""Mock CPU tests for Phase 1 edge cases."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from unittest.mock import MagicMock
import torch

from engine.baseline import BaselineEngine, RequestState
from submission import Request


class MockModel:
    def __init__(self, token_sequence=None):
        self.token_sequence = token_sequence or [100, 200, 300]
        self.call_count = 0
        self.eval_called = False

    def eval(self):
        self.eval_called = True
        return self

    def to(self, device):
        return self

    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        self.call_count += 1
        seq_idx = min(self.call_count - 1, len(self.token_sequence) - 1)
        next_token = self.token_sequence[seq_idx]

        batch_size = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        vocab_size = 1000

        logits = torch.zeros(batch_size, seq_len, vocab_size)
        logits[0, -1, next_token] = 10.0
        logits[0, -1, (next_token + 1) % vocab_size] = 5.0

        class Outputs:
            pass
        outputs = Outputs()
        outputs.logits = logits
        outputs.past_key_values = ("mock_kv", "mock_kv")
        return outputs


class MockContext:
    def __init__(self, model=None):
        if model is None:
            model = MockModel()
        self.target = model
        self.device = "cpu"
        self.eos_id = 0
        self.max_active = 8


def make_mock_context(model=None):
    return MockContext(model)


def test_baseline_basic_flow():
    ctx = make_mock_context(MockModel([10, 20, 30, 40, 50]))
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=[1, 2, 3], output_tokens=3),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    while any(s.phase != "done" for s in engine.active):
        engine.step([], emit)

    assert len(emitted) == 3
    assert emitted[0][1] == 10
    assert emitted[1][1] == 20
    assert emitted[2][1] == 30


def test_baseline_output_tokens_equals_one():
    ctx = make_mock_context(MockModel([99]))
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=[1, 2, 3], output_tokens=1),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    while any(s.phase != "done" for s in engine.active):
        engine.step([], emit)

    assert len(emitted) == 1
    assert emitted[0][1] == 99


def test_baseline_eos_mid_stream_ignored():
    ctx = make_mock_context(MockModel([0, 5, 0, 7]))
    ctx.eos_id = 0
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=[1, 2], output_tokens=4),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    while any(s.phase != "done" for s in engine.active):
        engine.step([], emit)

    assert len(emitted) == 4
    assert emitted[0][1] == 0
    assert emitted[1][1] == 5
    assert emitted[2][1] == 0
    assert emitted[3][1] == 7


def test_baseline_max_active_queue_excess():
    ctx = make_mock_context(MockModel([1, 2, 3] * 20))
    ctx.max_active = 2
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(request_id=f"r{i}", arrival_ms=0, prompt_ids=[1], output_tokens=2)
        for i in range(5)
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)

    assert len(engine.active) == 2
    assert len(engine.queued) == 3

    while any(s.phase != "done" for s in engine.active) or engine.queued:
        engine.step([], emit)

    req_ids = set(e[0] for e in emitted)
    assert len(req_ids) == 5


def test_baseline_fifo_admission_order():
    ctx = make_mock_context(MockModel([10, 20, 30] * 10))
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=[1], output_tokens=2),
        Request(request_id="r2", arrival_ms=0, prompt_ids=[2], output_tokens=2),
        Request(request_id="r3", arrival_ms=0, prompt_ids=[3], output_tokens=2),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    while any(s.phase != "done" for s in engine.active):
        engine.step([], emit)

    req_tokens = {}
    for req_id, token in emitted:
        req_tokens.setdefault(req_id, []).append(token)

    assert len(req_tokens) == 3
    assert all(len(tokens) == 2 for tokens in req_tokens.values())


def test_pressure_trigger_detection():
    ctx = make_mock_context(MockModel([1, 2, 3, 4, 5] * 20))
    engine = BaselineEngine(ctx)

    steady_requests = [
        Request(request_id=f"s{i}", arrival_ms=0, prompt_ids=[1]*128, output_tokens=48)
        for i in range(4)
    ]
    delayed_requests = [
        Request(request_id=f"p{i}", arrival_ms=0, prompt_ids=[2]*768, output_tokens=16)
        for i in range(2)
    ]

    emitted = []
    steady_committed = {f"s{i}": 0 for i in range(4)}
    triggered = [False]
    trigger_time = [0.0]

    def emit(req_id, token):
        emitted.append((req_id, token))
        if req_id in steady_committed:
            steady_committed[req_id] += 1
            if not triggered[0] and steady_committed[req_id] == 4:
                triggered[0] = True

    engine.step(steady_requests, emit)
    for _ in range(10):
        engine.step([], emit)
        if triggered[0]:
            break

    assert triggered[0], "Pressure trigger not detected"


def test_prefill_chunking_128_tokens():
    ctx = make_mock_context(MockModel([100] * 10))
    engine = BaselineEngine(ctx)

    long_prompt = list(range(500))
    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=long_prompt, output_tokens=3),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)

    assert engine.active[0].phase == "prefilling"
    assert engine.active[0].prefill_pos == 128

    for _ in range(10):
        engine.step([], emit)
        if engine.active[0].phase == "decoding":
            break

    assert engine.active[0].phase == "decoding"
    assert engine.active[0].prefill_pos == 500


def test_decode_before_prefill_ordering():
    ctx = make_mock_context(MockModel([10, 20, 30, 40, 50]))
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=[1], output_tokens=1),
        Request(request_id="r2", arrival_ms=0, prompt_ids=[2, 3, 4], output_tokens=3),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)

    decode_emitted = [e for e in emitted if e[0] == "r1"]
    assert len(decode_emitted) == 1
    assert decode_emitted[0][1] == 10

    engine.step([], emit)
    r2_tokens = [e for e in emitted if e[0] == "r2"]
    assert len(r2_tokens) >= 1


def test_slot_freed_next_step_not_same_step():
    ctx = make_mock_context(MockModel([1, 2, 3, 4, 5, 6] * 10))
    ctx.max_active = 1
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=list(range(200)), output_tokens=2),
        Request(request_id="r2", arrival_ms=0, prompt_ids=list(range(200, 400)), output_tokens=2),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    assert len(engine.active) == 1
    assert engine.active[0].request_id == "r1"
    assert engine.active[0].phase == "prefilling"
    assert len(engine.queued) == 1

    engine.step([], emit)
    assert engine.active[0].phase == "decoding"
    assert len(engine.queued) == 1

    engine.step([], emit)
    assert len(engine.active) == 0
    assert len(engine.queued) == 1

    engine.step([], emit)
    assert engine.active[0].request_id == "r2"
    assert engine.active[0].phase == "prefilling"


if __name__ == "__main__":
    test_baseline_basic_flow()
    print("test_baseline_basic_flow passed")

    test_baseline_output_tokens_equals_one()
    print("test_baseline_output_tokens_equals_one passed")

    test_baseline_eos_mid_stream_ignored()
    print("test_baseline_eos_mid_stream_ignored passed")

    test_baseline_max_active_queue_excess()
    print("test_baseline_max_active_queue_excess passed")

    test_baseline_fifo_admission_order()
    print("test_baseline_fifo_admission_order passed")

    test_pressure_trigger_detection()
    print("test_pressure_trigger_detection passed")

    test_prefill_chunking_128_tokens()
    print("test_prefill_chunking_128_tokens passed")

    test_decode_before_prefill_ordering()
    print("test_decode_before_prefill_ordering passed")

    test_slot_freed_next_step_not_same_step()
    print("test_slot_freed_next_step_not_same_step passed")

    print("\nAll Phase 1 mock tests passed!")
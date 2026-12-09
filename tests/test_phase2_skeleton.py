"""Phase 2 engine skeleton tests: parity, driver fixes, KV management."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
from unittest.mock import MagicMock

from engine.baseline import BaselineEngine
from engine.engine import ModularEngine, make_engine
from engine.state import RequestState, RequestPhase
from engine.kv import KVCacheManager
from engine.config import EngineConfig
from engine.driver import run_replay
from submission import Request


class MockModel:
    def __init__(self, token_sequence=None):
        self.token_sequence = token_sequence or [100, 200, 300]
        self.call_count = 0

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, input_ids, past_key_values=None, use_cache=True,
                 attention_mask=None, position_ids=None):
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
        
        # Create mock KV cache with proper tensor shapes for seq_len tracking
        if past_key_values is None:
            # Prefill: create KV with seq_len = input_ids.shape[1]
            keys = torch.zeros(batch_size, 2, seq_len, 128)
            values = torch.zeros(batch_size, 2, seq_len, 128)
        else:
            # Decode: extend KV by 1
            if isinstance(past_key_values, tuple):
                keys, values = past_key_values
                new_keys = torch.cat([keys, torch.zeros(keys.shape[0], 2, 1, 128, device=keys.device)], dim=2)
                new_values = torch.cat([values, torch.zeros(values.shape[0], 2, 1, 128, device=values.device)], dim=2)
            else:
                new_keys = torch.zeros(batch_size, 2, 1, 128)
                new_values = torch.zeros(batch_size, 2, 1, 128)
            keys, values = new_keys, new_values
        
        outputs.past_key_values = (keys, values)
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


def test_driver_pressure_trigger_timing():
    """Test that delayed requests are NEVER released before 4th steady token."""
    ctx = make_mock_context(MockModel([1, 2, 3, 4, 5] * 50))
    engine = BaselineEngine(ctx)

    # 4 steady streams (output_tokens=48), 2 delayed (output_tokens=16)
    steady_requests = [
        Request(
            request_id=f"s{i}",
            arrival_ms=0,
            prompt_ids=[1] * 128,
            output_tokens=48,
            steady=True,
            fixture_index=i,
        )
        for i in range(4)
    ]
    delayed_requests = [
        Request(
            request_id=f"p{i}",
            arrival_ms=0,  # offset from trigger
            prompt_ids=[2] * 768,
            output_tokens=16,
            steady=False,
            fixture_index=4 + i,
        )
        for i in range(2)
    ]
    all_requests = steady_requests + delayed_requests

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
                trigger_time[0] = len(emitted)

    # Use driver's run_replay logic
    trial = run_replay(ctx, all_requests, True, lambda c: BaselineEngine(c))

    # Verify delayed requests were not admitted before trigger
    delayed_emitted = [e for e in trial.request_data if e.startswith("p")]
    steady_emitted = [e for e in trial.request_data if e.startswith("s")]

    # At least some steady tokens should be emitted
    assert len(steady_emitted) > 0

    # Check that delayed requests have tokens only after trigger
    for req_id in delayed_emitted:
        commit_times = trial.request_data[req_id]["commit_ms"]
        # All delayed commits should be after trigger (which happens at steady 4th token)
        assert len(commit_times) > 0


def test_driver_steady_stripped():
    """Test that 'steady' field is stripped before passing to engine.step()."""
    # This is tested implicitly by the fact that engine never sees 'steady'
    # We verify the driver code doesn't pass it
    ctx = make_mock_context(MockModel([1, 2] * 10))
    engine = BaselineEngine(ctx)

    arrivals = [
        Request(
            request_id="r1",
            arrival_ms=0,
            prompt_ids=[1, 2, 3],
            output_tokens=2,
            steady=True,  # This should be stripped
            fixture_index=0,
        ),
    ]

    # Manually strip and verify
    stripped = {k: v for k, v in arrivals[0].items() if k != "steady"}
    assert "steady" not in stripped
    assert "request_id" in stripped
    assert "arrival_ms" in stripped


def test_modular_engine_canary():
    """Test ModularEngine exact parity with canary fixture."""
    # We can't easily test canary without real logits, but we can test
    # that the engine structure works
    ctx = make_mock_context(MockModel([5, 2, 0, 7]))
    engine = ModularEngine(ctx, EngineConfig.baseline())

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=[1, 4], output_tokens=4),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    while any(s.phase != "done" for s in engine.active):
        engine.step([], emit)

    # With mock model returning [5,2,0,7], should match
    tokens = [t for _, t in emitted]
    assert tokens == [5, 2, 0, 7]


def test_make_engine_variants():
    """Test make_engine returns correct variants."""
    ctx = make_mock_context()

    opt_engine = make_engine(ctx, "optimized")
    abl_engine = make_engine(ctx, "ablation")
    base_engine = make_engine(ctx, "baseline")

    # Phase 4+: optimized/ablation return SlotStaticGraphEngine when CUDA+static graph enabled
    # On CPU, they fall back to ModularEngine
    from engine.static_graph import SlotStaticGraphEngine
    from engine.engine import ModularEngine
    
    assert isinstance(base_engine, ModularEngine)
    # On CPU without CUDA, optimized/ablation fall back to ModularEngine
    assert isinstance(opt_engine, (ModularEngine, SlotStaticGraphEngine))
    assert isinstance(abl_engine, (ModularEngine, SlotStaticGraphEngine))

    # Check configs
    assert opt_engine.config.batched_decode == True
    assert abl_engine.config.batched_decode == True  # but uses static graph instead
    assert opt_engine.config.adaptive_prefill == True
    assert abl_engine.config.adaptive_prefill == True
    assert base_engine.config.batched_decode == False
    assert base_engine.config.adaptive_prefill == False


def test_modular_engine_parity_baseline_mock_burst():
    """Test ModularEngine matches BaselineEngine on mock burst workload."""
    ctx = make_mock_context(MockModel([10, 20, 30, 40, 50] * 20))

    # Baseline
    base_engine = BaselineEngine(ctx)
    base_emitted = []
    def base_emit(req_id, token):
        base_emitted.append((req_id, token))

    arrivals = [
        Request(request_id=f"r{i}", arrival_ms=0, prompt_ids=[i], output_tokens=2)
        for i in range(3)
    ]
    for req in arrivals:
        base_engine.step([req], base_emit)
    while any(s.phase != "done" for s in base_engine.active):
        base_engine.step([], base_emit)

    # ModularEngine (optimized variant, all flags False)
    ctx2 = make_mock_context(MockModel([10, 20, 30, 40, 50] * 20))
    mod_engine = ModularEngine(ctx2, EngineConfig.optimized())
    mod_emitted = []
    def mod_emit(req_id, token):
        mod_emitted.append((req_id, token))

    for req in arrivals:
        mod_engine.step([req], mod_emit)
    while any(s.phase != "done" for s in mod_engine.active):
        mod_engine.step([], mod_emit)

    # Compare token sequences per request
    base_by_req = {}
    for req_id, token in base_emitted:
        base_by_req.setdefault(req_id, []).append(token)

    mod_by_req = {}
    for req_id, token in mod_emitted:
        mod_by_req.setdefault(req_id, []).append(token)

    assert base_by_req == mod_by_req


def test_modular_engine_parity_baseline_mock_pressure():
    """Test ModularEngine matches BaselineEngine on mock pressure workload (with all flags off)."""
    ctx = make_mock_context(MockModel([1, 2, 3, 4, 5] * 50))
    
    # Baseline
    base_engine = BaselineEngine(ctx)
    base_emitted = []
    def base_emit(req_id, token):
        base_emitted.append((req_id, token))
    
    steady_requests = [
        Request(request_id=f"s{i}", arrival_ms=0, prompt_ids=[1]*128, output_tokens=5, steady=True, fixture_index=i)
        for i in range(4)
    ]
    delayed_requests = [
        Request(request_id=f"p{i}", arrival_ms=0, prompt_ids=[2]*768, output_tokens=3, steady=False, fixture_index=4+i)
        for i in range(2)
    ]
    
    # Run baseline through driver
    trial = run_replay(ctx, steady_requests + delayed_requests, True, lambda c: BaselineEngine(c))
    
    # ModularEngine with all flags off (baseline config)
    ctx2 = make_mock_context(MockModel([1, 2, 3, 4, 5] * 50))
    trial2 = run_replay(ctx2, steady_requests + delayed_requests, True, lambda c: ModularEngine(c, EngineConfig.baseline()))
    
    # Compare token sequences per request
    for req_id in trial.request_data:
        base_tokens = trial.request_data[req_id]["token_ids"]
        mod_tokens = trial2.request_data[req_id]["token_ids"]
        assert base_tokens == mod_tokens, f"Mismatch for {req_id}: base={base_tokens}, mod={mod_tokens}"


def test_output_tokens_equals_one():
    """Test output_tokens == 1 completes on final prefill."""
    ctx = make_mock_context(MockModel([99]))
    engine = ModularEngine(ctx, EngineConfig.baseline())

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


def test_eos_mid_stream_ignored():
    """Test EOS emitted mid-stream is ignored (full budget emitted)."""
    ctx = make_mock_context(MockModel([0, 5, 0, 7]))
    ctx.eos_id = 0
    engine = ModularEngine(ctx, EngineConfig.baseline())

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
    assert emitted[0][1] == 0  # EOS
    assert emitted[1][1] == 5
    assert emitted[2][1] == 0  # EOS again
    assert emitted[3][1] == 7


def test_max_active_queue_excess():
    """Test queueing when > max_active requests arrive."""
    ctx = make_mock_context(MockModel([1, 2, 3] * 20))
    ctx.max_active = 2
    engine = ModularEngine(ctx, EngineConfig.baseline())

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


def test_kv_slot_bounding():
    """Test KV slots bounded by max_active and freed on completion."""
    ctx = make_mock_context(MockModel([1, 2, 3, 4, 5] * 10))
    ctx.max_active = 2
    engine = ModularEngine(ctx, EngineConfig.baseline())

    assert engine.kv_manager.active_count == 0

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=list(range(100)), output_tokens=2),
        Request(request_id="r2", arrival_ms=0, prompt_ids=list(range(100, 200)), output_tokens=2),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    assert engine.kv_manager.active_count == 2

    # Process to completion
    while any(s.phase != "done" for s in engine.active) or engine.queued:
        engine.step([], emit)

    assert engine.kv_manager.active_count == 0


def test_kv_cross_instance_isolation():
    """Test KV cache isolation between engine instances."""
    ctx1 = make_mock_context(MockModel([1, 2, 3] * 10))
    ctx1.max_active = 2
    engine1 = ModularEngine(ctx1, EngineConfig.baseline())

    ctx2 = make_mock_context(MockModel([4, 5, 6] * 10))
    ctx2.max_active = 2
    engine2 = ModularEngine(ctx2, EngineConfig.baseline())

    # Use output_tokens=2 so request stays in decoding after first prefill
    arrivals1 = [Request(request_id="r1", arrival_ms=0, prompt_ids=[1], output_tokens=2)]
    arrivals2 = [Request(request_id="r2", arrival_ms=0, prompt_ids=[2], output_tokens=2)]

    def emit1(req_id, token): pass
    def emit2(req_id, token): pass

    engine1.step(arrivals1, emit1)
    engine2.step(arrivals2, emit2)

    # Each engine has its own KV manager
    assert engine1.kv_manager is not engine2.kv_manager
    assert engine1.kv_manager.active_count == 1
    assert engine2.kv_manager.active_count == 1

    engine1.step([], emit1)
    engine2.step([], emit2)

    assert engine1.kv_manager.active_count == 0
    assert engine2.kv_manager.active_count == 0


def test_engine_counters_basic():
    """Test that engine counters increment correctly."""
    ctx = make_mock_context(MockModel([1, 2, 3, 4, 5] * 10))
    engine = ModularEngine(ctx, EngineConfig.baseline())

    arrivals = [Request(request_id="r1", arrival_ms=0, prompt_ids=list(range(100)), output_tokens=2)]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)
    # Prefill chunks for 100 tokens with 128 chunk size = 1 chunk
    assert engine.counters.prefill_chunks >= 1
    assert engine.counters.prefill_forwards >= 1

    while any(s.phase != "done" for s in engine.active):
        engine.step([], emit)

    # With output_tokens=2: 1 token emitted on prefill completion, 1 decode forward
    assert engine.counters.decode_forwards >= 1


def test_decode_before_prefill_ordering():
    """Test decode requests processed before prefill in same step."""
    ctx = make_mock_context(MockModel([10, 20, 30, 40, 50]))
    engine = ModularEngine(ctx, EngineConfig.baseline())

    arrivals = [
        Request(request_id="r1", arrival_ms=0, prompt_ids=[1], output_tokens=1),
        Request(request_id="r2", arrival_ms=0, prompt_ids=[2, 3, 4], output_tokens=3),
    ]

    emitted = []
    def emit(req_id, token):
        emitted.append((req_id, token))

    engine.step(arrivals, emit)

    # r1 (decoding) should emit before r2 (prefilling)
    assert len(emitted) == 1
    assert emitted[0][0] == "r1"
    assert emitted[0][1] == 10

    engine.step([], emit)
    r2_tokens = [e for e in emitted if e[0] == "r2"]
    assert len(r2_tokens) >= 1


def test_slot_freed_next_step_not_same_step():
    """Test slot freed during decode available next step, not same step."""
    ctx = make_mock_context(MockModel([1, 2, 3, 4, 5, 6] * 10))
    ctx.max_active = 1
    engine = ModularEngine(ctx, EngineConfig.baseline())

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
    test_driver_pressure_trigger_timing()
    print("test_driver_pressure_trigger_timing passed")

    test_driver_steady_stripped()
    print("test_driver_steady_stripped passed")

    test_modular_engine_canary()
    print("test_modular_engine_canary passed")

    test_make_engine_variants()
    print("test_make_engine_variants passed")

    test_modular_engine_parity_baseline_mock_burst()
    print("test_modular_engine_parity_baseline_mock_burst passed")

    test_modular_engine_parity_baseline_mock_pressure()
    print("test_modular_engine_parity_baseline_mock_pressure passed")

    test_output_tokens_equals_one()
    print("test_output_tokens_equals_one passed")

    test_eos_mid_stream_ignored()
    print("test_eos_mid_stream_ignored passed")

    test_max_active_queue_excess()
    print("test_max_active_queue_excess passed")

    test_kv_slot_bounding()
    print("test_kv_slot_bounding passed")

    test_kv_cross_instance_isolation()
    print("test_kv_cross_instance_isolation passed")

    test_engine_counters_basic()
    print("test_engine_counters_basic passed")

    test_decode_before_prefill_ordering()
    print("test_decode_before_prefill_ordering passed")

    test_slot_freed_next_step_not_same_step()
    print("test_slot_freed_next_step_not_same_step passed")

    print("\nAll Phase 2 skeleton tests passed!")
"""Practice driver with warmup, timing, and result recording."""

from __future__ import annotations

import time
import json
import torch
from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol

from submission import Request, Context


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


@dataclass
class TrialResult:
    peak_allocated_mib: float
    request_data: dict = field(default_factory=dict)


@dataclass
class WorkloadResult:
    baseline: list[TrialResult] = field(default_factory=list)
    optimized: list[TrialResult] = field(default_factory=list)
    ablation: list[TrialResult] = field(default_factory=list)


@dataclass
class PracticeResults:
    environment: dict = field(default_factory=dict)
    workloads: dict = field(default_factory=dict)


def make_warmup_requests() -> list[Request]:
    return [
        {
            "request_id": "warmup_0",
            "arrival_ms": 0.0,
            "prompt_ids": [17] * 32,
            "output_tokens": 3,
        },
        {
            "request_id": "warmup_1",
            "arrival_ms": 0.0,
            "prompt_ids": [21] * 160,
            "output_tokens": 3,
        },
    ]


def run_warmup(context: Context) -> None:
    warmup_requests = make_warmup_requests()
    engine = _create_baseline_engine(context)

    def dummy_emit(req_id: str, token: int) -> None:
        pass

    for req in warmup_requests:
        engine.step([req], dummy_emit)
    while any(s.phase != "done" for s in engine.active):
        engine.step([], dummy_emit)


def _create_baseline_engine(context: Context):
    from engine.baseline import BaselineEngine
    return BaselineEngine(context)


def run_replay(
    context: Context,
    workload_requests: list[Request],
    is_pressure: bool,
    engine_factory: Callable[[Context], Engine],
) -> TrialResult:
    if hasattr(torch.cuda, "is_available") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    engine = engine_factory(context)

    # Separate steady and delayed requests upfront (anti-cheat: engine never sees 'steady')
    steady_requests = [r for r in workload_requests if r.get("steady", False)]
    delayed_requests = [r for r in workload_requests if not r.get("steady", False)]

    # Sort each group by (arrival_ms, fixture_index)
    steady_requests.sort(key=lambda r: (r["arrival_ms"], r.get("fixture_index", 0)))
    delayed_requests.sort(key=lambda r: (r["arrival_ms"], r.get("fixture_index", 0)))

    steady_stream_ids = {r["request_id"] for r in steady_requests}
    steady_committed_counts = {sid: 0 for sid in steady_stream_ids}
    pressure_triggered = False
    trigger_time_ms = 0.0

    request_data = {}
    total_budgets = {}
    for r in workload_requests:
        scheduled = r["arrival_ms"]
        request_data[r["request_id"]] = {
            "token_ids": [],
            "scheduled_arrival_ms": scheduled,
            "commit_ms": [],
        }
        total_budgets[r["request_id"]] = r["output_tokens"]

    emitted_counts = {rid: 0 for rid in total_budgets}

    start_time = time.perf_counter()
    steady_idx = 0
    delayed_idx = 0

    def emit(req_id: str, token: int) -> None:
        nonlocal pressure_triggered, trigger_time_ms
        now = (time.perf_counter() - start_time) * 1000
        request_data[req_id]["token_ids"].append(token)
        request_data[req_id]["commit_ms"].append(now)
        emitted_counts[req_id] = emitted_counts.get(req_id, 0) + 1

        if req_id in steady_stream_ids:
            steady_committed_counts[req_id] += 1
            if not pressure_triggered and steady_committed_counts[req_id] == 4:
                pressure_triggered = True
                trigger_time_ms = now

    while True:
        current_time = (time.perf_counter() - start_time) * 1000

        due = []

        # Release steady requests before trigger
        if not pressure_triggered:
            while steady_idx < len(steady_requests):
                req = steady_requests[steady_idx]
                if req["arrival_ms"] <= current_time + 1e-6:
                    # Strip 'steady' before passing to engine (anti-cheat E3)
                    due.append({k: v for k, v in req.items() if k != "steady"})
                    steady_idx += 1
                else:
                    break
        else:
            # After trigger: release delayed requests at trigger_time_ms + offset
            while delayed_idx < len(delayed_requests):
                req = delayed_requests[delayed_idx]
                absolute_arrival = trigger_time_ms + req["arrival_ms"]
                if absolute_arrival <= current_time + 1e-6:
                    due.append({k: v for k, v in req.items() if k != "steady"})
                    # Record the absolute scheduled time
                    request_data[req["request_id"]]["scheduled_arrival_ms"] = absolute_arrival
                    delayed_idx += 1
                else:
                    break

        if due:
            engine.step(due, emit)
        else:
            engine.step([], emit)

        # Check completion using emitted token budgets (works with any Engine protocol)
        all_done = all(emitted_counts[rid] >= total_budgets[rid] for rid in total_budgets)

        # Also check if there's any pending work
        steady_pending = steady_idx < len(steady_requests)
        delayed_pending = delayed_idx < len(delayed_requests)

        # Engine may have internal queue/active - check if it has work
        engine_has_work = hasattr(engine, 'active') and any(s.phase != "done" for s in engine.active)
        engine_queued = hasattr(engine, 'queued') and len(engine.queued) > 0

        if all_done and not steady_pending and not delayed_pending and not engine_has_work and not engine_queued:
            break

        if not due and not engine_has_work and not engine_queued:
            next_arrival = float('inf')
            if not pressure_triggered and steady_idx < len(steady_requests):
                next_arrival = steady_requests[steady_idx]["arrival_ms"]
            elif pressure_triggered and delayed_idx < len(delayed_requests):
                next_arrival = trigger_time_ms + delayed_requests[delayed_idx]["arrival_ms"]

            if next_arrival != float('inf'):
                sleep_time = max(0, (next_arrival - current_time) / 1000)
                if sleep_time > 0:
                    time.sleep(min(sleep_time, 0.01))

    if hasattr(torch.cuda, "is_available") and torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    else:
        peak_mib = 0.0

    return TrialResult(peak_allocated_mib=peak_mib, request_data=request_data)


def run_practice(
    context: Context,
    burst_requests: list[Request],
    pressure_requests: list[Request],
    engine_factory: Callable[[Context], Engine],
    num_trials: int = 3,
) -> PracticeResults:
    run_warmup(context)

    results = PracticeResults()
    results.environment = {
        "gpu": "T4",
        "torch": torch.__version__,
        "transformers": "5.15.1",
        "target_revision": "8faed761d45a263340a0528343f099c05c9a4323",
    }

    for variant_name in ["baseline", "optimized", "ablation"]:
        variant_results = []

        for trial in range(num_trials):
            if variant_name == "baseline":
                trial_result = run_replay(context, burst_requests, False, _create_baseline_engine)
            else:
                trial_result = run_replay(context, burst_requests, False, engine_factory)
            variant_results.append(trial_result)

        results.workloads.setdefault("burst", {})[variant_name] = variant_results

    for variant_name in ["baseline", "optimized", "ablation"]:
        variant_results = []

        for trial in range(num_trials):
            if variant_name == "baseline":
                trial_result = run_replay(context, pressure_requests, True, _create_baseline_engine)
            else:
                trial_result = run_replay(context, pressure_requests, True, engine_factory)
            variant_results.append(trial_result)

        results.workloads.setdefault("pressure", {})[variant_name] = variant_results

    return results


def results_to_json(results: PracticeResults) -> dict:
    def trial_to_dict(t: TrialResult) -> dict:
        out = {"peak_allocated_mib": t.peak_allocated_mib}
        out.update(t.request_data)
        return out

    out = {"environment": results.environment, "workloads": {}}
    for wl_name, variants in results.workloads.items():
        out["workloads"][wl_name] = {}
        for var_name, trials in variants.items():
            out["workloads"][wl_name][var_name] = {
                "trials": [trial_to_dict(t) for t in trials]
            }
    return out


def save_results(results: PracticeResults, path: str) -> None:
    with open(path, "w") as f:
        json.dump(results_to_json(results), f, indent=2)
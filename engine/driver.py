"""Practice driver with warmup, timing, and result recording."""

from __future__ import annotations

import time
import json
import torch
from dataclasses import dataclass, field
from typing import Callable, Literal

from submission import Request, Context
from engine.baseline import BaselineEngine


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
    engine = BaselineEngine(context)

    def dummy_emit(req_id: str, token: int) -> None:
        pass

    for req in warmup_requests:
        engine.step([req], dummy_emit)
    while any(s.phase != "done" for s in engine.active):
        engine.step([], dummy_emit)


def run_replay(
    context: Context,
    workload_requests: list[Request],
    is_pressure: bool,
    engine_factory: Callable[[Context], BaselineEngine],
) -> TrialResult:
    if hasattr(torch.cuda, "is_available") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    engine = engine_factory(context)
    pending = sorted(workload_requests, key=lambda r: (r["arrival_ms"], r["request_id"]))
    active_requests = {r["request_id"]: r for r in workload_requests}

    steady_stream_ids = {r["request_id"] for r in workload_requests if r.get("steady", False)}
    steady_committed_counts = {sid: 0 for sid in steady_stream_ids}
    pressure_triggered = False
    trigger_time_ms = 0.0

    request_data = {}
    for r in workload_requests:
        request_data[r["request_id"]] = {
            "token_ids": [],
            "scheduled_arrival_ms": r["arrival_ms"],
            "commit_ms": [],
        }

    start_time = time.perf_counter()
    next_release_idx = 0

    def emit(req_id: str, token: int) -> None:
        now = (time.perf_counter() - start_time) * 1000
        request_data[req_id]["token_ids"].append(token)
        request_data[req_id]["commit_ms"].append(now)

        if req_id in steady_stream_ids:
            steady_committed_counts[req_id] += 1
            if not pressure_triggered and steady_committed_counts[req_id] == 4:
                pressure_triggered = True
                trigger_time_ms = now

    while next_release_idx < len(pending) or any(
        any(s.phase != "done" for s in engine.active) for _ in [0]
    ):
        current_time = (time.perf_counter() - start_time) * 1000

        if not pressure_triggered:
            due = []
            while next_release_idx < len(pending):
                req = pending[next_release_idx]
                if req["arrival_ms"] <= current_time + 1e-6:
                    due.append(req)
                    next_release_idx += 1
                else:
                    break
        else:
            due = []
            while next_release_idx < len(pending):
                req = pending[next_release_idx]
                if req.get("steady", False):
                    next_release_idx += 1
                    continue
                absolute_arrival = trigger_time_ms + req["arrival_ms"]
                if absolute_arrival <= current_time + 1e-6:
                    req = {**req, "arrival_ms": absolute_arrival}
                    due.append(req)
                    next_release_idx += 1
                else:
                    break

        if due:
            engine.step(due, emit)
        else:
            engine.step([], emit)

        active_has_work = any(s.phase != "done" for s in engine.active)
        queued_has_work = len(engine.queued) > 0
        pending_has_work = next_release_idx < len(pending)

        if not active_has_work and not queued_has_work and not pending_has_work:
            break

        if not active_has_work and not queued_has_work and pending_has_work:
            next_arrival = pending[next_release_idx]["arrival_ms"]
            if pressure_triggered and not pending[next_release_idx].get("steady", False):
                next_arrival = trigger_time_ms + pending[next_release_idx]["arrival_ms"]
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
    engine_factory: Callable[[Context], BaselineEngine],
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
                trial_result = run_replay(context, burst_requests, False, BaselineEngine)
            else:
                trial_result = run_replay(context, burst_requests, False, engine_factory)
            variant_results.append(trial_result)

        results.workloads.setdefault("burst", {})[variant_name] = variant_results

    for variant_name in ["baseline", "optimized", "ablation"]:
        variant_results = []

        for trial in range(num_trials):
            if variant_name == "baseline":
                trial_result = run_replay(context, pressure_requests, True, BaselineEngine)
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
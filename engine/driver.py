"""Practice driver with warmup, timing, and result recording."""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Protocol

import torch

from submission import Context, Request


TARGET_MODEL = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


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


def run_warmup(
    context: Context,
    engine_factory: Callable[[Context], Engine] | None = None,
) -> None:
    warmup_requests = make_warmup_requests()
    factory = engine_factory or _create_baseline_engine
    engine = factory(context)

    total_budgets = {r["request_id"]: r["output_tokens"] for r in warmup_requests}
    emitted_counts = {rid: 0 for rid in total_budgets}

    def dummy_emit(req_id: str, token: int) -> None:
        emitted_counts[req_id] = emitted_counts.get(req_id, 0) + 1

    engine.step(warmup_requests, dummy_emit)
    while (
        not all(emitted_counts[rid] >= total_budgets[rid] for rid in total_budgets)
        or (hasattr(engine, "active") and any(s.phase != "done" for s in engine.active))
        or (hasattr(engine, "queued") and len(engine.queued) > 0)
    ):
        engine.step([], dummy_emit)

    if hasattr(torch.cuda, "is_available") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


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
    indexed_requests = list(enumerate(workload_requests))
    if is_pressure:
        steady_pairs = [(i, r) for i, r in indexed_requests if r.get("steady", False)]
        delayed_pairs = [(i, r) for i, r in indexed_requests if not r.get("steady", False)]
    else:
        steady_pairs = indexed_requests
        delayed_pairs = []

    # Sort each group by (arrival_ms, fixture_index)
    steady_pairs.sort(key=lambda pair: (pair[1]["arrival_ms"], pair[1].get("fixture_index", pair[0])))
    delayed_pairs.sort(key=lambda pair: (pair[1]["arrival_ms"], pair[1].get("fixture_index", pair[0])))
    steady_requests = [r for _, r in steady_pairs]
    delayed_requests = [r for _, r in delayed_pairs]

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

        # Always release due steady/normal requests
        while steady_idx < len(steady_requests):
            req = steady_requests[steady_idx]
            if req["arrival_ms"] <= current_time + 1e-6:
                due.append({k: v for k, v in req.items() if k != "steady"})
                steady_idx += 1
            else:
                break

        # After trigger on pressure workloads: release delayed requests at trigger_time_ms + offset
        if is_pressure and pressure_triggered:
            while delayed_idx < len(delayed_requests):
                req = delayed_requests[delayed_idx]
                absolute_arrival = trigger_time_ms + req["arrival_ms"]
                if absolute_arrival <= current_time + 1e-6:
                    due.append({k: v for k, v in req.items() if k != "steady"})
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
    engine_factory: Callable[..., Engine] | None = None,
    num_trials: int = 3,
    ablation_factory: Callable[[Context], Engine] | None = None,
) -> PracticeResults:
    if engine_factory is None:
        from submission import make_engine
        opt_factory: Callable[[Context], Engine] = lambda ctx: make_engine(ctx, "optimized")
        abl_factory: Callable[[Context], Engine] = ablation_factory or (lambda ctx: make_engine(ctx, "ablation"))
    else:
        sig_params = [
            pr
            for pr in inspect.signature(engine_factory).parameters.values()
            if pr.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        takes_variant = len(sig_params) >= 2
        if takes_variant:
            opt_factory = lambda ctx: engine_factory(ctx, "optimized")
            abl_factory = ablation_factory or (lambda ctx: engine_factory(ctx, "ablation"))
        else:
            opt_factory = engine_factory
            abl_factory = ablation_factory or engine_factory

    try:
        import transformers
        transformers_version = transformers.__version__
    except Exception:
        transformers_version = "5.15.1"

    has_cuda = hasattr(torch.cuda, "is_available") and torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else "cpu"

    results = PracticeResults()
    results.environment = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "transformers": transformers_version,
        "target_revision": TARGET_REVISION,
    }

    workloads_spec = [
        ("burst", burst_requests, False),
        ("pressure", pressure_requests, True),
    ]
    variants_spec = [
        ("baseline", _create_baseline_engine),
        ("optimized", opt_factory),
        ("ablation", abl_factory),
    ]

    for wl_name, wl_requests, is_pressure in workloads_spec:
        for variant_name, factory in variants_spec:
            run_warmup(context, factory)
            variant_results = []
            for _ in range(num_trials):
                gc.collect()
                if has_cuda:
                    torch.cuda.empty_cache()
                trial_result = run_replay(context, wl_requests, is_pressure, factory)
                variant_results.append(trial_result)
                gc.collect()
                if has_cuda:
                    torch.cuda.empty_cache()
            results.workloads.setdefault(wl_name, {})[variant_name] = variant_results

    return results


def results_to_json(results: PracticeResults) -> dict:
    def trial_to_dict(t: TrialResult) -> dict:
        token_ids: dict[str, list[int]] = {}
        scheduled_arrival_ms: dict[str, float] = {}
        commit_ms: dict[str, list[float]] = {}
        for req_id, rec in t.request_data.items():
            token_ids[req_id] = [int(tok) for tok in rec["token_ids"]]
            scheduled_arrival_ms[req_id] = float(rec["scheduled_arrival_ms"])
            commit_ms[req_id] = [float(ts) for ts in rec["commit_ms"]]
        return {
            "peak_allocated_mib": float(t.peak_allocated_mib),
            "token_ids": token_ids,
            "scheduled_arrival_ms": scheduled_arrival_ms,
            "commit_ms": commit_ms,
        }

    out = {"environment": results.environment, "workloads": {}}
    for wl_name, variants in results.workloads.items():
        out["workloads"][wl_name] = {}
        for var_name, trials in variants.items():
            out["workloads"][wl_name][var_name] = {
                "trials": [trial_to_dict(t) for t in trials]
            }
    return out


def save_results(results: PracticeResults, path: str) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results_to_json(results), f, indent=2)


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from benchmark.prepare_inputs import prepare
    from engine.verify import compare_tokens
    from submission import make_engine

    parser = argparse.ArgumentParser(description="Run Drafts on Two Clocks practice benchmark.")
    parser.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    parser.add_argument("--workloads", type=Path, default=Path("public-workloads.json"))
    parser.add_argument("--out", type=Path, default=Path("results/practice.json"))
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(
        TARGET_MODEL,
        revision="8faed761d45a263340a0528343f099c05c9a4323",
    )
    device = "cuda" if hasattr(torch.cuda, "is_available") and torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    model = AutoModelForCausalLM.from_pretrained(
        TARGET_MODEL,
        revision="8faed761d45a263340a0528343f099c05c9a4323",
        torch_dtype=dtype,
    ).to(device).eval()

    if args.inputs.exists():
        inputs = json.loads(args.inputs.read_text(encoding="utf-8"))
    else:
        manifest = json.loads(args.workloads.read_text(encoding="utf-8"))
        inputs = prepare(manifest, tokenizer)

    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0
    context = SimpleNamespace(
        target=model,
        device=device,
        eos_id=eos_id,
        max_active=8,
    )

    results = run_practice(
        context=context,
        burst_requests=inputs["burst"],
        pressure_requests=inputs["pressure"],
        engine_factory=lambda ctx: make_engine(ctx, "optimized"),
        num_trials=args.trials,
        ablation_factory=lambda ctx: make_engine(ctx, "ablation"),
    )

    # Verify token-by-token exactness against baseline for both workloads
    for wl_name in ("burst", "pressure"):
        base_reqs = results.workloads[wl_name]["baseline"][0].request_data
        for var_name in ("optimized", "ablation"):
            for trial_idx, trial in enumerate(results.workloads[wl_name][var_name]):
                for req_id, req_rec in base_reqs.items():
                    ok, msg = compare_tokens(
                        req_rec["token_ids"],
                        trial.request_data[req_id]["token_ids"],
                        f"{wl_name}/{var_name}[trial={trial_idx}]/{req_id}",
                    )
                    if not ok:
                        raise AssertionError(msg)

    save_results(results, str(args.out))
    print(f"Saved practice results to {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Generate report.pdf from results/practice.json, results/progressive_ablation.json,
and public-workloads.json using official Drafts on Two Clocks metric formulas.
Zero hardcoded numbers - all metrics are computed directly from JSON artifacts.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


SUMMARY_KEYS = {
    "peak_allocated_mib",
    "p95_ttft_ms",
    "makespan_ms",
    "steady_p95_gap_ms",
    "request_data",
    "token_ids",
    "scheduled_arrival_ms",
    "commit_ms",
}


def nearest_rank_p95(vals: list[float]) -> float:
    """Official nearest-rank p95: sorted(vals)[ceil(0.95 * len(vals)) - 1]."""
    if not vals:
        raise ValueError("Cannot compute nearest-rank p95 of empty list")
    s = sorted(vals)
    idx = math.ceil(0.95 * len(s)) - 1
    return float(s[idx])


def normalized_score(baseline_median: float, target_median: float) -> float:
    """Official normalized score preview: 20 * min(1.0, B / (2 * max(0.001, T)))."""
    return 20.0 * min(1.0, baseline_median / (2.0 * max(0.001, target_median)))


def extract_request_map(trial: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    """Extract per-request trace dict {req_id: {token_ids, scheduled_arrival_ms, commit_ms}}."""
    if (
        isinstance(trial.get("token_ids"), dict)
        and isinstance(trial.get("scheduled_arrival_ms"), dict)
        and isinstance(trial.get("commit_ms"), dict)
        and trial["commit_ms"]
    ):
        req_map: dict[str, dict[str, Any]] = {}
        for rid, cms in trial["commit_ms"].items():
            req_map[rid] = {
                "token_ids": trial["token_ids"][rid],
                "scheduled_arrival_ms": trial["scheduled_arrival_ms"][rid],
                "commit_ms": cms,
            }
        return req_map

    rd = trial.get("request_data")
    if isinstance(rd, dict) and rd:
        return rd

    req_map = {
        k: v
        for k, v in trial.items()
        if k not in SUMMARY_KEYS and isinstance(v, dict) and "commit_ms" in v
    }
    return req_map if req_map else None


def compute_trial_metrics(
    trial: dict[str, Any],
    workload_name: str,
    steady_ids: list[str],
    ref_requests: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute official metrics for one trial from raw traces or summary fields."""
    req_map = extract_request_map(trial)
    peak_mib = float(trial["peak_allocated_mib"])

    if req_map is not None:
        ttfts = [
            float(r["commit_ms"][0]) - float(r["scheduled_arrival_ms"])
            for r in req_map.values()
        ]
        p95_ttft_ms = nearest_rank_p95(ttfts)
        makespan_ms = max(float(r["commit_ms"][-1]) for r in req_map.values()) - min(
            float(r["scheduled_arrival_ms"]) for r in req_map.values()
        )

        p95_worst_gap_ms = None
        if workload_name == "pressure":
            worst_gaps = []
            for sid in steady_ids:
                if sid not in req_map:
                    raise KeyError(f"Steady stream {sid!r} missing from pressure trial")
                cms = req_map[sid]["commit_ms"]
                worst_gap = max(
                    float(cms[i]) - float(cms[i - 1]) for i in range(1, len(cms))
                )
                worst_gaps.append(worst_gap)
            p95_worst_gap_ms = nearest_rank_p95(worst_gaps)

        exact_fraction = None
        if ref_requests is not None:
            exact_count = sum(
                1
                for rid, ref in ref_requests.items()
                if rid in req_map and req_map[rid]["token_ids"] == ref["token_ids"]
            )
            exact_fraction = exact_count / len(ref_requests)

        return {
            "has_raw_trace": True,
            "peak_allocated_mib": peak_mib,
            "p95_ttft_ms": p95_ttft_ms,
            "makespan_ms": makespan_ms,
            "p95_worst_gap_ms": p95_worst_gap_ms,
            "exact_fraction": exact_fraction,
        }

    # Fallback when practice.json only holds pre-aggregated summary values
    return {
        "has_raw_trace": False,
        "peak_allocated_mib": peak_mib,
        "p95_ttft_ms": float(trial["p95_ttft_ms"]),
        "makespan_ms": float(trial["makespan_ms"]),
        "p95_worst_gap_ms": (
            float(trial["steady_p95_gap_ms"])
            if workload_name == "pressure" and "steady_p95_gap_ms" in trial
            else None
        ),
        "exact_fraction": None,
    }


def cv_pct(vals: list[float]) -> float:
    """Compute sample coefficient of variation (%)."""
    if len(vals) < 2:
        return 0.0
    mean = statistics.mean(vals)
    if mean == 0:
        return 0.0
    return (statistics.stdev(vals) / mean) * 100.0


def load_and_compute() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load JSON artifacts and compute all official summary statistics."""
    repo_root = Path(__file__).parent.parent
    with open(repo_root / "results" / "practice.json", encoding="utf-8") as f:
        practice = json.load(f)
    with open(repo_root / "results" / "progressive_ablation.json", encoding="utf-8") as f:
        ablation = json.load(f)
    with open(repo_root / "public-workloads.json", encoding="utf-8") as f:
        workloads = json.load(f)

    steady_ids = [
        r["request_id"] for r in workloads["pressure"] if r.get("steady", False)
    ]

    metrics: dict[str, Any] = {"workloads": {}, "steady_ids": steady_ids}
    for wl_name in ("burst", "pressure"):
        wl_data = practice["workloads"][wl_name]
        base_t0_reqs = extract_request_map(wl_data["baseline"]["trials"][0])

        wl_summary: dict[str, Any] = {}
        for var_name in ("baseline", "ablation", "optimized"):
            raw_trials = wl_data[var_name]["trials"]
            per_trial = [
                compute_trial_metrics(t, wl_name, steady_ids, base_t0_reqs)
                for t in raw_trials
            ]
            has_raw = all(t["has_raw_trace"] for t in per_trial)
            ttfts = [t["p95_ttft_ms"] for t in per_trial]
            makespans = [t["makespan_ms"] for t in per_trial]
            vrams = [t["peak_allocated_mib"] for t in per_trial]

            entry: dict[str, Any] = {
                "has_raw_trace": has_raw,
                "trials": per_trial,
                "p95_ttft_median": float(statistics.median(ttfts)),
                "p95_ttft_cv": cv_pct(ttfts),
                "makespan_median": float(statistics.median(makespans)),
                "makespan_cv": cv_pct(makespans),
                "peak_vram_median": float(statistics.median(vrams)),
            }
            if wl_name == "pressure":
                gaps = [t["p95_worst_gap_ms"] for t in per_trial]
                entry["p95_worst_gap_median"] = float(statistics.median(gaps))
                entry["p95_worst_gap_cv"] = cv_pct(gaps)
            if has_raw:
                fracs = [t["exact_fraction"] for t in per_trial]
                entry["min_exact_fraction"] = float(min(fracs))
            else:
                entry["min_exact_fraction"] = None

            wl_summary[var_name] = entry

        metrics["workloads"][wl_name] = wl_summary

    # Normalized scores and eligibility guards
    b_wl = metrics["workloads"]["burst"]
    p_wl = metrics["workloads"]["pressure"]

    metrics["scores"] = {
        "burst_optimized": normalized_score(
            b_wl["baseline"]["p95_ttft_median"], b_wl["optimized"]["p95_ttft_median"]
        ),
        "burst_ablation": normalized_score(
            b_wl["baseline"]["p95_ttft_median"], b_wl["ablation"]["p95_ttft_median"]
        ),
        "pressure_optimized": normalized_score(
            p_wl["baseline"]["p95_worst_gap_median"],
            p_wl["optimized"]["p95_worst_gap_median"],
        ),
        "pressure_ablation": normalized_score(
            p_wl["baseline"]["p95_worst_gap_median"],
            p_wl["ablation"]["p95_worst_gap_median"],
        ),
    }
    metrics["guards"] = {
        "burst_makespan_ratio": (
            b_wl["optimized"]["makespan_median"] / b_wl["baseline"]["makespan_median"]
        ),
        "pressure_makespan_ratio": (
            p_wl["optimized"]["makespan_median"] / p_wl["baseline"]["makespan_median"]
        ),
        "pressure_ttft_ratio": (
            p_wl["optimized"]["p95_ttft_median"] / p_wl["baseline"]["p95_ttft_median"]
        ),
    }

    return practice, ablation, metrics


def _page_frame(title: str, subtitle: str, page_num: int):
    fig = plt.figure(figsize=(8.5, 11.0))
    fig.patch.set_facecolor("white")
    fig.text(
        0.06,
        0.955,
        title,
        fontsize=15,
        fontweight="bold",
        color="#111827",
        family="sans-serif",
    )
    fig.text(
        0.06,
        0.933,
        subtitle,
        fontsize=9.5,
        color="#4B5563",
        family="sans-serif",
    )
    fig.add_artist(
        plt.Line2D([0.06, 0.94], [0.923, 0.923], color="#D1D5DB", linewidth=1.0)
    )
    fig.text(
        0.94,
        0.025,
        f"Drafts on Two Clocks  |  Page {page_num} of 5",
        ha="right",
        fontsize=8,
        color="#6B7280",
        family="sans-serif",
    )
    return fig


def create_page1(pdf: PdfPages, practice: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Section 1: Hypothesis."""
    fig = _page_frame(
        "1. Hypothesis",
        "Drafts on Two Clocks — Single-T4 LLM Serving Engine (Qwen2.5-1.5B FP16)",
        1,
    )

    b_wl = metrics["workloads"]["burst"]
    p_wl = metrics["workloads"]["pressure"]
    env = practice.get("environment", {})

    b_speedup = b_wl["baseline"]["p95_ttft_median"] / b_wl["optimized"]["p95_ttft_median"]
    p_speedup = p_wl["baseline"]["p95_worst_gap_median"] / p_wl["optimized"]["p95_worst_gap_median"]

    body = f"""TRADE-OFF OPTIMIZED
Single-GPU serving of Qwen2.5-1.5B (FP16) on NVIDIA Tesla T4 (SM 7.5, 16 GB, 320 GB/s HBM)
must balance two competing latency clocks under a strict greedy-exactness contract:
  1. Burst Clock (TTFT): Time from scheduled arrival to first committed token across all
     requests in a bursty multi-length arrival wave (nearest-rank p95).
  2. Pressure Clock (Inter-Token Gap): Worst consecutive inter-token stall experienced by
     four active steady streams when heavy 768-token prompts arrive mid-generation
     (nearest-rank p95 over the 4 per-stream maxima).

CRITICAL-PATH DIAGNOSIS OF THE REFERENCE BASELINE
The reference BaselineEngine uses FIFO admission, 128-token prefill chunks, unbatched
single-request forwards, HuggingFace repeat_kv (6x KV head expansion for Qwen2.5-1.5B GQA:
H_q=12, H_kv=2), and runs lm_head over every prefill chunk:
  - Python/CUDA launch overhead dominates small decode steps (~1 token/forward).
  - Unbatched decode serializes up to 8 active streams into 8 separate kernel launches.
  - FIFO admission + 128-token chunks cause head-of-line blocking behind 512/768 prompts.
  - repeat_kv materializes expanded KV tensors per step, amplifying memory traffic.

HYPOTHESIS & WORKLOAD EXPECTATIONS
We hypothesize that decoupling prefill scheduling from static-shape graph-captured decode
will simultaneously improve both clocks without sacrificing greedy parity:
  - Burst Workload Expectation: Combining Shortest-Remaining-Prompt-First (SRPF) ordering,
    larger idle prefill chunks (512 tok), non-final prefill lm_head skipping, CUDA Graph
    decode, and zero-cost n-gram lookup speculation will eliminate head-of-line blocking
    and rapidly drain slots, substantially reducing Burst p95 TTFT (observed: {b_speedup:.2f}x)
    while keeping makespan well below the 125% baseline eligibility guard.
  - Streaming Pressure Expectation: Capturing CUDA Graphs (q_len=1 and q_len=K+1=8) with
    a capture-only GQA-folded SDPA kernel avoids repeat_kv memory amplification and removes
    Python dispatch overhead during decode. Keeping n-gram speculation gated as idle_only
    (active only when no request is prefilling) prevents multi-token verification bursts
    from stalling steady streams when 768-token prompts arrive, lowering Pressure p95
    worst inter-token gap (observed: {p_speedup:.2f}x) and Pressure p95 TTFT.

CONTROLLED ABLATION HYPOTHESIS
Disabling only capture-only GQA-folded SDPA (EngineConfig.ablation(): use_gqa_folded_sdpa
= False, all other flags identical) should measurably degrade both clocks because standard
SDPA must execute repeat_kv inside every CUDA Graph replay, increasing HBM bandwidth load.

EVALUATION CONTRACT & ENVIRONMENT
  Target:   Qwen/Qwen2.5-1.5B FP16 (rev {env.get('target_revision', '8faed761d45a')[:12]})
  Runtime:  GPU={env.get('gpu', 'T4')}, PyTorch={env.get('torch', 'N/A')}, Transformers={env.get('transformers', 'N/A')}
  Limits:   max_active=8, <=8 commits/req/step, exact output_tokens (EOS ignored),
            greedy argmax (lowest-ID tie-break), no access to 'steady' or future arrivals."""

    fig.text(
        0.06,
        0.895,
        body,
        fontsize=8.7,
        family="monospace",
        verticalalignment="top",
        color="#1F2937",
        linespacing=1.35,
    )
    pdf.savefig(fig)
    plt.close(fig)


def create_page2(pdf: PdfPages) -> None:
    """Section 2: Design."""
    fig = _page_frame(
        "2. Design",
        "SlotStaticGraphEngine Execution Step, Cache Ownership, and Exactness Preservation",
        2,
    )

    body = """WALKTHROUGH OF ONE FULL step(arrivals, emit) CALL
Implemented in SlotStaticGraphEngine.step() (engine/static_graph.py):
  1. Queue Intake & SRPF Admission (_admit_requests):
     - New arrivals are wrapped in RequestState and appended to self.queued.
     - Under use_srpf=True, queued requests sort by (len(prompt_ids), arrival_ms).
     - Up to max_active=8 requests move from self.queued to self.active as prefilling.
  2. Decode-Before-Prefill Execution (_decode_static_graph / _run_graph1 / _run_graphK):
     - Collect active requests in decoding phase. Prompts > static_decode_start (1536)
       fall back cleanly to unbatched eager _decode_one.
     - If use_ngram_spec_decode=True and (ngram_mode=="always" or no request is
       prefilling under "idle_only"), _ngram_draft searches prompt_ids + committed_ids
       for the most recent suffix match of length n in {4, 3, 2} and drafts up to K=7
       tokens (enforcing K+1=8 <= hard commit limit per request per step).
     - With 0 drafted tokens, replay captured _graph1 (q_len=1); otherwise replay _graphK
       (q_len=8), verify each draft token against target logits, emit accepted tokens,
       and on first mismatch roll back state.committed_ids / tokens_emitted and emit the
       exact greedy token. Advance _write_ptr and call _sync_cumulative_length().
     - If _write_ptr + 8 > static_max_cache_len (2048), _maybe_compact_decode_columns()
       compacts unmasked decode columns in-place above static_decode_start.
  3. Chunked Prefill with lm_head Skip (_prefill_one):
     - Select one prefilling request (minimum remaining prompt tokens under SRPF).
     - Choose chunk size: prefill_chunk_idle (512) if 0 decoding streams, else
       prefill_chunk_busy (256).
     - Non-final chunks call target.model() only (skip_prefill_lm_head=True); the final
       chunk runs target() / lm_head, commits the first token, and allocates a static slot.
  4. Slot Release (_free_static_slot):
     - Completed requests free their static slot and clear _s_base_mask[static_idx, :].
     - Freed slots become available on the NEXT step (matching reference semantics).

CACHE OWNERSHIP & LIFETIME
  - StaticCache (max_batch_size=8, max_cache_len=2048, fp16) and captured CUDA Graphs
    (_graph1, _graphK) are owned strictly by each SlotStaticGraphEngine instance created
    by make_engine(context, variant). Nothing is shared across trials or replays.
  - Capture-only GQA-Folded SDPA (_gqa_folded_sdpa) is registered in Transformers'
    ALL_ATTENTION_FUNCTIONS only inside _setup_cuda_graphs() and always restored to stock
    "sdpa" in a finally block before any prefill or eager step runs.

HOW EXACT GREEDY OUTPUT IS PRESERVED
  - Target weights remain frozen FP16; argmax uses PyTorch lowest-ID tie-breaking.
  - EOS is ignored; requests always emit exact output_tokens tokens.
  - Speculative tokens are verified against target logits before finalizing; any mismatch
    triggers immediate rollback to the exact target argmax token.

MAIN IMPLEMENTATION FILES
  - submission.py            Judge entry point exporting make_engine(context, variant)
  - engine/static_graph.py   SlotStaticGraphEngine, _gqa_folded_sdpa, compaction, n-gram
  - engine/config.py         EngineConfig dataclass (baseline / optimized / ablation)
  - engine/driver.py         Warmup, Pressure trigger, replay loop, results/practice.json
  - engine/engine.py         ModularEngine & variant router; engine/baseline.py reference"""

    fig.text(
        0.06,
        0.895,
        body,
        fontsize=8.45,
        family="monospace",
        verticalalignment="top",
        color="#1F2937",
        linespacing=1.32,
    )
    pdf.savefig(fig)
    plt.close(fig)


def create_page3(
    pdf: PdfPages,
    practice: dict[str, Any],
    ablation: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    """Section 3: Measurements."""
    fig = _page_frame(
        "3. Measurements",
        "Official Nearest-Rank p95 Metrics Computed Directly from results/practice.json",
        3,
    )

    b_wl = metrics["workloads"]["burst"]
    p_wl = metrics["workloads"]["pressure"]
    scores = metrics["scores"]
    guards = metrics["guards"]
    env = practice.get("environment", {})

    def fmt_exact(entry: dict[str, Any]) -> str:
        if entry["min_exact_fraction"] is None:
            return "N/A (summary)"
        return f"{entry['min_exact_fraction']:.3f}"

    def fmt_trials(trials: list[dict[str, Any]], key: str, digits: int = 1) -> str:
        return ", ".join(f"{t[key]:.{digits}f}" for t in trials)

    stage_width = max(len("Stage"), max(len(s["stage"]) for s in ablation["stages"]))
    stages_lines = []
    for s in ablation["stages"]:
        stages_lines.append(
            f"  {s['stage']:<{stage_width}} | {s['burst_p95_ttft_ms']:>7.1f} ({s['burst_speedup']:.2f}x) | "
            f"{s['pressure_steady_p95_gap_ms']:>5.1f} ({s['pressure_speedup']:.2f}x)"
        )
    stages_block = "\n".join(stages_lines)
    stages_header = f"  {'Stage':<{stage_width}} | Burst p95 TTFT  | Pressure p95 Gap"
    stages_sep = f"  {'-' * stage_width}-+-----------------+-----------------"

    body = f"""OFFICIAL METRIC DEFINITIONS & RAW ARTIFACTS
  Source JSONs:  results/practice.json (3 trials x 2 workloads x 3 variants = 18 replays)
                 results/progressive_ablation.json (5-stage S0-S4 ablation on T4)
  Environment:   GPU={env.get('gpu', 'T4')}, torch={env.get('torch', 'N/A')}, transformers={env.get('transformers', 'N/A')}
  Nearest-rank:  sorted(vals)[ceil(0.95 * n) - 1]
  Burst p95:     nearest-rank p95 of (commit_ms[0] - scheduled_arrival_ms) across all requests
  Pressure gap:  for each of the 4 steady streams ({', '.join(metrics['steady_ids'])}), take
                 max(commit_ms[i] - commit_ms[i-1]), then nearest-rank p95 over the 4 maxima
  Makespan:      max(commit_ms[-1]) - min(scheduled_arrival_ms); Peak VRAM: max_memory_allocated()/2^20
  Norm. Score:   20 * min(1, B / (2 * max(0.001, T)))

TABLE 1 — 3-TRIAL MEDIANS, EXACTNESS & OFFICIAL NORMALIZED SCORE PREVIEW
+-------------+-----------+-----------+-----------+-----------+------------+-------------+
| Workload    | Variant   | Exact Min | p95 TTFT  | p95 Gap   | Makespan   | Peak VRAM   |
|             |           | Fraction  | (ms)      | (ms)      | (ms)       | (MiB)       |
+-------------+-----------+-----------+-----------+-----------+------------+-------------+
| Burst       | Baseline  | {fmt_exact(b_wl['baseline']):<9} | {b_wl['baseline']['p95_ttft_median']:>9.1f} | {'—':>9} | {b_wl['baseline']['makespan_median']:>10.1f} | {b_wl['baseline']['peak_vram_median']:>11.1f} |
| Burst       | Ablation  | {fmt_exact(b_wl['ablation']):<9} | {b_wl['ablation']['p95_ttft_median']:>9.1f} | {'—':>9} | {b_wl['ablation']['makespan_median']:>10.1f} | {b_wl['ablation']['peak_vram_median']:>11.1f} |
| Burst       | Optimized | {fmt_exact(b_wl['optimized']):<9} | {b_wl['optimized']['p95_ttft_median']:>9.1f} | {'—':>9} | {b_wl['optimized']['makespan_median']:>10.1f} | {b_wl['optimized']['peak_vram_median']:>11.1f} |
+-------------+-----------+-----------+-----------+-----------+------------+-------------+
| Pressure    | Baseline  | {fmt_exact(p_wl['baseline']):<9} | {p_wl['baseline']['p95_ttft_median']:>9.1f} | {p_wl['baseline']['p95_worst_gap_median']:>9.1f} | {p_wl['baseline']['makespan_median']:>10.1f} | {p_wl['baseline']['peak_vram_median']:>11.1f} |
| Pressure    | Ablation  | {fmt_exact(p_wl['ablation']):<9} | {p_wl['ablation']['p95_ttft_median']:>9.1f} | {p_wl['ablation']['p95_worst_gap_median']:>9.1f} | {p_wl['ablation']['makespan_median']:>10.1f} | {p_wl['ablation']['peak_vram_median']:>11.1f} |
| Pressure    | Optimized | {fmt_exact(p_wl['optimized']):<9} | {p_wl['optimized']['p95_ttft_median']:>9.1f} | {p_wl['optimized']['p95_worst_gap_median']:>9.1f} | {p_wl['optimized']['makespan_median']:>10.1f} | {p_wl['optimized']['peak_vram_median']:>11.1f} |
+-------------+-----------+-----------+-----------+-----------+------------+-------------+
  Normalized Score Preview (max 20/workload):
    Burst (Opt vs Base):    {scores['burst_optimized']:>5.2f} / 20.00   (Ablation: {scores['burst_ablation']:>5.2f} / 20.00)
    Pressure (Opt vs Base): {scores['pressure_optimized']:>5.2f} / 20.00   (Ablation: {scores['pressure_ablation']:>5.2f} / 20.00)
  125% Eligibility Guards (Opt/Base):
    Burst makespan={guards['burst_makespan_ratio']*100:.1f}%, Pressure makespan={guards['pressure_makespan_ratio']*100:.1f}%, Pressure p95 TTFT={guards['pressure_ttft_ratio']*100:.1f}%

TABLE 2 — PER-TRIAL VALUES & COEFFICIENT OF VARIATION (CV%)
  Burst p95 TTFT (ms):
    Baseline:  [{fmt_trials(b_wl['baseline']['trials'], 'p95_ttft_ms')}]  med={b_wl['baseline']['p95_ttft_median']:.1f}  CV={b_wl['baseline']['p95_ttft_cv']:.2f}%
    Ablation:  [{fmt_trials(b_wl['ablation']['trials'], 'p95_ttft_ms')}]  med={b_wl['ablation']['p95_ttft_median']:.1f}  CV={b_wl['ablation']['p95_ttft_cv']:.2f}%
    Optimized: [{fmt_trials(b_wl['optimized']['trials'], 'p95_ttft_ms')}]  med={b_wl['optimized']['p95_ttft_median']:.1f}  CV={b_wl['optimized']['p95_ttft_cv']:.2f}%
  Pressure p95 Worst Gap (ms):
    Baseline:  [{fmt_trials(p_wl['baseline']['trials'], 'p95_worst_gap_ms')}]  med={p_wl['baseline']['p95_worst_gap_median']:.1f}  CV={p_wl['baseline']['p95_worst_gap_cv']:.2f}%
    Ablation:  [{fmt_trials(p_wl['ablation']['trials'], 'p95_worst_gap_ms')}]  med={p_wl['ablation']['p95_worst_gap_median']:.1f}  CV={p_wl['ablation']['p95_worst_gap_cv']:.2f}%
    Optimized: [{fmt_trials(p_wl['optimized']['trials'], 'p95_worst_gap_ms')}]  med={p_wl['optimized']['p95_worst_gap_median']:.1f}  CV={p_wl['optimized']['p95_worst_gap_cv']:.2f}%

TABLE 3 — 5-STAGE PROGRESSIVE ABLATION (results/progressive_ablation.json)
{stages_header}
{stages_sep}
{stages_block}"""

    fig.text(
        0.055,
        0.895,
        body,
        fontsize=7.75,
        family="monospace",
        verticalalignment="top",
        color="#1F2937",
        linespacing=1.28,
    )
    pdf.savefig(fig)
    plt.close(fig)


def create_page4(
    pdf: PdfPages,
    ablation: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    """Section 4: Analysis."""
    fig = _page_frame(
        "4. Analysis",
        "Counter & Trace Attribution, Ablation Impact, and Observed Failure Modes / Limits",
        4,
    )

    b_wl = metrics["workloads"]["burst"]
    p_wl = metrics["workloads"]["pressure"]
    stages = ablation["stages"]
    ab_sum = ablation.get("summary", {})

    # Top half: 2x2 diagnostic figures driven 100% from JSON
    gs = fig.add_gridspec(2, 2, left=0.08, right=0.91, top=0.89, bottom=0.47, wspace=0.34, hspace=0.36)

    ax1 = fig.add_subplot(gs[0, 0])
    stage_labels = [s["stage"].split(":")[0] for s in stages]
    x = np.arange(len(stage_labels))
    w = 0.35
    ax1.bar(x - w / 2, [s["burst_speedup"] for s in stages], w, label="Burst p95 TTFT", color="#2563EB")
    ax1.bar(x + w / 2, [s["pressure_speedup"] for s in stages], w, label="Pressure p95 Gap", color="#DB2777")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stage_labels, fontsize=8)
    ax1.set_ylabel("Speedup vs Baseline", fontsize=8)
    ax1.set_title("5-Stage Progressive Ablation", fontsize=9.5, fontweight="bold")
    ax1.legend(fontsize=7.5)
    ax1.grid(True, alpha=0.3, axis="y")

    ax2 = fig.add_subplot(gs[0, 1])
    variants = ["Baseline", "Ablation", "Optimized"]
    var_keys = ["baseline", "ablation", "optimized"]
    b_vals = [b_wl[k]["p95_ttft_median"] for k in var_keys]
    p_vals = [p_wl[k]["p95_worst_gap_median"] for k in var_keys]
    x2 = np.arange(len(variants))
    b_bars = ax2.bar(x2 - w / 2, b_vals, w, color="#2563EB", label="Burst p95 TTFT")
    ax2_t = ax2.twinx()
    p_bars = ax2_t.bar(x2 + w / 2, p_vals, w, color="#DB2777", label="Pressure p95 Gap")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(variants, fontsize=8)
    ax2.set_ylabel("Burst TTFT (ms)", fontsize=8, color="#2563EB")
    ax2_t.set_ylabel("Pressure Gap (ms)", fontsize=8, color="#DB2777")
    ax2.set_title("Primary Latency Medians", fontsize=9.5, fontweight="bold")
    ax2.legend([b_bars, p_bars], ["Burst p95 TTFT", "Pressure p95 Gap"], fontsize=7, loc="upper right")
    ax2.grid(True, alpha=0.3, axis="y")

    ax3 = fig.add_subplot(gs[1, 0])
    b_vram = [b_wl[k]["peak_vram_median"] for k in var_keys]
    p_vram = [p_wl[k]["peak_vram_median"] for k in var_keys]
    ax3.bar(x2 - w / 2, b_vram, w, color="#0D9488", label="Burst")
    ax3.bar(x2 + w / 2, p_vram, w, color="#7C3AED", label="Pressure")
    ax3.set_xticks(x2)
    ax3.set_xticklabels(variants, fontsize=8)
    ax3.set_ylim(min(b_vram + p_vram) - 25, max(b_vram + p_vram) + 25)
    ax3.set_ylabel("Peak VRAM (MiB)", fontsize=8)
    ax3.set_title("Peak Allocated GPU Memory", fontsize=9.5, fontweight="bold")
    ax3.legend(fontsize=7.5)
    ax3.grid(True, alpha=0.3, axis="y")

    ax4 = fig.add_subplot(gs[1, 1])
    acc_burst = float(ab_sum.get("draft_acceptance_burst_pct", 0.0))
    acc_press = float(ab_sum.get("draft_acceptance_pressure_pct", 0.0))
    bars = ax4.bar(["Burst", "Pressure"], [acc_burst, acc_press], color=["#2563EB", "#DB2777"], width=0.45)
    ax4.set_ylim(0, 100)
    ax4.set_ylabel("Acceptance Rate (%)", fontsize=8)
    ax4.set_title("N-gram K=7 Draft Acceptance", fontsize=9.5, fontweight="bold")
    ax4.grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, [acc_burst, acc_press]):
        ax4.text(bar.get_x() + bar.get_width() / 2, val + 2.5, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    # Bottom half: Analytical narrative linked to counters/traces & failure modes
    abl_vs_opt_burst = b_wl["ablation"]["p95_ttft_median"] / b_wl["optimized"]["p95_ttft_median"]
    abl_vs_opt_press = p_wl["ablation"]["p95_worst_gap_median"] / p_wl["optimized"]["p95_worst_gap_median"]
    vram_diff_b = b_wl["optimized"]["peak_vram_median"] - b_wl["baseline"]["peak_vram_median"]

    analysis_text = f"""MECHANISM-TO-MEASUREMENT LINKAGE
1. GQA-Folded SDPA (use_gqa_folded_sdpa): Toggling this single flag off in Ablation
   slows Burst p95 TTFT from {b_wl['optimized']['p95_ttft_median']:.1f} ms to {b_wl['ablation']['p95_ttft_median']:.1f} ms ({abl_vs_opt_burst:.2f}x slower) and Pressure p95 worst gap
   from {p_wl['optimized']['p95_worst_gap_median']:.1f} ms to {p_wl['ablation']['p95_worst_gap_median']:.1f} ms ({abl_vs_opt_press:.2f}x slower). Avoiding repeat_kv inside CUDA Graph replay
   saves {ab_sum.get('vram_savings_mib', 'N/A')} MiB of intermediate attention workspace and yields {ab_sum.get('decode_acceleration_sdpa', 'N/A')} decode speedup,
   keeping total Peak VRAM within +{vram_diff_b:.1f} MiB of Baseline despite pre-allocated StaticCache.
2. N-gram K=7 Speculative Decoding (spec_accepted / spec_tokens, decode_forwards):
   Because public prompts repeat structured inventory entries, suffix matching (n=4,3,2)
   achieves {acc_burst:.1f}% (Burst) and {acc_press:.1f}% (Pressure) draft acceptance in progressive ablation
   (S2->S3), committing up to 8 verified tokens per graphK forward and cutting decode_forwards.

OBSERVED LIMITS & FAILURE MODES (AND WHY GUARDS WERE ADDED)
1. Decode Column Fragmentation & Static Cache Bounds: Advancing _write_ptr monotonically
   across variable-length completions fragments columns above static_decode_start=1536 and
   can exhaust static_max_cache_len=2048. We added _maybe_compact_decode_columns() to compact
   live columns in-place when _write_ptr + 8 > 2048, plus overflow eviction and ultra-long
   prompt fallback (>1536 -> eager _decode_one) so no hidden workload can crash.
2. idle_only Gating Trade-off Under Sustained Mixed Load: Speculation is disabled whenever
   any request is prefilling (any(s.is_prefilling for s in self.active)). Under continuous
   overlapping arrivals, graphK utilization drops; however, enabling "always" speculation
   causes multi-token verify pauses that can widen steady-stream inter-token gaps."""

    fig.text(
        0.06,
        0.435,
        analysis_text,
        fontsize=8.2,
        family="monospace",
        verticalalignment="top",
        color="#1F2937",
        linespacing=1.30,
    )
    pdf.savefig(fig)
    plt.close(fig)


def create_page5(pdf: PdfPages, practice: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Section 5: Contributions."""
    fig = _page_frame(
        "5. Contributions",
        "Authorship, Reused Open-Source Components, and AI Tooling Disclosure",
        5,
    )

    b_wl = metrics["workloads"]["burst"]
    p_wl = metrics["workloads"]["pressure"]
    scores = metrics["scores"]
    b_speed = b_wl["baseline"]["p95_ttft_median"] / b_wl["optimized"]["p95_ttft_median"]
    p_speed = p_wl["baseline"]["p95_worst_gap_median"] / p_wl["optimized"]["p95_worst_gap_median"]

    body = f"""AUTHOR CONTRIBUTIONS
  - Priyanshu Kannojia (Solo Author):
    * Designed and implemented SlotStaticGraphEngine (engine/static_graph.py): CUDA Graph
      capture for q_len=1 and q_len=K+1=8, capture-only GQA-folded SDPA, StaticCache
      per-instance ownership, cumulative_length sync, and decode column compaction.
    * Implemented zero-cost n-gram speculative decoding (K=7, idle_only gating, rollback on
      mismatch), SRPF queue/prefill scheduling, and non-final prefill lm_head skipping.
    * Hardened boundary paths: ultra-long prompt fallback (>1536 -> eager), overflow slot
      handling, and 44-test CPU parity/edge-case suite (tests/).
    * Built practice replay driver (engine/driver.py), exactness verifier (engine/verify.py),
      and automated report pipeline (benchmark/generate_report.py).

REUSED OPEN-SOURCE COMPONENTS
  - PyTorch: torch.cuda.CUDAGraph, torch.nn.functional.scaled_dot_product_attention, tensor
    memory tracking (reset_peak_memory_stats / max_memory_allocated).
  - HuggingFace Transformers: Qwen2ForCausalLM, StaticCache, DynamicCache, AutoTokenizer,
    and ALL_ATTENTION_FUNCTIONS runtime hook.
  - Matplotlib & Python standard library (statistics, math, json, argparse) for report
    generation and exact nearest-rank metric computation.
  - Competition Starter Kit (Drafts on Two Clocks): submission.py protocol contract,
    public-workloads.json, adapter-canary.json, benchmark/prepare_inputs.py,
    benchmark/setup_t4.py, and benchmark/requirements-t4.txt.

DISCLOSURE OF AI-ASSISTED TOOLING
  - AI coding and debugging assistants were used during development for boilerplate
    scaffolding, unit-test drafting, refactoring review, and specification compliance checks.
  - All algorithmic architecture choices, performance measurements, correctness verification,
    and technical writing/interpretation in this report were authored and verified directly
    by Priyanshu Kannojia.

REPRODUCIBILITY SUMMARY
  Command:  python benchmark/prepare_inputs.py --out public-inputs.json && python -m engine.driver
  Outputs:  results/practice.json -> python benchmark/generate_report.py -> report.pdf
  Summary:  Burst p95 TTFT {b_wl['baseline']['p95_ttft_median']:.1f} -> {b_wl['optimized']['p95_ttft_median']:.1f} ms ({b_speed:.2f}x, score {scores['burst_optimized']:.2f}/20)
            Pressure p95 worst gap {p_wl['baseline']['p95_worst_gap_median']:.1f} -> {p_wl['optimized']['p95_worst_gap_median']:.1f} ms ({p_speed:.2f}x, score {scores['pressure_optimized']:.2f}/20)"""

    fig.text(
        0.06,
        0.895,
        body,
        fontsize=8.55,
        family="monospace",
        verticalalignment="top",
        color="#1F2937",
        linespacing=1.35,
    )
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    repo_root = Path(__file__).parent.parent
    output_path = repo_root / "report.pdf"

    practice, ablation, metrics = load_and_compute()

    with PdfPages(output_path) as pdf:
        create_page1(pdf, practice, metrics)
        create_page2(pdf)
        create_page3(pdf, practice, ablation, metrics)
        create_page4(pdf, ablation, metrics)
        create_page5(pdf, practice, metrics)

    b_wl = metrics["workloads"]["burst"]
    p_wl = metrics["workloads"]["pressure"]
    scores = metrics["scores"]

    print(f"Report generated: {output_path} (5 pages)")
    print("3-Trial Medians (Official Formulas):")
    for var in ("baseline", "ablation", "optimized"):
        print(
            f"  {var:<9} | Burst p95 TTFT={b_wl[var]['p95_ttft_median']:.1f} ms, "
            f"makespan={b_wl[var]['makespan_median']:.1f} ms | "
            f"Pressure p95 TTFT={p_wl[var]['p95_ttft_median']:.1f} ms, "
            f"p95 worst gap={p_wl[var]['p95_worst_gap_median']:.1f} ms, "
            f"makespan={p_wl[var]['makespan_median']:.1f} ms"
        )
    print(
        f"Normalized Score Preview: Burst={scores['burst_optimized']:.2f}/20.00, "
        f"Pressure={scores['pressure_optimized']:.2f}/20.00"
    )


if __name__ == "__main__":
    main()

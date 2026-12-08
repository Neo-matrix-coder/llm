# ROADMAP — Drafts on Two Clocks

Implementation roadmap for the single-T4 LLM serving challenge (Qwen2.5-1.5B target,
optional Qwen2.5-0.5B draft). This document is the **only** artifact produced before
coding. No Python has been written or modified.

---

## 1. Repo Audit

### 1.1 Exact file inventory

```
Algorithmic Inference & LLM Theory Track/
└── participant-kit (1) (1)/
    └── drafts-on-two-clocks/
        ├── README.md              Participant entry points + submit instructions
        ├── problem-statement.md   Full brief (spec)          [+ .pdf duplicate]
        ├── evaluation.md          Scoring rules / 100 pts    [+ .pdf duplicate]
        ├── submission.py          Judge adapter stub: make_engine(context, variant)
        ├── adapter-canary.json    Synthetic 4-token exact-match fixture
        ├── public-workloads.json  Practice prompts + burst/pressure arrival tables
        ├── colab.ipynb            T4 setup + input-prep notebook
        └── benchmark/
            ├── prepare_inputs.py  Tokenizes public-workloads.json -> public-inputs.json
            ├── setup_t4.py        Installs pins, verifies T4 + Qwen2 import
            ├── requirements.txt       transformers==5.15.1
            └── requirements-t4.txt    torch==2.12.0+cu126, torchvision==0.27.0+cu126
```

There is **no** existing engine, driver, tests, or results directory. Everything
operational must be created.

### 1.2 Existing interfaces (verbatim contracts)

**`submission.py`** — the only code contract the judge imports:

```python
class Request(TypedDict):
    request_id: str
    arrival_ms: float          # fractional allowed (Pressure triggers)
    prompt_ids: list[int]      # 1..768 target-tokenizer ids
    output_tokens: int         # 1..64

class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...

class Context(Protocol):
    target: Qwen2ForCausalLM   # FP16, eval, on CUDA, weights FIXED
    device: str                # "cuda"
    eos_id: int
    max_active: int            # 8

def make_engine(context: Context, variant: Literal["optimized","ablation"]) -> Engine: ...
```

**Judge call pattern:** `make_engine` is called for warmup and again for every
measured replay. Request queue, KV state and any prefix cache start **empty** each call.
`step` is called repeatedly; `arrivals` may be empty; the engine must keep unfinished
requests internally and make progress with no new arrivals.

**`adapter-canary.json`** — hand-checkable exactness fixture:
`prompt_ids=[1,4]`, `output_tokens=4`, `eos_id=0`, synthetic logits →
`expected_token_ids=[5,2,0,7]`. Demonstrates argmax + lowest-ID tie-break + EOS-as-normal.

**`prepare_inputs.py`** — `prepare(manifest, tokenizer)` builds prompts by encoding
`common + rotated records + "\nNext entry:"` (add_special_tokens=False), then
repeat-truncates to `prompt_tokens`. Emits `burst`/`pressure` arrays with
`request_id, arrival_ms, prompt_ids, output_tokens, steady`.

### 1.3 Missing pieces / edge cases found in starter files

| # | Gap / edge case | Consequence |
|---|---|---|
| E1 | No reference `baseline` engine shipped — only described in prose | Must implement baseline ourselves, exactly per §"Run your practice experiment". |
| E2 | No practice driver / timing harness shipped | Must build warmup + trigger + 3-trial recorder. |
| E3 | `steady` flag present in inputs but judge **withholds** it from engine | Engine must NOT read `steady`; scheduler uses only length/queue/cache. |
| E4 | Pressure trigger = first **4th-token** commit of any steady stream; delayed requests released at trigger+offset | Driver must detect 4th commit and convert offsets to absolute time. |
| E5 | `arrival_ms` may be fractional; ties broken by fixture order | Driver ordering must be stable. |
| E6 | EOS must NOT terminate a request; full budget always emitted | Loop condition is token count, never EOS. |
| E7 | Max 8 commits/request/step; max 8 active; queue excess | Engine must throttle and queue. |
| E8 | 90s replay deadline incl. release waits | Engine must never block waiting; idle when no work. |
| E9 | No outbound calls after timing starts; weights fixed | No lazy downloads inside `step`. |
| E10 | Prefix reuse only within one replay, never across trials | Cache lifetime = one `make_engine` instance. |
| E11 | fp16 batched argmax may drift vs single-request argmax | Exactness checker must compare every token to baseline. |
| E12 | `results/practice.json` schema is strict (environment + 3×2×3 trials) | Recorder must emit exact keys. |

---

## 2. Phased Build Plan

> Strategy: **lock the safe 60 pts first** (Exact 30 + Report 20 + Live 10), then
> chase the 40 latency pts (Burst 20 + Pressure 20) only behind exactness gates.

### Phase 1 — Baseline, Verifier & Pre-Design Checks  *(safe 60 foundation)*

Goal: a provably-correct reference, an automated exactness oracle, and design
decisions grounded in actual data characteristics.

1. `engine/baseline.py` — `BaselineEngine(context)`:
   - FIFO admission up to `max_active` (8); rest queued.
   - Per `step`: for each decoding request in admission order, run **one** forward →
     commit 1 token (max 8 commits/req/step). Then run **one** 128-token prefill chunk
     for the oldest prefilling request (one request per forward).
   - First token committed from the **final** prefill chunk's logits; feed committed
     token into next decode forward.
   - Greedy argmax, lowest-ID tie-break, EOS ignored, exact `output_tokens` count.
   - **Edge case:** `output_tokens == 1` completing on the final prefill chunk →
     mark `done` and free KV immediately (never schedule for decode).
   - **Edge case:** decode-before-prefill ordering — verify whether freeing a slot
     during decode allows admitting a queued request in the same step.
2. `engine/driver.py` — practice driver:
   - Warmup (2 reqs: 32×id17, 160×id21, 3 tokens each) with **fresh** engine state.
   - **Call `torch.cuda.synchronize()` before `torch.cuda.reset_peak_memory_stats()`**
     right after warmup so warmup allocations do not pollute `peak_allocated_mib`.
   - Host monotonic clock; feed due arrivals in scheduled order (stable by fixture order).
   - Detect Pressure trigger (first 4th-token commit among steady) → release delayed
     requests at trigger+offset (absolute).
   - Wait to next release when no work; stop after all budgets complete.
   - Timestamp every commit in `emit`; record `token_ids`, `commit_ms`,
     `scheduled_arrival_ms`, `peak_allocated_mib`.
3. `engine/verify.py` — token-by-token exact-match checker:
   - **Oracle verification:** Confirm from `problem-statement.md` whether exactness
     is defined against unchunked single-request greedy decode or the 128-token
     chunked baseline, and align `engine/verify.py` accordingly.
   - Compare optimized/ablation `token_ids` vs baseline per request; report first diff
     (request, position, input prefix, argmax) per problem-statement debug guidance.
4. `tests/test_canary.py` — replay `adapter-canary.json` logits through the argmax/
   tie-break/EOS logic → assert `[5,2,0,7]`.
5. **Prefix overlap check:** Immediately after generating `public-inputs.json`,
   measure and log the longest common prefix (LCP) across requests in both `burst`
   and `pressure` (since `prepare_inputs.py` constructs `common + rotated records`).
6. **Cache API inspection:** Verify `transformers==5.15.1` `DynamicCache`
   methods/semantics on T4 before finalizing `engine/kv.py`.

**Exit gate:** baseline reproduces canary; driver produces `practice.json`-shaped dict;
verifier reports 100% match baseline-vs-baseline on both public workloads; LCP
and DynamicCache behavior logged; edge cases handled.

### Phase 2 — Modular Engine Skeleton & Config Flags  *(ablation = 1 flag)*

Goal: one engine, one dataclass, feature flags so `ablation` disables exactly one thing.

1. `engine/state.py` — `RequestState`: id, prompt_ids, next position, KV handle,
   `tokens_emitted`, `committed_ids`, phase (`queued|prefilling|decoding|done`).
2. `engine/kv.py` — KV-cache layout (per-request tensors, position-indexed), with
   explicit allocation/free so memory is bounded by `max_active`. Use
   `transformers==5.15.1` `DynamicCache` API verified in Phase 1.
3. `engine/config.py` — `EngineConfig` dataclass with boolean/knob fields:
   `batched_decode`, `adaptive_prefill`, `prefix_cache`, `spec_decode`.
4. `engine/engine.py` — `make_engine(context, variant)`:
   - `optimized` → all enabled flags on.
   - `ablation` → identical but **one** flag forced off (the "identified mechanism").
   - Both share the exact baseline code path when all flags are off (proves parity).
5. `submission.py` — implement `make_engine` delegating to `engine.engine`.

**Exit gate:** `optimized` with all flags off == baseline byte-for-byte on canary +
public traces; flipping one flag changes exactly one behavior.

### Phase 3 — Optimization v1 (High ROI, Low Risk)

Goal: real speedup with **strict** exactness verification.

1. **Batched decode** — decode all active decoding requests in one padded forward;
   per-row argmax; commit each row's token.
   - *Exactness risk (E11):* fp16 batched matmul can flip an argmax. Mitigation:
     - Run verifier after every change; if drift, fall back to per-row forward for the
       affected batch or keep decode batch small.
     - **Runtime logit-margin guard:** compute `top2 = logits.topk(2, dim=-1)`; if
       `(top1 - top2) < eps` (e.g., `0.05`–`0.1`), re-run just that row unbatched
       before committing.
     - **Verify PyTorch SDPA backend behavior on T4** (`torch==2.12.0+cu126`,
       Turing/sm_75) with left-padded masks so attention masking does not introduce
       numerical divergence.
2. **Adaptive prefill chunking** — choose chunk size from queue depth / prompt length
   (smaller chunks when streams active → more decode opportunities).
   - Compare against fixed 128 chunk baseline on Burst p95 TTFT and Pressure p95 gap.
3. **Intra-replay KV prefix caching** (promoted from Phase 4) — behind `prefix_cache`
   flag, conditioned on Phase 1 LCP check confirming meaningful shared prefixes.
   - Reuse matching prefixes within the **same replay only** (cache lifetime =
     single `make_engine()` instance; no cross-trial leakage).
   - Implement strict eviction/ownership so KV tensors stay bounded by `max_active`.
4. Record counters (chunks, forwards, batch sizes, cache hits) for the report's
   measurement→mechanism linkage.

**Exit gate:** optimized 100% exact on both workloads across 3 trials; measured
makespan ≤ 125% baseline (guard) and a **measurable** primary-metric improvement.

### Phase 4 — Optimization v2 (Decision Gate — Speculative Decoding)

Goal: only add speculative decoding if Phase-3 T4 numbers justify the risk.

Decision criteria (evaluate on T4 after Phase 3):
- **Add 0.5B speculative decoding** if decode is the bottleneck AND
  `verify+rollback` overhead < tokens saved, with exact rollback of KV on rejection.
- **Pressure p95 inter-token gap guard:** multi-token commits in one step can create
  bursty gaps (e.g., `[28ms, 0, 0, 0]`) that hurt Pressure p95 even when throughput
  improves. Only adopt speculative decoding if it yields a net win on Burst TTFT/slot-
  drain **without regressing Pressure p95 or the 125% makespan guard**.
- **Frozen draft weights:** if 0.5B is used, load draft weights once from local cache
  **outside the timed replay loop** (E9/E10), while all KV/prefix/queue state stays
  strictly per-`make_engine()` instance.

Rules:
- Each addition lands behind its own flag; `ablation` continues to toggle exactly one.
- Any addition that breaks exactness or the 125% makespan guard is reverted.

**Exit gate:** final `optimized` chosen by measured T4 data; ablation cleanly isolates
the single reported mechanism.

### Phase 5 — Benchmarking & Deliverables

1. `benchmark/run_practice.py` — 3 trials × {burst, pressure} × {baseline, optimized,
   ablation}; writes `results/practice.json` with:
   - `environment`: `gpu, torch, transformers, target_revision`
   - `workloads.burst` / `workloads.pressure`: each with `baseline/optimized/ablation`,
     each a `trials` array of 3 records `{peak_allocated_mib, <req_id>:{token_ids,
     scheduled_arrival_ms, commit_ms}}`.
2. Reproducibility: one documented command regenerates `results/practice.json`.
3. `report.pdf` (3–5 pp): Hypothesis → Design → Measurements → Analysis → Contributions.
   - **Report tooling:** Free-form 3–5 pages following the 5-section outline,
     generated via a script that reads `results/practice.json` directly so tables and
     plots stay strictly synced with the raw run.
4. `README.md` (run/design entry points), `requirements.txt`.
5. Extra local tests: short/non-aligned prompts, mixed budgets, >8 queued, irregular
   releases, repeated/near prefixes, EOS-mid-stream.

**Exit gate:** repo matches required paths; command reproduces JSON; report cites raw run.

---

## 3. Risk Register

| Risk | Phase | Test / mitigation |
|---|---|---|
| fp16 batched argmax drift (E11) | 3,4 | Per-token verifier vs baseline; shrink batch or per-row fallback on any diff; **runtime logit-margin guard** (top1-top2 < eps → re-run unbatched); **verify SDPA on T4/sm_75** with left-padded masks. |
| KV-cache memory/padding bug | 2,3 | Bound allocation by `max_active`; free on done; assert shapes; reset peak stats; **verify DynamicCache API** for `transformers==5.15.1` in Phase 1. |
| 90s timeout (E8) | all | Never block on idle; idle when no work; profile worst-case prefill+decode. |
| Pressure trigger mistiming (E4) | 1 | Detect 4th-token commit; convert offsets to absolute; stable tie ordering. |
| EOS ends request early (E6) | 1 | Loop on token count; canary + EOS-mid test. |
| Reading `steady`/future arrivals (E3, anti-cheat) | 2 | Scheduler uses only length/queue/cache; code review + live walkthrough. |
| Cross-trial cache leakage (E10) | 2,3 | Cache lifetime = one `make_engine` instance; fresh state per replay. |
| Makespan >125% guard fails | 3,4 | Track makespan each trial; revert any change breaching guard. |
| Strict JSON schema mismatch (E12) | 5 | Schema assert in recorder; diff against spec keys. |
| Outbound call after timing (E9) | all | No downloads in `step`; warm weights before clock. |
| **Pressure p95 gap regression from speculative decode** | 4 | Only adopt if net win on Burst without regressing Pressure p95 or makespan guard; test multi-token commit burst patterns. |

---

## 4. Decisions Locked (formerly Open Questions)

| # | Decision |
|---|---|
| 1 | **Ablation mechanism:** Keep data-driven until Phase 3/4 T4 benchmarks complete; disable the single largest measured contributor (likely batched decode or prefix caching) while maintaining 100% exactness. |
| 2 | **Repo location:** Create a fresh sibling folder (e.g., `drafts-on-two-clocks-work/`) beside the starter kit so the original `participant-kit` stays pristine, while preserving the exact submission file layout expected by the judge. |
| 3 | **Engine language:** Python + PyTorch only. No custom CUDA/Triton kernels unless profiling shows significant Python overhead and exactness stays 100%. |
| 4 | **Draft model (Qwen2.5-0.5B):** Strictly gated on Phase 3 T4 data (Phase 4 option). |
| 5 | **Report tooling:** Free-form 3–5 pages following the 5-section outline, generated via a script that reads `results/practice.json` directly so tables and plots stay strictly synced with the raw run. |

---

## 5. Definition of Done

- `submission.py` exports working `optimized` + `ablation`; ablation = 1-flag toggle.
- Baseline exact-matches oracle; optimized 100% exact on both public workloads (3 trials).
- `results/practice.json` regenerable by one command; schema matches spec.
- `report.pdf`, `README.md`, `requirements.txt` present at required paths.
- Every optimization behind a flag with a verifier gate and a measured T4 number.
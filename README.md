# Drafts on Two Clocks — LLM Serving Engine

Implementation of a single-GPU LLM inference engine for the **Algorithmic Inference & LLM Theory Track** hackathon challenge. Target model: **Qwen2.5-1.5B** (FP16) on NVIDIA T4, optional draft model **Qwen2.5-0.5B**.

---

## Final T4 Benchmark Results (3-trial median, `results/practice.json`)

| Workload | Metric (Official Nearest-Rank p95 / Makespan) | Baseline | Ablation | Optimized | Speedup (Opt vs Base) |
|----------|-----------------------------------------------|----------|----------|-----------|-----------------------|
| **Burst** | p95 TTFT (ms) | **8597.7** | 1153.1 | **1090.1** | **7.89×** |
| **Burst** | Makespan (ms) | 11998.7 | 1866.5 | 1625.3 | 7.38× |
| **Pressure** | **p95 worst gap** (ms, 4 steady streams) | **408.7** | 124.7 | **93.1** | **4.39×** |
| **Pressure** | p95 TTFT (ms) | 12788.5 | 1836.9 | 1782.5 | 7.17× |
| **Pressure** | Makespan (ms) | 14190.8 | 2818.1 | 2557.5 | 5.55× |
| **Both** | Exactness (min across 3 trials) | 12/12 (100%) | 12/12 (100%) | 12/12 (100%) | — |
| **Preview** | Normalized Score (`20 * min(1, B / (2*T))`) | — | 20.00 / 20 (Burst & Pressure) | **20.00 / 20** (Burst & Pressure) | — |

**Recorded Colab T4 snapshot (`results/practice.json`):** Tesla T4, PyTorch `2.14.1+cu130`, Transformers `5.24.1`, Qwen2.5-1.5B FP16 (`rev 8faed761d45a263340a0528343f099c05c9a4323`)  
**Target judge T4 runtime (`benchmark/requirements-t4.txt`):** `torch==2.12.0+cu126`, `torchvision==0.27.0+cu126`, `transformers==5.15.1`  
**Peak Allocated VRAM (Burst / Pressure median):** Baseline `3071.0 / 3145.8 MiB`, Ablation `3584.8 / 3649.8 MiB`, Optimized `3485.5 / 3557.5 MiB` (**`-99.3 / -92.3 MiB`** saved by GQA-folded SDPA vs. Ablation)  
**125% Eligibility Guards (Opt / Base):** Burst makespan `13.5%`, Pressure makespan `18.0%`, Pressure p95 TTFT `13.9%` (all pass `<= 125%`)  
**Exactness:** 100% greedy parity across all 18 replays (12/12 requests per trial; lowest-ID tie-break, EOS ignored)

---

## Single Reproducibility Command (Colab T4)

```bash
python benchmark/prepare_inputs.py --out public-inputs.json && python -m engine.driver
```

Then regenerate the 5-page report from `results/practice.json` and `results/progressive_ablation.json`:

```bash
python benchmark/generate_report.py
```

---

## Architecture Overview

```
                    ┌─────────────────────────────────────┐
                    │        Request Router               │
                    │  (SRPF: shortest remaining prompt)  │
                    └──────────────┬──────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
       ┌─────────────┐      ┌─────────────┐      ┌─────────────┐
       │  Prefill    │      │  Prefill    │      │  Prefill    │
       │  Chunk 1    │      │  Chunk 2    │      │  Chunk N    │
       │  (512 tok)  │      │  (256 tok)  │      │  (final)    │
       │  lm_head ✗  │      │  lm_head ✗  │      │  lm_head ✓  │
       └──────┬──────┘      └──────┬──────┘      └──────┬──────┘
              │                    │                    │
              └────────────────────┼────────────────────┘
                                   ▼
                    ┌─────────────────────────────────────┐
                    │        StaticCache Slots            │
                    │  (8 fixed slots, 2048 max len)      │
                    │  cumulative_length sync per layer   │
                    └──────────────┬──────────────────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
       ┌─────────────┐      ┌─────────────┐      ┌─────────────┐
       │  Decode     │      │  Decode     │      │  Decode     │
       │  graph1     │      │  graphK     │      │  Eager      │
       │  (q_len=1)  │      │  (q_len=8)  │      │  fallback   │
       │  GQA-folded │      │  N-gram     │      │  (ultra-    │
       │  SDPA       │      │  speculation│      │   long)     │
       └─────────────┘      └─────────────┘      └─────────────┘
```

### Core Optimizations

1. **Capture-Only GQA-Folded SDPA** — Registered during CUDA Graph capture only (`ALL_ATTENTION_FUNCTIONS["gqa_folded"]`): reshapes 4D `query (B, H_q, q_len, D) → (B, H_kv, G*q_len, D)`, avoids `repeat_kv` (**92–99 MiB VRAM saved** vs. Ablation), and accelerates Burst TTFT and Pressure worst gap (`1.06×` / `1.34×` over Ablation). Always restored to stock `"sdpa"` after capture.

2. **Zero-Cost N-gram Speculative Decoding** (`idle_only`, `K=7`) — Suffix lookup in `prompt_ids + committed_ids` (lengths 4,3,2), `idle_only` gating, ≤8 commits/req/step, zero VRAM overhead.

3. **SRPF Scheduling** — Shortest Remaining Prompt First admission & prefill selection eliminates head-of-line blocking.

4. **lm_head Skip** — Prefill runs `target.model()` only; `lm_head()` called ONLY on final chunk.

5. **FP32-Accumulation Exactness Guard & Crash Hardening** — `@_preserve_fp32_accum` / `_fp32_accum_context()` scopes `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False` inside `SlotStaticGraphEngine.__init__` and `step` (always restoring the caller's setting in `finally:`), eliminating FP16 GEMM reduction drift in `B=8` batched decode on T4 (`12/12` exact match on `pressure/s0@tok15` and `s3@tok27` without mutating global PyTorch state outside the engine). Paired with per-slot in-place decode column compaction, overflow eviction-to-eager, and ultra-long prompt fallback (`len > 1536` → eager).

---

## Folder Structure

```
drafts-on-two-clocks-github/
├── README.md                 # This file
├── ROADMAP.md                # Phased implementation plan
├── submission.py             # Judge entry point: make_engine(context, variant)
├── requirements.txt          # Additional dependencies beyond benchmark/requirements-t4.txt (matplotlib)
├── adapter-canary.json       # Exact-match fixture (4-token synthetic logits)
├── public-workloads.json     # Practice prompt manifest
├── pytest.ini                # pytest config (pythonpath = .)
├── .gitignore
├── engine/
│   ├── __init__.py
│   ├── baseline.py           # BaselineEngine (reference FIFO)
│   ├── state.py              # RequestState dataclass
│   ├── kv.py                 # KV-cache management (DynamicCache pack/unpack)
│   ├── config.py             # EngineConfig feature flags
│   ├── engine.py             # ModularEngine + make_engine factory
│   ├── static_graph.py       # SlotStaticGraphEngine (production)
│   ├── verify.py             # Exactness verification utilities
│   └── driver.py             # Warmup, replay driver, results recorder
├── benchmark/
│   ├── prepare_inputs.py     # Tokenizes public-workloads.json → public-inputs.json
│   ├── setup_t4.py           # Colab T4 environment verification
│   ├── generate_report.py    # Generates report.pdf from results/*.json
│   └── requirements-t4.txt   # Pinned T4 requirements
├── tests/
│   ├── test_canary.py        # adapter-canary.json exactness check
│   ├── test_phase1_mock.py   # Baseline mock tests (CPU)
│   ├── test_phase2_skeleton.py # ModularEngine parity tests
│   ├── test_phase3_opt.py    # Phase 3 optimization tests
│   └── test_phase4_static.py # SlotStaticGraphEngine tests
└── results/
    ├── practice.json         # 3-trial benchmark (tracked by git)
    ├── progressive_ablation.json # 5-stage ablation data
    ├── phase1_baseline.json  # Baseline reference
    └── .gitkeep
```

---

## Quick Start (Local CPU Tests)

```bash
# 1. Install dependencies (judge T4 environment + additional matplotlib)
pip install -r benchmark/requirements-t4.txt
pip install -r requirements.txt
# Or CPU-only for local tests:
pip install transformers==5.15.1 torch --index-url https://download.pytorch.org/whl/cpu

# 2. Run all unit tests (45 tests, CPU, no model downloads)
pytest -v

# 3. Generate tokenized inputs
python benchmark/prepare_inputs.py --out public-inputs.json
```

---

## Kaggle T4 Benchmark (Reproduce Official Results)

### 1. Colab T4 Setup
```bash
# Runtime → Change runtime type → T4 GPU
nvidia-smi --query-gpu=name --format=csv,noheader
# Should show: Tesla T4

# Install pinned environment
python benchmark/setup_t4.py
```

### 2. Run Practice Benchmark (3 trials × 2 workloads × 3 variants)
```bash
# From repo root (single reproducibility command)
python benchmark/prepare_inputs.py --out public-inputs.json && python -m engine.driver
```

### 3. Generate Report
```bash
python benchmark/generate_report.py  # Creates report.pdf
```

### 4. Expected Output
- `results/practice.json` — 18 trials (3×2×3) with `peak_allocated_mib`, per-request `token_ids`, `scheduled_arrival_ms`, `commit_ms`
- `report.pdf` — 5-page publication-grade report (auto-generated from JSON)
- Raw `results/practice.json` + `report.pdf` for submission

---

## Development Notes

- **Exactness is mandatory**: All variants match independent oracle's greedy argmax (lowest-ID tie-break). EOS treated as normal token; full `output_tokens` budget always emitted.
- **Anti-cheat**: Engine never reads `steady` flag or future arrivals. Scheduling uses only observable state (prompt length, queue depth, cache).
- **Cache lifetime**: KV/prefix cache scoped to single `make_engine()` instance; fresh state per trial.
- **Phase gates**: 
  - Phase 3 (batched decode, adaptive prefill) → exactness + 125% makespan guard
  - Phase 4 (CUDA Graph, GQA-folded SDPA, n-gram speculation) → exactness + VRAM + crash hardening

---

## License

Internal hackathon submission. Not for external distribution.
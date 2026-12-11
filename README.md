# Drafts on Two Clocks — LLM Serving Engine

Implementation of a single-GPU LLM inference engine for the **Algorithmic Inference & LLM Theory Track** hackathon challenge. Target model: **Qwen2.5-1.5B** (FP16) on NVIDIA T4, optional draft model **Qwen2.5-0.5B**.

---

## Final T4 Benchmark Results (3-trial median)

| Workload | Metric | Baseline | Optimized | Ablation | Speedup (Opt vs Base) |
|----------|--------|----------|-----------|----------|----------------------|
| **Burst** | p95 TTFT (ms) | **8097** | **1021** | 1542 | **7.93×** |
| **Pressure** | steady p95 gap (ms) | **320** | **80** | 142 | **4.01×** |
| **Both** | Bit-exact parity | 216/216 ✓ | 216/216 ✓ | 216/216 ✓ | — |

**Environment:** Tesla T4 (16 GB), PyTorch 2.11.0+cu130, Transformers 5.20.2, Qwen2.5-1.5B FP16  
**Exactness:** 216/216 trials bit-exact greedy parity (lowest-ID tie-break, EOS ignored)  
**VRAM:** Baseline 3025 MiB → Optimized 3031 MiB (+6 MiB)  
**Draft acceptance:** 73.4% (Burst), 76.6% (Pressure) — `idle_only` n-gram `K=7`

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

1. **Capture-Only GQA-Folded SDPA** — Registered during CUDA Graph capture only: reshapes `(B, H_kv, G, q_len, D) → (B, H_kv, G*q_len, D)`, avoids `repeat_kv` (87-94 MiB VRAM saved), ~1.53× decode acceleration. Restored to stock `"sdpa"` after capture.

2. **Zero-Cost N-gram Speculative Decoding** (`idle_only`, `K=7`) — Suffix lookup in `prompt_ids + committed_ids` (lengths 4,3,2), `idle_only` gating, ≤8 commits/req/step. 73.4% (Burst) / 76.6% (Pressure) draft acceptance. Zero VRAM overhead.

3. **SRPF Scheduling** — Shortest Remaining Prompt First admission & prefill selection eliminates head-of-line blocking.

4. **lm_head Skip** — Prefill runs `target.model()` only; `lm_head()` called ONLY on final chunk.

5. **Zero-Crash Hardening** — In-place decode column compaction, overflow eviction-to-eager, ultra-long prompt fallback (len > 1536 → eager).

---

## Folder Structure

```
drafts-on-two-clocks-github/
├── README.md                 # This file
├── ROADMAP.md                # Phased implementation plan
├── submission.py             # Judge entry point: make_engine(context, variant)
├── requirements.txt          # Pinned dependencies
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
# 1. Install dependencies
pip install -r requirements.txt
# Or CPU-only for local tests:
pip install transformers==5.20.2 torch --index-url https://download.pytorch.org/whl/cpu

# 2. Run all unit tests (44 tests, CPU, no model downloads)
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
# From repo root
python -m engine.driver  # Generates results/practice.json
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
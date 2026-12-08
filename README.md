# Drafts on Two Clocks — LLM Serving Engine

Implementation of a single-GPU LLM inference engine for the **Algorithmic Inference & LLM Theory Track** hackathon challenge. Target model: **Qwen2.5-1.5B** (FP16) on NVIDIA T4, optional draft model **Qwen2.5-0.5B**.

---

## Project Overview

This repository contains a modular inference engine that balances two latency metrics:
- **Burst p95 TTFT** — time-to-first-token for newly arrived requests
- **Pressure p95 worst gap** — maximum inter-token stall for active streaming requests

The engine implements the judge adapter interface (`submission.py`) with three variants:
- `baseline` — FIFO, 128-token prefill chunks, 1 request per forward
- `optimized` — batched decode + adaptive prefill chunking + intra-replay prefix caching
- `ablation` — optimized with the single highest-impact mechanism disabled

---

## Folder Structure

```
drafts-on-two-clocks-github/
├── README.md                 # This file
├── ROADMAP.md                # Phased implementation plan
├── submission.py             # Judge entry point: make_engine(context, variant)
├── requirements.txt          # Pinned dependencies (transformers, torch, torchvision)
├── adapter-canary.json       # Exact-match fixture (4-token synthetic logits)
├── public-workloads.json     # Practice prompt manifest
├── .gitignore
├── engine/
│   ├── __init__.py
│   ├── baseline.py           # BaselineEngine (reference FIFO implementation)
│   ├── state.py              # RequestState dataclass
│   ├── kv.py                 # KV-cache management
│   ├── config.py             # EngineConfig feature flags
│   ├── engine.py             # Main Engine + make_engine factory
│   ├── verify.py             # Exactness verification utilities
│   └── driver.py             # Warmup, replay driver, results recorder
├── benchmark/
│   ├── prepare_inputs.py     # Tokenizes public-workloads.json → public-inputs.json
│   ├── setup_t4.py           # Colab T4 environment verification
│   └── requirements-t4.txt   # Pinned T4 requirements
├── tests/
│   ├── test_canary.py        # adapter-canary.json exactness check
│   └── test_phase1_mock.py   # Baseline mock tests (CPU, no model weights)
└── results/
    └── .gitkeep              # Folder for practice.json output
```

---

## Local Setup & Unit Tests

### Prerequisites
- Python 3.11+
- PyTorch (CPU for tests, CUDA 12.6 for T4 benchmarks)

### Install Dependencies
```bash
pip install -r requirements.txt
# Or CPU-only for local tests:
pip install transformers==5.15.1 torch --index-url https://download.pytorch.org/whl/cpu
```

### Run Unit Tests (CPU, no model downloads)
```bash
# All tests
pytest tests/ -v

# Specific test files
pytest tests/test_canary.py -v
pytest tests/test_phase1_mock.py -v
```

### Generate Tokenized Inputs
```bash
python benchmark/prepare_inputs.py --out public-inputs.json
```

---

## Kaggle T4 Benchmark Instructions

### 1. Colab T4 Setup
```bash
# Select Runtime → Change runtime type → T4 GPU
# Verify T4:
nvidia-smi --query-gpu=name --format=csv,noheader
# Should show: Tesla T4

# Install pinned environment:
python benchmark/setup_t4.py
```

### 2. Run Practice Benchmark (3 trials × 2 workloads × 3 variants)
```bash
# From repo root
python -m engine.driver  # Generates results/practice.json
```

Expected output structure in `results/practice.json`:
```json
{
  "environment": { "gpu": "T4", "torch": "...", "transformers": "5.15.1", "target_revision": "..." },
  "workloads": {
    "burst": { "baseline": {"trials": [...]}, "optimized": {...}, "ablation": {...} },
    "pressure": { "baseline": {"trials": [...]}, "optimized": {...}, "ablation": {...} }
  }
}
```
Each trial contains `peak_allocated_mib` and per-request `{token_ids, scheduled_arrival_ms, commit_ms}`.

### 3. Submit
- Make repo public
- Submit GitHub URL + commit SHA per event instructions
- Include `report.pdf`, raw `results/practice.json`, and rerun command in README

---

## Development Notes

- **Exactness is mandatory**: All variants must match the independent oracle's greedy argmax (lowest-ID tie-break). EOS is treated as a normal token; full `output_tokens` budget always emitted.
- **Anti-cheat**: Engine never reads `steady` flag or future arrivals. Scheduling uses only observable state (prompt length, queue depth, cache).
- **Cache lifetime**: Prefix/KV cache scoped to a single `make_engine()` instance; fresh state per trial.
- **Phase gates**: Optimization v1 (batched decode, adaptive prefill, prefix cache) → gate by exactness + 125% makespan guard. Speculative decoding (Phase 4) → only if T4 data justifies.

---

## License

Internal hackathon submission. Not for external distribution.
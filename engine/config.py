"""Engine configuration with feature flags."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class EngineConfig:
    # Core feature flags (Phase 3)
    batched_decode: bool = False
    adaptive_prefill: bool = False
    prefix_cache: bool = False
    spec_decode: bool = False
    logit_margin_eps: float = 0.0

    # Prefill chunk sizes (Phase 3)
    prefill_chunk_size: int = 128       # Fixed chunk size when adaptive_prefill=False
    prefill_chunk_idle: int = 256       # Chunk size when no decoding requests active
    prefill_chunk_busy: int = 64        # Chunk size when >=1 decoding requests active

    # Production-hardened flags (Phase 4+)
    use_static_cuda_graph: bool = True
    use_gqa_folded_sdpa: bool = True
    use_ngram_spec_decode: bool = True
    ngram_mode: str = "idle_only"       # "off" | "idle_only" | "always"
    ngram_k: int = 7                    # max K+1 = 8 commits/req/step (competition hard limit)
    use_srpf: bool = True               # Shortest Remaining Prompt First scheduling
    skip_prefill_lm_head: bool = True   # Only run lm_head on final prefill chunk
    
    # Static cache / CUDA Graph parameters
    prefill_chunk_med: int = 256        # Medium chunk size
    busy_decode_thresh: int = 99        # Threshold for "busy" decode
    static_decode_start: int = 1536     # Start of static decode region
    static_max_cache_len: int = 2048    # Max static cache length

    # Metadata
    name: str = "custom"

    @classmethod
    def baseline(cls) -> "EngineConfig":
        return cls(
            batched_decode=False,
            adaptive_prefill=False,
            prefix_cache=False,
            spec_decode=False,
            prefill_chunk_size=128,
            prefill_chunk_idle=256,
            prefill_chunk_busy=64,
            logit_margin_eps=0.0,
            use_static_cuda_graph=False,
            use_gqa_folded_sdpa=False,
            use_ngram_spec_decode=False,
            ngram_mode="off",
            ngram_k=0,
            use_srpf=False,
            skip_prefill_lm_head=False,
            prefill_chunk_med=256,
            busy_decode_thresh=99,
            static_decode_start=1536,
            static_max_cache_len=2048,
            name="baseline",
        )

    @classmethod
    def optimized(cls) -> "EngineConfig":
        return cls(
            # Phase 3 optimizations
            batched_decode=True,
            adaptive_prefill=True,
            prefix_cache=False,
            spec_decode=False,
            logit_margin_eps=0.0,
            
            # Phase 4+ production-hardened
            use_static_cuda_graph=True,
            use_gqa_folded_sdpa=True,
            use_ngram_spec_decode=True,
            ngram_mode="idle_only",
            ngram_k=7,
            use_srpf=True,
            skip_prefill_lm_head=True,
            prefill_chunk_size=128,
            prefill_chunk_idle=512,
            prefill_chunk_med=256,
            prefill_chunk_busy=256,
            busy_decode_thresh=99,
            static_decode_start=1536,
            static_max_cache_len=2048,
            name="optimized",
        )

    @classmethod
    def ablation(cls) -> "EngineConfig":
        # Ablation = optimized with single flag toggled off (use_gqa_folded_sdpa=False)
        opt = cls.optimized()
        opt.use_gqa_folded_sdpa = False
        opt.name = "ablation"
        return opt

    def with_overrides(self, **kwargs) -> "EngineConfig":
        """Create a copy with specific flags overridden."""
        return EngineConfig(
            batched_decode=kwargs.get("batched_decode", self.batched_decode),
            adaptive_prefill=kwargs.get("adaptive_prefill", self.adaptive_prefill),
            prefix_cache=kwargs.get("prefix_cache", self.prefix_cache),
            spec_decode=kwargs.get("spec_decode", self.spec_decode),
            logit_margin_eps=kwargs.get("logit_margin_eps", self.logit_margin_eps),
            prefill_chunk_size=kwargs.get("prefill_chunk_size", self.prefill_chunk_size),
            prefill_chunk_idle=kwargs.get("prefill_chunk_idle", self.prefill_chunk_idle),
            prefill_chunk_med=kwargs.get("prefill_chunk_med", self.prefill_chunk_med),
            prefill_chunk_busy=kwargs.get("prefill_chunk_busy", self.prefill_chunk_busy),
            busy_decode_thresh=kwargs.get("busy_decode_thresh", self.busy_decode_thresh),
            static_decode_start=kwargs.get("static_decode_start", self.static_decode_start),
            static_max_cache_len=kwargs.get("static_max_cache_len", self.static_max_cache_len),
            use_static_cuda_graph=kwargs.get("use_static_cuda_graph", self.use_static_cuda_graph),
            use_gqa_folded_sdpa=kwargs.get("use_gqa_folded_sdpa", self.use_gqa_folded_sdpa),
            use_ngram_spec_decode=kwargs.get("use_ngram_spec_decode", self.use_ngram_spec_decode),
            ngram_mode=kwargs.get("ngram_mode", self.ngram_mode),
            ngram_k=kwargs.get("ngram_k", self.ngram_k),
            use_srpf=kwargs.get("use_srpf", self.use_srpf),
            skip_prefill_lm_head=kwargs.get("skip_prefill_lm_head", self.skip_prefill_lm_head),
            name=kwargs.get("name", self.name),
        )
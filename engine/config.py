"""Engine configuration with feature flags."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class EngineConfig:
    # Core feature flags
    batched_decode: bool = False
    adaptive_prefill: bool = False
    prefix_cache: bool = False
    spec_decode: bool = False

    # Tunable parameters
    prefill_chunk_size: int = 128       # Fixed chunk size when adaptive_prefill=False
    prefill_chunk_idle: int = 256       # Chunk size when no decoding requests active
    prefill_chunk_busy: int = 64        # Chunk size when >=1 decoding requests active
    logit_margin_eps: float = 0.0       # Margin for batched decode fallback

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
            name="baseline",
        )

    @classmethod
    def optimized(cls) -> "EngineConfig":
        return cls(
            batched_decode=True,
            adaptive_prefill=True,
            prefix_cache=False,  # LCP only 16 tokens, not worth it
            spec_decode=False,
            prefill_chunk_size=128,
            prefill_chunk_idle=256,
            prefill_chunk_busy=64,
            logit_margin_eps=0.1,
            name="optimized",
        )

    @classmethod
    def ablation(cls) -> "EngineConfig":
        # Ablation = optimized with batched_decode disabled (clean 1-flag toggle)
        return cls(
            batched_decode=False,
            adaptive_prefill=True,
            prefix_cache=False,
            spec_decode=False,
            prefill_chunk_size=128,
            prefill_chunk_idle=256,
            prefill_chunk_busy=64,
            logit_margin_eps=0.1,
            name="ablation",
        )

    def with_overrides(self, **kwargs) -> "EngineConfig":
        """Create a copy with specific flags overridden."""
        return EngineConfig(
            batched_decode=kwargs.get("batched_decode", self.batched_decode),
            adaptive_prefill=kwargs.get("adaptive_prefill", self.adaptive_prefill),
            prefix_cache=kwargs.get("prefix_cache", self.prefix_cache),
            spec_decode=kwargs.get("spec_decode", self.spec_decode),
            prefill_chunk_size=kwargs.get("prefill_chunk_size", self.prefill_chunk_size),
            prefill_chunk_idle=kwargs.get("prefill_chunk_idle", self.prefill_chunk_idle),
            prefill_chunk_busy=kwargs.get("prefill_chunk_busy", self.prefill_chunk_busy),
            logit_margin_eps=kwargs.get("logit_margin_eps", self.logit_margin_eps),
            name=kwargs.get("name", self.name),
        )
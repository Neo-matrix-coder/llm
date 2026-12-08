"""Engine configuration with feature flags."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class EngineConfig:
    # Core feature flags (all False for Phase 2 parity with baseline)
    batched_decode: bool = False
    adaptive_prefill: bool = False
    prefix_cache: bool = False
    spec_decode: bool = False

    # Tunable parameters
    prefill_chunk_size: int = 128
    logit_margin_eps: float = 0.0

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
            logit_margin_eps=0.0,
            name="baseline",
        )

    @classmethod
    def optimized(cls) -> "EngineConfig":
        # Phase 2: keep all optimizations OFF for exact parity
        # Phase 3+ will enable: batched_decode=True, adaptive_prefill=True, prefix_cache=True
        return cls(
            batched_decode=False,
            adaptive_prefill=False,
            prefix_cache=False,
            spec_decode=False,
            prefill_chunk_size=128,
            logit_margin_eps=0.0,
            name="optimized",
        )

    @classmethod
    def ablation(cls) -> "EngineConfig":
        # Ablation = optimized with the single highest-impact mechanism disabled
        # Since all are False in Phase 2, ablation = baseline
        # Phase 3+ will disable one flag that was enabled in optimized
        return cls(
            batched_decode=False,
            adaptive_prefill=False,
            prefix_cache=False,
            spec_decode=False,
            prefill_chunk_size=128,
            logit_margin_eps=0.0,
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
            logit_margin_eps=kwargs.get("logit_margin_eps", self.logit_margin_eps),
            name=kwargs.get("name", self.name),
        )
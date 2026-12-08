"""Request state management for the modular engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional
import torch


RequestPhase = Literal["queued", "prefilling", "decoding", "done"]


@dataclass
class RequestState:
    request_id: str
    arrival_ms: float
    fixture_index: int
    prompt_ids: list[int]
    output_tokens: int

    # Mutable state
    prefill_cursor: int = 0
    kv_cache: Optional[object] = None  # DynamicCache or mock
    tokens_emitted: int = 0
    committed_ids: list[int] = field(default_factory=list)
    phase: RequestPhase = "queued"

    @property
    def is_prefilling(self) -> bool:
        return self.phase == "prefilling"

    @property
    def is_decoding(self) -> bool:
        return self.phase == "decoding"

    @property
    def is_done(self) -> bool:
        return self.phase == "done"

    @property
    def prompt_complete(self) -> bool:
        return self.prefill_cursor >= len(self.prompt_ids)

    @property
    def tokens_remaining(self) -> int:
        return self.output_tokens - self.tokens_emitted

    def next_prefill_chunk(self, chunk_size: int) -> list[int]:
        start = self.prefill_cursor
        end = min(start + chunk_size, len(self.prompt_ids))
        return self.prompt_ids[start:end]

    def advance_prefill(self, chunk_size: int) -> None:
        self.prefill_cursor = min(self.prefill_cursor + chunk_size, len(self.prompt_ids))

    def commit_token(self, token_id: int) -> None:
        self.committed_ids.append(token_id)
        self.tokens_emitted += 1
        if self.tokens_emitted >= self.output_tokens:
            self.phase = "done"

    def set_decoding(self) -> None:
        self.phase = "decoding"

    def set_prefilling(self) -> None:
        self.phase = "prefilling"
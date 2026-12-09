"""BaselineEngine — reference FIFO engine with 128-token prefill chunks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import torch

from submission import Request, Context


@dataclass
class RequestState:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    tokens_emitted: int = 0
    committed_ids: list[int] = field(default_factory=list)
    phase: Literal["queued", "prefilling", "decoding", "done"] = "queued"
    prefill_pos: int = 0
    kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None


class BaselineEngine:
    def __init__(self, context: Context):
        self.context = context
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = context.max_active
        self.queued: list[RequestState] = []
        self.active: list[RequestState] = []
        self.next_request_idx = 0

    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None:
        for arr in arrivals:
            state = RequestState(
                request_id=arr["request_id"],
                prompt_ids=arr["prompt_ids"],
                output_tokens=arr["output_tokens"],
            )
            self.queued.append(state)

        self._admit_requests()

        for state in self.active:
            if state.phase == "decoding":
                self._decode_one(state, emit)
            elif state.phase == "prefilling":
                continue

        self._prefill_one(emit)

        self.active = [s for s in self.active if s.phase != "done"]

    def _admit_requests(self) -> None:
        while len(self.active) < self.max_active and self.queued:
            state = self.queued.pop(0)
            state.phase = "prefilling"
            state.prefill_pos = 0
            self.active.append(state)

    def _decode_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        if state.tokens_emitted >= state.output_tokens:
            state.phase = "done"
            return

        input_ids = torch.tensor([[state.committed_ids[-1]]], device=self.device, dtype=torch.long)
        with torch.no_grad():
            outputs = self.target(input_ids, past_key_values=state.kv_cache, use_cache=True)
            logits = outputs.logits[0, -1]
            next_token = int(torch.argmax(logits).item())
            state.kv_cache = outputs.past_key_values

        state.committed_ids.append(next_token)
        state.tokens_emitted += 1
        emit(state.request_id, next_token)

        if state.tokens_emitted >= state.output_tokens:
            state.phase = "done"
            state.kv_cache = None

    def _prefill_one(self, emit: Callable[[str, int], None]) -> None:
        prefilling = [s for s in self.active if s.phase == "prefilling"]
        if not prefilling:
            return

        state = prefilling[0]
        chunk_size = 128
        remaining = len(state.prompt_ids) - state.prefill_pos
        if remaining <= 0:
            state.phase = "decoding"
            return

        chunk_end = min(state.prefill_pos + chunk_size, len(state.prompt_ids))
        chunk_ids = state.prompt_ids[state.prefill_pos:chunk_end]

        input_ids = torch.tensor([chunk_ids], device=self.device, dtype=torch.long)
        with torch.no_grad():
            outputs = self.target(input_ids, past_key_values=state.kv_cache, use_cache=True)
            logits = outputs.logits[0, -1]
            state.kv_cache = outputs.past_key_values

        state.prefill_pos = chunk_end

        if state.prefill_pos >= len(state.prompt_ids):
            next_token = int(torch.argmax(logits).item())
            state.committed_ids.append(next_token)
            state.tokens_emitted += 1
            emit(state.request_id, next_token)

            if state.tokens_emitted >= state.output_tokens:
                state.phase = "done"
                state.kv_cache = None
            else:
                state.phase = "decoding"
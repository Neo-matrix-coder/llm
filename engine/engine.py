"""Modular inference engine with configurable features."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

from submission import Request, Context
from engine.state import RequestState, RequestPhase
from engine.kv import KVCacheManager, create_initial_kv
from engine.config import EngineConfig


@dataclass
class EngineCounters:
    decode_forwards: int = 0
    prefill_forwards: int = 0
    prefill_chunks: int = 0
    max_decode_batch: int = 0
    prefix_cache_hits: int = 0


class ModularEngine:
    """
    Modular LLM inference engine with feature flags.
    When all flags are False, matches BaselineEngine step-for-step.
    """

    def __init__(self, context: Context, config: EngineConfig):
        self.context = context
        self.config = config
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = context.max_active

        self.kv_manager = KVCacheManager(self.max_active, self.device)
        self.counters = EngineCounters()

        # Request queues
        self.queued: List[RequestState] = []
        self.active: List[RequestState] = []

    def step(self, arrivals: List[Request], emit: Callable[[str, int], None]) -> None:
        # Admit new arrivals to queue
        for idx, arr in enumerate(arrivals):
            state = RequestState(
                request_id=arr["request_id"],
                arrival_ms=arr["arrival_ms"],
                fixture_index=idx,
                prompt_ids=arr["prompt_ids"],
                output_tokens=arr["output_tokens"],
            )
            self.queued.append(state)

        # Admit from queue to active (FIFO) - allocate KV slots
        self._admit_requests()

        # Process active decoding requests (decode-before-prefill ordering)
        decoding_states = [s for s in self.active if s.is_decoding]
        for state in decoding_states:
            self._decode_one(state, emit)

        # Process one prefill chunk for oldest prefilling request
        prefilling_states = [s for s in self.active if s.is_prefilling]
        if prefilling_states:
            oldest = prefilling_states[0]
            self._prefill_one(oldest, emit)

        # Clean up done requests and free KV slots
        # BUT don't admit new requests in the same step (slot freed next step)
        done_requests = [s for s in self.active if s.is_done]
        for req in done_requests:
            if req.kv_cache is not None:
                self.kv_manager.free_by_request_id(req.request_id)
                req.kv_cache = None
        self.active = [s for s in self.active if not s.is_done]
        # NOTE: _admit_requests() is NOT called here - freed slots available NEXT step

    def _admit_requests(self) -> None:
        while len(self.active) < self.max_active and self.queued:
            state = self.queued.pop(0)
            state.set_prefilling()
            state.prefill_cursor = 0
            # Allocate KV slot
            initial_kv = None  # Will be created on first prefill
            slot = self.kv_manager.allocate(state.request_id, initial_kv)
            # Store slot reference if needed (not needed for mock)
            self.active.append(state)

    def _decode_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        if state.tokens_emitted >= state.output_tokens:
            state.phase = "done"
            if state.kv_cache is not None:
                self.kv_manager.free_by_request_id(state.request_id)
                state.kv_cache = None
            return

        # Get the last committed token as input
        if state.committed_ids:
            input_ids = torch.tensor([[state.committed_ids[-1]]], device=self.device, dtype=torch.long)
        else:
            # First token after prefill - use the last prompt token
            input_ids = torch.tensor([[state.prompt_ids[-1]]], device=self.device, dtype=torch.long)

        with torch.no_grad():
            outputs = self.target(
                input_ids,
                past_key_values=state.kv_cache,
                use_cache=True,
            )
            logits = outputs.logits[0, -1]
            state.kv_cache = outputs.past_key_values

        next_token = int(torch.argmax(logits).item())

        state.commit_token(next_token)
        emit(state.request_id, next_token)

        self.counters.decode_forwards += 1

        if state.is_done:
            if state.kv_cache is not None:
                self.kv_manager.free_by_request_id(state.request_id)
                state.kv_cache = None

    def _prefill_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        chunk_size = self.config.prefill_chunk_size
        remaining = len(state.prompt_ids) - state.prefill_cursor
        if remaining <= 0:
            state.set_decoding()
            return

        chunk_ids = state.next_prefill_chunk(chunk_size)
        input_ids = torch.tensor([chunk_ids], device=self.device, dtype=torch.long)

        with torch.no_grad():
            if state.kv_cache is None:
                # First prefill chunk - no past KV
                outputs = self.target(input_ids, past_key_values=None, use_cache=True)
            else:
                # Subsequent prefill chunks - append to existing KV
                outputs = self.target(input_ids, past_key_values=state.kv_cache, use_cache=True)

            logits = outputs.logits[0, -1]
            state.kv_cache = outputs.past_key_values

        state.advance_prefill(chunk_size)
        self.counters.prefill_forwards += 1
        self.counters.prefill_chunks += 1

        # If prefill complete, emit first token and transition to decoding
        if state.prompt_complete:
            next_token = int(torch.argmax(logits).item())
            state.commit_token(next_token)
            emit(state.request_id, next_token)

            if state.is_done:
                # output_tokens == 1 case: completes on final prefill
                if state.kv_cache is not None:
                    self.kv_manager.free_by_request_id(state.request_id)
                    state.kv_cache = None
            else:
                state.set_decoding()


def make_engine(context: Context, variant: str) -> ModularEngine:
    """Factory function for submission.py"""
    if variant == "optimized":
        config = EngineConfig.optimized()
    elif variant == "ablation":
        config = EngineConfig.ablation()
    else:
        config = EngineConfig.baseline()
    return ModularEngine(context, config)
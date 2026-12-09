"""Modular inference engine with configurable features."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

from submission import Request, Context
from engine.state import RequestState, RequestPhase
from engine.kv import KVCacheManager, create_initial_kv
from engine.config import EngineConfig
from engine.static_graph import SlotStaticGraphEngine, make_static_engine


@dataclass
class EngineCounters:
    decode_forwards: int = 0
    prefill_forwards: int = 0
    prefill_chunks: int = 0
    max_decode_batch: int = 0
    prefix_cache_hits: int = 0
    margin_fallbacks: int = 0
    spec_tokens: int = 0
    spec_accepted: int = 0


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
        if self.config.batched_decode and len(decoding_states) >= 2:
            self._decode_batched(decoding_states, emit)
        else:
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
        """Unbatched decode for single request."""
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

    def _decode_batched(self, decoding_states: List[RequestState], emit: Callable[[str, int], None]) -> None:
        """Batched decode with runtime logit-margin guard."""
        batch_size = len(decoding_states)
        self.counters.max_decode_batch = max(self.counters.max_decode_batch, batch_size)
        self.counters.decode_forwards += 1

        # Collect per-request KV caches and seq_lens BEFORE forward (for fallback)
        pre_step_kvs = [s.kv_cache for s in decoding_states]
        pre_step_seq_lens = [self.kv_manager.get_seq_length(kv) for kv in pre_step_kvs]

        # Pack KV caches into batched cache
        batched_kv, old_seq_lens, max_len = self.kv_manager.pack_batch(pre_step_kvs)
        
        # Build input_ids: (B, 1) - last committed token for each request
        input_ids_list = []
        for state in decoding_states:
            if state.committed_ids:
                input_ids_list.append(state.committed_ids[-1])
            else:
                input_ids_list.append(state.prompt_ids[-1])
        input_ids = torch.tensor(input_ids_list, device=self.device, dtype=torch.long).unsqueeze(1)  # (B, 1)

        # Build attention_mask: (B, max_len + 1) - 0 for left padding, 1 for valid + new token
        attention_mask = torch.zeros(batch_size, max_len + 1, device=self.device, dtype=torch.long)
        for i, seq_len in enumerate(old_seq_lens):
            # Valid positions: rightmost seq_len + 1 (including the new token position)
            attention_mask[i, max_len - seq_len:] = 1

        # Build position_ids: (B, 1) - exact seq_len for RoPE
        position_ids = torch.tensor(old_seq_lens, device=self.device, dtype=torch.long).unsqueeze(1)

        # Single batched forward pass
        with torch.no_grad():
            outputs = self.target(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=batched_kv,
                use_cache=True,
            )
            logits = outputs.logits[:, -1, :]  # (B, vocab_size)
            new_batched_kv = outputs.past_key_values

        # Unpack the batched KV cache
        unpacked_kvs = self.kv_manager.unpack_batch(new_batched_kv, old_seq_lens, max_len)

        # Runtime Logit-Margin Guard (E11)
        eps = self.config.logit_margin_eps
        if eps > 0:
            top2 = torch.topk(logits, k=2, dim=-1)  # (B, 2)
            margins = (top2.values[:, 0] - top2.values[:, 1]).tolist()
        else:
            margins = [float('inf')] * batch_size

        for i, state in enumerate(decoding_states):
            # Check if this row needs margin fallback
            if margins[i] < eps:
                # Re-run unbatched with pre-step KV
                self.counters.margin_fallbacks += 1
                self._decode_one_with_kv(state, pre_step_kvs[i], emit)
            else:
                # Commit greedy lowest-ID argmax from batched logits
                next_token = int(torch.argmax(logits[i]).item())
                state.commit_token(next_token)
                emit(state.request_id, next_token)
                state.kv_cache = unpacked_kvs[i]

                if state.is_done:
                    if state.kv_cache is not None:
                        self.kv_manager.free_by_request_id(state.request_id)
                        state.kv_cache = None

    def _decode_one_with_kv(self, state: RequestState, kv_cache: any, emit: Callable[[str, int], None]) -> None:
        """Unbatched decode using a specific pre-step KV cache (for margin fallback)."""
        if state.tokens_emitted >= state.output_tokens:
            state.phase = "done"
            if state.kv_cache is not None:
                self.kv_manager.free_by_request_id(state.request_id)
                state.kv_cache = None
            return

        if state.committed_ids:
            input_ids = torch.tensor([[state.committed_ids[-1]]], device=self.device, dtype=torch.long)
        else:
            input_ids = torch.tensor([[state.prompt_ids[-1]]], device=self.device, dtype=torch.long)

        with torch.no_grad():
            outputs = self.target(
                input_ids,
                past_key_values=kv_cache,
                use_cache=True,
            )
            logits = outputs.logits[0, -1]
            new_kv = outputs.past_key_values

        next_token = int(torch.argmax(logits).item())

        state.commit_token(next_token)
        emit(state.request_id, next_token)
        state.kv_cache = new_kv

        if state.is_done:
            if state.kv_cache is not None:
                self.kv_manager.free_by_request_id(state.request_id)
                state.kv_cache = None

    def _prefill_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        # Choose chunk size based on adaptive_prefill flag
        if self.config.adaptive_prefill:
            num_decoding = sum(1 for s in self.active if s.is_decoding)
            if num_decoding > 0:
                chunk_size = self.config.prefill_chunk_busy
            else:
                chunk_size = self.config.prefill_chunk_idle
        else:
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


def make_engine(context: Context, variant: str):
    """Factory function for submission.py"""
    if variant == "optimized":
        config = EngineConfig.optimized()
        # Use static graph engine if CUDA and static graph enabled
        if config.use_static_cuda_graph:
            from engine.static_graph import make_static_engine
            return make_static_engine(context, config)
    elif variant == "ablation":
        config = EngineConfig.ablation()
        if config.use_static_cuda_graph:
            from engine.static_graph import make_static_engine
            return make_static_engine(context, config)
    else:
        config = EngineConfig.baseline()
    return ModularEngine(context, config)
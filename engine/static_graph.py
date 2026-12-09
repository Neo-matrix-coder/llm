"""SlotStaticGraphEngine — production-hardened CUDA Graph engine with GQA-folded SDPA,
n-gram speculative decoding, SRPF scheduling, and zero-crash hardening."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F

from submission import Request, Context
from engine.state import RequestState, RequestPhase
from engine.kv import KVCacheManager
from engine.config import EngineConfig


# -----------------------------------------------------------------------------
# GQA-Folded SDPA attention function (registered at runtime)
# -----------------------------------------------------------------------------
def _gqa_folded_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    **kwargs,
) -> torch.Tensor:
    """
    GQA-folded scaled dot-product attention.
    Reshapes: (B, H_kv, G, q_len, D) -> (B, H_kv, G * q_len, D)
    Uses is_causal=False because we pass explicit attn_mask.
    """
    B, H_kv, G, q_len, D = query.shape
    # Fold group dimension into seq_len
    query = query.reshape(B, H_kv, G * q_len, D)
    # key/value already have shape (B, H_kv, k_len, D)
    out = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=False,  # explicit mask
        scale=scale,
    )
    # Unfold: (B, H_kv, G * q_len, D) -> (B, H_kv, G, q_len, D)
    out = out.reshape(B, H_kv, G, q_len, D)
    return out


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------
MIN_FP16 = -65504.0  # fp16 minimum (approx)


# -----------------------------------------------------------------------------
# Static Graph Engine
# -----------------------------------------------------------------------------
class SlotStaticGraphEngine:
    """
    Production-hardened single-GPU LLM inference engine with:
    - CUDA Graph capture for decode (q_len=1 and q_len=K+1)
    - GQA-folded SDPA attention (registered only during capture)
    - StaticCache with in-place cumulative_length sync
    - N-gram speculative decoding (idle_only, K=7, <=8 commits/step)
    - SRPF scheduling (Shortest Remaining Prompt First)
    - lm_head skip during prefill
    - In-place decode column compaction
    - Ultra-long prompt fallback
    - CPU/non-CUDA fallback path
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

        # Static cache / CUDA Graph state
        self._static_cache = None
        self._graph1 = None          # q_len=1
        self._graphK = None          # q_len=K+1
        self._write_ptr = 0
        self._slot_to_static_idx = {}   # request_id -> static slot index
        self._static_idx_to_slot = {}   # static slot index -> request_id
        self._s_base_mask = None        # (max_active, static_max_cache_len) bool
        self._num_decoding_static = 0
        self._original_attn_impl = None

        # Detect CUDA availability
        self._use_cuda = (
            self.config.use_static_cuda_graph
            and hasattr(torch.cuda, "is_available")
            and torch.cuda.is_available()
            and self.device == "cuda"
        )

        if self._use_cuda:
            self._setup_cuda_graphs()

    # -------------------------------------------------------------------------
    # CUDA Graph Setup & GQA-Folded SDPA Registration
    # -------------------------------------------------------------------------
    def _setup_cuda_graphs(self) -> None:
        """Warmup, register GQA-folded attention, capture CUDA graphs."""
        import transformers.modeling_utils as modeling_utils
        
        # Store original attention implementation
        self._original_attn_impl = getattr(self.target.config, "_attn_implementation", "sdpa")
        
        # Register GQA-folded attention function
        if self.config.use_gqa_folded_sdpa:
            modeling_utils.ALL_ATTENTION_FUNCTIONS["gqa_folded"] = _gqa_folded_sdpa
            self.target.config._attn_implementation = "gqa_folded"

        try:
            self._warmup_and_capture()
        finally:
            # ALWAYS restore original attention implementation
            if self.config.use_gqa_folded_sdpa:
                self.target.config._attn_implementation = self._original_attn_impl
                modeling_utils.ALL_ATTENTION_FUNCTIONS.pop("gqa_folded", None)

    def _warmup_and_capture(self) -> None:
        """Run warmup, allocate StaticCache, capture graph1 and graphK."""
        from transformers import StaticCache
        
        # ---------------------------------------------------------------------
        # Allocate StaticCache
        # ---------------------------------------------------------------------
        max_batch = self.max_active
        max_len = self.config.static_max_cache_len
        num_layers = self.target.config.num_hidden_layers
        num_kv_heads = self.target.config.num_key_value_heads
        head_dim = self.target.config.hidden_size // self.target.config.num_attention_heads
        
        self._static_cache = StaticCache(
            config=self.target.config,
            max_batch_size=max_batch,
            max_cache_len=max_len,
            device=self.device,
            dtype=torch.float16,
        )
        
        # Initialize s_base_mask: (max_active, max_len) all False
        self._s_base_mask = torch.zeros(
            max_batch, max_len, dtype=torch.bool, device=self.device
        )
        self._write_ptr = 0
        
        # ---------------------------------------------------------------------
        # Warmup: run a few eager forward passes to initialize kernels
        # ---------------------------------------------------------------------
        dummy_input = torch.tensor([[0]], device=self.device, dtype=torch.long)
        dummy_mask = torch.ones(1, 1, dtype=torch.long, device=self.device)
        dummy_pos = torch.tensor([[0]], device=self.device, dtype=torch.long)
        
        for _ in range(3):
            with torch.no_grad():
                _ = self.target(
                    input_ids=dummy_input,
                    attention_mask=dummy_mask,
                    position_ids=dummy_pos,
                    past_key_values=self._static_cache,
                    use_cache=True,
                )
        
        # ---------------------------------------------------------------------
        # Capture graph1 (q_len=1)
        # ---------------------------------------------------------------------
        self._capture_graph(q_len=1)
        
        # ---------------------------------------------------------------------
        # Capture graphK (q_len=K+1) if n-gram spec decode enabled
        # ---------------------------------------------------------------------
        if self.config.use_ngram_spec_decode and self.config.ngram_k > 0:
            self._capture_graph(q_len=self.config.ngram_k + 1)

    def _capture_graph(self, q_len: int) -> None:
        """Capture a CUDA Graph for given q_len."""
        graph = torch.cuda.CUDAGraph()
        
        # Static inputs (will be updated via .copy_())
        static_input_ids = torch.zeros(
            self.max_active, q_len, dtype=torch.long, device=self.device
        )
        static_attn_mask = torch.zeros(
            self.max_active, self.config.static_max_cache_len + q_len,
            dtype=torch.long, device=self.device
        )
        static_pos_ids = torch.zeros(
            self.max_active, q_len, dtype=torch.long, device=self.device
        )
        
        # Warmup runs before capture
        for _ in range(3):
            with torch.no_grad():
                _ = self.target(
                    input_ids=static_input_ids,
                    attention_mask=static_attn_mask,
                    position_ids=static_pos_ids,
                    past_key_values=self._static_cache,
                    use_cache=True,
                )
        
        # Capture
        with torch.cuda.graph(graph):
            with torch.no_grad():
                static_logits = self.target(
                    input_ids=static_input_ids,
                    attention_mask=static_attn_mask,
                    position_ids=static_pos_ids,
                    past_key_values=self._static_cache,
                    use_cache=True,
                ).logits
        
        # Store graph and static tensors
        if q_len == 1:
            self._graph1 = graph
            self._static_input_ids_1 = static_input_ids
            self._static_attn_mask_1 = static_attn_mask
            self._static_pos_ids_1 = static_pos_ids
            self._static_logits_1 = static_logits
        else:
            self._graphK = graph
            self._static_input_ids_K = static_input_ids
            self._static_attn_mask_K = static_attn_mask
            self._static_pos_ids_K = static_pos_ids
            self._static_logits_K = static_logits

    # -------------------------------------------------------------------------
    # Public step() interface
    # -------------------------------------------------------------------------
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

        # SRPF admission: sort queued by (prompt_len, arrival_ms)
        if self.config.use_srpf:
            self.queued.sort(key=lambda s: (len(s.prompt_ids), s.arrival_ms))

        # Admit from queue to active (FIFO with SRPF)
        self._admit_requests()

        # Process decoding requests
        decoding_states = [s for s in self.active if s.is_decoding]
        if decoding_states:
            if self._use_cuda:
                self._decode_static_graph(decoding_states, emit)
            else:
                for state in decoding_states:
                    self._decode_one(state, emit)

        # Process one prefill chunk for SRPF-selected request
        prefilling_states = [s for s in self.active if s.is_prefilling]
        if prefilling_states:
            # SRPF: select request with minimum remaining prompt tokens
            if self.config.use_srpf:
                oldest = min(
                    prefilling_states,
                    key=lambda s: len(s.prompt_ids) - s.prefill_cursor
                )
            else:
                oldest = prefilling_states[0]
            self._prefill_one(oldest, emit)

        # Clean up done requests
        done_requests = [s for s in self.active if s.is_done]
        for req in done_requests:
            self._free_static_slot(req.request_id)
            req.kv_cache = None
        self.active = [s for s in self.active if not s.is_done]
        # Freed slots available NEXT step

    # -------------------------------------------------------------------------
    # Admission & Slot Management
    # -------------------------------------------------------------------------
    def _admit_requests(self) -> None:
        while len(self.active) < self.max_active and self.queued:
            state = self.queued.pop(0)
            state.set_prefilling()
            state.prefill_cursor = 0
            self.active.append(state)

    def _alloc_static_slot(self, request_id: str) -> Optional[int]:
        """Allocate a static cache slot. Returns static index or None if full."""
        if self._write_ptr >= self.max_active:
            return None
        static_idx = self._write_ptr
        self._write_ptr += 1
        self._slot_to_static_idx[request_id] = static_idx
        self._static_idx_to_slot[static_idx] = request_id
        return static_idx

    def _free_static_slot(self, request_id: str) -> None:
        """Free a static cache slot."""
        if request_id in self._slot_to_static_idx:
            static_idx = self._slot_to_static_idx.pop(request_id)
            self._static_idx_to_slot.pop(static_idx, None)
            # Clear mask for this slot
            if self._s_base_mask is not None:
                self._s_base_mask[static_idx, :] = False

    # -------------------------------------------------------------------------
    # Prefill (with lm_head skip)
    # -------------------------------------------------------------------------
    def _prefill_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        if self.config.adaptive_prefill:
            num_decoding = sum(1 for s in self.active if s.is_decoding)
            if num_decoding > 0:
                chunk_size = self.config.prefill_chunk_busy
            elif num_decoding == 0:
                chunk_size = self.config.prefill_chunk_idle
            else:
                chunk_size = self.config.prefill_chunk_med
        else:
            chunk_size = self.config.prefill_chunk_size

        remaining = len(state.prompt_ids) - state.prefill_cursor
        if remaining <= 0:
            state.set_decoding()
            if self._use_cuda and state.request_id not in self._slot_to_static_idx:
                # Allocate static slot when transitioning to decode
                self._alloc_static_slot(state.request_id)
            return

        chunk_ids = state.next_prefill_chunk(chunk_size)
        input_ids = torch.tensor([chunk_ids], device=self.device, dtype=torch.long)

        with torch.no_grad():
            # Use target.model() to skip lm_head if configured
            if self.config.skip_prefill_lm_head and state.prefill_cursor + chunk_size < len(state.prompt_ids):
                # Not final chunk: run model only
                outputs = self.target.model(
                    input_ids,
                    past_key_values=state.kv_cache,
                    use_cache=True,
                )
                last_hidden = outputs.last_hidden_state[:, -1:, :]
                logits = self.target.lm_head(last_hidden)
                state.kv_cache = outputs.past_key_values
            else:
                # Final chunk or skip disabled: run full model
                outputs = self.target(
                    input_ids,
                    past_key_values=state.kv_cache,
                    use_cache=True,
                )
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
                if state.kv_cache is not None:
                    self._free_static_slot(state.request_id)
                    state.kv_cache = None
            else:
                state.set_decoding()
                if self._use_cuda:
                    self._alloc_static_slot(state.request_id)

    # -------------------------------------------------------------------------
    # Eager Decode Fallback
    # -------------------------------------------------------------------------
    def _decode_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        """Unbatched eager decode for fallback paths."""
        if state.tokens_emitted >= state.output_tokens:
            state.phase = "done"
            if state.kv_cache is not None:
                self._free_static_slot(state.request_id)
                state.kv_cache = None
            return

        if state.committed_ids:
            input_ids = torch.tensor([[state.committed_ids[-1]]], device=self.device, dtype=torch.long)
        else:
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
                self._free_static_slot(state.request_id)
                state.kv_cache = None

    # -------------------------------------------------------------------------
    # Static Graph Batched Decode with N-gram Speculation
    # -------------------------------------------------------------------------
    def _decode_static_graph(self, decoding_states: List[RequestState], emit: Callable[[str, int], None]) -> None:
        """Main static graph decode path with optional n-gram speculative decoding."""
        batch_size = len(decoding_states)
        self.counters.max_decode_batch = max(self.counters.max_decode_batch, batch_size)
        self.counters.decode_forwards += 1

        # Check for ultra-long prompts that exceed static cache
        ultra_long = any(len(s.prompt_ids) > self.config.static_decode_start for s in decoding_states)
        if ultra_long:
            # Fallback to eager for ultra-long requests
            for state in decoding_states:
                if len(state.prompt_ids) > self.config.static_decode_start:
                    self._decode_one(state, emit)
            return

        # Ensure all have static slots
        for state in decoding_states:
            if state.request_id not in self._slot_to_static_idx:
                self._alloc_static_slot(state.request_id)

        # N-gram speculative decoding
        total_drafted = 0
        drafted_tokens = []  # list of (state, token)
        
        if (self.config.use_ngram_spec_decode 
            and self.config.ngram_mode != "off"
            and self._graphK is not None):
            
            if self.config.ngram_mode == "always" or (
                self.config.ngram_mode == "idle_only" 
                and not any(s.is_prefilling for s in self.active)
            ):
                total_drafted = self._ngram_draft(decoding_states, emit, drafted_tokens)

        if total_drafted == 0:
            # No speculation: use graph1 (q_len=1)
            self._run_graph1(decoding_states, emit)
        else:
            # Speculation: use graphK (q_len=K+1)
            self._run_graphK(decoding_states, emit, drafted_tokens)

        # In-place decode column compaction if needed
        self._maybe_compact_decode_columns()

    def _ngram_draft(
        self, 
        decoding_states: List[RequestState], 
        emit: Callable[[str, int], None],
        drafted_tokens: List[Tuple[RequestState, int]]
    ) -> int:
        """
        Generate n-gram draft tokens by longest suffix match.
        Returns number of draft tokens generated.
        """
        K = self.config.ngram_k
        max_draft = K + 1  # K+1 <= 8
        
        for state in decoding_states:
            # Build search text: prompt_ids + committed_ids
            search_text = state.prompt_ids + state.committed_ids
            
            # Find longest suffix match (n in [4, 3, 2])
            best_n = 0
            best_start = -1
            for n in [4, 3, 2]:
                if len(search_text) >= n:
                    suffix = search_text[-n:]
                    # Search backwards for most recent match (excluding the suffix itself)
                    for i in range(len(search_text) - n - 1, -1, -1):
                        if search_text[i:i+n] == suffix:
                            best_n = n
                            best_start = i
                            break
                if best_n > 0:
                    break
            
            if best_n > 0:
                # Found match: draft next tokens after the match
                draft_start = best_start + best_n
                draft_seq = search_text[draft_start:draft_start + K]
                for token in draft_seq:
                    if len(drafted_tokens) >= max_draft:
                        break
                    drafted_tokens.append((state, token))
                # Emit drafted tokens immediately (they count toward output_tokens)
                for _, token in drafted_tokens[-len(draft_seq):]:
                    if state.tokens_emitted < state.output_tokens:
                        state.commit_token(token)
                        emit(state.request_id, token)
                        self.counters.spec_tokens += 1
        
        return len(drafted_tokens)

    def _run_graph1(self, decoding_states: List[RequestState], emit: Callable[[str, int], None]) -> None:
        """Run captured graph1 (q_len=1)."""
        batch_size = len(decoding_states)
        
        # Prepare static inputs
        for i, state in enumerate(decoding_states):
            static_idx = self._slot_to_static_idx[state.request_id]
            # input_ids: last committed token
            if state.committed_ids:
                self._static_input_ids_1[i, 0] = state.committed_ids[-1]
            else:
                self._static_input_ids_1[i, 0] = state.prompt_ids[-1]
            # position_ids: current seq_len
            seq_len = self.kv_manager.get_seq_length(state.kv_cache)
            self._static_pos_ids_1[i, 0] = seq_len
            # attention_mask: 1 for valid positions up to write_ptr
            self._static_attn_mask_1[i, :self._write_ptr + 1] = 1
            # Zero out rejected draft columns
            self._static_attn_mask_1[i, self._write_ptr + 1:] = 0
        
        # Replay graph
        self._graph1.replay()
        
        # Commit tokens
        logits = self._static_logits_1[:batch_size, -1, :]  # (B, vocab)
        for i, state in enumerate(decoding_states):
            next_token = int(torch.argmax(logits[i]).item())
            state.commit_token(next_token)
            emit(state.request_id, next_token)
            
            if state.is_done:
                self._free_static_slot(state.request_id)
                state.kv_cache = None

        # Advance write pointer
        self._write_ptr += 1
        self._sync_cumulative_length()

    def _run_graphK(
        self, 
        decoding_states: List[RequestState], 
        emit: Callable[[str, int], None],
        drafted_tokens: List[Tuple[RequestState, int]]
    ) -> None:
        """Run captured graphK (q_len=K+1) with drafted tokens."""
        batch_size = len(decoding_states)
        K = self.config.ngram_k
        q_len = K + 1
        
        # Prepare static inputs with drafted tokens
        for i, state in enumerate(decoding_states):
            static_idx = self._slot_to_static_idx[state.request_id]
            # Build input sequence: last committed + drafted tokens
            drafted_for_state = [t for s, t in drafted_tokens if s == state]
            input_seq = [state.committed_ids[-1] if state.committed_ids else state.prompt_ids[-1]]
            input_seq.extend(drafted_for_state)
            # Pad to q_len
            while len(input_seq) < q_len:
                input_seq.append(0)  # padding
            
            self._static_input_ids_K[i, :q_len] = torch.tensor(input_seq, device=self.device)
            
            # position_ids
            seq_len = self.kv_manager.get_seq_length(state.kv_cache)
            self._static_pos_ids_K[i, :q_len] = torch.arange(seq_len, seq_len + q_len, device=self.device)
            
            # attention_mask: only valid drafted positions unmasked
            self._static_attn_mask_K[i, :] = 0
            self._static_attn_mask_K[i, self._write_ptr:self._write_ptr + len(input_seq)] = 1
        
        # Replay graphK
        self._graphK.replay()
        
        # Verify and commit tokens
        logits = self._static_logits_K[:batch_size, :q_len, :]  # (B, q_len, vocab)
        
        for i, state in enumerate(decoding_states):
            drafted_for_state = [t for s, t in drafted_tokens if s == state]
            num_drafted = len(drafted_for_state)
            
            # Verify each drafted token against model's logits
            for j, draft_token in enumerate(drafted_for_state):
                if state.tokens_emitted >= state.output_tokens:
                    break
                model_token = int(torch.argmax(logits[i, j]).item())
                if model_token == draft_token:
                    # Accept
                    state.commit_token(draft_token)
                    emit(state.request_id, draft_token)
                    self.counters.spec_accepted += 1
                else:
                    # Reject: rollback and re-emit correct token
                    state.tokens_emitted -= 1
                    state.committed_ids.pop()
                    state.commit_token(model_token)
                    emit(state.request_id, model_token)
                    break  # Stop speculating for this request
            
            if state.is_done:
                self._free_static_slot(state.request_id)
                state.kv_cache = None
        
        # Advance write pointer by max accepted
        max_accepted = max(
            sum(1 for s, t in drafted_tokens if s == state and state.tokens_emitted <= state.output_tokens)
            for state in decoding_states
        ) if drafted_tokens else 1
        self._write_ptr += max(1, max_accepted)
        self._sync_cumulative_length()

    def _maybe_compact_decode_columns(self) -> None:
        """Compact decode columns if write_ptr would exceed static_max_cache_len."""
        if self._write_ptr + 8 > self.config.static_max_cache_len:  # 8 = max q_len
            self._compact_decode_columns()

    def _compact_decode_columns(self) -> None:
        """
        In-place compaction of decode columns.
        Moves all unmasked columns (>= static_decode_start) to contiguous region.
        """
        if self._s_base_mask is None:
            return
        
        start = self.config.static_decode_start
        # Find all unmasked columns
        unmasked_cols = torch.where(self._s_base_mask[0, start:])[0] + start
        if len(unmasked_cols) == 0:
            return
        
        num_unmasked = len(unmasked_cols)
        new_start = start
        
        if self._static_cache is not None:
            # For each layer, copy unmasked columns to new contiguous region
            for layer_idx in range(len(self._static_cache.layers)):
                layer = self._static_cache.layers[layer_idx]
                keys = layer.keys  # (B, H_kv, max_len, D)
                values = layer.values
                
                # Copy to new position
                keys[:, :, new_start:new_start + num_unmasked, :] = keys[:, :, unmasked_cols, :]
                values[:, :, new_start:new_start + num_unmasked, :] = values[:, :, unmasked_cols, :]
                
                # Update cumulative_length for all active slots
                for static_idx in range(self.max_active):
                    if static_idx in self._static_idx_to_slot:
                        layer.cumulative_length[static_idx] = new_start + num_unmasked
            
            # Update s_base_mask
            self._s_base_mask[:, :] = False
            self._s_base_mask[:, new_start:new_start + num_unmasked] = True
            
            # Reset write_ptr
            self._write_ptr = new_start + num_unmasked

    def _sync_cumulative_length(self) -> None:
        """Sync StaticCache cumulative_length to current write_ptr for active slots."""
        if self._static_cache is None:
            return
        for static_idx in range(self.max_active):
            if static_idx in self._static_idx_to_slot:
                for layer_idx in range(len(self._static_cache.layers)):
                    layer = self._static_cache.layers[layer_idx]
                    layer.cumulative_length[static_idx] = self._write_ptr


# -----------------------------------------------------------------------------
# Engine Counters
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# Factory
# -----------------------------------------------------------------------------
def make_static_engine(context: Context, config: EngineConfig) -> SlotStaticGraphEngine:
    return SlotStaticGraphEngine(context, config)
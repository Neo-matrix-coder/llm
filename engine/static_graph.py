"""SlotStaticGraphEngine — production-hardened CUDA Graph engine with GQA-folded SDPA,
n-gram speculative decoding, SRPF scheduling, and zero-crash hardening."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from submission import Request, Context
from engine.state import RequestState
from engine.kv import KVCacheManager
from engine.config import EngineConfig


MIN_FP16 = float(torch.finfo(torch.float16).min)


@contextmanager
def _fp32_accum_context():
    """Temporarily disable FP16 reduced-precision matmul reduction on CUDA for exactness."""
    if hasattr(torch.cuda, "is_available") and torch.cuda.is_available():
        prev = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev
    else:
        yield


def _preserve_fp32_accum(fn):
    """Decorator enforcing FP32 matmul accumulation inside engine calls without leaking global state."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with _fp32_accum_context():
            return fn(*args, **kwargs)
    return wrapper


def _gqa_folded_sdpa(
    module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    is_causal: Optional[bool] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """
    HuggingFace ALL_ATTENTION_FUNCTIONS compatible GQA-folded SDPA.
    Folds G = H_q // H_kv query heads into the sequence dimension so Flash/MemEff
    SDPA avoids materializing repeat_kv copies of StaticCache K/V on T4 (SM75).
    """
    B, H_q, q_len, D = query.shape
    H_kv = key.shape[1]
    G = H_q // H_kv

    q_folded = query.reshape(B, H_kv, G * q_len, D)
    if attention_mask is None:
        m_folded = None
    elif q_len == 1:
        m_folded = attention_mask  # (B, 1, 1, L) broadcasts across H_kv and G
    else:
        m_folded = (
            attention_mask.unsqueeze(2)
            .expand(B, 1, G, q_len, -1)
            .reshape(B, 1, G * q_len, -1)
        )

    out = F.scaled_dot_product_attention(
        q_folded,
        key,
        value,
        attn_mask=m_folded,
        dropout_p=0.0,
        is_causal=False,
        scale=scaling,
    )
    return out.reshape(B, H_q, q_len, D).transpose(1, 2).contiguous(), None


def ngram_draft(ctx_tokens: List[int], k: int = 7, max_n: int = 4, min_n: int = 2) -> List[int]:
    """Zero-cost prompt/output lookup n-gram drafter (most recent longest suffix match)."""
    if k <= 0:
        return []
    n_tok = len(ctx_tokens)
    for n in range(min(max_n, n_tok - 1), min_n - 1, -1):
        suffix = ctx_tokens[-n:]
        for i in range(n_tok - n - 1, -1, -1):
            if ctx_tokens[i:i + n] == suffix:
                return ctx_tokens[i + n:i + n + k]
    return []


@dataclass
class EngineCounters:
    decode_forwards: int = 0
    prefill_forwards: int = 0
    prefill_chunks: int = 0
    max_decode_batch: int = 0
    prefix_cache_hits: int = 0
    margin_fallbacks: int = 0
    spec_steps: int = 0
    spec_tokens: int = 0
    spec_accepted: int = 0
    compactions: int = 0
    evictions: int = 0
    eager_fallbacks: int = 0


class SlotStaticGraphEngine:
    """
    Production-hardened single-GPU LLM inference engine:
    - Fixed-slot StaticCache + CUDA Graph capture for q=1 decode & optional q=K+1 verify
    - Capture-only GQA-folded SDPA (always restores stock 'sdpa' for multi-chunk prefill)
    - Zero-cost n-gram speculative decoding (idle_only, K=7, <=8 commits/req/step)
    - SRPF (Shortest Remaining Prompt First) queue & prefill selection
    - Prefill lm_head skipping on non-final chunks
    - Per-slot in-place decode column compaction + overflow eviction-to-eager + ultra-long fallback
    """

    @_preserve_fp32_accum
    def __init__(self, context: Context, config: EngineConfig):
        self.context = context
        self.config = config
        self.target = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = context.max_active

        self.kv_manager = KVCacheManager(self.max_active, self.device)
        self.counters = EngineCounters()

        self.queued: List[RequestState] = []
        self.active: List[RequestState] = []

        self.B = self.max_active
        self.decode_start = self.config.static_decode_start
        self.max_cache_len = self.config.static_max_cache_len
        self.K = min(max(0, self.config.ngram_k), 7)  # Hard cap: K+1 <= 8 commits/req/step
        self.Q = self.K + 1

        # Static slot state (strictly separate from KV column write pointer!)
        self._slot_owner: List[Optional[str]] = [None] * self.B
        self._slot_seq_len: List[int] = [0] * self.B
        self._req_to_slot: Dict[str, int] = {}
        self._write_ptr: int = self.decode_start

        # CUDA Graph buffers
        self._static_cache = None
        self._s_base_mask: Optional[torch.Tensor] = None
        self._graph1 = None
        self._graphK = None
        self._s_inp1 = self._s_pos1 = self._s_mask1 = self._g_logits1 = None
        self._s_inpK = self._s_posK = self._s_maskK = self._g_logitsK = None
        self.capture_ms: float = 0.0

        self._use_cuda = (
            self.config.use_static_cuda_graph
            and hasattr(torch.cuda, "is_available")
            and torch.cuda.is_available()
            and str(self.device).startswith("cuda")
        )
        self._has_ngram_graph = (
            self._use_cuda
            and self.config.use_ngram_spec_decode
            and self.config.ngram_mode != "off"
            and self.K > 0
        )

        if self._use_cuda:
            self._setup_cuda_graphs()

    # -------------------------------------------------------------------------
    # CUDA Graph Capture (Capture-Only GQA-Folded SDPA)
    # -------------------------------------------------------------------------
    def _setup_cuda_graphs(self) -> None:
        from transformers import StaticCache
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        t0 = time.perf_counter()
        self._static_cache = StaticCache(
            config=self.target.config,
            max_cache_len=self.max_cache_len,
        )
        self._s_base_mask = torch.full(
            (self.B, 1, 1, self.max_cache_len),
            MIN_FP16,
            device=self.device,
            dtype=torch.float16,
        )

        # Static I/O buffers for q=1 decode graph
        self._s_inp1 = torch.zeros((self.B, 1), device=self.device, dtype=torch.long)
        self._s_pos1 = torch.zeros((self.B, 1), device=self.device, dtype=torch.long)
        self._s_mask1 = torch.full(
            (self.B, 1, 1, self.max_cache_len),
            MIN_FP16,
            device=self.device,
            dtype=torch.float16,
        )
        self._s_mask1[:, :, :, 0] = 0.0

        # Static I/O buffers for q=K+1 speculative verify graph
        if self._has_ngram_graph:
            self._s_inpK = torch.zeros((self.B, self.Q), device=self.device, dtype=torch.long)
            self._s_posK = torch.zeros((self.B, self.Q), device=self.device, dtype=torch.long)
            self._s_maskK = torch.full(
                (self.B, 1, self.Q, self.max_cache_len),
                MIN_FP16,
                device=self.device,
                dtype=torch.float16,
            )
            for q in range(self.Q):
                self._s_maskK[:, :, q, :q + 1] = 0.0

        orig_impl = getattr(self.target.config, "_attn_implementation", "sdpa")
        registered_gqa = False
        if self.config.use_gqa_folded_sdpa:
            ALL_ATTENTION_FUNCTIONS["gqa_folded"] = _gqa_folded_sdpa
            self.target.config._attn_implementation = "gqa_folded"
            registered_gqa = True

        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream), torch.no_grad():
                for _ in range(3):
                    self._reset_cache_cursor_zero()
                    out = self.target.model(
                        input_ids=self._s_inp1,
                        attention_mask=self._s_mask1,
                        position_ids=self._s_pos1,
                        past_key_values=self._static_cache,
                        use_cache=True,
                    )
                    _ = self.target.lm_head(out.last_hidden_state)[:, -1, :]

                if self._has_ngram_graph:
                    for _ in range(2):
                        self._reset_cache_cursor_zero()
                        outK = self.target.model(
                            input_ids=self._s_inpK,
                            attention_mask=self._s_maskK,
                            position_ids=self._s_posK,
                            past_key_values=self._static_cache,
                            use_cache=True,
                        )
                        _ = self.target.lm_head(outK.last_hidden_state)
            torch.cuda.current_stream().wait_stream(stream)

            self._reset_cache_cursor_zero()
            self._graph1 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph1), torch.no_grad():
                g_out1 = self.target.model(
                    input_ids=self._s_inp1,
                    attention_mask=self._s_mask1,
                    position_ids=self._s_pos1,
                    past_key_values=self._static_cache,
                    use_cache=True,
                )
                self._g_logits1 = self.target.lm_head(g_out1.last_hidden_state)[:, -1, :]

            if self._has_ngram_graph:
                self._reset_cache_cursor_zero()
                self._graphK = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self._graphK), torch.no_grad():
                    g_outK = self.target.model(
                        input_ids=self._s_inpK,
                        attention_mask=self._s_maskK,
                        position_ids=self._s_posK,
                        past_key_values=self._static_cache,
                        use_cache=True,
                    )
                    self._g_logitsK = self.target.lm_head(g_outK.last_hidden_state)
        finally:
            self.target.config._attn_implementation = orig_impl
            if registered_gqa:
                ALL_ATTENTION_FUNCTIONS.pop("gqa_folded", None)

        torch.cuda.synchronize()
        self.capture_ms = (time.perf_counter() - t0) * 1000.0
        self._sync_write_ptr(self.decode_start)

    def _reset_cache_cursor_zero(self) -> None:
        if self._static_cache is None:
            return
        for layer in self._static_cache.layers:
            cl = getattr(layer, "cumulative_length", None)
            if isinstance(cl, torch.Tensor):
                cl.fill_(0)
            elif cl is not None:
                layer.cumulative_length = 0

    def _sync_write_ptr(self, ptr: int) -> None:
        self._write_ptr = ptr
        if self._static_cache is None:
            return
        for layer in self._static_cache.layers:
            cl = getattr(layer, "cumulative_length", None)
            if isinstance(cl, torch.Tensor):
                cl.fill_(ptr)
            elif cl is not None:
                layer.cumulative_length = ptr

    # -------------------------------------------------------------------------
    # Slot Management, Compaction & Eviction Hardening
    # -------------------------------------------------------------------------
    def _alloc_slot(self, request_id: str) -> Optional[int]:
        for s in range(self.B):
            if self._slot_owner[s] is None:
                self._slot_owner[s] = request_id
                self._req_to_slot[request_id] = s
                return s
        return None

    def _free_slot(self, request_id: str) -> None:
        s = self._req_to_slot.pop(request_id, None)
        if s is not None:
            self._slot_owner[s] = None
            self._slot_seq_len[s] = 0
            if self._s_base_mask is not None:
                self._s_base_mask[s].fill_(MIN_FP16)

    def _install_prefill_kv(self, state: RequestState) -> bool:
        """Copy prefill DynamicCache into a static slot. Returns False if eager fallback needed."""
        if not self._use_cuda or state.kv_cache is None:
            return False
        P = state.kv_cache.layers[0].keys.shape[2]
        if P > self.decode_start:
            self.counters.eager_fallbacks += 1
            return False
        s = self._alloc_slot(state.request_id)
        if s is None:
            self.counters.eager_fallbacks += 1
            return False

        with torch.no_grad():
            for l_idx, layer in enumerate(state.kv_cache.layers):
                self._static_cache.layers[l_idx].keys[s:s + 1, :, 0:P, :].copy_(layer.keys)
                self._static_cache.layers[l_idx].values[s:s + 1, :, 0:P, :].copy_(layer.values)
            self._s_base_mask[s].fill_(MIN_FP16)
            self._s_base_mask[s, :, :, 0:P].fill_(0.0)
        self._slot_seq_len[s] = P
        state.kv_cache = None
        return True

    def _compact_decode_columns(self) -> None:
        """
        Per-slot in-place compaction of decode columns (>= decode_start).
        Preserves prompt columns [0:decode_start] and ascending temporal order of decode KVs.
        """
        if self._s_base_mask is None or self._static_cache is None:
            return
        D = self.decode_start
        w = self._write_ptr
        if w <= D:
            return

        self.counters.compactions += 1
        max_n = 0
        with torch.no_grad():
            for s in range(self.B):
                if self._slot_owner[s] is None:
                    self._s_base_mask[s, :, :, D:].fill_(MIN_FP16)
                    continue
                valid_dec = (
                    (self._s_base_mask[s, 0, 0, D:w] == 0.0)
                    .nonzero(as_tuple=False)
                    .squeeze(-1)
                    + D
                )
                n_s = int(valid_dec.numel())
                if n_s > 0:
                    for layer in self._static_cache.layers:
                        k_src = layer.keys[s, :, valid_dec, :].clone()
                        v_src = layer.values[s, :, valid_dec, :].clone()
                        layer.keys[s, :, D:D + n_s, :].copy_(k_src)
                        layer.values[s, :, D:D + n_s, :].copy_(v_src)
                self._s_base_mask[s, :, :, D:].fill_(MIN_FP16)
                if n_s > 0:
                    self._s_base_mask[s, :, :, D:D + n_s].fill_(0.0)
                if n_s > max_n:
                    max_n = n_s

        self._sync_write_ptr(D + max_n)

    def _evict_slot_to_eager(self, state: RequestState) -> None:
        """
        Overflow safety valve: if a single request's live decode tokens exhaust
        (max_cache_len - decode_start) even after compaction, extract its live KV
        back into a DynamicCache and seamlessly continue on eager _decode_one.
        """
        from transformers.cache_utils import DynamicCache

        s = self._req_to_slot[state.request_id]
        valid_cols = (
            (self._s_base_mask[s, 0, 0, :self._write_ptr] == 0.0)
            .nonzero(as_tuple=False)
            .squeeze(-1)
        )
        cache = DynamicCache()
        with torch.no_grad():
            for l_idx, layer in enumerate(self._static_cache.layers):
                k = layer.keys[s:s + 1, :, valid_cols, :].contiguous().clone()
                v = layer.values[s:s + 1, :, valid_cols, :].contiguous().clone()
                cache.update(k, v, l_idx)
        state.kv_cache = cache
        self._free_slot(state.request_id)
        self.counters.evictions += 1

    # -------------------------------------------------------------------------
    # Public step() Interface
    # -------------------------------------------------------------------------
    @_preserve_fp32_accum
    def step(self, arrivals: List[Request], emit: Callable[[str, int], None]) -> None:
        for idx, arr in enumerate(arrivals):
            self.queued.append(
                RequestState(
                    request_id=arr["request_id"],
                    arrival_ms=arr["arrival_ms"],
                    fixture_index=idx,
                    prompt_ids=arr["prompt_ids"],
                    output_tokens=arr["output_tokens"],
                )
            )

        if self.config.use_srpf and len(self.queued) > 1:
            self.queued.sort(key=lambda s: (len(s.prompt_ids), s.arrival_ms))

        self._admit_requests()

        prefilling_states = [s for s in self.active if s.is_prefilling]
        decoding_states = [s for s in self.active if s.is_decoding]

        if decoding_states:
            if self._use_cuda:
                static_dec = [s for s in decoding_states if s.request_id in self._req_to_slot]
                eager_dec = [s for s in decoding_states if s.request_id not in self._req_to_slot]
                if static_dec:
                    evicted = self._decode_static_graph(static_dec, prefilling_states, emit)
                    eager_dec.extend(evicted)
                for st in eager_dec:
                    self._decode_one(st, emit)
            else:
                for st in decoding_states:
                    self._decode_one(st, emit)
        elif self._use_cuda and not any(o is not None for o in self._slot_owner):
            self._sync_write_ptr(self.decode_start)

        if prefilling_states:
            target_p = (
                min(prefilling_states, key=lambda s: len(s.prompt_ids) - s.prefill_cursor)
                if self.config.use_srpf
                else prefilling_states[0]
            )
            self._prefill_one(target_p, emit)

        done_requests = [s for s in self.active if s.is_done]
        for req in done_requests:
            self._free_slot(req.request_id)
            self.kv_manager.free_by_request_id(req.request_id)
            req.kv_cache = None
        self.active = [s for s in self.active if not s.is_done]

    def _admit_requests(self) -> None:
        while len(self.active) < self.max_active and self.queued:
            state = self.queued.pop(0)
            state.set_prefilling()
            state.prefill_cursor = 0
            self.active.append(state)

    # -------------------------------------------------------------------------
    # Prefill (Stock SDPA + lm_head Skip on Non-Final Chunks)
    # -------------------------------------------------------------------------
    def _prefill_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        if self.config.adaptive_prefill:
            num_dec = sum(1 for s in self.active if s.is_decoding)
            if num_dec == 0:
                chunk_size = self.config.prefill_chunk_idle
            elif num_dec < self.config.busy_decode_thresh:
                chunk_size = self.config.prefill_chunk_med
            else:
                chunk_size = self.config.prefill_chunk_busy
        else:
            chunk_size = self.config.prefill_chunk_size

        remaining = len(state.prompt_ids) - state.prefill_cursor
        if remaining <= 0:
            state.set_decoding()
            return

        chunk_ids = state.next_prefill_chunk(chunk_size)
        is_final = (state.prefill_cursor + len(chunk_ids)) >= len(state.prompt_ids)
        input_ids = torch.tensor([chunk_ids], device=self.device, dtype=torch.long)

        logits = None
        with torch.no_grad():
            if (
                self.config.skip_prefill_lm_head
                and hasattr(self.target, "model")
                and hasattr(self.target, "lm_head")
            ):
                body_out = self.target.model(
                    input_ids=input_ids,
                    past_key_values=state.kv_cache,
                    use_cache=True,
                )
                state.kv_cache = body_out.past_key_values
                if is_final:
                    logits = self.target.lm_head(body_out.last_hidden_state[:, -1:, :])[0, -1]
            else:
                outputs = self.target(
                    input_ids,
                    past_key_values=state.kv_cache,
                    use_cache=True,
                )
                state.kv_cache = outputs.past_key_values
                if is_final:
                    logits = outputs.logits[0, -1]

        state.advance_prefill(chunk_size)
        self.counters.prefill_forwards += 1
        self.counters.prefill_chunks += 1

        if state.prompt_complete:
            next_token = int(torch.argmax(logits).item())
            state.commit_token(next_token)
            emit(state.request_id, next_token)
            if state.is_done:
                self.kv_manager.free_by_request_id(state.request_id)
                state.kv_cache = None
            else:
                if self._use_cuda:
                    self._install_prefill_kv(state)
                state.set_decoding()

    # -------------------------------------------------------------------------
    # Eager Decode Fallback (CPU tests, ultra-long prompts, overflow evictions)
    # -------------------------------------------------------------------------
    def _decode_one(self, state: RequestState, emit: Callable[[str, int], None]) -> None:
        if state.is_done:
            return

        last_tok = state.committed_ids[-1] if state.committed_ids else state.prompt_ids[-1]
        input_ids = torch.tensor([[last_tok]], device=self.device, dtype=torch.long)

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

    # -------------------------------------------------------------------------
    # CUDA Graph Static Decode (q=1 + Zero-Cost N-gram q=K+1)
    # -------------------------------------------------------------------------
    def _decode_static_graph(
        self,
        decoding_states: List[RequestState],
        prefilling_states: List[RequestState],
        emit: Callable[[str, int], None],
    ) -> List[RequestState]:
        """Returns any states evicted to eager fallback due to extreme decode length."""
        evicted: List[RequestState] = []
        self.counters.max_decode_batch = max(self.counters.max_decode_batch, len(decoding_states))

        use_spec = (
            self._has_ngram_graph
            and (
                self.config.ngram_mode == "always"
                or (self.config.ngram_mode == "idle_only" and len(prefilling_states) == 0)
            )
        )

        # Ensure decode column headroom before graph replay
        needed = self.Q if use_spec else 1
        if self._write_ptr + needed > self.max_cache_len:
            self._compact_decode_columns()

        # If speculative verify still doesn't fit after compaction, degrade cleanly to q=1
        if use_spec and (self._write_ptr + self.Q) > self.max_cache_len:
            use_spec = False

        # If even q=1 doesn't fit after compaction, evict longest-decoding slot(s) to eager
        while decoding_states and (self._write_ptr + 1) > self.max_cache_len:
            victim = max(
                decoding_states,
                key=lambda st: int(
                    (self._s_base_mask[self._req_to_slot[st.request_id], 0, 0, self.decode_start:self._write_ptr] == 0.0).sum().item()
                ),
            )
            self._evict_slot_to_eager(victim)
            decoding_states = [st for st in decoding_states if st.request_id != victim.request_id]
            evicted.append(victim)
            self._compact_decode_columns()

        if not decoding_states:
            return evicted

        if use_spec:
            drafts: Dict[str, List[int]] = {}
            total_drafted = 0
            for st in decoding_states:
                rem = st.output_tokens - st.tokens_emitted
                max_d = min(self.K, max(0, rem - 1), 7)
                d = ngram_draft(st.prompt_ids + st.committed_ids, k=max_d) if max_d > 0 else []
                drafts[st.request_id] = d
                total_drafted += len(d)

            if total_drafted > 0:
                self._run_graphK(decoding_states, drafts, emit)
                return evicted

        self._run_graph1(decoding_states, emit)
        return evicted

    def _run_graph1(self, decoding_states: List[RequestState], emit: Callable[[str, int], None]) -> None:
        w = self._write_ptr
        self.counters.decode_forwards += 1

        inp_vals = [0] * self.B
        pos_vals = [0] * self.B
        active_slots: List[Tuple[int, RequestState]] = []
        for st in decoding_states:
            s = self._req_to_slot[st.request_id]
            active_slots.append((s, st))
            inp_vals[s] = st.committed_ids[-1]
            pos_vals[s] = self._slot_seq_len[s]

        with torch.no_grad():
            self._s_inp1[:, 0].copy_(torch.tensor(inp_vals, device=self.device, dtype=torch.long))
            self._s_pos1[:, 0].copy_(torch.tensor(pos_vals, device=self.device, dtype=torch.long))
            self._s_mask1.copy_(self._s_base_mask)
            self._s_mask1[:, :, :, w].fill_(0.0)

        self._graph1.replay()
        self._write_ptr += 1

        argmax_all = torch.argmax(self._g_logits1, dim=-1).tolist()
        for s, st in active_slots:
            self._s_base_mask[s, :, :, w] = 0.0
            self._slot_seq_len[s] += 1
            tok = int(argmax_all[s])
            st.commit_token(tok)
            emit(st.request_id, tok)

    def _run_graphK(
        self,
        decoding_states: List[RequestState],
        drafts: Dict[str, List[int]],
        emit: Callable[[str, int], None],
    ) -> None:
        w = self._write_ptr
        self.counters.decode_forwards += 1
        self.counters.spec_steps += 1

        inp_rows = [[0] * self.Q for _ in range(self.B)]
        pos_rows = [[0] * self.Q for _ in range(self.B)]
        active_slots: List[Tuple[int, RequestState]] = []
        for st in decoding_states:
            s = self._req_to_slot[st.request_id]
            active_slots.append((s, st))
            L = self._slot_seq_len[s]
            d = drafts[st.request_id]
            inp_rows[s] = [st.committed_ids[-1]] + d + [0] * (self.K - len(d))
            pos_rows[s] = [L + q for q in range(self.Q)]

        with torch.no_grad():
            self._s_inpK.copy_(torch.tensor(inp_rows, device=self.device, dtype=torch.long))
            self._s_posK.copy_(torch.tensor(pos_rows, device=self.device, dtype=torch.long))
            self._s_maskK.copy_(self._s_base_mask.expand(self.B, 1, self.Q, self.max_cache_len))
            for q in range(self.Q):
                self._s_maskK[:, :, q, w:w + q + 1].fill_(0.0)

        self._graphK.replay()
        self._write_ptr += self.Q

        preds = torch.argmax(self._g_logitsK, dim=-1).tolist()  # [B][Q]
        for s, st in active_slots:
            d = drafts[st.request_id]
            rem = st.output_tokens - st.tokens_emitted
            n_comm = 0
            all_matched = True
            for j, d_tok in enumerate(d):
                if n_comm >= rem:
                    all_matched = False
                    break
                p_tok = int(preds[s][j])
                st.commit_token(p_tok)
                emit(st.request_id, p_tok)
                n_comm += 1
                self.counters.spec_tokens += 1
                if p_tok != d_tok:
                    all_matched = False
                    break
                self.counters.spec_accepted += 1

            if all_matched and n_comm < rem:
                bonus = int(preds[s][len(d)])
                st.commit_token(bonus)
                emit(st.request_id, bonus)
                n_comm += 1
                self.counters.spec_tokens += 1

            # Keep ONLY [w : w + n_comm] unmasked; rejected draft columns remain MIN_FP16
            self._s_base_mask[s, :, :, w:w + n_comm].fill_(0.0)
            self._slot_seq_len[s] += n_comm


def make_static_engine(context: Context, config: EngineConfig) -> SlotStaticGraphEngine:
    return SlotStaticGraphEngine(context, config)

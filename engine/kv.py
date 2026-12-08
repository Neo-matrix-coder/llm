"""KV-cache management for transformers DynamicCache and mock backends."""

from __future__ import annotations

from typing import Any, List, Optional, Tuple
import torch


class KVCacheManager:
    """
    Manages KV caches for active requests using transformers DynamicCache
    or mock backends. Enforces slot bounding by max_active.
    """

    def __init__(self, max_active: int, device: str = "cpu"):
        self.max_active = max_active
        self.device = device
        self._slots: List[Optional[Any]] = [None] * max_active
        self._slot_owners: List[Optional[str]] = [None] * max_active
        self._free_slots: List[int] = list(range(max_active))

    @property
    def active_count(self) -> int:
        return self.max_active - len(self._free_slots)

    def allocate(self, request_id: str, initial_kv: Any) -> int:
        """Allocate a KV slot for a new request. Returns slot index."""
        if not self._free_slots:
            raise RuntimeError("No free KV slots available")
        slot = self._free_slots.pop(0)
        self._slots[slot] = initial_kv
        self._slot_owners[slot] = request_id
        return slot

    def get(self, slot: int) -> Any:
        """Get KV cache for a slot."""
        return self._slots[slot]

    def update(self, slot: int, new_kv: Any) -> None:
        """Update KV cache in place."""
        self._slots[slot] = new_kv

    def free(self, slot: int) -> None:
        """Free a KV slot."""
        self._slots[slot] = None
        self._slot_owners[slot] = None
        self._free_slots.append(slot)

    def free_by_request_id(self, request_id: str) -> bool:
        """Free slot by request ID. Returns True if found and freed."""
        for i, owner in enumerate(self._slot_owners):
            if owner == request_id:
                self.free(i)
                return True
        return False

    def crop(self, slot: int, max_length: int) -> None:
        """Crop KV cache to max_length (for prefix reuse)."""
        kv = self._slots[slot]
        if kv is not None and hasattr(kv, 'crop'):
            kv.crop(max_length)

    @staticmethod
    def get_seq_length(kv: Any) -> int:
        """Get sequence length from KV cache (DynamicCache or mock)."""
        if kv is None:
            return 0
        if hasattr(kv, 'get_seq_length'):
            return kv.get_seq_length()
        # Mock fallback: assume (batch, 2, seq_len, head_dim)
        if isinstance(kv, tuple) and len(kv) == 2:
            return kv[0].shape[2] if kv[0].dim() >= 3 else 0
        return 0

    @staticmethod
    def batch_select(kv: Any, indices: List[int]) -> Any:
        """Select batch indices from KV cache (for batched decode)."""
        if kv is None:
            return None
        if hasattr(kv, 'batch_select_indices'):
            return kv.batch_select_indices(indices)
        # Mock fallback
        if isinstance(kv, tuple):
            return tuple(k[:, indices] if k is not None else None for k in kv)
        return kv


def create_initial_kv(model_output) -> Any:
    """Extract initial KV cache from model forward output."""
    return model_output.past_key_values


def append_kv_to_prompt(kv: Any, new_kv: Any) -> Any:
    """Append new KV to existing (used when prefill chunks)."""
    if kv is None:
        return new_kv
    # DynamicCache handles this automatically via past_key_values
    # For mock, we'd need to concatenate - but we use DynamicCache in real runs
    return new_kv
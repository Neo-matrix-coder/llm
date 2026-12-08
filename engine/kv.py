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

    def pack_batch(self, caches: List[Any]) -> Tuple[Any, List[int], int]:
        """
        Pack individual per-request KV caches into a batched DynamicCache.
        
        Args:
            caches: List of per-request KV caches (batch size 1 each, varying seq_len)
            
        Returns:
            Tuple of (batched_cache, seq_lens, max_len)
            - batched_cache: DynamicCache with batch size B, left-padded to max_len
            - seq_lens: Original sequence lengths for each request
            - max_len: Maximum sequence length in the batch
        """
        if not caches:
            return None, [], 0

        seq_lens = [self.get_seq_length(c) for c in caches]
        max_len = max(seq_lens) if seq_lens else 0
        batch_size = len(caches)

        # Check if we're using DynamicCache (has layers attribute)
        first_cache = caches[0]
        if first_cache is None:
            return None, seq_lens, 0

        # Handle DynamicCache (transformers 5.15.1)
        if hasattr(first_cache, 'layers'):
            return self._pack_dynamic_cache(caches, seq_lens, max_len, batch_size)
        else:
            # Mock KV fallback
            return self._pack_mock_cache(caches, seq_lens, max_len, batch_size)

    def _pack_dynamic_cache(self, caches: List[Any], seq_lens: List[int], 
                            max_len: int, batch_size: int) -> Tuple[Any, List[int], int]:
        """Pack DynamicCache objects with left-padding."""
        from transformers import DynamicCache

        # Create new empty DynamicCache for the batch
        batched_cache = DynamicCache()
        
        # Get number of layers from first cache
        num_layers = len(caches[0].layers)
        
        # Initialize layers in batched_cache
        for _ in range(num_layers):
            batched_cache.layers.append(type(caches[0].layers[0])())

        for layer_idx in range(num_layers):
            # Get keys and values for this layer from all caches
            layer_keys = []
            layer_values = []
            
            for cache in caches:
                layer = cache.layers[layer_idx]
                keys = layer.keys  # shape: (1, num_kv_heads, seq_len, head_dim)
                values = layer.values  # shape: (1, num_kv_heads, seq_len, head_dim)
                
                # Left-pad to max_len along dim=2 (seq_len)
                seq_len = keys.shape[2]
                if seq_len < max_len:
                    pad_len = max_len - seq_len
                    pad_shape = (1, keys.shape[1], pad_len, keys.shape[3])
                    keys = torch.cat([
                        torch.zeros(pad_shape, dtype=keys.dtype, device=keys.device),
                        keys
                    ], dim=2)
                    values = torch.cat([
                        torch.zeros(pad_shape, dtype=values.dtype, device=values.device),
                        values
                    ], dim=2)
                
                layer_keys.append(keys)
                layer_values.append(values)
            
            # Concatenate along batch dimension (dim=0)
            batched_keys = torch.cat(layer_keys, dim=0)  # (B, num_kv_heads, max_len, head_dim)
            batched_values = torch.cat(layer_values, dim=0)
            
            # Assign to batched cache layer
            batched_cache.layers[layer_idx].keys = batched_keys
            batched_cache.layers[layer_idx].values = batched_values

        return batched_cache, seq_lens, max_len

    def _pack_mock_cache(self, caches: List[Any], seq_lens: List[int], 
                         max_len: int, batch_size: int) -> Tuple[Any, List[int], int]:
        """Pack mock KV tuples with left-padding."""
        # Mock KV format: tuple of (keys, values) with shape (1, 2, seq_len, head_dim)
        all_keys = []
        all_values = []
        
        for cache in caches:
            if cache is None:
                # Create empty mock
                keys = torch.zeros(1, 2, max_len, 128, device=self.device)
                values = torch.zeros(1, 2, max_len, 128, device=self.device)
            else:
                keys, values = cache
                seq_len = keys.shape[2]
                if seq_len < max_len:
                    pad_len = max_len - seq_len
                    pad_shape = (1, 2, pad_len, 128)
                    keys = torch.cat([
                        torch.zeros(pad_shape, dtype=keys.dtype, device=keys.device),
                        keys
                    ], dim=2)
                    values = torch.cat([
                        torch.zeros(pad_shape, dtype=values.dtype, device=values.device),
                        values
                    ], dim=2)
            all_keys.append(keys)
            all_values.append(values)
        
        batched_keys = torch.cat(all_keys, dim=0)  # (B, 2, max_len, 128)
        batched_values = torch.cat(all_values, dim=0)
        
        return (batched_keys, batched_values), seq_lens, max_len

    def unpack_batch(self, batched_cache: Any, old_seq_lens: List[int], max_len: int) -> List[Any]:
        """
        Unpack batched KV cache back into individual per-request caches.
        
        Args:
            batched_cache: Batched DynamicCache or mock tuple
            old_seq_lens: Original sequence lengths before the forward pass
            max_len: The max_len used during packing
            
        Returns:
            List of individual KV caches (batch size 1, seq_len = old_seq_len + 1)
        """
        if batched_cache is None:
            return [None] * len(old_seq_lens)

        # Handle DynamicCache
        if hasattr(batched_cache, 'layers'):
            return self._unpack_dynamic_cache(batched_cache, old_seq_lens, max_len)
        else:
            return self._unpack_mock_cache(batched_cache, old_seq_lens, max_len)

    def _unpack_dynamic_cache(self, batched_cache: Any, old_seq_lens: List[int], 
                              max_len: int) -> List[Any]:
        """Unpack DynamicCache by slicing rightmost valid positions (removing left padding)."""
        from transformers import DynamicCache

        batch_size = len(old_seq_lens)
        num_layers = len(batched_cache.layers)
        
        # Create individual caches
        individual_caches = [DynamicCache() for _ in range(batch_size)]
        for cache in individual_caches:
            for _ in range(num_layers):
                cache.layers.append(type(batched_cache.layers[0])())

        for layer_idx in range(num_layers):
            batched_keys = batched_cache.layers[layer_idx].keys  # (B, num_kv_heads, max_len, head_dim)
            batched_values = batched_cache.layers[layer_idx].values
            
            for i in range(batch_size):
                # Rightmost (old_seq_len + 1) positions after forward pass
                new_seq_len = old_seq_lens[i] + 1
                start = max_len - new_seq_len
                
                keys = batched_keys[i:i+1, :, start:, :]  # (1, num_kv_heads, new_seq_len, head_dim)
                values = batched_values[i:i+1, :, start:, :]
                
                individual_caches[i].layers[layer_idx].keys = keys
                individual_caches[i].layers[layer_idx].values = values

        return individual_caches

    def _unpack_mock_cache(self, batched_cache: Any, old_seq_lens: List[int], 
                           max_len: int) -> List[Any]:
        """Unpack mock KV tuple by slicing rightmost valid positions."""
        batched_keys, batched_values = batched_cache
        batch_size = len(old_seq_lens)
        
        individual_caches = []
        for i in range(batch_size):
            new_seq_len = old_seq_lens[i] + 1
            start = max_len - new_seq_len
            
            keys = batched_keys[i:i+1, :, start:, :]  # (1, 2, new_seq_len, 128)
            values = batched_values[i:i+1, :, start:, :]
            
            individual_caches.append((keys, values))
        
        return individual_caches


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
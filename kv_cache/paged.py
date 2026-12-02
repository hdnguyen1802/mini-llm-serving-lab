"""Store attention keys and values in a pool of fixed-size blocks."""

import torch


class PagedKVCache:
    """Provide a fixed pool of blocks for multiple sequences."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if min(num_layers, num_blocks, block_size, num_kv_heads, head_dim) <= 0:
            raise ValueError("Cache dimensions must be positive")

        self.num_layers = num_layers
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        self._keys = torch.empty(shape, dtype=dtype, device=device)
        self._values = torch.empty_like(self._keys)
        self._free_block_ids = list(reversed(range(num_blocks)))

    @property
    def num_free_blocks(self) -> int:
        """Return the number of blocks available for allocation."""
        return len(self._free_block_ids)

    def new_sequence(self) -> "SequenceCache":
        """Create an empty cache for one sequence."""
        return SequenceCache(self)

    def _allocate_blocks(self, count: int) -> list[int]:
        if count > self.num_free_blocks:
            raise RuntimeError(
                f"KV cache needs {count} more blocks and has {self.num_free_blocks} free"
            )
        return [self._free_block_ids.pop() for _ in range(count)]

    def _free_blocks(self, block_ids: list[int]) -> None:
        self._free_block_ids.extend(reversed(block_ids))


class SequenceCache:
    """Track the block order and the valid token count for each layer."""

    def __init__(self, pool: PagedKVCache) -> None:
        self._pool = pool
        self._block_ids: list[int] = []
        self._layer_lengths = [0] * pool.num_layers

    @property
    def block_ids(self) -> tuple[int, ...]:
        """Return the physical block IDs in sequence order."""
        return tuple(self._block_ids)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return how many token positions this layer has filled."""
        if not 0 <= layer_idx < self._pool.num_layers:
            raise IndexError(f"Invalid cache layer: {layer_idx}")
        return self._layer_lengths[layer_idx]

    @torch.inference_mode()
    def append(
        self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor
    ) -> None:
        """Append tensors with shape [KV heads, new tokens, head dimension]."""
        pool = self._pool
        start = self.get_seq_length(layer_idx)
        if (
            keys.ndim != 3
            or keys.shape != values.shape
            or keys.size(0) != pool.num_kv_heads
            or keys.size(2) != pool.head_dim
        ):
            raise ValueError("Keys and values must match [KV heads, tokens, head dimension]")
        if keys.dtype != pool._keys.dtype or values.dtype != pool._values.dtype:
            raise ValueError("Keys and values must use the cache dtype")
        if keys.device != pool._keys.device or values.device != pool._values.device:
            raise ValueError("Keys and values must be on the cache device")

        end = start + keys.size(1)
        required_blocks = (end + pool.block_size - 1) // pool.block_size
        new_blocks = pool._allocate_blocks(max(0, required_blocks - len(self._block_ids)))
        try:
            block_ids = self._block_ids + new_blocks
            position = start
            while position < end:
                logical_block, slot = divmod(position, pool.block_size)
                physical_block = block_ids[logical_block]
                count = min(end - position, pool.block_size - slot)
                source = slice(position - start, position - start + count)
                target = slice(slot, slot + count)
                key_block = pool._keys[layer_idx, physical_block]
                value_block = pool._values[layer_idx, physical_block]
                key_block[:, target, :].copy_(keys[:, source, :])
                value_block[:, target, :].copy_(values[:, source, :])
                position += count
        except BaseException:
            pool._free_blocks(new_blocks)
            raise

        self._block_ids = block_ids
        self._layer_lengths[layer_idx] = end

    def gather(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the valid keys and values for a layer in sequence order."""
        pool = self._pool
        length = self.get_seq_length(layer_idx)
        if length == 0:
            shape = (pool.num_kv_heads, 0, pool.head_dim)
            return pool._keys.new_empty(shape), pool._values.new_empty(shape)

        key_parts = []
        value_parts = []
        for logical_block, start in enumerate(range(0, length, pool.block_size)):
            physical_block = self._block_ids[logical_block]
            count = min(length - start, pool.block_size)
            key_parts.append(pool._keys[layer_idx, physical_block, :, :count, :])
            value_parts.append(pool._values[layer_idx, physical_block, :, :count, :])

        return torch.cat(key_parts, dim=1), torch.cat(value_parts, dim=1)

    def release(self) -> None:
        """Return this sequence's blocks and reset its token counts."""
        self._pool._free_blocks(self._block_ids)
        self._block_ids.clear()
        self._layer_lengths = [0] * self._pool.num_layers

    def _rollback_append(self, length: int, block_count: int) -> None:
        """Restore the cache after a model step fails across layers."""
        self._pool._free_blocks(self._block_ids[block_count:])
        del self._block_ids[block_count:]
        self._layer_lengths = [length] * self._pool.num_layers

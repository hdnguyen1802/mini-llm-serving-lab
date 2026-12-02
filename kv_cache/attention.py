"""Run CUDA decode attention directly on cache blocks."""

import torch

from ._volta import VoltaDecode
from .paged import PagedKVCache, SequenceCache


def _create_wrapper(pool: PagedKVCache):
    device = pool._keys.device
    if device.type != "cuda":
        raise ValueError("Paged decode needs a cache on a CUDA device")
    capability = torch.cuda.get_device_capability(device)
    if capability == (7, 0):
        return VoltaDecode(device)
    if capability < (7, 5):
        raise ValueError("Paged decode needs Volta (7.0) or compute capability 7.5 or later")
    try:
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper
    except ImportError as error:
        raise ImportError(
            "Install requirements-cuda.txt on Linux with CUDA to use FlashInfer decode"
        ) from error

    workspace = torch.zeros(
        128 * 1024 * 1024, dtype=torch.uint8, device=pool._keys.device
    )
    return BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="HND")


class PagedDecodeAttention:
    """Decode one token for one sequence with a reusable CUDA backend.

    Create one decoder per pool and query head count. Reuse it across layers
    and tokens on one CUDA stream. Append the current token's keys and values
    before calling decode. Apply the model's position encoding to queries and
    keys before this call. Keep cache writes, decode, and release on that stream.
    """

    def __init__(self, pool: PagedKVCache, *, num_query_heads: int) -> None:
        if num_query_heads <= 0 or num_query_heads % pool.num_kv_heads:
            raise ValueError("Query heads must be a positive multiple of KV heads")
        if pool._keys.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Paged decode needs a float16 or bfloat16 cache")

        self._pool = pool
        self._num_query_heads = num_query_heads
        self._wrapper = _create_wrapper(pool)
        self._plan_signature: tuple[tuple[int, ...], int] | None = None

    @torch.inference_mode()
    def decode(
        self, query: torch.Tensor, sequence: SequenceCache, layer_idx: int = 0
    ) -> torch.Tensor:
        """Return [query heads, head dimension] for the last cached position."""
        pool = self._pool
        if sequence._pool is not pool:
            raise ValueError("The sequence must belong to this decoder's cache pool")
        length = sequence.get_seq_length(layer_idx)
        if length == 0:
            raise ValueError("Append keys and values before decode")
        if query.shape != (self._num_query_heads, pool.head_dim):
            raise ValueError("Query must match [query heads, head dimension]")
        if query.dtype != pool._keys.dtype or query.device != pool._keys.device:
            raise ValueError("Query must use the cache dtype and device")

        num_blocks = (length + pool.block_size - 1) // pool.block_size
        block_ids = tuple(sequence._block_ids[:num_blocks])
        signature = (block_ids, length)
        with torch.cuda.device(pool._keys.device):
            # The layer tensors are views. The kernels read the cache in place.
            keys = pool._keys[layer_idx]
            values = pool._values[layer_idx]
            query = query.contiguous()
            if isinstance(self._wrapper, VoltaDecode):
                return self._wrapper.run(query, keys, values, block_ids, length)

            if signature != self._plan_signature:
                # A shorter layer can use fewer blocks than the sequence owns.
                indptr = torch.tensor([0, num_blocks], dtype=torch.int32, device="cpu")
                indices = torch.tensor(block_ids, dtype=torch.int32, device="cpu")
                last_page_len = torch.tensor(
                    [(length - 1) % pool.block_size + 1],
                    dtype=torch.int32,
                    device="cpu",
                )
                # A failed plan can change the wrapper's state. Force a retry.
                self._plan_signature = None
                self._wrapper.plan(
                    indptr,
                    indices,
                    last_page_len,
                    self._num_query_heads,
                    pool.num_kv_heads,
                    pool.head_dim,
                    pool.block_size,
                    q_data_type=query.dtype,
                    kv_data_type=pool._keys.dtype,
                    pos_encoding_mode="NONE",
                    sm_scale=pool.head_dim ** -0.5,
                    non_blocking=False,
                )
                self._plan_signature = signature

            output = self._wrapper.run(query.unsqueeze(0), (keys, values))
        return output.squeeze(0)

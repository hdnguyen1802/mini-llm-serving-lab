"""Read paged attention in Triton and check it on the V100."""

import torch
import torch.nn.functional as functional
import triton
import triton.language as tl

from kv_cache import PagedDecodeAttention, PagedKVCache, SequenceCache


TOKENS_PER_PARTITION = 128


@triton.jit
def decode_partitions(
    query, keys, values, block_table, partial_values, maxima, totals,
    length, num_kv_heads: tl.constexpr, group_size: tl.constexpr,
    block_size: tl.constexpr, head_dim: tl.constexpr, num_partitions: tl.constexpr,
    token_tile: tl.constexpr, dim_tile: tl.constexpr, scale: tl.constexpr,
):
    head = tl.program_id(0)
    partition = tl.program_id(1)
    tokens = partition * token_tile + tl.arange(0, token_tile)
    dims = tl.arange(0, dim_tile)
    valid_tokens = tokens < length
    valid_dims = dims < head_dim

    # Same block lookup as decode_partitions in volta_decode.cu.
    blocks = tl.load(block_table + tokens // block_size, valid_tokens, other=0)
    kv_head = head // group_size
    slots = tokens % block_size
    starts = ((blocks.to(tl.int64) * num_kv_heads + kv_head) * block_size + slots) * head_dim
    offsets = starts[:, None] + dims[None, :]
    valid = valid_tokens[:, None] & valid_dims[None, :]

    # Each row holds the key and value for one token in this partition.
    q = tl.load(query + head * head_dim + dims, valid_dims, other=0).to(tl.float32)
    k = tl.load(keys + offsets, valid, other=0).to(tl.float32)
    v = tl.load(values + offsets, valid, other=0).to(tl.float32)
    scores = tl.sum(k * q[None, :], axis=1) * scale

    # Save the three quantities that the CUDA code also passes to its merge.
    scores = tl.where(valid_tokens, scores, -float("inf"))
    maximum = tl.max(scores, axis=0)
    weights = tl.exp(scores - maximum)
    total = tl.sum(weights, axis=0)
    weighted_values = tl.sum(weights[:, None] * v, axis=0)

    row = head * num_partitions + partition
    tl.store(maxima + row, maximum)
    tl.store(totals + row, total)
    tl.store(partial_values + row * head_dim + dims, weighted_values, valid_dims)


@triton.jit
def merge_partitions(
    partial_values, maxima, totals, output,
    head_dim: tl.constexpr, num_partitions: tl.constexpr,
    partition_tile: tl.constexpr, dim_tile: tl.constexpr,
):
    head = tl.program_id(0)
    partitions = tl.arange(0, partition_tile)
    dims = tl.arange(0, dim_tile)
    valid_partitions = partitions < num_partitions
    valid_dims = dims < head_dim
    rows = head * num_partitions + partitions

    # Rescale all partitions to the same maximum. Then divide once.
    local_maxima = tl.load(maxima + rows, valid_partitions, other=-float("inf"))
    weights = tl.exp(local_maxima - tl.max(local_maxima, axis=0))
    local_totals = tl.load(totals + rows, valid_partitions, other=0)
    total = tl.sum(local_totals * weights, axis=0)
    offsets = rows[:, None] * head_dim + dims[None, :]
    valid = valid_partitions[:, None] & valid_dims[None, :]
    local_values = tl.load(partial_values + offsets, valid, other=0)
    output_row = tl.sum(local_values * weights[:, None], axis=0) / total
    tl.store(output + head * head_dim + dims, output_row, valid_dims)


def decode_triton(
    query: torch.Tensor, sequence: SequenceCache, layer_idx: int
) -> torch.Tensor:
    """Compute attention for one query in a nonempty FP16 cache on CUDA."""
    pool = sequence._pool
    length = sequence.get_seq_length(layer_idx)
    query = query.contiguous()
    query_heads, head_dim = query.shape
    num_blocks = triton.cdiv(length, pool.block_size)
    num_partitions = triton.cdiv(length, TOKENS_PER_PARTITION)
    dim_tile = triton.next_power_of_2(head_dim)

    with torch.cuda.device(query.device):
        block_table = torch.tensor(
            sequence.block_ids[:num_blocks], device=query.device, dtype=torch.int32
        )
        partial_values = torch.empty(
            (query_heads, num_partitions, head_dim), device=query.device, dtype=torch.float32
        )
        maxima = torch.empty(
            (query_heads, num_partitions), device=query.device, dtype=torch.float32
        )
        totals = torch.empty_like(maxima)
        output = torch.empty_like(query)

        decode_partitions[(query_heads, num_partitions)](
            query, pool._keys[layer_idx], pool._values[layer_idx], block_table,
            partial_values, maxima, totals,
            length, pool.num_kv_heads, query_heads // pool.num_kv_heads,
            pool.block_size, head_dim, num_partitions, TOKENS_PER_PARTITION,
            dim_tile, head_dim ** -0.5,
        )
        merge_partitions[(query_heads,)](
            partial_values, maxima, totals, output, head_dim, num_partitions,
            triton.next_power_of_2(num_partitions), dim_tile,
        )
    return output


@torch.inference_mode()
def main() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        raise SystemExit("Run this example on a Volta GPU with compute capability 7.0")
    torch.manual_seed(0)
    pool = PagedKVCache(
        num_layers=1, num_blocks=20, block_size=16, num_kv_heads=2, head_dim=64,
        dtype=torch.float16, device="cuda",
    )
    sequence = pool.new_sequence()
    other = pool.new_sequence()
    decoder = PagedDecodeAttention(pool, num_query_heads=8)
    query = torch.randn(8, 64, dtype=torch.float16, device="cuda")

    def append(cache: SequenceCache, tokens: int) -> None:
        keys = torch.randn(2, tokens, 64, dtype=torch.float16, device="cuda")
        cache.append(0, keys, torch.randn_like(keys))

    append(sequence, 16)
    append(other, 16)
    append(sequence, 16)
    other.release()

    for added_tokens in (3, 228):
        append(sequence, added_tokens)
        assert sequence.block_ids[:3] == (0, 2, 1)
        length = sequence.get_seq_length()
        triton_output = decode_triton(query, sequence, 0)
        cuda_output = decoder.decode(query, sequence)

        keys, values = sequence.gather(0)
        dense_output = functional.scaled_dot_product_attention(
            query.float()[None, :, None, :],
            keys.float().repeat_interleave(4, dim=0)[None],
            values.float().repeat_interleave(4, dim=0)[None],
        )[0, :, 0].to(query.dtype)
        for output in (triton_output, cuda_output):
            torch.testing.assert_close(output, dense_output, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(triton_output, cuda_output, atol=2e-3, rtol=2e-3)
        print(f"{length} tokens, blocks {sequence.block_ids}: Triton and CUDA match dense attention.")

    sequence.release()


if __name__ == "__main__":
    main()

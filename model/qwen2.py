"""Run Qwen2 weights with the lab's paged cache."""

from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as functional
from transformers import AutoModelForCausalLM, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from kv_cache import PagedDecodeAttention, PagedKVCache, SequenceCache


class PagedQwen2:
    """Run causal prompt prefill and decode batches of one token per sequence."""

    def __init__(
        self, weights: Qwen2ForCausalLM, *, num_blocks: int, block_size: int = 16
    ) -> None:
        if not isinstance(weights, Qwen2ForCausalLM):
            raise ValueError("PagedQwen2 needs Qwen2ForCausalLM weights")
        config = weights.config
        has_sliding = getattr(weights.model, "has_sliding_layers", False) or any(
            getattr(layer, "attention_type", "full_attention") != "full_attention"
            or getattr(layer.self_attn, "sliding_window", None) is not None
            for layer in weights.model.layers
        )
        if has_sliding or weights.model.rotary_emb.rope_type != "default":
            raise ValueError("PagedQwen2 needs full attention and default Qwen2 RoPE")

        embedding = weights.model.embed_tokens.weight
        self.device = embedding.device
        self.dtype = embedding.dtype
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("PagedQwen2 needs a CPU or CUDA device")
        if self.device.type == "cuda":
            if self.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("CUDA decode needs float16 or bfloat16 weights")
            if self.dtype == torch.bfloat16 and torch.cuda.get_device_capability(self.device) < (8, 0):
                raise ValueError("Use float16 weights on CUDA devices below capability 8.0")
        elif self.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("CPU decode needs float32, float16, or bfloat16 weights")

        if any(
            parameter.device != self.device or parameter.dtype != self.dtype
            for parameter in weights.parameters()
        ):
            raise ValueError("Model weights must share one device and dtype")

        self._weights = weights.eval()
        self._query_heads = config.num_attention_heads
        self._kv_heads = config.num_key_value_heads
        self._head_dim = getattr(config, "head_dim", None) or config.hidden_size // self._query_heads
        self._groups = self._query_heads // self._kv_heads
        self._max_positions = config.max_position_embeddings
        generation_config = weights.generation_config
        stop_ids = None if generation_config is None else generation_config.eos_token_id
        if stop_ids is None:
            stop_ids = config.eos_token_id
        self.stop_token_ids = (stop_ids,) if isinstance(stop_ids, int) else tuple(stop_ids or ())
        self.pool = PagedKVCache(
            num_layers=len(weights.model.layers),
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=self._kv_heads,
            head_dim=self._head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self._attention = (
            PagedDecodeAttention(self.pool, num_query_heads=self._query_heads)
            if self.device.type == "cuda"
            else None
        )

    @classmethod
    def from_pretrained(
        cls,
        source: str | Path,
        *,
        num_blocks: int,
        block_size: int = 16,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> "PagedQwen2":
        """Load a Hugging Face Qwen2 checkpoint or a local model folder."""
        device = torch.device(device)
        if dtype is None:
            dtype = torch.float16 if device.type == "cuda" else torch.float32
        weights = AutoModelForCausalLM.from_pretrained(
            source, dtype=dtype, use_safetensors=True, trust_remote_code=False
        )
        return cls(weights.to(device), num_blocks=num_blocks, block_size=block_size)

    def _check_tokens(self, token_ids: Sequence[int]) -> None:
        if any(not 0 <= token_id < self._weights.config.vocab_size for token_id in token_ids):
            raise ValueError("Input token ID is outside the model vocabulary")

    def _check_capacity(self, needed: int) -> None:
        free_blocks = self.pool.num_free_blocks
        if needed > free_blocks:
            raise RuntimeError(f"KV cache needs {needed} more blocks and has {free_blocks} free")

    def _blocks_for(self, length: int) -> int:
        return (length + self.pool.block_size - 1) // self.pool.block_size

    def check_prefill_capacity(self, prompt_lengths: Sequence[int]) -> None:
        """Check that all prompt caches fit in the pool at the start of a batch."""
        if any(not 0 < length <= self._max_positions for length in prompt_lengths):
            raise ValueError("Prompt length exceeds the model context or is empty")
        self._check_capacity(sum(self._blocks_for(length) for length in prompt_lengths))

    def _check_step(
        self, sequences: Sequence[SequenceCache], positions: Sequence[int], width: int
    ) -> list[int]:
        if len({id(sequence) for sequence in sequences}) != len(sequences):
            raise ValueError("Each row must use a different sequence cache")
        needed = 0
        block_counts = []
        for sequence, position in zip(sequences, positions, strict=True):
            if sequence._pool is not self.pool:
                raise ValueError("Each sequence must use this model's cache pool")
            if any(sequence.get_seq_length(layer) != position for layer in range(self.pool.num_layers)):
                raise ValueError("Input position must match the cache length in every layer")
            if position + width > self._max_positions:
                raise ValueError("Model step exceeds the model context limit")
            block_count = len(sequence._block_ids)
            block_counts.append(block_count)
            needed += max(0, self._blocks_for(position + width) - block_count)
        self._check_capacity(needed)
        return block_counts

    def _dense_attention(
        self, query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, *, causal: bool
    ) -> torch.Tensor:
        return functional.scaled_dot_product_attention(
            query,
            keys.repeat_interleave(self._groups, dim=1),
            values.repeat_interleave(self._groups, dim=1),
            is_causal=causal,
        )

    def _forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        sequences: Sequence[SequenceCache],
        *,
        prefill: bool,
    ) -> torch.Tensor:
        trunk = self._weights.model
        hidden = trunk.embed_tokens(input_ids)
        cos, sin = trunk.rotary_emb(hidden, positions)
        batch, width = input_ids.shape
        for layer_idx, layer in enumerate(trunk.layers):
            inputs = layer.input_layernorm(hidden)
            attention = layer.self_attn
            query = attention.q_proj(inputs).view(batch, width, self._query_heads, self._head_dim)
            keys = attention.k_proj(inputs).view(batch, width, self._kv_heads, self._head_dim)
            values = attention.v_proj(inputs).view_as(keys).transpose(1, 2)
            query, keys = apply_rotary_pos_emb(query.transpose(1, 2), keys.transpose(1, 2), cos, sin)

            for row, sequence in enumerate(sequences):
                sequence.append(layer_idx, keys[row], values[row])
            if prefill:
                attended = self._dense_attention(query, keys, values, causal=True)
            else:
                rows = []
                for row, sequence in enumerate(sequences):
                    if self._attention is not None:
                        result = self._attention.decode(query[row, :, 0], sequence, layer_idx)
                        rows.append(result.unsqueeze(1))
                    else:
                        cached_keys, cached_values = sequence.gather(layer_idx)
                        rows.append(self._dense_attention(
                            query[row:row + 1], cached_keys.unsqueeze(0),
                            cached_values.unsqueeze(0), causal=False,
                        )[0])
                attended = torch.stack(rows)

            hidden = hidden + attention.o_proj(attended.transpose(1, 2).reshape(batch, width, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return self._weights.lm_head(trunk.norm(hidden[:, -1]))

    def _step(
        self,
        tokens: Sequence[Sequence[int]],
        positions: Sequence[int],
        sequences: Sequence[SequenceCache],
        *,
        prefill: bool,
    ) -> torch.Tensor:
        width = len(tokens[0])
        block_counts = self._check_step(sequences, positions, width)
        input_ids = torch.tensor(tokens, device=self.device, dtype=torch.long)
        position_ids = torch.tensor(positions, device=self.device, dtype=torch.long)[:, None]
        position_ids = position_ids + torch.arange(width, device=self.device)
        try:
            return self._forward(input_ids, position_ids, sequences, prefill=prefill)
        except BaseException:
            for sequence, position, count in reversed(list(zip(sequences, positions, block_counts))):
                sequence._rollback_append(position, count)
            raise

    @torch.inference_mode()
    def prefill(self, prompt_ids: Sequence[int], sequence: SequenceCache) -> torch.Tensor:
        """Fill an empty cache and return the scores for the first new token."""
        if not prompt_ids:
            raise ValueError("Prompt must contain at least one token")
        self._check_tokens(prompt_ids)
        return self._step((prompt_ids,), (0,), (sequence,), prefill=True)[0]

    @torch.inference_mode()
    def decode_batch(
        self,
        token_ids: Sequence[int],
        positions: Sequence[int],
        sequences: Sequence[SequenceCache],
    ) -> torch.Tensor:
        """Append one input token per row and return next-token scores for each row."""
        if not token_ids or len(token_ids) != len(positions) or len(token_ids) != len(sequences):
            raise ValueError("Decode needs a token, position, and cache for each row")
        if any(position <= 0 for position in positions):
            raise ValueError("Prefill each sequence before decode")
        self._check_tokens(token_ids)
        tokens = tuple((token_id,) for token_id in token_ids)
        return self._step(tokens, positions, sequences, prefill=False)

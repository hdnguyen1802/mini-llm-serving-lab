# Mini LLM Serving Lab

Building a small Python server to put what I’ve learned about LLM inference into practice.

## Project structure

| Folder | What I plan to build |
| --- | --- |
| `sampling/` | Select the next token from the model’s scores. |
| `tokenization/` | Load the tokenizer for a pretrained model and convert text to token IDs and back. |
| `model/` | Run pretrained model weights to score the next token. |
| `kv_cache/` | Store attention keys and values in reusable blocks. |
| `batching/` | Track each sequence and advance the batch together. |
| `scheduler/` | Select which requests enter or leave the active batch. |
| `serving/` | Accept requests and stream generated tokens. |
| `benchmarks/` | Measure time to the first token, gaps between tokens, and throughput. |

## Tokenization

Install the dependencies with `python -m pip install -r requirements.txt`.

```python
from tokenization import decode_tokens, encode_prompt, load_tokenizer

tokenizer = load_tokenizer("Qwen/Qwen2.5-1.5B-Instruct")
token_ids = encode_prompt("The sky is blue.", tokenizer)
text = decode_tokens(token_ids, tokenizer)
```

For a local model, pass the folder, its `tokenizer.json`, or a checkpoint file in the same folder. For example, `load_tokenizer("./my-model/model.safetensors")` finds the tokenizer files in `./my-model`.

If the tokenizer is stored separately, use `load_tokenizer("./my-model", tokenizer_path="./my-tokenizer")`. Use the full tokenizer export to load model-specific settings such as the end-of-sequence token.

## Paged KV cache

Create a pool once. Create one sequence cache for each sequence. Append keys and values from one layer at a time. For a single request, take the batch row from the model tensors to get the shape `[KV heads, tokens, head dimension]`.

```python
import torch

from kv_cache import PagedKVCache

pool = PagedKVCache(num_layers=1, num_blocks=8, block_size=4, num_kv_heads=2, head_dim=8)
sequence = pool.new_sequence()

keys = torch.ones(2, 5, 8)
values = torch.full_like(keys, 2)
sequence.append(0, keys, values)
stored_keys, stored_values = sequence.gather(0)
sequence.release()
```

The example writes five positions across two blocks. The gather step returns the five valid positions in order.

### GPU decode

`PagedDecodeAttention` passes the block IDs and valid token count to a CUDA
kernel. The kernel reads keys and values directly from the pool. Use Linux and
install PyTorch with CUDA support for your GPU.

- On Volta (compute capability 7.0), use a CUDA toolkit with Volta support, such
  as CUDA 12.3, a C++ compiler, and Ninja (`python -m pip install ninja`).
  PyTorch builds the kernel when you first create a decoder. Use FP16 on the V100.
- On GPUs with compute capability 7.5 or later, install the FlashInfer
  dependencies with `python -m pip install -r requirements-cuda.txt`.
  [FlashInfer installation guide](https://docs.flashinfer.ai/installation.html)

```python
import torch

from kv_cache import PagedDecodeAttention, PagedKVCache

pool = PagedKVCache(
    num_layers=1,
    num_blocks=64,
    block_size=16,
    num_kv_heads=2,
    head_dim=64,
    dtype=torch.float16,
    device="cuda",
)
sequence = pool.new_sequence()
attention = PagedDecodeAttention(pool, num_query_heads=8)

# Use the current token's query, keys, and values from the model's layer.
# Apply the model's position encoding to queries and keys first.
query = torch.randn(8, 64, dtype=torch.float16, device="cuda")
keys = torch.randn(2, 1, 64, dtype=torch.float16, device="cuda")
values = torch.randn_like(keys)
sequence.append(0, keys, values)
output = attention.decode(query, sequence, layer_idx=0)
assert output.shape == (8, 64)
sequence.release()
```

Append each new token's keys and values before decode. The query must belong to
the last cached position. This operation computes full causal attention for that
position. It supports grouped query heads with FP16 or BF16 keys and values.
Create the decoder once and reuse it. Keep cache writes, decode calls, and block
release on one CUDA stream. The FlashInfer decoder reserves 128 MiB for its workspace.

The Qwen2 runner uses this call in each attention layer during CUDA decode.
Use `gather()` with dense attention to check the result.

Run the checks with `python -m unittest discover -s tests -v`. On a CUDA device,
the checks compare paged decode with dense attention.

#### Read the Volta kernel in Triton

Run `python -m examples.volta_decode_triton` on a V100 with Triton 3.1.0 and
the CUDA build tools above. The example compares Triton and CUDA C++ with
dense PyTorch attention for 35 and 263 tokens.

In [the Triton example](examples/volta_decode_triton.py), `decode_partitions`
assigns one GPU program to each query head and group of 128 tokens. It uses the
block table to read the keys and values. `tl.sum` and `tl.max` express the
reductions that [the CUDA kernel](kv_cache/volta_decode.cu) does across threads.
Both versions use the maximum score from each group to combine the partial
results into one softmax across all valid tokens.

## Sequences and static batching

Load Qwen2 weights and submit a fixed group of requests. Each request has its
own cache. Prefill selects the first token. Each decode step feeds one token
from each unfinished request into the model. The loop releases each cache when
the request finishes and returns the token lists in input order.

```python
from batching import make_request, static_batch_generate
from model import PagedQwen2
from tokenization import decode_tokens, encode_prompt, load_tokenizer

source = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = load_tokenizer(source)
model = PagedQwen2.from_pretrained(source, num_blocks=16)
requests = [
    make_request(encode_prompt("The sky is", tokenizer), max_new_tokens=8),
    make_request(encode_prompt("Water freezes at", tokenizer), max_new_tokens=12),
]
for tokens in static_batch_generate(model, requests):
    print(decode_tokens(tokens, tokenizer))
```

Use `device="cuda"` when loading the model to use paged attention on the GPU.
The model runs its projections and feed-forward layers on the batch. Each
CUDA attention call reads the blocks for one request. The CPU path uses dense
attention. Generation selects the highest score and counts an end token in the
output limit. A request with a limit of zero returns an empty list.

The pool must have enough free blocks for all prompts at the start of the batch.
During decode, the runner checks capacity before each step and releases blocks
as requests finish.

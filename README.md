# Mini LLM Serving Lab

Building a small Python server to put what I’ve learned about LLM inference into practice.

## Project structure

| Folder | What I plan to build |
| --- | --- |
| `sampling/` | Select the next token from the model’s scores. |
| `tokenization/` | Convert text to token IDs and back. |
| `model/` | Process prompts and generate token scores with a small transformer. |
| `kv_cache/` | Store attention keys and values in reusable blocks. |
| `batching/` | Track each sequence and advance the batch together. |
| `scheduler/` | Select which requests enter or leave the active batch. |
| `serving/` | Accept requests and stream generated tokens. |
| `benchmarks/` | Measure time to the first token, gaps between tokens, and throughput. |

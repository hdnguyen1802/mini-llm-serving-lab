# Mini LLM Serving Lab

Mini LLM Serving Lab is a Python project for building a small inference server. The goal is to generate text for multiple requests, stream tokens as the model generates them, and measure latency and throughput.

The repository contains the initial folder structure. Each folder has one responsibility.

## Components

| Folder | Responsibility |
| --- | --- |
| [`sampling/`](sampling/) | Convert model scores into token choices with softmax, temperature, and filters. |
| [`tokenization/`](tokenization/) | Convert text to token IDs and back. |
| [`model/`](model/) | Process prompts and generate token scores with a small transformer. |
| [`kv_cache/`](kv_cache/) | Store attention keys and values in reusable blocks. |
| [`batching/`](batching/) | Track each sequence and advance a fixed batch. |
| [`scheduler/`](scheduler/) | Admit requests and update the batch between decode steps. |
| [`serving/`](serving/) | Accept requests and stream the generated text. |
| [`benchmarks/`](benchmarks/) | Measure the time to the first token, the gaps between tokens, and throughput. |

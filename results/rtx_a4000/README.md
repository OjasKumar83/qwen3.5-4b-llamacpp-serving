# Qwen3.5-4B Q4_K_M on an NVIDIA RTX A4000

At 8 concurrent users, the RTX A4000 serves Qwen3.5-4B at **408 output tokens/s in total, 2.8 times the Kaggle T4** under the same load test. Each user gets 57 tokens/s and the first token in 0.31 s (p95). It writes 107 tokens/s for a single user (1.6 times the T4) and reads prompts at about 4,500 tokens/s (2.3 times).

| | |
|---|---|
| GPU | NVIDIA RTX A4000, 16 GB (16,376 MiB), Ampere, CUDA arch 86 |
| Machine | Ubuntu 22.04, kernel 6.8.0-149, driver 595.112.07, CUDA 13.2 |
| Model | `unsloth/Qwen3.5-4B-GGUF`, `Qwen3.5-4B-Q4_K_M.gguf` (2.54 GiB, 4.21 B params) |
| llama.cpp | commit `6606b17`, `-DGGML_CUDA_NO_VMM=ON`, flash attention on, all layers on GPU |
| Date | 2026-12-08 |

The build matches the Kaggle T4 run ([../kaggle_t4/](../kaggle_t4/)): same commit, flags, model file and test settings.

## Files

| File | What it is | Made by |
|---|---|---|
| [llama-batched-bench.txt](llama-batched-bench.txt) | Raw GPU speed with 1 to 16 sequences at once (512-token prompt, 128-token answer each) | `scripts/04_bench.sh` |
| [loadtest_NVIDIA_RTX_A4000_parallel8.csv](loadtest_NVIDIA_RTX_A4000_parallel8.csv) | Real llama-server with 8 slots, 1 to 16 concurrent streaming users | `scripts/05_loadtest.sh` |

`llama-bench.txt` (single-user pp512, pp2048 and tg128) is missing here. It was saved on the server in `results/NVIDIA_RTX_A4000_20261208_1645/` but never copied off. The batched-bench row with 1 sequence measures the same thing: 3,785 tokens/s prompt reading and 107 tokens/s writing.

## Raw GPU speed (llama-batched-bench)

`S_TG` is the total writing speed across all sequences; divide by B for the speed each user gets. `T` is the time to finish the whole batch.

| Sequences at once (B) | A4000 prompt reading, tok/s | A4000 writing total, tok/s | A4000 per sequence, tok/s | A4000 batch time, s | T4 writing total, tok/s | A4000 vs T4, writing |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,785 | 107 | 107 | 1.33 | 65 | 1.64× |
| 2 | 4,479 | 202 | 101 | 1.49 | 113 | 1.79× |
| 4 | 4,507 | 342 | 86 | 1.95 | 152 | 2.25× |
| 8 | 4,509 | 584 | 73 | 2.66 | 190 | 3.08× |
| 16 | 4,510 | 879 | 55 | 4.15 | 460 | 1.91× |

## Server load test (llama-server, 8 slots)

Each user streams requests with answers of about 245 tokens. Above 8 users, requests wait for a free slot.

| Concurrent users | Requests | Errors | First token p50 / p95, s | Full answer p50 / p95, s | Per user, tok/s | Total, tok/s | T4 total, tok/s | T4 first token p95, s |
|---:|---:|---:|---|---|---:|---:|---:|---:|
| 1 | 8 | 0 | 0.06 / 0.07 | 2.50 / 2.51 | 104.5 | 102.4 | 60.7 | 0.14 |
| 2 | 8 | 0 | 0.09 / 0.09 | 2.82 / 2.86 | 93.9 | 176.8 | 97.5 | 0.21 |
| 4 | 12 | 0 | 0.16 / 0.18 | 3.55 / 6.27 | 65.8 | 228.5 | 108.8 | 0.38 |
| 8 | 24 | 0 | 0.24 / 0.31 | 4.68 / 5.02 | 56.8 | 407.8 | 143.6 | 0.65 |
| 16 | 48 | 0 | 4.82 / 5.05 | 9.44 / 9.88 | 55.1 | 404.7 | 134.8 | 15.74 |

- **Up to 8 users:** every request starts writing within a third of a second, and a 245-token answer is complete in about 5 s.
- **16 users on 8 slots:** total throughput stays at about 405 tokens/s, but half the requests wait about 4.8 s for a slot. On the T4 that wait was 14.8 s.
- **No errors** in any run.

This load test ran with 4,096 tokens of context per slot. The service now uses 8,192 per slot. On this hybrid model that adds only 1 GiB of KV cache, and short-prompt speed is unchanged.

## Live service check (2026-12-14)

The deployed service (FastAPI, then the logging proxy, then llama-server; 8 slots × 8,192 tokens) was tested end to end with `bench/capability_test.py`:

| Measure | Result |
|---|---|
| One request, writing speed | about 103 tokens/s |
| 8 streams at once | all done in 1.2 s; first token 0.06 to 0.33 s |
| 8 non-streamed `/chat` requests at once | all done in 1.2 to 2.0 s |
| Prompt of about 6,000 tokens | answered in 1.6 s |
| Thinking mode (1,081 tokens including reasoning) | 10.6 s |
| Capability checks | all passed: tool calling, streaming, JSON schema output, context-limit errors |

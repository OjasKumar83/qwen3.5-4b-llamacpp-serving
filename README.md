# Self-hosted LLM service: Qwen3.5-4B on llama.cpp

A small open-source language model (Qwen3.5-4B), deployed on a GPU server as a **monitored, OpenAI-compatible API** that other applications can call.

I benchmarked it on a free Kaggle T4 first, then built and deployed the serving stack around it: a client-facing API, request logging, health checks, auto-restarting services, and a load test.

**In one line:** I took an open model from "runs in a notebook" to "a service other people's code can depend on".

| | |
|---|---|
| **Model** | Qwen3.5-4B, 4-bit quantized (Q4_K_M GGUF, 2.5 GB) |
| **Inference engine** | llama.cpp, built with CUDA |
| **API layer** | FastAPI (Python), OpenAI-compatible, with streaming and tool calling |
| **Ops** | systemd services, daily request logs, GPU health checks |
| **Hardware tested** | Tesla T4 (Kaggle) and RTX A4000 (deployed) |

## The problem

Calling a hosted model API is easy. Running your own is where the real engineering is, and teams do it for cost, privacy or control. A model that runs in a notebook is not yet a service. To be one, it has to:

1. **Serve many users at once**, not one prompt at a time.
2. **Fit in GPU memory** with room to spare, at a context length that is actually useful.
3. **Be a drop-in replacement** for the OpenAI API, so existing apps (LangChain, LlamaIndex, plain scripts) work without code changes.
4. **Fail in a predictable way.** Overload, timeouts, bad input and a crashed model each need a clear answer, not a hung connection.
5. **Be observable.** When something is slow or broken, someone has to be able to find out why.
6. **Be reproducible.** The same setup should rebuild on another machine and give comparable numbers.

This project is my answer to those six points.

## How it works

```
 your app / OpenAI SDK / curl
            │
            ▼
   FastAPI service  :8000   validates input, limits load, shapes errors      (the only public port)
            │
            ▼
   Logging proxy    :8080   logs every request, runs health checks           (localhost only)
            │
            ▼
   llama-server     :8081   runs the model, batches users on the GPU         (localhost only)
            │
            ▼
        GPU (CUDA)
```

Each layer has one job, and only the top layer is reachable from the network.

- **FastAPI service** ([api/app.py](api/app.py)): the public face. It checks every request and passes on only the fields it allows. Clients can't reach llama.cpp's internal options. It supports `/v1/chat/completions` (OpenAI format, including streaming, tool calling and JSON output), a simpler `/chat` endpoint for RAG-style calls, `/v1/models` and `/health`.
- **Logging proxy** ([proxy/log_proxy.py](proxy/log_proxy.py)): sits between the API and the model. It writes one log line and one CSV row per request: latency, time to first token, token counts, tokens/sec and client IP. It also checks the model's health in the background.
- **llama-server**: llama.cpp's server. It uses *continuous batching*, so several users share the GPU at the same time.

## Results

Both GPUs ran the same llama.cpp commit, build flags, model file and test settings, so the numbers are comparable. Raw data and notes are in [results/rtx_a4000/](results/rtx_a4000/) and [results/kaggle_t4/](results/kaggle_t4/).

> **At 8 users, the RTX A4000 serves 408 tokens/s in total, 2.8x the Kaggle T4.** Each user gets 57 tokens/s, and the first word appears in 0.31 s (p95).

**Under load** (8 parallel slots, real HTTP requests, streaming, 0 errors at every level)

| Users at once | First token wait (p95), A4000 / T4 | Speed per user, A4000 / T4 | Total throughput, A4000 / T4 |
|---|---|---|---|
| 1 | 0.07 s / 0.14 s | 104 / 62 tok/s | 102 / 61 tok/s |
| 4 | 0.18 s / 0.38 s | 66 / 30 tok/s | 228 / 109 tok/s |
| 8 | 0.31 s / 0.65 s | 57 / 19 tok/s | 408 / 144 tok/s |
| 16 | **5.1 s** / **15.7 s** | 55 / 18 tok/s | 405 / 135 tok/s |

**Raw GPU speed** (`llama-batched-bench`: 512-token prompt, 128-token answer per stream)

| Test | A4000 | T4 |
|---|---|---|
| Reading a prompt | ~4,500 tok/s | ~1,990 tok/s |
| Writing, 1 stream | 107 tok/s | 65 tok/s |
| Writing, 8 streams (total) | 584 tok/s | 190 tok/s |
| Writing, 16 streams (total) | 879 tok/s | 460 tok/s |

**What this shows**

- Up to 8 users, both GPUs stay responsive. On the A4000 the first word appears in about a third of a second, and a 245-token answer finishes in about 5 s.
- At 16 users on 8 slots, total throughput stops growing and the extra users **queue**. The wait for the first token jumps to 5 s on the A4000 and to 15.7 s on the T4. That is the cost of having fewer slots than users, and it is the sort of thing a load test is for.
- Bigger batches pay off on both cards. With 16 streams at once the A4000 writes 879 tokens/s in total, against 584 with 8. The T4 shows the same effect, more strongly (460 against 190). So the next experiment is `PARALLEL=16`, which is one line in [config.env](config.env). I haven't re-run the server load test with it yet.
- The load test ran with 4,096 tokens of context per slot. The deployed service now uses 8,192, which adds only 1 GiB of GPU memory on this model.

**Checked on the live deployment** with [bench/capability_test.py](bench/capability_test.py): about 103 tokens/s for one request, 8 simultaneous streams all finished in 1.2 s, and a prompt of about 6,000 tokens was answered in 1.6 s. Tool calling, streaming, JSON schema output and context-limit errors all passed. Details are in [results/rtx_a4000/README.md](results/rtx_a4000/README.md).

## Design decisions

These are the choices I'd want to talk through.

**Memory planning.** Qwen3.5-4B is a hybrid model: only 8 of its 32 layers keep a cache that grows with context. That makes each token of context cost just **32 KiB** of GPU memory. Eight parallel requests at 8,192 tokens each reserve about 2 GiB, on top of 2.5 GB of weights, so the whole thing fits easily on a 16 GB card. I worked this out up front instead of finding out by crashing.

**Backpressure and failure modes.** The API refuses new work when it is overloaded, rather than letting requests pile up.

| Situation | Response |
|---|---|
| More than 64 requests in flight | `503` with a `Retry-After` header |
| No answer within 300 s | `504` |
| Prompt longer than the context window | `400`, with an explanation |
| Invalid or oversized input | `422`, naming the field |
| Model down or restarting | `503` (one automatic retry first) |
| Model dies in the middle of a streamed answer | Error sent *inside* the stream, so the client isn't left hanging |

If a client disconnects mid-stream, the API closes the upstream connection so the GPU stops generating text nobody will read.

**Traceability.** Every request gets a short ID. It appears in the response body, in the `X-Request-ID` header and in the log line. So when a user reports an error, I can find the exact request.

**Observability without a monitoring stack.** The proxy checks health every 5 minutes. Once an hour it also sends a real test question to the model and records GPU memory, temperature, busy and queued slots, and errors since the last report. It logs `WENT DOWN` and `RECOVERED` events the moment they happen. Logs keep only the first 50 characters of each query (a privacy choice), stay on the server, and are deleted after 30 days.

**Reproducibility.** The llama.cpp commit is pinned and the build flags are identical on Kaggle and on the server, so the T4 and A4000 numbers are comparable. Setup is a set of numbered scripts (`00_` to `05_`) that are safe to re-run: builds resume, downloads skip files that exist. All settings live in one file ([config.env](config.env)), and secrets are kept out of git in a separate file.

**Always on.** The three processes run as systemd services. They start at boot, restart on a crash and start in the right order ([scripts/install_service.sh](scripts/install_service.sh)).

**Tested against the live service.** [bench/capability_test.py](bench/capability_test.py) sends real requests to the deployed API from another machine and checks tool calling (including forced tool use), streaming with token usage, JSON output and error handling. [bench/loadtest.py](bench/loadtest.py) produced the load-test numbers above.

## Known limitations

I'd rather list these than have you find them.

- **No authentication yet.** The API is meant for a private network or an IP allowlist. Adding API-key auth is the first item on the roadmap.
- **No automated unit tests or CI.** Verification is done with the end-to-end scripts above.
- **No Docker image.** Setup is shell scripts for Ubuntu with an NVIDIA GPU.
- **One GPU, one machine.** There is no horizontal scaling, and rate limiting is global, not per client.
- **CORS is open (`*`)** by default, which is fine for a private network and should be tightened before exposing it.

## Roadmap

1. API-key authentication and per-client rate limits
2. Re-run the load test at `PARALLEL=16` on both GPUs and compare it with the 8-slot results
3. Dockerfile, plus pytest tests and a GitHub Actions check that run without a GPU
4. Prometheus metrics endpoint and a dashboard
5. A RAG demo app that uses this service (this model chats but does not embed text, so it needs a separate embedding model)

## Repo layout

```
api/                FastAPI service (the public API)
proxy/              logging and health-check proxy
bench/              load test and end-to-end capability test
scripts/            numbered setup scripts, service installer, log viewer
notebooks/          the Kaggle T4 benchmark notebook (where this started)
results/            benchmark output (CSV and raw llama.cpp tables)
docs/               operations guide, deployment steps, API reference
config.env          every setting in one place
```

## Run it yourself

Needs Ubuntu with an NVIDIA GPU and a driver installed.

```bash
git clone <this-repo> qwen_4b && cd qwen_4b
bash scripts/01_install_deps.sh     # build tools, CUDA toolkit, Python venv
bash scripts/02_build_llama.sh      # build llama.cpp at the pinned commit
bash scripts/03_download_model.sh   # fetch the 4-bit model
bash scripts/install_service.sh     # start all three services (and at boot)
curl http://127.0.0.1:8000/health
```

Then call it like any OpenAI endpoint:

```python
from openai import OpenAI
client = OpenAI(base_url="http://<server-ip>:8000/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="qwen3.5-4b",
    messages=[{"role": "user", "content": "Explain continuous batching in two sentences."}],
)
print(reply.choices[0].message.content)
```

More detail:

- [docs/DEPLOY.md](docs/DEPLOY.md): server deployment checklist
- [docs/OPERATIONS.md](docs/OPERATIONS.md): setup in depth, log format, tuning, troubleshooting
- [docs/API.md](docs/API.md): request and response reference for people calling the API

# Operations guide: setup, logs, tuning, troubleshooting

Runs **Qwen3.5-4B (Q4_K_M GGUF)** with **llama.cpp** on an NVIDIA GPU server (Ubuntu, RTX A4000).
The model is served as an **OpenAI-compatible API**, so any app on the machine can use it.
That includes RAG apps, chat UIs, scripts, LangChain and LlamaIndex.
The same benchmarks were first run on a Kaggle T4 ([qwen35_4b_kaggle_benchmark.ipynb](../notebooks/qwen35_4b_kaggle_benchmark.ipynb)).
Those numbers are in [results/kaggle_t4/](../results/kaggle_t4/) for comparison.

## Where things live on the server

| What | Path |
|---|---|
| This repo (scripts and settings) | `~/qwen_4b` |
| llama.cpp source and binaries | `/opt/llama.cpp` (binaries in `/opt/llama.cpp/build/bin`) |
| Model file | `/opt/models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf` |
| **API for clients** (FastAPI) | `http://<server-ip>:8000`: OpenAI-compatible `/v1/chat/completions` and simple `/chat`, docs at `/docs` |
| Logging proxy (internal only) | `http://127.0.0.1:8080`, model name `qwen3.5-4b` |
| llama-server itself (internal only) | `http://127.0.0.1:8081` |
| Request and health logs | `~/qwen_4b/logs/YYYY-MM-DD.log` and `.csv` (`latest.log` = today) |

```
clients ──> API :8000  (/v1/chat/completions, /chat) ──> logging proxy :8080 ──> llama-server :8081 ──> GPU
                                                               │
                                                               └──> logs/2026-12-08.log  (+ .csv)
```

**Deploying on the server? Follow [DEPLOY.md](DEPLOY.md).** For the people calling the API, see [API.md](API.md).

All settings are in [config.env](../config.env): paths, port, slots, context size and llama.cpp commit.
Secrets and per-machine overrides go in `config.local.env`. Git ignores that file.

## Repo layout

```
config.env                  settings used by every script
scripts/00_check_system.sh  read-only check: GPU, driver, tools (changes nothing)
scripts/01_install_deps.sh  build tools, CUDA toolkit, Python venv (uses sudo)
scripts/02_build_llama.sh   build llama.cpp with CUDA at the pinned commit
scripts/03_download_model.sh  download the GGUF (skips if already there)
scripts/04_bench.sh         raw speed: llama-bench + llama-batched-bench
scripts/start_server.sh     run llama-server in the foreground (Ctrl+C stops it)
scripts/start_proxy.sh      run the logging proxy in the foreground (Ctrl+C stops it)
scripts/start_api.sh        run the REST API in the foreground (Ctrl+C stops it)
scripts/install_service.sh  run all three as background services (start at boot)
scripts/logs.sh             view logs: live, errors only, health lines, search, merge CSVs
scripts/05_loadtest.sh      concurrent-users load test against the running server
api/app.py                  the API for clients (FastAPI: /v1/chat/completions, /v1/models, /chat, /health)
bench/capability_test.py    checks the deployed service from any machine (address in .env)
proxy/log_proxy.py          the logging proxy (request log + health checks)
bench/loadtest.py           the load-test program (used by 05_loadtest.sh)
results/                    benchmark outputs (kaggle_t4/ = baseline)
```

## Setup on the server (one time)

Run every command from the repo folder: `cd ~/qwen_4b`.

**0. Get the repo onto the server**
```bash
cd ~
git clone <your-repo-url> qwen_4b
cd qwen_4b
```

**1. Check the machine.** This changes nothing.
```bash
bash scripts/00_check_system.sh
```
It lists the GPU and driver, and any tools that are `NOT FOUND`. The next step installs those.

**2. Install dependencies.** It asks for your password, and possibly for confirmation to install the CUDA toolkit.
```bash
bash scripts/01_install_deps.sh
```

**3. Build llama.cpp inside tmux.** The build takes several minutes. tmux keeps it running even if your SSH connection drops.
```bash
tmux new -s build                 # opens a tmux session called "build"
bash scripts/02_build_llama.sh
```
- Detach and leave it running: press `Ctrl+B`, then `D`.
- Reattach later: `tmux attach -t build`.
- If it gets interrupted, run the same command again and it continues.
- `--clean` starts from scratch.

**4. Model.** Skips the download if the file is already in `/opt/models/qwen3.5-4b`.
```bash
bash scripts/03_download_model.sh
```

**5. Raw speed benchmark.** Saved to `results/<GPU>_<date>/`.
```bash
bash scripts/04_bench.sh
```

**6. Start the server, the logging proxy and the REST API as services.** All three run in the background, start at boot and restart if they crash.
```bash
bash scripts/install_service.sh
bash scripts/logs.sh              # watch requests arrive live (Ctrl+C to stop watching)
```
To try them in the foreground instead, use three terminals (or three tmux windows):
`bash scripts/start_server.sh`, `bash scripts/start_proxy.sh` and `bash scripts/start_api.sh`.

**7. Load test.** The server must be running.
```bash
bash scripts/05_loadtest.sh
bash scripts/05_loadtest.sh --levels 1,2,4,8,16,32     # more levels
```

## API for clients

**For the people who call the API, hand over [API.md](API.md).** It is the request contract: fields, responses, errors and code examples.
It listens on all network interfaces, port 8000 (`API_HOST`, `API_PORT` in `config.env`), and offers two formats:

- **`POST /v1/chat/completions`** (recommended): OpenAI-compatible. Messages, tool calling, streaming, JSON output. Any OpenAI client library works with `base_url="http://<server-ip>:8000/v1"` and `model="qwen3.5-4b"`.
  It accepts only the fields listed in API.md and drops the rest, so clients can't set llama-server's own options (`id_slot`, `n_predict`, …). Thinking is off unless the request sends `chat_template_kwargs: {"enable_thinking": true}`. Errors use OpenAI's `{"error": {...}}` format.
- **`POST /chat`**: the simple format below.

> **No authentication yet.** Anyone who can reach port 8000 can use the model.
> Keep it on a private network, or allow only known IPs in the firewall, until auth is added.

To check the deployed service from your own machine, put its address in `.env` (`QWEN_API_URL=http://<server-ip>:8000`) and run `python bench/capability_test.py`.

**`POST /chat`**

```bash
curl http://<server-ip>:8000/chat -H "Content-Type: application/json" \
  -d '{"query": "What is the refund period?", "context": "Refunds are accepted within 30 days of purchase."}'
```

```json
{"id": "3f9a1c", "response": "The refund period is 30 days from purchase.", "model": "qwen3.5-4b",
 "finish_reason": "stop", "prompt_tokens": 58, "completion_tokens": 11, "latency_ms": 412}
```

| Field | Required | Default | Meaning |
|---|---|---|---|
| `query` | yes | | The user's question. |
| `context` | no | | Retrieved documents for RAG. They go into the system prompt, so the log shows the question rather than the documents. |
| `system` | no | "You are a helpful assistant." | System prompt. |
| `history` | no | `[]` | Earlier turns, oldest first: `[{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]`. |
| `max_tokens` | no | no cap | Optional cap on the answer length, in tokens, chosen by the caller. Leave it out and the model writes until its answer is complete. |
| `temperature` | no | 0.7 | 0 to 2. Use 0 for the most repeatable answers. |
| `thinking` | no | `false` | Qwen reasoning mode. Slower, and the reasoning also counts toward `max_tokens`. Only the final answer is returned. |

`finish_reason` is `"stop"` when the answer is complete. It is `"length"` when the answer was cut off, either by the caller's `max_tokens` or because the request used up its context.

**The only built-in limit is the context size.** Each request has `CTX_PER_SLOT` tokens (8192 by default) for prompt plus answer together. That is the model server's working memory per request, not an answer cap.
Qwen3.5-4B is a hybrid model: only 8 of its 32 layers keep a cache that grows with context (the other 24 keep a fixed-size state). So each token of context costs only 32 KiB of GPU memory, and 8 slots × 8192 tokens reserve 2 GiB. The model was trained for up to 262,144 tokens.

**Errors** are always JSON: `{"id": "...", "error": "message"}`. The same `id` is in the `X-Request-ID` header and in the log line.

| Status | When | What the client should do |
|---|---|---|
| 400 | The model rejected the input, e.g. the prompt alone is longer than the context (`CTX_PER_SLOT`) | Send less context, or raise `CTX_PER_SLOT` |
| 422 | Invalid request body: missing `query`, a field over `API_MAX_INPUT_CHARS`, or `max_tokens` below 1 | Fix the request; the reply says which field is wrong |
| 503 | Busy (more than `API_MAX_INFLIGHT` requests at once), or the model is down or still loading | Retry after a few seconds (`Retry-After` header) |
| 504 | No answer within `API_REQUEST_TIMEOUT_S` (300 s) | Retry, or send a smaller `max_tokens` |
| 500 | Unexpected bug | Report it with the `id` |

**`GET /health`** returns 200 `{"status": "ok"}` when the model answers, otherwise 503. Use it for load balancer and uptime checks.

**`GET /docs`** opens interactive docs in a browser where you can send test requests.

**Opening the port:** if the firewall is on, run `sudo ufw allow 8000/tcp`.
Behind nginx or a load balancer, set `API_FORWARDED_ALLOW_IPS` to its IP so the logs show the real client IP.

## The logging proxy (port 8080, internal)

The API on port 8000 sends every request through the logging proxy, which passes it unchanged to llama-server.
The proxy listens only on the server itself (`HOST="127.0.0.1"`). Keep it that way: clients use port 8000, where requests are checked.
For a quick test on the server itself:
```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hi"}]}'
```

> RAG also needs an **embedding model** to search documents. Qwen3.5-4B is a chat model and does not do that job.
> Run the embedding model as its own server on another port.

## Logs and health checks

Every request that goes through port 8080 (all `/v1/chat/completions` and `/chat` calls from the API) is logged twice:

- **`logs/YYYY-MM-DD.log`:** one plain line per request, for reading in the terminal. Each day's file starts with a date heading.
- **`logs/YYYY-MM-DD.csv`:** the same data in columns, for sorting and filtering in Excel.

```
================================================================================
  2026-12-08  Tuesday   |   llama.cpp request log   |   server time IST, UTC+0530
================================================================================

2026-12-08 09:00:01  ----  proxy started: apps -> http://127.0.0.1:8080  ->  llama-server http://127.0.0.1:8081  (health check every 5 min, report every 60 min)
2026-12-08 09:00:21  OK    HEALTH 200    310ms  health  UP | health 8 ms | test generation HTTP 200 | gpu 4235/16376MiB util 3% 45C | busy 0/8 queued 0 | since start: 0 requests, 0 errors, 0 tokens out  reply: OK
2026-12-08 09:12:07  OK    CHAT   200   4210ms  9e0c48  Q: What is our refund policy for damaged items?  =>  A: Our refund policy allows returns within 30 days...  (10.0.0.12, 31->246 tok, 62.1 tok/s)
2026-12-08 09:12:30  FAIL  CHAT   400     10ms  a4d40b  Q: Summarise this document: ...  =>  A: ERROR: the request exceeds the available context s...  (10.0.0.12)
2026-12-08 09:40:02  FAIL  HEALTH   0   2003ms  health  WENT DOWN | health 2003 ms | gpu 310/16376MiB util 0% 40C | busy n/a  reply: unreachable: ...
2026-12-08 09:41:02  OK    HEALTH 200      8ms  health  RECOVERED | ...
```

How to read a line, left to right:

| Part | Meaning |
|---|---|
| Date and time | When the request finished. |
| `OK` / `FAIL` | `FAIL` = HTTP status 400 or higher, or no connection at all. `bash scripts/logs.sh errors` shows only these lines. |
| Type | `CHAT`, `COMPL` (completion), `EMBED`, `HEALTH` or `OTHER`. |
| Status | HTTP status. 200 = OK, 400 = bad request (e.g. prompt too long), 401 = wrong API key, 499 = the app hung up mid-answer, 502 = llama-server not reachable, 0 = health check could not connect. |
| Time | Total time for the request, in milliseconds. |
| ID | Request ID. Clients get the same ID in the REST API reply (`id`) and in the `X-Request-ID` header, so a client's error can be matched to its log line. |
| `Q:` / `A:` | First 50 characters (`LOG_TEXT_CHARS`) of the question and of the answer. |
| `( ... )` | Client IP, prompt and answer tokens, generation speed, time to first token (streamed requests), endpoint and error details. |

The CSV has the same data as columns: `DATE, TIME, ID, TYPE, STATUS, LAT_MS, TTFT_MS, IN_TOK, OUT_TOK, TOK/S, CLIENT, INPUT, RESPONSE, NOTE`.

**Health checks:**
- **Every 5 minutes, silently:** the proxy checks llama-server. If it goes down or comes back, a `WENT DOWN` or `RECOVERED` line is written straight away.
- **Every 60 minutes:** a full `HEALTH` line is written. It includes:
  - a real test question to the model,
  - GPU memory, load and temperature,
  - busy and queued slots,
  - requests, errors and tokens since the last report.

Change the intervals in `config.env`, under `HEALTH_*`.

**Viewing logs:**
```bash
bash scripts/logs.sh                    # live view of today's log (Ctrl+C to stop)
bash scripts/logs.sh errors             # today's failed requests only
bash scripts/logs.sh health             # today's health lines
bash scripts/logs.sh day 2026-12-07     # one day (arrow keys to scroll, q to quit)
bash scripts/logs.sh search "refund"    # search every day
bash scripts/logs.sh csv                # merge all days into logs/all.csv for Excel
```

**Housekeeping:**
- Logs older than 30 days are deleted automatically (`LOG_RETENTION_DAYS`).
- The logs contain the start of user queries. They stay on the server, and git ignores `logs/`.
- Load tests go straight to llama-server, so they don't fill the request log.

## Everyday commands

| Task | Command |
|---|---|
| Status | `systemctl status llama-server llama-proxy llama-api` |
| Live request log | `bash scripts/logs.sh` |
| Raw service output | `journalctl -u llama-server -f`, `-u llama-proxy -f` or `-u llama-api -f` (Ctrl+C to exit) |
| Restart after changing `config.env` | `sudo systemctl restart llama-server llama-proxy llama-api` |
| Stop / start | `sudo systemctl stop llama-api llama-proxy llama-server` / `sudo systemctl start llama-server llama-proxy llama-api` |
| Don't start at boot | `sudo systemctl disable llama-server llama-proxy llama-api` |
| GPU usage | `nvidia-smi` (or `watch -n 1 nvidia-smi`) |
| Update scripts from git | `cd ~/qwen_4b && git pull` |

Stop the server before running `04_bench.sh`, so the benchmark gets the GPU to itself.

## Tuning

Change these in `config.env`, then restart the server:
- `PARALLEL`: how many requests are generated at once.
  - On the T4, 16 slots gave far more total throughput than 8 (see below).
  - More slots use more GPU memory, but 8 slots used only ~4.2 GB of 16 GB.
- `CTX_PER_SLOT`: the longest prompt plus answer for one request.
  - RAG prompts with many document chunks may need 8192.
  - Total context = `PARALLEL × CTX_PER_SLOT`.

## Kaggle T4 baseline (same commit and flags)

| Test | T4 result |
|---|---|
| Prompt reading (`pp512`) | ~1,970 tok/s |
| Writing, 1 user (`tg128`) | ~65 tok/s |
| Batched, 8 users total / per user | 190 / 24 tok/s |
| Batched, 16 users total / per user | 460 / 29 tok/s |
| Server, 8 slots, 8 users: TTFT p95 / per user / total | 0.65 s / 19 tok/s / 144 tok/s |
| Server, 8 slots, 16 users: TTFT p50 | 14.8 s (requests queue for a free slot) |

The A4000 results (about 2.8x the T4 at 8 users) are in [results/rtx_a4000/](../results/rtx_a4000/README.md).
To get numbers for your own GPU, run steps 5 and 7.

## Build details (keep identical when comparing GPUs)

- llama.cpp commit `6606b17`.
- CMake: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=<auto> -DGGML_CUDA_NO_VMM=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF`.
- `GGML_CUDA_NO_VMM=ON` was needed on Kaggle (CMake could not find `libcuda`). It is kept here for an identical comparison.
  - To drop it later, set `EXTRA_CMAKE=""` and run `bash scripts/02_build_llama.sh --clean`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `nvcc not found` | Run `01_install_deps.sh`, or open a new terminal (PATH is set in `~/.bashrc`). |
| Configure error mentioning `CUDA::cuda_driver` | Keep `EXTRA_CMAKE="-DGGML_CUDA_NO_VMM=ON"`, then `02_build_llama.sh --clean`. |
| `$'\r': command not found` when running a script | Windows line endings got in. Fix with `sed -i 's/\r$//' scripts/*.sh config.env`. |
| Server won't start | `journalctl -u llama-server -n 50` shows why. |
| Apps get `502` | The proxy is up but llama-server is not. Check `systemctl status llama-server`. |
| No log lines appear | Requests must go through the proxy (8080), not straight to 8081. Check `systemctl status llama-proxy llama-api`. |
| Clients get `503` from `/chat` | Read the `error` text. "busy" = too many requests at once (raise `API_MAX_INFLIGHT` or `PARALLEL`). "not reachable" or "not available" = check `systemctl status llama-proxy llama-server`. |
| Clients on other machines can't connect to 8000 | Check `systemctl status llama-api`, then the firewall: `sudo ufw allow 8000/tcp`. Test on the server first with `curl http://127.0.0.1:8000/health`. |
| `Address already in use` | Something else is on port 8000, 8080 or 8081. Check with `sudo ss -ltnp \| grep -E '8000\|8080\|8081'`. |

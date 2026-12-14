# Deployment runbook: Qwen3.5-4B on the A4000 server

These are the steps to bring the model service up on the GPU server, check it, and run it day to day.
[OPERATIONS.md](OPERATIONS.md) explains each step in more depth.

## What gets deployed

```
clients (API.md) ──> API           :8000  /v1/chat/completions, /chat   (service: llama-api)
                     └─> logging proxy :8080  (localhost only)        (service: llama-proxy)  -> logs/
                          └─> llama-server :8081 (localhost only) -> RTX A4000   (service: llama-server)
```

| Port | Service | Who connects | Default bind |
|---|---|---|---|
| 8000 | `llama-api`: FastAPI. OpenAI-compatible `/v1/chat/completions` and simple `/chat` (see [API.md](API.md)) | All clients | `0.0.0.0` (all interfaces) |
| 8080 | `llama-proxy`: request logging in front of llama-server | `llama-api` only | `127.0.0.1`, keep it that way |
| 8081 | `llama-server`: llama.cpp running the model on the GPU | `llama-proxy` only | `127.0.0.1`, never exposed |

## Already done on the server

- Model file: `/opt/models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf` (2.6 GB).

## Prerequisites

- Ubuntu with the NVIDIA driver installed (`nvidia-smi` works).
- A normal user account with `sudo`. Don't use root: the services run as whichever user runs `install_service.sh`.
- Internet access to GitHub, Ubuntu's package servers (apt) and PyPI (Python packages).

## One-time setup

Run everything from the repo folder, as the same user throughout.

```bash
# 1. Get the code
cd ~
git clone <repo-url> qwen_4b
cd qwen_4b

# 2. Read-only system check (GPU, driver, tools). Changes nothing.
bash scripts/00_check_system.sh

# 3. Install build tools, the CUDA toolkit if missing, and the Python venv (.venv). Uses sudo.
bash scripts/01_install_deps.sh

# 4. Build llama.cpp (CUDA) into /opt/llama.cpp. Takes several minutes, so run it inside tmux.
tmux new -s build
bash scripts/02_build_llama.sh        # re-running continues an interrupted build; --clean starts over
#    detach: Ctrl+B then D     reattach: tmux attach -t build

# 5. Confirm the model file. It is already there, so this only checks it and skips the download.
bash scripts/03_download_model.sh

# 6. (Optional) server-specific settings: create config.local.env before starting the services
#    (see "Settings" below)

# 7. Install and start the three systemd services (start at boot, restart on crash)
bash scripts/install_service.sh
```

## Check that it works

```bash
systemctl status llama-server llama-proxy llama-api      # all three should be "active (running)"

curl -s http://127.0.0.1:8000/health                       # {"status":"ok","model":"qwen3.5-4b"}
curl -s http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -d '{"query":"Reply with one word: hello"}'           # {"id":"...","response":"Hello",...}
curl -s http://127.0.0.1:8000/v1/models                    # OpenAI-style model list
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
     -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hi"}]}'

bash scripts/logs.sh                                       # live request log (Ctrl+C to stop watching)
```

Then from another machine: `curl http://<server-ip>:8000/health`.
If that fails, open the firewall (see "Network and security").
For a full check from a developer machine, set `QWEN_API_URL=http://<server-ip>:8000` in `.env` and run `python bench/capability_test.py`.

## Settings

Defaults are in `config.env`, which is committed to git. Put server-specific overrides in `config.local.env` in the repo folder. Git ignores that file. Only the variables you want to change are needed:

```bash
# config.local.env (example)
API_KEY="<long random string>"     # llama-server key (openssl rand -hex 24); the client API sends it for you
API_CORS_ORIGINS="https://app.example.com"   # browsers allowed to call the API; default * (any)
```

After any settings change:

```bash
sudo systemctl restart llama-server llama-proxy llama-api
```

| Setting | Default | Meaning |
|---|---|---|
| `PARALLEL` | 8 | Requests generated at the same time on the GPU |
| `CTX_PER_SLOT` | 8192 | Context per request (prompt + answer), in tokens. Part of the published contract (API.md). GPU memory for it: 32 KiB per token × `PARALLEL` × `CTX_PER_SLOT` (2 GiB at 8 × 8192). |
| `MODEL_ALIAS` | `qwen3.5-4b` | The model name clients send. It's part of the published contract (API.md), so don't change it casually. |
| `HOST` / `PORT` | `127.0.0.1` / 8080 | Where the logging proxy listens. Keep it on `127.0.0.1`. |
| `API_HOST` / `API_PORT` | `0.0.0.0` / 8000 | Where the client API listens |
| `API_KEY` | empty | If set, llama-server requires this key. The client API sends it for you; clients don't need it. |
| `API_MAX_INFLIGHT` | 64 | Concurrent requests on the client API before it answers 503 "busy" |
| `API_REQUEST_TIMEOUT_S` | 300 | Client API timeout per request |
| `API_MAX_PROMPT_CHARS` | 64000 | `/v1/chat/completions`: all messages together, in characters |
| `LOG_RETENTION_DAYS` | 30 | Daily log files older than this are deleted |

## Network and security

- **The REST API (8000) has no authentication.** Expose it only on a private network, or restrict it to known IPs:
  ```bash
  sudo ufw allow from <client-ip-or-subnet> to any port 8000 proto tcp
  ```
- **Ports 8080 and 8081 must never be opened.** Clients, including OpenAI-style backends, use `http://<server-ip>:8000/v1`.
- **Behind nginx or a load balancer:** set `API_FORWARDED_ALLOW_IPS="<proxy-ip>"` so the logs record the real client IPs.
- **Logs contain user queries:** the first 50 characters of each question and answer. They stay in `logs/` on the server and are never committed.

## Day-to-day operations

| Task | Command |
|---|---|
| Status | `systemctl status llama-server llama-proxy llama-api` |
| Restart all | `sudo systemctl restart llama-server llama-proxy llama-api` |
| Stop all | `sudo systemctl stop llama-api llama-proxy llama-server` |
| Request log, live | `bash scripts/logs.sh` |
| Failed requests today | `bash scripts/logs.sh errors` |
| Health lines today (every hour, plus down/recovered events) | `bash scripts/logs.sh health` |
| Search all logs | `bash scripts/logs.sh search "text"` |
| All logs as one CSV | `bash scripts/logs.sh csv`, which writes `logs/all.csv` |
| Service output | `journalctl -u llama-server -f` (or `llama-proxy`, `llama-api`) |
| GPU | `nvidia-smi` |

**Health monitoring:** `GET http://<server-ip>:8000/health` returns 200 when the model can answer and 503 when it can't.

## Updating

```bash
cd ~/qwen_4b
git pull
bash scripts/01_install_deps.sh          # only if bench/requirements.txt changed
sudo systemctl restart llama-server llama-proxy llama-api
```

If `LLAMA_COMMIT` in `config.env` changed, rebuild before restarting:

```bash
bash scripts/02_build_llama.sh --clean
```

## Optional: benchmarks

```bash
sudo systemctl stop llama-api llama-proxy llama-server   # the benchmark needs the GPU to itself
bash scripts/04_bench.sh                                  # results in results/<GPU>_<date>/
sudo systemctl start llama-server llama-proxy llama-api
bash scripts/05_loadtest.sh                               # concurrent-users test (services must be running)
```

## Troubleshooting

| Symptom | Check |
|---|---|
| A service is not running | `journalctl -u <service> -n 50` |
| `/chat` returns 503 "not available" | llama-server is down or still loading: `systemctl status llama-server` |
| `/chat` returns 503 "busy" | More than `API_MAX_INFLIGHT` requests at once. Raise it, or `PARALLEL`. |
| Can't connect from another machine | Firewall (`sudo ufw status`), and the bind address (`HOST` / `API_HOST`) |
| `Address already in use` | `sudo ss -ltnp \| grep -E '8000\|8080\|8081'` |
| Build error mentioning `CUDA::cuda_driver` | Keep `EXTRA_CMAKE="-DGGML_CUDA_NO_VMM=ON"`, then `bash scripts/02_build_llama.sh --clean` |
| `$'\r': command not found` | Windows line endings: `sed -i 's/\r$//' scripts/*.sh config.env` |

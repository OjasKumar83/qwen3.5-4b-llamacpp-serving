#!/usr/bin/env python3
"""Concurrent streaming load test for an OpenAI-compatible llama-server.

Same method as the Kaggle notebook: for each concurrency level, N users send chat requests
at the same time and we measure time-to-first-token (TTFT), full latency, per-user and total
tokens/sec. Results are saved as CSV + PNG in --out-dir.

Normally run through scripts/05_loadtest.sh, which fills in the URL, model and API key.
"""
import argparse
import asyncio
import json
import os
import subprocess
import time
from datetime import datetime

import httpx
import numpy as np
import pandas as pd

PROMPTS = [
    "Explain the difference between TCP and UDP in simple terms.",
    "Write a Python function that checks whether a string is a palindrome, with a short explanation.",
    "Summarize the main causes of the French Revolution in a few paragraphs.",
    "Give me a 5-day beginner workout plan.",
    "What are the pros and cons of microservices compared to a monolith?",
    "Draft a polite email asking a client for overdue payment.",
    "Explain how gradient descent works to a high-school student.",
    "List 10 creative names for a coffee shop and explain two of them.",
]


def gpu_name(gpu_id):
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", gpu_id], text=True).strip()
    except Exception:
        return "unknown-gpu"


def build_payload(prompt, a):
    p = {
        "model": a.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": a.max_tokens,
        "temperature": 0.7, "top_p": 0.8, "top_k": 20,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": a.thinking},
    }
    if a.fixed_len:
        p["ignore_eos"] = True
    return p


async def stream_chat(client, prompt, a):
    """Send one streaming request and return timing metrics."""
    t_start = time.perf_counter()
    t_first = None
    chunks, text, usage, timings = 0, [], None, None
    try:
        async with client.stream("POST", f"{a.base_url}/v1/chat/completions", json=build_payload(prompt, a)) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data.strip() == "[DONE]":
                    break
                obj = json.loads(data)
                usage = obj.get("usage") or usage
                timings = obj.get("timings") or timings
                for ch in obj.get("choices", []):
                    delta = ch.get("delta", {})
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                    if piece:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunks += 1
                        text.append(piece)
    except Exception as e:
        return {"ok": False, "error": repr(e)}
    t_end = time.perf_counter()
    n_out = (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n") or chunks
    n_in = (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n")
    decode_time = max(t_end - (t_first or t_end), 1e-9)
    return {
        "ok": True, "ttft_s": (t_first or t_end) - t_start, "latency_s": t_end - t_start,
        "prompt_tokens": n_in, "output_tokens": n_out,
        "decode_tok_s": (n_out - 1) / decode_time if n_out > 1 else None,
        "text": "".join(text),
    }


def new_client(a, max_conn=8):
    headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
    return httpx.AsyncClient(timeout=900, headers=headers,
                             limits=httpx.Limits(max_connections=max_conn), trust_env=False)


async def smoke_test(a):
    async with new_client(a) as client:
        await stream_chat(client, "Hi!", a)  # warm-up
        res = await stream_chat(client, "Explain what a GGUF file is in 3 sentences.", a)
    if not res["ok"]:
        raise SystemExit(f"Smoke test failed: {res['error']}")
    print(res["text"].strip(), "\n")
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if k != "text"}, "\n")


async def run_level(concurrency, a):
    n_requests = max(8, concurrency * 3)
    sem = asyncio.Semaphore(concurrency)
    async with new_client(a, concurrency + 4) as client:
        async def one(i):
            async with sem:
                return await stream_chat(client, PROMPTS[i % len(PROMPTS)], a)
        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(i) for i in range(n_requests)))
        wall = time.perf_counter() - t0
    ok = [r for r in results if r["ok"]]
    errs = [r for r in results if not r["ok"]]
    if errs:
        print(f"  {len(errs)} errors, e.g. {errs[0]['error']}")
    if not ok:
        return {"concurrency": concurrency, "requests": n_requests, "errors": len(errs)}
    ttft = np.array([r["ttft_s"] for r in ok])
    lat = np.array([r["latency_s"] for r in ok])
    dec = np.array([r["decode_tok_s"] for r in ok if r["decode_tok_s"]])
    out_tok = sum(r["output_tokens"] for r in ok)
    return {
        "concurrency": concurrency, "requests": n_requests, "errors": len(errs),
        "ttft_p50_s": np.percentile(ttft, 50), "ttft_p95_s": np.percentile(ttft, 95),
        "latency_p50_s": np.percentile(lat, 50), "latency_p95_s": np.percentile(lat, 95),
        "per_user_tok_s": dec.mean() if len(dec) else np.nan,
        "aggregate_tok_s": out_tok / wall,
        "req_per_s": len(ok) / wall,
        "avg_output_tokens": out_tok / max(len(ok), 1),
        "wall_s": wall,
    }


def server_slots(a):
    try:
        headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
        return httpx.get(f"{a.base_url}/props", headers=headers, timeout=5, trust_env=False).json().get("total_slots")
    except Exception:
        return None


def plot(df, path, title, slots):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ax[0].plot(df.concurrency, df.aggregate_tok_s, "o-", label="aggregate")
    ax[0].plot(df.concurrency, df.per_user_tok_s, "s--", label="per user")
    ax[0].set(title="Output tokens/sec", xlabel="concurrent users")
    ax[1].plot(df.concurrency, df.ttft_p50_s, "o-", label="p50")
    ax[1].plot(df.concurrency, df.ttft_p95_s, "s--", label="p95")
    ax[1].set(title="Time to first token (s)", xlabel="concurrent users")
    ax[2].plot(df.concurrency, df.latency_p50_s, "o-", label="p50")
    ax[2].plot(df.concurrency, df.latency_p95_s, "s--", label="p95")
    ax[2].set(title="Full response latency (s)", xlabel="concurrent users")
    for x in ax:
        if slots:
            x.axvline(slots, color="gray", ls=":", lw=1)
        x.grid(alpha=.3)
        x.legend()
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    ap.add_argument("--model", default="qwen3.5-4b")
    ap.add_argument("--levels", default="1,2,4,8,16", help="comma-separated concurrency levels")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--thinking", action="store_true", help="enable Qwen reasoning mode (longer outputs)")
    ap.add_argument("--fixed-len", action="store_true", help="ignore EOS so every answer is exactly --max-tokens")
    ap.add_argument("--gpu-id", default="0")
    ap.add_argument("--out-dir", default="results")
    a = ap.parse_args()
    a.base_url = a.base_url.rstrip("/")

    gpu = gpu_name(a.gpu_id)
    slots = server_slots(a)
    print(f"GPU: {gpu}   server slots: {slots}   levels: {a.levels}\n")

    asyncio.run(smoke_test(a))

    rows = []
    for c in [int(x) for x in a.levels.split(",")]:
        print(f"Running concurrency={c} ...", flush=True)
        rows.append(asyncio.run(run_level(c, a)))

    df = pd.DataFrame(rows).round(2)
    os.makedirs(a.out_dir, exist_ok=True)
    stem = f"{a.out_dir}/loadtest_{gpu.replace(' ', '_')}_parallel{slots}_{datetime.now():%Y%m%d_%H%M}"
    df.to_csv(f"{stem}.csv", index=False)
    plot(df, f"{stem}.png", f"{a.model} on {gpu}, llama-server --parallel {slots}  (dotted line = slot count)", slots)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n", df.to_string(index=False))
    print(f"\nSaved {stem}.csv and {stem}.png")


if __name__ == "__main__":
    main()

"""Check what the deployed Qwen3.5-4B service can do, from any machine that can reach it.

    python bench/capability_test.py            # reads the addresses from .env in the repo root

Part 1 tests the simple shape (POST {QWEN_API_URL}/chat).
Part 2 tests the OpenAI-compatible shape (POST {QWEN_API_URL}/v1/chat/completions), using the requests
a real client sends (the request shapes of an OpenAI-style client): tool calling, streaming with usage, JSON output, errors.
"""
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx

try:  # use the OS certificate store if available (needed behind HTTPS-scanning antivirus, e.g. Kaspersky)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent


def load_env(path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


load_env(ROOT / ".env")
API = os.environ.get("QWEN_API_URL", "").rstrip("/")
V1 = f"{API}/v1"

results = []


def report(name, ok, detail=""):
    mark = {True: "PASS", False: "FAIL", None: "INFO"}[ok]
    results.append((name, mark, detail))
    print(f"[{mark}] {name}" + (f"\n       {detail}" if detail else ""))


def short(s, n=160):
    s = re.sub(r"\s+", " ", str(s)).strip()
    return s if len(s) <= n else s[:n] + "..."


# ----------------------------------------------------------------------------------------------
# Part 1: the REST API
# ----------------------------------------------------------------------------------------------
async def chat(c, **body):
    t0 = time.perf_counter()
    r = await c.post(f"{API}/chat", json=body)
    return r, (time.perf_counter() - t0)


async def part1():
    print(f"\n=== Part 1: REST API at {API} ===")
    async with httpx.AsyncClient(timeout=300, trust_env=False) as c:
        r = await c.get(f"{API}/health")
        report("health", r.status_code == 200, r.text)

        r, dt = await chat(c, query="What is the capital of France? Answer in one word.", temperature=0.1)
        d = r.json()
        report("basic answer", r.status_code == 200 and "paris" in d.get("response", "").lower(),
               f"{dt:.2f}s, {d.get('completion_tokens')} tokens: {short(d.get('response', d))}")

        ctx = "Acme refund policy: refunds are accepted within 45 days of purchase with the original receipt."
        r, _ = await chat(c, query="How many days do I have to get a refund?", context=ctx, temperature=0.1)
        d = r.json()
        report("RAG: answers from context", "45" in d.get("response", ""), short(d.get("response", d)))

        r, _ = await chat(c, query="What is Acme's shipping cost to Canada?", context=ctx, temperature=0.1)
        d = r.json()
        txt = d.get("response", "").lower()
        said_unknown = any(w in txt for w in ("not", "no information", "doesn't", "does not", "unable", "cannot"))
        report("RAG: admits when the answer isn't in context", said_unknown, short(d.get("response", d)))

        r, _ = await chat(c, query="What is my name?", temperature=0.1, history=[
            {"role": "user", "content": "Hi, my name is Ravi."},
            {"role": "assistant", "content": "Nice to meet you, Ravi!"}])
        d = r.json()
        report("multi-turn history", "ravi" in d.get("response", "").lower(), short(d.get("response", d)))

        r, _ = await chat(c, query="Write a long essay about the history of Rome.", max_tokens=20)
        d = r.json()
        report("max_tokens cap -> finish_reason 'length'",
               d.get("finish_reason") == "length" and (d.get("completion_tokens") or 99) <= 20,
               f"finish_reason={d.get('finish_reason')}, completion_tokens={d.get('completion_tokens')}")

        r, dt = await chat(c, query="Is 391 a prime number? Answer yes or no, then the reason.", thinking=True,
                           temperature=0.6)
        d = r.json()
        txt = d.get("response", "")
        report("thinking mode (391 = 17 x 23, so 'no')",
               r.status_code == 200 and "<think>" not in txt and txt.lower().lstrip("*# ").startswith("no"),
               f"{dt:.1f}s, {d.get('completion_tokens')} tokens (incl. reasoning): {short(txt)}")

        # Structured output by prompt only (the /chat API has no tools field). Shows the model
        # can produce valid JSON; real tool calling is tested through the proxy in Part 2.
        r, _ = await chat(c, temperature=0.1, system="Reply with JSON only, no other text.",
                          query='Extract {"name": string, "age": integer, "city": string} from: '
                                '"Priya, 29, recently moved to Pune for work."')
        txt = r.json().get("response", "")
        try:
            obj = json.loads(re.sub(r"^```(?:json)?|```$", "", txt.strip()).strip())
            ok = obj.get("name") == "Priya" and obj.get("age") == 29 and obj.get("city") == "Pune"
        except Exception:
            ok = False
        report("JSON extraction by prompt", ok, short(txt))

        labels = ["billing", "technical", "sales", "other"]
        r, _ = await chat(c, temperature=0.1, query=f"Classify this message into exactly one of {labels}. "
                          "Reply with the label only.\n\nMessage: My invoice charged me twice this month.")
        txt = r.json().get("response", "").strip().lower().strip(".'\"* ")
        report("classification (one label)", txt == "billing", repr(txt))

        r = await c.post(f"{API}/chat", json={"context": "no query"})
        d = r.json()
        report("bad request -> 422 with {id, error}", r.status_code == 422 and set(d) == {"id", "error"}, short(d))

        # Context size: CTX_PER_SLOT is 8192 tokens on the server; each API field is capped at
        # API_MAX_INPUT_CHARS (16000 chars, ~3600 tokens), so the 6000 case splits the text over two fields.
        sentence = "The quick brown fox jumps over the lazy dog. "
        for approx_tokens in (3000, 6000):
            filler = sentence * (approx_tokens // 10)
            r, dt = await chat(c, query="How many times does the word 'fox' appear? Just guess a number.",
                               context=filler[:15900], system=filler[15900:31800] or None, max_tokens=10)
            d = r.json()
            report(f"long prompt (~{approx_tokens} tokens of context)", None,
                   f"HTTP {r.status_code}, {dt:.1f}s, prompt_tokens={d.get('prompt_tokens')}"
                   + (f", error: {short(d['error'])}" if "error" in d else ""))

        n = 8
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[chat(c, query=f"Write two sentences about the number {i}.", max_tokens=100)
                                    for i in range(n)])
        wall = time.perf_counter() - t0
        ok = [x for x, _ in rs if x.status_code == 200]
        toks = sum(x.json().get("completion_tokens") or 0 for x in ok)
        lat = sorted(dt for _, dt in rs)
        report(f"{n} requests at once", len(ok) == n,
               f"{len(ok)}/{n} OK, wall {wall:.1f}s, ~{toks / wall:.0f} tok/s aggregate, "
               f"latency min {lat[0]:.1f}s / max {lat[-1]:.1f}s")


# ----------------------------------------------------------------------------------------------
# Part 2: the OpenAI-compatible endpoint (what OpenAI client libraries call)
# ----------------------------------------------------------------------------------------------
WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


INTENT_TOOL = {"type": "function", "function": {
    "name": "classify_intent", "description": "Record the intent of the visitor's message",
    "parameters": {"type": "object", "required": ["intent", "confidence"], "properties": {
        "intent": {"type": "string", "enum": ["pricing", "support", "careers", "other"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1}}}}}


def first_call(d):
    call = d["choices"][0]["message"]["tool_calls"][0]["function"]
    return call["name"], json.loads(call["arguments"])


async def stream_chat(c, body):
    """Returns (chunks, usage, text, seconds to first content)."""
    chunks, usage, text, ttft, t0 = 0, None, "", None, time.perf_counter()
    async with c.stream("POST", f"{V1}/chat/completions", json={**body, "stream": True}) as s:
        if s.status_code != 200:
            await s.aread()
            return 0, None, f"HTTP {s.status_code}: {s.text}", None
        async for line in s.aiter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            chunks += 1
            usage = d.get("usage") or usage
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece and ttft is None:
                    ttft = time.perf_counter() - t0
                text += piece
    return chunks, usage, text, ttft


async def part2():
    print(f"\n=== Part 2: OpenAI-compatible shape at {V1} ===")
    # OpenAI clients always send a Bearer key; no key is checked yet, so any value works
    async with httpx.AsyncClient(timeout=300, trust_env=False, headers={"Authorization": "Bearer not-needed"}) as c:
        r = await c.get(f"{V1}/models")
        if r.status_code == 404:
            report("/v1 endpoints deployed", False, "GET /v1/models is 404: the server runs an older api/app.py")
            return
        cards = r.json().get("data", [])
        model = cards[0]["id"] if cards else "?"
        report("GET /v1/models", r.status_code == 200 and bool(cards),
               f"model={model}, context_length={cards[0].get('context_length') if cards else None}")
        base = {"model": model, "temperature": 0.1, "chat_template_kwargs": {"enable_thinking": False},
                "cache_prompt": True}                   # typical of a real client: sent on every call

        # A structured call, as an agent would make: tools + tool_choice "required" (+ a llama-only field, ignored)
        r = await c.post(f"{V1}/chat/completions", json={
            **base, "max_tokens": 420, "id_slot": 0, "tools": [INTENT_TOOL], "tool_choice": "required",
            "messages": [{"role": "system", "content": "Classify the visitor's message."},
                         {"role": "user", "content": "How much does the enterprise plan cost per year?"}]})
        try:
            name, args = first_call(r.json())
            report("tool calling, tool_choice='required' (MUST HAVE)",
                   name == "classify_intent" and args.get("intent") == "pricing", f"{name}({json.dumps(args)})")
        except Exception:
            report("tool calling, tool_choice='required' (MUST HAVE)", False, f"HTTP {r.status_code}: {short(r.text, 300)}")

        r = await c.post(f"{V1}/chat/completions", json={
            **base, "max_tokens": 200, "tools": [WEATHER_TOOL], "tool_choice": "required",
            "messages": [{"role": "user", "content": "What is the weather in Paris?"}]})
        try:
            name, args = first_call(r.json())
            report("tool calling: argument extraction", "paris" in str(args.get("city", "")).lower(),
                   f"{name}({json.dumps(args)})")
            msg = r.json()["choices"][0]["message"]
            tc = msg["tool_calls"][0]
            r2 = await c.post(f"{V1}/chat/completions", json={**base, "max_tokens": 100, "tools": [WEATHER_TOOL],
                              "messages": [{"role": "user", "content": "What is the weather in Paris?"},
                                           {"role": "assistant", "content": None, "tool_calls": [tc]},
                                           {"role": "tool", "tool_call_id": tc.get("id"),
                                            "content": '{"temp_c": 18, "sky": "sunny"}'}]})
            answer = r2.json()["choices"][0]["message"].get("content") or ""
            report("tool loop: answers from the tool result", "18" in answer, short(answer))
        except Exception:
            report("tool calling: argument extraction", False, f"HTTP {r.status_code}: {short(r.text, 300)}")

        r = await c.post(f"{V1}/chat/completions", json={
            **base, "max_tokens": 100, "tools": [WEATHER_TOOL], "tool_choice": "auto",
            "messages": [{"role": "user", "content": "What is 2 + 2? Answer with the number only."}]})
        msg = r.json()["choices"][0]["message"] if r.status_code == 200 else {}
        report("tool_choice='auto' skips the tool when it isn't needed", r.status_code == 200 and not msg.get("tool_calls"),
               short(msg.get("content") or msg.get("tool_calls") or r.text))

        r = await c.post(f"{V1}/chat/completions", json={
            **base, "max_tokens": 200, "messages": [{"role": "user", "content": "Priya, 29, lives in Pune."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "person", "schema": {
                "type": "object", "required": ["name", "age", "city"], "additionalProperties": False,
                "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}}}}})
        txt = r.json()["choices"][0]["message"].get("content", "") if r.status_code == 200 else r.text
        try:
            obj = json.loads(txt)
            # the schema is what's enforced: exactly these keys, right types (wording of values may vary)
            ok = (set(obj) == {"name", "age", "city"} and obj["name"] == "Priya" and obj["age"] == 29
                  and isinstance(obj["city"], str) and "Pune" in obj["city"])
        except Exception:
            ok = False
        report("response_format json_schema", ok, short(txt))

        # A reply writer, as a chat UI would use: streamed, 800-token cap, usage at the end
        chunks, usage, text, ttft = await stream_chat(c, {
            **base, "max_tokens": 800, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "In three sentences, what is a GPU?"}]})
        report("streaming + include_usage", chunks > 3 and usage is not None,
               f"{chunks} chunks, first token {ttft or 0:.2f}s, usage={usage}, text: {short(text, 80)}")

        r = await c.post(f"{V1}/chat/completions", json={**base, "max_tokens": 10,
                         "messages": [{"role": "user", "content": "Write a long story about Rome."}]})
        d = r.json()
        report("max_tokens cap -> finish_reason 'length'", d["choices"][0]["finish_reason"] == "length",
               f"completion_tokens={d['usage']['completion_tokens']}")

        msgs = [{"role": "system", "content": "You are a support assistant for Acme. " * 60},
                {"role": "user", "content": "Say OK."}]
        cached = []
        for _ in range(2):
            d = (await c.post(f"{V1}/chat/completions", json={**base, "max_tokens": 5, "messages": msgs})).json()
            cached.append(((d.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens",
                          (d.get("timings") or {}).get("cache_n")))
        report("prompt cache (same prompt twice)", None, f"cached tokens on call 1 / call 2: {cached}")

        r = await c.post(f"{V1}/chat/completions", json={**base, "model": "Qwen3.5-4B-Q4_K_M",
                         "messages": [{"role": "user", "content": "Hi"}]})
        e = r.json().get("error") or {}
        report("wrong model name -> 404 model_not_found", r.status_code == 404 and e.get("code") == "model_not_found",
               short(e.get("message")))

        r = await c.post(f"{V1}/chat/completions", json={**base,
                         "messages": [{"role": "user", "content": "The quick brown fox. " * 3000}]})
        e = r.json().get("error") or {}
        report("prompt over the context -> 400 with a code", r.status_code == 400 and bool(e.get("code")),
               f"code={e.get('code')}: {short(e.get('message'))}")

        n = 8
        t0 = time.perf_counter()
        rs = await asyncio.gather(*[stream_chat(c, {**base, "max_tokens": 100, "messages": [
            {"role": "user", "content": f"Write two sentences about the number {i}."}]}) for i in range(n)])
        wall = time.perf_counter() - t0
        ttfts = sorted(x[3] for x in rs if x[3] is not None)
        report(f"{n} streams at once", len(ttfts) == n,
               f"{len(ttfts)}/{n} OK, wall {wall:.1f}s, first token min {ttfts[0] if ttfts else 0:.2f}s / "
               f"max {ttfts[-1] if ttfts else 0:.2f}s")


async def main():
    if not API:
        sys.exit("QWEN_API_URL is not set. Put it in .env in the repo root.")
    await part1()
    await part2()
    print("\n=== Summary ===")
    for name, mark, _ in results:
        print(f"  {mark}  {name}")


if __name__ == "__main__":
    asyncio.run(main())

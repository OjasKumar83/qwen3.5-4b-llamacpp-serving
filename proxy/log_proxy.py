#!/usr/bin/env python3
"""Logging reverse proxy for llama-server.

Apps talk to this proxy (PORT, default 8080). It forwards every request unchanged to
llama-server (LLAMA_PORT, default 8081, localhost only) and streams the answer back.
For each request it writes one entry to two daily files:

    logs/YYYY-MM-DD.log   one simple line per request, easy to read and follow live (tail -F logs/latest.log)
    logs/YYYY-MM-DD.csv   the same data in columns, for sorting/filtering in Excel or pandas

Each entry: date, time, OK/FAIL, type, HTTP status, latency, request id, first N chars of the
input and of the response, client IP, tokens in/out, tokens/sec, time to first token, and a note.

Health: /health is checked every HEALTH_CHECK_INTERVAL_MIN minutes. A HEALTH row is written
every HEALTH_REPORT_INTERVAL_MIN minutes (with a real test generation, GPU stats and a summary
of the period), and immediately whenever the server goes down or comes back.

Settings come from environment variables (config.env, loaded by scripts/start_proxy.sh).
"""
import asyncio
import csv
import json
import os
import re
import signal
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from aiohttp import ClientError, ClientSession, ClientTimeout, web


def env(name, default):
    return os.environ.get(name, default) or default


LISTEN_HOST = env("HOST", "127.0.0.1")
LISTEN_PORT = int(env("PORT", "8080"))
UPSTREAM = f"http://127.0.0.1:{env('LLAMA_PORT', '8081')}"
API_KEY = os.environ.get("API_KEY", "")
MODEL_ALIAS = env("MODEL_ALIAS", "model")
PARALLEL = env("PARALLEL", "?")
GPU_ID = env("GPU_ID", "0")
LOG_DIR = Path(env("LOG_DIR", "logs"))
TEXT_CHARS = int(env("LOG_TEXT_CHARS", "50"))
RETENTION_DAYS = int(env("LOG_RETENTION_DAYS", "30"))
CHECK_EVERY_S = float(env("HEALTH_CHECK_INTERVAL_MIN", "5")) * 60
REPORT_EVERY_S = float(env("HEALTH_REPORT_INTERVAL_MIN", "60")) * 60
GENERATE_TEST = env("HEALTH_GENERATE_TEST", "1") == "1"

HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
               "transfer-encoding", "upgrade", "host", "content-length", "content-encoding"}
MAX_KEEP_CHARS = 400   # we only need the first TEXT_CHARS of a response; don't hold whole answers in memory


def clip(value, n=TEXT_CHARS):
    """One line, no table separators, at most n chars (+ '...')."""
    if value is None:
        return ""
    s = re.sub(r"\s+", " ", str(value)).strip().replace("|", "/")
    return s if len(s) <= n else s[:n] + "..."


def fmt_num(v, digits=0):
    if v is None or v == "":
        return ""
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return str(v)


# ----------------------------------------------------------------------------------------------
# Daily log (.log lines for people, .csv columns for sorting)
# ----------------------------------------------------------------------------------------------
class TableLog:
    COLS = [("DATE", 10), ("TIME", 8), ("ID", 6), ("TYPE", 6), ("STATUS", 6), ("LAT_MS", 7),
            ("TTFT_MS", 7), ("IN_TOK", 6), ("OUT_TOK", 7), ("TOK/S", 6), ("CLIENT", 15),
            ("INPUT", TEXT_CHARS + 3), ("RESPONSE", TEXT_CHARS + 3), ("NOTE", 0)]

    def __init__(self, log_dir, retention_days):
        self.dir = log_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.day = None
        self.txt = self.csv = self.csvw = None

    @staticmethod
    def _line(now, f):
        """One easy-to-read line per request, e.g.
        2026-12-08 12:31:58  OK    CHAT   200   337ms  ed7cd3  Q: What is the refund period?  =>  A: The refund...  (10.0.0.12, 47->26 tok, 62.1 tok/s)
        """
        status = f.get("status", "")
        ok = isinstance(status, int) and 0 < status < 400
        lat = f"{fmt_num(f.get('lat_ms'))}ms" if f.get("lat_ms") is not None else ""
        line = f"{now:%Y-%m-%d %H:%M:%S}  {'OK' if ok else 'FAIL':<4}  {f.get('type', ''):<6} {status!s:>3}  {lat:>7}  {f.get('id', ''):<6}"
        if f.get("type") == "HEALTH":
            line += f"  {f.get('note', '')}"
            if f.get("response"):
                line += f"  reply: {clip(f['response'])}"
            return line
        if f.get("input") or f.get("response"):
            line += f"  Q: {clip(f.get('input')) or '-'}  =>  A: {clip(f.get('response')) or '-'}"
        details = [f.get("client", "")]
        if f.get("out_tok") not in (None, ""):
            details.append(f"{f.get('in_tok', '?')}->{f['out_tok']} tok")
        if f.get("tok_s") not in (None, ""):
            details.append(f"{fmt_num(f['tok_s'], 1)} tok/s")
        if f.get("ttft_ms") is not None:
            details.append(f"first token {fmt_num(f['ttft_ms'])}ms")
        details.append(f.get("note", ""))
        return line + "  (" + ", ".join(d for d in details if d) + ")"

    def _emit(self, lines):
        for line in lines:
            self.txt.write(line + "\n")
            print(line, flush=True)          # also goes to journalctl -u llama-proxy

    def _open_day(self, now):
        day = now.strftime("%Y-%m-%d")
        if day == self.day:
            return
        for f in (self.txt, self.csv):
            if f:
                f.close()
        self.day = day
        txt_path, csv_path = self.dir / f"{day}.log", self.dir / f"{day}.csv"
        new_txt, new_csv = not txt_path.exists(), not csv_path.exists()
        self.txt = open(txt_path, "a", buffering=1, encoding="utf-8")
        self.csv = open(csv_path, "a", newline="", encoding="utf-8")
        self.csvw = csv.writer(self.csv)
        if new_txt:
            bar = "=" * 80
            tz = now.astimezone().strftime("%Z, UTC%z")
            self._emit([bar, f"  {day}  {now:%A}   |   llama.cpp request log   |   server time {tz}", bar])
        if new_csv:
            self.csvw.writerow([n for n, _ in self.COLS])
            self.csv.flush()
        for link_name, target in (("latest.log", txt_path.name), ("latest.csv", csv_path.name)):
            link = self.dir / link_name
            try:
                if link.is_symlink() or link.exists():
                    link.unlink()
                link.symlink_to(target)
            except OSError:
                pass
        cutoff = (now - timedelta(days=self.retention_days)).strftime("%Y-%m-%d")
        for p in self.dir.glob("????-??-??.*"):
            if p.stem < cutoff:
                p.unlink(missing_ok=True)

    def row(self, **f):
        now = datetime.now()
        self._open_day(now)
        values = [now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S"), f.get("id", ""), f.get("type", ""),
                  f.get("status", ""), fmt_num(f.get("lat_ms")), fmt_num(f.get("ttft_ms")),
                  f.get("in_tok", ""), f.get("out_tok", ""), fmt_num(f.get("tok_s"), 1), f.get("client", ""),
                  clip(f.get("input")), clip(f.get("response")), f.get("note", "")]
        self._emit([self._line(now, f)])
        self.csvw.writerow(values)
        self.csv.flush()

    def banner(self, text):
        now = datetime.now()
        self._open_day(now)
        self._emit(["", f"{now:%Y-%m-%d %H:%M:%S}  ----  {text}"])


# ----------------------------------------------------------------------------------------------
# Request / response parsing
# ----------------------------------------------------------------------------------------------
def request_type(path):
    p = path.rstrip("/")
    if p.endswith("chat/completions"):
        return "CHAT"
    if p.endswith("completions") or p.endswith("/completion"):
        return "COMPL"
    if "embedding" in p:
        return "EMBED"
    if p.endswith("rerank") or p.endswith("reranking"):
        return "RERANK"
    return "OTHER"


def extract_input(req):
    """Last user message (chat) or the prompt/input field (completion, embedding)."""
    if not isinstance(req, dict):
        return ""
    msgs = req.get("messages")
    if isinstance(msgs, list) and msgs:
        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"] or msgs
        content = users[-1].get("content") if isinstance(users[-1], dict) else users[-1]
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content
    for key in ("prompt", "input", "query", "content"):
        v = req.get(key)
        if isinstance(v, list):
            v = f"[{len(v)} items] {v[0] if v else ''}"
        if v:
            return v
    return ""


def error_message(obj):
    err = obj.get("error") if isinstance(obj, dict) else None
    if isinstance(err, dict):
        return err.get("message") or json.dumps(err)
    return str(err) if err else ""


def extract_response(obj):
    """Text of a non-streamed response (chat, completion, native /completion, embeddings)."""
    if not isinstance(obj, dict):
        return ""
    if obj.get("error"):
        return "ERROR: " + error_message(obj)
    choices = obj.get("choices") or []
    if choices:
        c = choices[0]
        msg = c.get("message") or {}
        text = msg.get("content") or c.get("text") or ""
        if not text and msg.get("tool_calls"):
            calls = [tc.get("function") or {} for tc in msg["tool_calls"] if isinstance(tc, dict)]
            text = "[tool] " + ", ".join(f"{f.get('name', '?')}({f.get('arguments', '')})" for f in calls)
        if not text and msg.get("reasoning_content"):
            text = "[thinking] " + msg["reasoning_content"]
        return text
    if isinstance(obj.get("data"), list):                     # embeddings
        d = obj["data"]
        dim = len(d[0].get("embedding", [])) if d and isinstance(d[0], dict) else 0
        return f"[{len(d)} embeddings, dim {dim}]"
    return obj.get("content", "")


def token_stats(usage, timings):
    usage, timings = usage or {}, timings or {}
    in_tok = usage.get("prompt_tokens") or timings.get("prompt_n") or ""
    out_tok = usage.get("completion_tokens") or timings.get("predicted_n") or ""
    tok_s = timings.get("predicted_per_second") or ""
    return in_tok, out_tok, tok_s


class StreamCollector:
    """Reads server-sent events as they pass through, keeping only what the log needs."""

    def __init__(self, t0):
        self.t0, self.buf = t0, b""
        self.text, self.reasoning, self.tools = "", "", ""
        self.ttft_ms = None
        self.usage = self.timings = None
        self.error = ""

    def feed(self, chunk):
        self.buf += chunk
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                continue
            try:
                self._consume(json.loads(data))
            except (ValueError, AttributeError):
                pass

    def _consume(self, obj):
        if obj.get("error"):
            self.error = error_message(obj)
        self.usage = obj.get("usage") or self.usage
        self.timings = obj.get("timings") or self.timings
        pieces = []
        for ch in obj.get("choices") or []:
            delta = ch.get("delta") or {}
            pieces.append((delta.get("content") or ch.get("text") or "", delta.get("reasoning_content") or ""))
            for tc in delta.get("tool_calls") or []:          # streamed tool calls arrive in pieces
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                if self.ttft_ms is None:
                    self.ttft_ms = (time.perf_counter() - self.t0) * 1000
                if len(self.tools) < MAX_KEEP_CHARS:
                    if fn.get("name"):
                        self.tools += ("), " if self.tools else "") + fn["name"] + "("
                    self.tools += fn.get("arguments") or ""
        if "content" in obj and not obj.get("choices"):          # native /completion stream
            pieces.append((obj.get("content") or "", ""))
        for content, reasoning in pieces:
            if (content or reasoning) and self.ttft_ms is None:
                self.ttft_ms = (time.perf_counter() - self.t0) * 1000
            if content and len(self.text) < MAX_KEEP_CHARS:
                self.text += content
            if reasoning and len(self.reasoning) < MAX_KEEP_CHARS:
                self.reasoning += reasoning

    def response_text(self):
        if self.error:
            return "ERROR: " + self.error
        if self.text.strip():
            return self.text
        if self.tools:
            return "[tool] " + self.tools + ")"
        return ("[thinking] " + self.reasoning) if self.reasoning else ""


# ----------------------------------------------------------------------------------------------
# Proxy + health monitor
# ----------------------------------------------------------------------------------------------
class Proxy:
    def __init__(self):
        self.log = TableLog(LOG_DIR, RETENTION_DAYS)
        self.session = None
        self.up = None
        self.last_report = 0.0
        self.period = {"req": 0, "err": 0, "out_tok": 0}

    def auth_headers(self):
        return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}

    def record(self, status, out_tok, **fields):
        self.period["req"] += 1
        if not isinstance(status, int) or status >= 400:
            self.period["err"] += 1
        if isinstance(out_tok, int):
            self.period["out_tok"] += out_tok
        self.log.row(status=status, out_tok=out_tok, **fields)

    async def handle(self, request):
        rid = request.headers.get("X-Request-ID", "")        # set by api/app.py so both use the same ID
        if not re.fullmatch(r"[0-9a-f]{6}", rid):
            rid = uuid.uuid4().hex[:6]
        t0 = time.perf_counter()
        body = await request.read()
        try:
            req = json.loads(body) if body else None
        except ValueError:
            req = None
        rtype = request_type(request.path)
        client = request.headers.get("X-Forwarded-For", request.remote or "")
        quiet = request.method in ("GET", "HEAD", "OPTIONS")     # polling (health, metrics, models): log only failures
        note = f"{request.method} {request.path}"
        if isinstance(req, dict) and req.get("stream"):
            note += " stream"

        fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        status, response_text, ttft_ms, in_tok, out_tok, tok_s = 0, "", None, "", "", ""
        resp = None
        try:
            async with self.session.request(request.method, UPSTREAM + request.rel_url.path_qs,
                                            headers=fwd_headers, data=body or None) as up:
                status = up.status
                out_headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS}
                out_headers["X-Request-ID"] = rid
                if "text/event-stream" in up.headers.get("Content-Type", ""):
                    resp = web.StreamResponse(status=up.status, headers=out_headers)
                    await resp.prepare(request)
                    sse = StreamCollector(t0)
                    try:
                        async for chunk in up.content.iter_any():
                            sse.feed(chunk)
                            await resp.write(chunk)
                        await resp.write_eof()
                    except ConnectionResetError:
                        status, note = 499, note + " | client disconnected mid-answer"
                    response_text, ttft_ms = sse.response_text(), sse.ttft_ms
                    in_tok, out_tok, tok_s = token_stats(sse.usage, sse.timings)
                else:
                    data = await up.read()
                    resp = web.Response(status=up.status, body=data, headers=out_headers)
                    try:
                        obj = json.loads(data) if data else {}
                    except ValueError:
                        obj = {}
                    response_text = extract_response(obj) if obj else data[:200].decode("utf-8", "replace")
                    if isinstance(obj, dict):
                        in_tok, out_tok, tok_s = token_stats(obj.get("usage"), obj.get("timings"))
        except (ClientError, asyncio.TimeoutError, OSError) as e:
            status = 502
            response_text = f"ERROR: llama-server unreachable ({type(e).__name__})"
            note += f" | {type(e).__name__}: {e}"[:200]
            if resp is None or not resp.prepared:
                resp = web.json_response({"error": {"message": "llama-server is not reachable", "code": 502}},
                                         status=502, headers={"X-Request-ID": rid})
        finally:
            if not (quiet and isinstance(status, int) and status < 400):
                self.record(status, out_tok, id=rid, type=rtype, lat_ms=(time.perf_counter() - t0) * 1000,
                            ttft_ms=ttft_ms, in_tok=in_tok, tok_s=tok_s, client=client,
                            input=extract_input(req), response=response_text, note=note)
        return resp

    # ---- health ----
    async def check_health(self):
        t = time.perf_counter()
        try:
            async with self.session.get(f"{UPSTREAM}/health", timeout=ClientTimeout(total=10)) as r:
                return r.status, (time.perf_counter() - t) * 1000, (await r.text())[:200]
        except Exception as e:  # noqa: BLE001 - any failure means "down"
            return 0, (time.perf_counter() - t) * 1000, f"unreachable: {type(e).__name__}: {e}"[:200]

    async def generate_test(self):
        prompt = "Reply with just the word OK."
        payload = {"model": MODEL_ALIAS, "messages": [{"role": "user", "content": prompt}],
                   "max_tokens": 16, "temperature": 0,
                   "chat_template_kwargs": {"enable_thinking": False}}
        t = time.perf_counter()
        try:
            async with self.session.post(f"{UPSTREAM}/v1/chat/completions", json=payload,
                                         headers=self.auth_headers(), timeout=ClientTimeout(total=60)) as r:
                obj = await r.json(content_type=None)
                in_tok, out_tok, tok_s = token_stats(obj.get("usage"), obj.get("timings"))
                return dict(status=r.status, lat_ms=(time.perf_counter() - t) * 1000, input=prompt,
                            response=extract_response(obj), in_tok=in_tok, out_tok=out_tok, tok_s=tok_s)
        except Exception as e:  # noqa: BLE001
            return dict(status=0, lat_ms=(time.perf_counter() - t) * 1000, input=prompt,
                        response=f"ERROR: test generation failed ({type(e).__name__}: {e})")

    async def gpu_stats(self):
        try:
            p = await asyncio.create_subprocess_exec(
                "nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits", "-i", GPU_ID,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            out, _ = await asyncio.wait_for(p.communicate(), 10)
            used, total, util, temp = [x.strip() for x in out.decode().split(",")]
            return f"gpu {used}/{total}MiB util {util}% {temp}C"
        except Exception:  # noqa: BLE001
            return "gpu n/a"

    async def slot_stats(self):
        try:
            async with self.session.get(f"{UPSTREAM}/metrics", headers=self.auth_headers(),
                                        timeout=ClientTimeout(total=10)) as r:
                text = await r.text()
            busy = re.search(r"^llamacpp:requests_processing\s+([\d.]+)", text, re.M)
            queued = re.search(r"^llamacpp:requests_deferred\s+([\d.]+)", text, re.M)
            return f"busy {int(float(busy[1])) if busy else '?'}/{PARALLEL} queued {int(float(queued[1])) if queued else '?'}"
        except Exception:  # noqa: BLE001
            return "slots n/a"

    async def health_loop(self):
        await asyncio.sleep(min(20, CHECK_EVERY_S))   # give llama-server time to load the model at boot
        while True:
            status, lat_ms, body = await self.check_health()
            up = status == 200
            changed = self.up is not None and up != self.up
            due = time.monotonic() - self.last_report >= REPORT_EVERY_S
            if changed or due:
                await self.report(status, lat_ms, body, up, changed, due)
            self.up = up
            await asyncio.sleep(CHECK_EVERY_S)

    async def report(self, status, lat_ms, body, up, changed, due):
        state = "UP" if up else "DOWN"
        if changed:
            state = "RECOVERED" if up else "WENT DOWN"
        fields = dict(id="health", type="HEALTH", status=status, lat_ms=lat_ms, input="GET /health",
                      response="" if up else body)       # when down, the error text is the useful part
        parts = [state, f"health {lat_ms:.0f} ms"]
        if up and due and GENERATE_TEST:
            g = await self.generate_test()
            fields.update(g)
            parts.append(f"test generation HTTP {g['status']}")
        parts += [await self.gpu_stats(), await self.slot_stats()]
        if due:
            label = f"last {REPORT_EVERY_S / 60:g} min" if self.last_report else "since start"
            p = self.period
            parts.append(f"{label}: {p['req']} requests, {p['err']} errors, {p['out_tok']} tokens out")
            self.period = {"req": 0, "err": 0, "out_tok": 0}
            self.last_report = time.monotonic()
        self.log.row(note=" | ".join(parts), **fields)

    # ---- lifecycle ----
    async def run(self):
        self.session = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10, sock_read=900))
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_route("*", "/{tail:.*}", self.handle)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, LISTEN_HOST, LISTEN_PORT).start()
        self.log.banner(f"proxy started: apps -> http://{LISTEN_HOST}:{LISTEN_PORT}  ->  llama-server {UPSTREAM}"
                        f"  (health check every {CHECK_EVERY_S / 60:g} min, report every {REPORT_EVERY_S / 60:g} min)")
        health = asyncio.create_task(self.health_loop())

        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop.set)
            except NotImplementedError:          # Windows (local testing only)
                pass
        await stop.wait()

        health.cancel()
        self.log.banner("proxy stopped")
        await runner.cleanup()
        await self.session.close()


if __name__ == "__main__":
    asyncio.run(Proxy().run())

"""Client-facing REST API for the Qwen3.5-4B model (FastAPI).

    client --POST /chat--> this API (:API_PORT) --> logging proxy (:PORT) --> llama-server --> GPU

Endpoints
    POST /v1/chat/completions   OpenAI-compatible chat completions: messages, tools, streaming, JSON output.
                                Works with any OpenAI client library (set base_url to http://<host>:8000/v1).
    GET  /v1/models             the model name to send, and its context size
    POST /chat                  simple shape: send a question, get the answer back as JSON
    GET  /health                200 when the model can answer, 503 when it can't (for load balancers / monitoring)
    GET  /docs                  interactive API docs (try requests from the browser)

The /v1 endpoint accepts only the fields listed in ChatCompletionRequest and drops every other field,
so llama-server's own options (id_slot, n_predict, ...) can't be set by clients.

Every call goes through the logging proxy, so it appears in logs/YYYY-MM-DD.log with the same
request ID that this API returns in the response body and in the X-Request-ID header.

Settings come from environment variables (config.env, loaded by scripts/start_api.sh).
"""
import asyncio
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional, Union

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.background import BackgroundTask
from starlette.exceptions import HTTPException as StarletteHTTPException


def env(name, default):
    return os.environ.get(name, default) or default


UPSTREAM = f"http://127.0.0.1:{env('PORT', '8080')}"        # the logging proxy
UPSTREAM_KEY = os.environ.get("API_KEY", "")                # llama-server key, if one is set
MODEL = env("MODEL_ALIAS", "qwen3.5-4b")
MAX_INFLIGHT = int(env("API_MAX_INFLIGHT", "64"))
REQUEST_TIMEOUT_S = float(env("API_REQUEST_TIMEOUT_S", "300"))
MAX_INPUT_CHARS = int(env("API_MAX_INPUT_CHARS", "16000"))
MAX_PROMPT_CHARS = int(env("API_MAX_PROMPT_CHARS", "64000"))   # /v1: all messages together
CTX_PER_SLOT = int(env("CTX_PER_SLOT", "8192"))                # context tokens per request (prompt + answer)
STARTED = int(time.time())
CORS_ORIGINS = [o.strip() for o in env("API_CORS_ORIGINS", "*").split(",") if o.strip()]
DEFAULT_SYSTEM = "You are a helpful assistant."

log = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)     # one line per request from us is enough


# ----------------------------------------------------------------------------------------------
# Request / response shapes (shown at /docs)
# ----------------------------------------------------------------------------------------------
class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_INPUT_CHARS)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_INPUT_CHARS, description="The user's question.")
    context: Optional[str] = Field(None, max_length=MAX_INPUT_CHARS,
                                   description="Optional RAG context (retrieved documents). The model answers using it.")
    system: Optional[str] = Field(None, max_length=MAX_INPUT_CHARS, description="Optional system prompt.")
    history: List[Message] = Field(default_factory=list, max_length=50,
                                   description="Optional earlier turns, oldest first.")
    max_tokens: Optional[int] = Field(None, ge=1, description="Optional cap on the answer length, in tokens, set by the "
                                      "caller. Leave it out for no cap: the model stops when its answer is complete.")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    thinking: bool = Field(False, description="Qwen reasoning mode. Slower; the reasoning also counts toward max_tokens.")

    model_config = {"json_schema_extra": {"examples": [
        {"query": "What is the refund period?", "context": "Refunds are accepted within 30 days of purchase."}]}}


class ChatResponse(BaseModel):
    id: str
    response: str
    model: str
    finish_reason: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    latency_ms: int


# ---- OpenAI-compatible shapes (POST /v1/chat/completions). Unknown fields are dropped. ----
class TextPart(BaseModel):
    type: Literal["text"]                    # text only: this deployment has no image input
    text: str


class ToolCallFunction(BaseModel):
    name: str
    arguments: str                           # JSON text, as the model produced it


class ToolCall(BaseModel):
    id: Optional[str] = None
    type: Literal["function"] = "function"
    function: ToolCallFunction


class OAIMessage(BaseModel):
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Union[str, List[TextPart], None] = None
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None     # assistant turns that called a tool
    tool_call_id: Optional[str] = None              # tool turns: which call this result answers

    @field_validator("content", mode="before")
    @classmethod
    def text_only(cls, v):
        if isinstance(v, list) and any(not isinstance(p, dict) or p.get("type") != "text" for p in v):
            raise ValueError("only text content parts are supported (no images, audio or files)")
        return v


class FunctionDef(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    description: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None     # JSON schema of the arguments


class Tool(BaseModel):
    type: Literal["function"]
    function: FunctionDef


class NamedFunction(BaseModel):
    name: str


class NamedToolChoice(BaseModel):
    type: Literal["function"]
    function: NamedFunction


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: Optional[Dict[str, Any]] = None    # {"name": ..., "schema": {...}} for type json_schema


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatTemplateKwargs(BaseModel):
    enable_thinking: bool = False                   # Qwen reasoning mode; other keys are dropped


class ChatCompletionRequest(BaseModel):
    model: str = Field(description="Must be the name from GET /v1/models.")
    messages: List[OAIMessage] = Field(min_length=1, max_length=200)
    temperature: Optional[float] = Field(None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(None, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(None, ge=0, description="Extension (not in OpenAI's API).")
    min_p: Optional[float] = Field(None, ge=0.0, le=1.0, description="Extension (not in OpenAI's API).")
    max_tokens: Optional[int] = Field(None, ge=1)
    max_completion_tokens: Optional[int] = Field(None, ge=1, description="Same as max_tokens.")
    stop: Union[str, List[str], None] = None
    seed: Optional[int] = None
    presence_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    frequency_penalty: Optional[float] = Field(None, ge=-2.0, le=2.0)
    n: Optional[int] = Field(None, ge=1, le=1, description="Only 1 is supported.")
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    tools: Optional[List[Tool]] = Field(None, max_length=64)
    tool_choice: Union[Literal["none", "auto", "required"], NamedToolChoice, None] = None
    parallel_tool_calls: Optional[bool] = None
    response_format: Optional[ResponseFormat] = None
    chat_template_kwargs: Optional[ChatTemplateKwargs] = Field(
        None, description='Extension. {"enable_thinking": true} turns on Qwen reasoning (default off).')

    @model_validator(mode="after")
    def check_sizes(self):
        if isinstance(self.stop, list) and len(self.stop) > 4:
            raise ValueError("stop: at most 4 sequences")
        total = 0
        for m in self.messages:
            if isinstance(m.content, str):
                total += len(m.content)
            elif m.content:
                total += sum(len(p.text) for p in m.content)
        if total > MAX_PROMPT_CHARS:
            raise ValueError(f"messages: {total} characters in total, the limit is {MAX_PROMPT_CHARS}")
        return self

    model_config = {"json_schema_extra": {"examples": [{
        "model": "qwen3.5-4b",
        "messages": [{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": "What is the refund period?"}],
        "temperature": 0.1}]}}


# ----------------------------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app):
    headers = {"Authorization": f"Bearer {UPSTREAM_KEY}"} if UPSTREAM_KEY else {}
    app.state.http = httpx.AsyncClient(
        base_url=UPSTREAM, headers=headers, trust_env=False,
        timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=5.0),
        limits=httpx.Limits(max_connections=MAX_INFLIGHT + 8, max_keepalive_connections=32))
    app.state.inflight = 0
    log.info("API ready: upstream %s, model %s, max in-flight %d", UPSTREAM, MODEL, MAX_INFLIGHT)
    yield
    await app.state.http.aclose()


app = FastAPI(title="Qwen3.5-4B API", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST", "OPTIONS"],
                   allow_headers=["*"], expose_headers=["X-Request-ID"])


def error(status, message, rid, headers=None):
    h = {"X-Request-ID": rid, **(headers or {})}
    return JSONResponse({"id": rid, "error": message}, status_code=status, headers=h)


def oai_error(status, message, rid, headers=None, code=None, err_type=None):
    """OpenAI's error shape, so OpenAI client libraries raise the right exception with this message."""
    if err_type is None:
        err_type = "invalid_request_error" if status < 500 else "server_error"
    h = {"X-Request-ID": rid, **(headers or {})}
    return JSONResponse({"error": {"message": message, "type": err_type, "param": None, "code": code}},
                        status_code=status, headers=h)


def is_v1(request: Request):
    return request.url.path.startswith("/v1/")


# Errors on /chat and /health: {"id": "...", "error": "..."}. Errors on /v1/...: OpenAI's {"error": {...}}.
@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    rid = uuid.uuid4().hex[:6]
    problems = []
    for e in exc.errors():
        if e.get("type") == "json_invalid":
            problems.append("the body is not valid JSON")
            continue
        where = ".".join(str(x) for x in e.get("loc", ()) if x != "body") or "body"
        msg = str(e.get("msg", "invalid")).removeprefix("Value error, ")
        problems.append(msg if msg.split(":")[0] in ("messages", "stop") else f"{where}: {msg}")
    message = "Invalid request. " + "; ".join(problems)
    if is_v1(request):                       # OpenAI answers bad parameters with 400, not 422
        log.info("%s 400 %s", rid, message[:300])
        return oai_error(400, message, rid)
    log.info("%s 422 %s", rid, message[:300])
    return error(422, message, rid)


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    rid, headers = uuid.uuid4().hex[:6], getattr(exc, "headers", None)
    if is_v1(request):
        return oai_error(exc.status_code, str(exc.detail), rid, headers)
    return error(exc.status_code, str(exc.detail), rid, headers)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    rid = getattr(request.state, "rid", "-")
    log.exception("%s unhandled error", rid)
    if is_v1(request):
        return oai_error(500, "Internal error. Quote the X-Request-ID header when reporting it.", rid)
    return error(500, "Internal error. Quote this id when reporting it.", rid)


def build_messages(req: ChatRequest):
    system = req.system or DEFAULT_SYSTEM
    if req.context:
        system += ("\n\nAnswer using the context below. If the answer is not in the context, say so.\n\n"
                   f"Context:\n{req.context}")
    return ([{"role": "system", "content": system}]
            + [m.model_dump() for m in req.history]
            + [{"role": "user", "content": req.query}])


def upstream_message(r: httpx.Response):
    try:
        e = r.json().get("error")
        return e.get("message") if isinstance(e, dict) else str(e or r.text)
    except Exception:
        return r.text[:300]


def upstream_error_type(r: httpx.Response):
    """llama-server's error type, e.g. 'exceed_context_size_error', for the client's error code."""
    try:
        e = r.json().get("error")
        return e.get("type") if isinstance(e, dict) else None
    except Exception:
        return None


THINK_TAGS = re.compile(r"<think>.*?</think>\s*", re.S)
CONNECTION_ERRORS = (httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError)


async def post_upstream(payload, headers, stream=False):
    """POST a chat completion to the model. Retries once on a broken connection (e.g. the proxy just restarted).
    With stream=True the caller must close the returned response."""
    for attempt in (1, 2):
        try:
            req = app.state.http.build_request("POST", "/v1/chat/completions", json=payload, headers=headers)
            return await app.state.http.send(req, stream=stream)
        except CONNECTION_ERRORS:
            if attempt == 2:
                raise
            await asyncio.sleep(1)


# ----------------------------------------------------------------------------------------------
# Endpoints
# ----------------------------------------------------------------------------------------------
@app.post("/chat", response_model=ChatResponse,
          responses={400: {"description": "Bad input (e.g. prompt too long for the context)"},
                     503: {"description": "Busy or model not available; retry later"},
                     504: {"description": "Model took too long"}})
async def chat(req: ChatRequest, request: Request):
    rid = uuid.uuid4().hex[:6]
    request.state.rid = rid
    t0 = time.perf_counter()
    client_ip = request.client.host if request.client else ""

    if app.state.inflight >= MAX_INFLIGHT:                 # shed load instead of queueing forever
        log.warning("%s 503 busy (%d in flight) client=%s", rid, app.state.inflight, client_ip)
        return error(503, "Server is busy. Retry in a few seconds.", rid, {"Retry-After": "5"})

    payload = {"model": MODEL, "messages": build_messages(req),
               "temperature": req.temperature, "stream": False,
               "chat_template_kwargs": {"enable_thinking": req.thinking}}
    if req.max_tokens is not None:                          # only the caller sets a cap; none by default
        payload["max_tokens"] = req.max_tokens
    headers = {"X-Request-ID": rid, "X-Forwarded-For": client_ip}

    app.state.inflight += 1
    try:
        r = await post_upstream(payload, headers)
    except CONNECTION_ERRORS:
        return finish(rid, t0, client_ip, error(503, "Model service is not reachable. Retry later.", rid))
    except httpx.TimeoutException:
        return finish(rid, t0, client_ip, error(504, f"No answer within {REQUEST_TIMEOUT_S:g} s.", rid))
    except httpx.HTTPError as e:
        return finish(rid, t0, client_ip, error(502, f"Upstream error: {type(e).__name__}", rid))
    finally:
        app.state.inflight -= 1

    if r.status_code != 200:
        msg = upstream_message(r)
        if r.status_code in (502, 503):                     # llama-server down or still loading the model
            return finish(rid, t0, client_ip, error(503, f"Model not available: {msg}", rid, {"Retry-After": "10"}))
        if 400 <= r.status_code < 500:
            return finish(rid, t0, client_ip, error(400, msg, rid))
        return finish(rid, t0, client_ip, error(502, f"Model error ({r.status_code}): {msg}", rid))

    try:
        data = r.json()
        choice = data["choices"][0]
        text = THINK_TAGS.sub("", choice["message"].get("content") or "").strip()
        usage = data.get("usage") or {}
    except Exception:
        return finish(rid, t0, client_ip, error(502, "Unexpected reply from the model server.", rid))

    body = ChatResponse(id=rid, response=text, model=MODEL, finish_reason=choice.get("finish_reason"),
                        prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                        latency_ms=int((time.perf_counter() - t0) * 1000))
    return finish(rid, t0, client_ip, JSONResponse(body.model_dump(), headers={"X-Request-ID": rid}))


def finish(rid, t0, client_ip, response):
    log.info("%s %d %dms client=%s", rid, response.status_code, (time.perf_counter() - t0) * 1000, client_ip)
    return response


# ---- OpenAI-compatible endpoints ----
def upstream_payload(req: ChatCompletionRequest):
    """What llama-server gets: only the fields we accept, our model name, thinking off unless asked for."""
    p = req.model_dump(exclude_none=True,
                       exclude={"model", "messages", "n", "max_completion_tokens", "chat_template_kwargs"})
    messages = []
    for m in req.messages:
        d = m.model_dump(exclude_none=True)
        if d["role"] == "developer":         # newer OpenAI clients send "developer"; Qwen's template knows "system"
            d["role"] = "system"
        d.setdefault("content", "")          # e.g. an assistant turn that only called a tool
        messages.append(d)
    p["model"], p["messages"] = MODEL, messages
    if req.max_tokens is None and req.max_completion_tokens is not None:
        p["max_tokens"] = req.max_completion_tokens
    thinking = req.chat_template_kwargs.enable_thinking if req.chat_template_kwargs else False
    p["chat_template_kwargs"] = {"enable_thinking": thinking}
    if not req.stream:
        p.pop("stream_options", None)
    return p


def upstream_failure(r: httpx.Response, rid):
    msg = upstream_message(r)
    if r.status_code in (502, 503):                         # llama-server down or still loading the model
        return oai_error(503, f"Model not available: {msg}", rid, {"Retry-After": "10"})
    if 400 <= r.status_code < 500:                          # e.g. prompt longer than the context
        return oai_error(400, msg, rid, code=upstream_error_type(r))
    return oai_error(502, f"Model error ({r.status_code}): {msg}", rid)


@app.post("/v1/chat/completions",
          responses={400: {"description": "Bad input (e.g. prompt too long for the context, unknown parameter value)"},
                     404: {"description": "Unknown model name (see GET /v1/models)"},
                     503: {"description": "Busy or model not available; retry later"},
                     504: {"description": "Model took too long"}})
async def chat_completions(req: ChatCompletionRequest, request: Request):
    """OpenAI-compatible chat completions. Streams server-sent events when `stream` is true."""
    rid = uuid.uuid4().hex[:6]
    request.state.rid = rid
    t0 = time.perf_counter()
    client_ip = request.client.host if request.client else ""

    if req.model != MODEL:
        return finish(rid, t0, client_ip, oai_error(
            404, f"The model '{req.model}' does not exist. Use '{MODEL}' (see GET /v1/models).", rid,
            code="model_not_found"))
    if app.state.inflight >= MAX_INFLIGHT:
        log.warning("%s 503 busy (%d in flight) client=%s", rid, app.state.inflight, client_ip)
        return oai_error(503, "Server is busy. Retry in a few seconds.", rid, {"Retry-After": "5"})

    headers = {"X-Request-ID": rid, "X-Forwarded-For": client_ip}
    app.state.inflight += 1
    streaming = False                       # once True, relay() owns the connection and the in-flight count
    try:
        try:
            r = await post_upstream(upstream_payload(req), headers, stream=req.stream)
        except CONNECTION_ERRORS:
            return finish(rid, t0, client_ip, oai_error(503, "Model service is not reachable. Retry later.", rid))
        except httpx.TimeoutException:
            return finish(rid, t0, client_ip, oai_error(504, f"No answer within {REQUEST_TIMEOUT_S:g} s.", rid))
        except httpx.HTTPError as e:
            return finish(rid, t0, client_ip, oai_error(502, f"Upstream error: {type(e).__name__}", rid))

        if r.status_code != 200:
            if req.stream:
                await r.aread()
                await r.aclose()
            return finish(rid, t0, client_ip, upstream_failure(r, rid))

        if not req.stream:
            try:
                data = r.json()
            except ValueError:
                return finish(rid, t0, client_ip, oai_error(502, "Unexpected reply from the model server.", rid))
            return finish(rid, t0, client_ip, JSONResponse(data, headers={"X-Request-ID": rid}))

        done = False

        async def cleanup():                # runs once, from relay() or the background task, whichever is first
            nonlocal done
            if done:
                return
            done = True
            await r.aclose()                # also stops generation if the client went away
            app.state.inflight -= 1
            log.info("%s 200 stream %dms client=%s", rid, (time.perf_counter() - t0) * 1000, client_ip)

        async def relay():
            try:
                async for chunk in r.aiter_raw():
                    yield chunk
            except httpx.HTTPError as e:     # model connection broke mid-answer: tell the client in-stream
                log.warning("%s stream broke: %s", rid, type(e).__name__)
                yield (b'data: {"error": {"message": "The model connection broke mid-answer. Retry.", '
                       b'"type": "server_error", "param": null, "code": null}}\n\n')
            finally:
                await cleanup()

        streaming = True
        return StreamingResponse(relay(), media_type="text/event-stream", background=BackgroundTask(cleanup),
                                 headers={"X-Request-ID": rid, "Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})
    finally:
        if not streaming:
            app.state.inflight -= 1


def model_card():
    return {"id": MODEL, "object": "model", "created": STARTED, "owned_by": "self-hosted",
            "context_length": CTX_PER_SLOT}     # extension: tokens per request, prompt + answer


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": [model_card()]}


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str):
    if model_id != MODEL:
        raise StarletteHTTPException(404, f"The model '{model_id}' does not exist. Use '{MODEL}'.")
    return model_card()


@app.get("/health")
async def health():
    try:
        r = await app.state.http.get("/health", timeout=5.0)
        if r.status_code == 200:
            return {"status": "ok", "model": MODEL}
        return JSONResponse({"status": "unavailable", "detail": upstream_message(r)}, status_code=503)
    except httpx.HTTPError as e:
        return JSONResponse({"status": "unavailable", "detail": type(e).__name__}, status_code=503)

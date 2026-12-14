# Qwen3.5-4B API

A hosted Qwen3.5-4B model you can call from your own service. There are two request formats on the same server:

| Format | Endpoint | Use it when |
|---|---|---|
| **OpenAI-compatible** (recommended) | `POST /v1/chat/completions` | You use an OpenAI client library or a framework (LangChain, LlamaIndex, …), or you need tool calling, streaming or JSON output. |
| **Simple** | `POST /chat` | You want to send a question (plus optional reference text) and get the answer as one string. |

- **Base URL:** `https://your-server.example.com`
- **Model name:** `qwen3.5-4b`. Send exactly this as `model`. `GET /v1/models` returns it.
- **Format:** JSON in, JSON out (`Content-Type: application/json`). Streaming replies use server-sent events.
- **Authentication:** none at the moment. If your client library requires an API key, any value works.
- **Interactive docs:** open `https://your-server.example.com/docs` in a browser to see every field and send test requests.

**Size limit (both formats):** your prompt and the answer together must fit in **8,192 tokens** per request, roughly 6,000 English words. `GET /v1/models` reports the current limit as `context_length`. If the prompt alone is larger, you get a `400` error. If the answer reaches the limit, it's cut off and `finish_reason` is `"length"`.

---

## OpenAI-compatible: `POST /v1/chat/completions`

This follows OpenAI's Chat Completions API. Any OpenAI client works once you change the base URL and the model name.

### Quick start

**Python (`openai` package):**
```python
from openai import OpenAI

client = OpenAI(base_url="https://your-server.example.com/v1", api_key="unused", timeout=300)

r = client.chat.completions.create(
    model="qwen3.5-4b",
    messages=[
        {"role": "system", "content": "You are a support assistant."},
        {"role": "user", "content": "What is the refund period?"},
    ],
    temperature=0.1,
)
print(r.choices[0].message.content)
```

**JavaScript (`openai` package):**
```javascript
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "https://your-server.example.com/v1", apiKey: "unused", timeout: 300_000 });
const r = await client.chat.completions.create({
  model: "qwen3.5-4b",
  messages: [{ role: "user", content: "What is the refund period?" }],
});
console.log(r.choices[0].message.content);
```

**curl:**
```bash
curl https://your-server.example.com/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "qwen3.5-4b",
  "messages": [{"role": "user", "content": "What is the refund period?"}]
}'
```

### Request fields

Only `model` and `messages` are required. **Fields not in this table are ignored**, so requests written for OpenAI or for other servers don't fail. Those fields simply have no effect.

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | string | | **Required.** Must be `"qwen3.5-4b"`. Any other name gets `404 model_not_found`. |
| `messages` | array | | **Required.** The conversation, oldest first, 1 to 200 messages. Roles: `system`, `developer` (treated as `system`), `user`, `assistant`, `tool`. `content` is a string, or an array of `{"type": "text", "text": "..."}` parts. Text only: images, audio and files are rejected. All messages together are limited to 64,000 characters. |
| `temperature` | number | server default | Randomness, `0` to `2`. Use `0` to `0.2` for extraction, classification and tool calls. |
| `top_p` | number | server default | Nucleus sampling, `0` to `1`. |
| `max_tokens` | integer | no cap | Maximum length of the answer, in tokens. Without it, the model writes until its answer is complete or the context is full. `max_completion_tokens` is accepted as the same thing. |
| `stop` | string or array | none | Up to 4 sequences that end the answer. |
| `seed` | integer | random | Makes sampling repeatable. |
| `presence_penalty`, `frequency_penalty` | number | `0` | `-2` to `2`. |
| `n` | integer | `1` | Only `1` is supported. |
| `stream` | boolean | `false` | Send the answer piece by piece as server-sent events. See [Streaming](#streaming). |
| `stream_options` | object | | `{"include_usage": true}` adds token counts to the last chunk. |
| `tools` | array | none | Functions the model can call, up to 64. See [Tool calling](#tool-calling). |
| `tool_choice` | string or object | `"auto"` with tools | `"auto"`: the model decides. `"required"`: it must call a tool. `"none"`: it must not. `{"type": "function", "function": {"name": "..."}}`: a specific tool. |
| `parallel_tool_calls` | boolean | | Whether the model may call several tools in one reply. |
| `response_format` | object | text | `{"type": "json_object"}` for any valid JSON, or `{"type": "json_schema", "json_schema": {"name": "...", "schema": {...}}}` for JSON that matches your schema. See [JSON output](#json-output). |
| `top_k`, `min_p` | number | server default | **Extensions** (not in OpenAI's API): extra sampling controls. |
| `chat_template_kwargs` | object | `{"enable_thinking": false}` | **Extension.** `{"enable_thinking": true}` turns on Qwen's reasoning mode: slower, sometimes better on hard questions. The reasoning comes back separately in `message.reasoning_content` and counts toward `max_tokens`. |

With the OpenAI Python library, send extensions through `extra_body`, for example `extra_body={"chat_template_kwargs": {"enable_thinking": True}}`.

### Response

The standard OpenAI chat completion object:

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1797230000,
  "model": "qwen3.5-4b",
  "choices": [{
    "index": 0,
    "message": { "role": "assistant", "content": "The refund period is 30 days." },
    "finish_reason": "stop"
  }],
  "usage": { "prompt_tokens": 25, "completion_tokens": 9, "total_tokens": 34 }
}
```

- `choices[0].message.content`: the answer text. It's `null` or empty when the model called a tool.
- `choices[0].message.tool_calls`: the tool calls, if any.
- `choices[0].finish_reason`: `"stop"` (complete), `"length"` (cut off by `max_tokens` or the context limit) or `"tool_calls"`.
- The reply may contain extra fields from the model server, such as `timings`. Ignore them.
- Every reply has an `X-Request-ID` header. Quote it when reporting a problem.

### Tool calling

Describe your functions in `tools`. The model replies with the function to call and its arguments as JSON text. Your code runs the function. To continue, send the result back as a `tool` message.

```python
tools = [{
    "type": "function",
    "function": {
        "name": "classify_intent",
        "description": "Record the intent of the visitor's message",
        "parameters": {
            "type": "object",
            "properties": {"intent": {"type": "string", "enum": ["pricing", "support", "careers", "other"]}},
            "required": ["intent"],
        },
    },
}]
r = client.chat.completions.create(
    model="qwen3.5-4b", temperature=0.1, tools=tools, tool_choice="required",
    messages=[{"role": "user", "content": "How much does the enterprise plan cost?"}],
)
call = r.choices[0].message.tool_calls[0]
print(call.function.name, call.function.arguments)    # classify_intent {"intent": "pricing"}
```

`tool_choice: "required"` is a reliable way to get structured output: the answer is always in `tool_calls[0].function.arguments`.

To give a tool's result back to the model, send the assistant turn and the result:
```json
"messages": [
  {"role": "user", "content": "What is the weather in Paris?"},
  {"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function",
    "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
  {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp_c\": 18, \"sky\": \"sunny\"}"}
]
```

### JSON output

Without tools, `response_format` makes the answer valid JSON:

```python
r = client.chat.completions.create(
    model="qwen3.5-4b", temperature=0,
    messages=[{"role": "user", "content": "Priya, 29, lives in Pune."}],
    response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": {
        "type": "object", "required": ["name", "age", "city"],
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}}}},
)
data = json.loads(r.choices[0].message.content)     # {"name": "Priya", "age": 29, "city": "Pune"}
```

### Streaming

With `"stream": true`, the reply is a stream of `data: {...}` lines (server-sent events), ending with `data: [DONE]`. Each chunk carries the next piece in `choices[0].delta.content`, or pieces of a tool call in `choices[0].delta.tool_calls`. With `"stream_options": {"include_usage": true}`, the last chunk before `[DONE]` has `usage` and an empty `choices` list.

```python
stream = client.chat.completions.create(
    model="qwen3.5-4b", stream=True, stream_options={"include_usage": True},
    messages=[{"role": "user", "content": "Explain what a GPU is."}],
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
    if chunk.usage:
        print("\n", chunk.usage)
```

If the connection to the model breaks mid-answer, the stream sends a chunk with an `error` object instead of `[DONE]`. Closing your connection early stops generation on the server.

### `GET /v1/models`

```json
{ "object": "list",
  "data": [{ "id": "qwen3.5-4b", "object": "model", "created": 1797229151, "owned_by": "self-hosted",
             "context_length": 8192 }] }
```
`context_length` (an extension) is the token limit per request, prompt and answer together. `GET /v1/models/qwen3.5-4b` returns the single entry.

### Errors

Errors use OpenAI's format, so OpenAI client libraries raise their usual exceptions (`BadRequestError`, `NotFoundError`, …) with this message:

```json
{ "error": { "message": "The model 'gpt-4o' does not exist. Use 'qwen3.5-4b' (see GET /v1/models).",
             "type": "invalid_request_error", "param": null, "code": "model_not_found" } }
```

| Status | Meaning | What to do |
|---|---|---|
| `400` | Invalid request: a bad field value, invalid JSON, non-text content, or a prompt too long for the context (`code: "exceed_context_size_error"`). The message names the problem. | Fix the request. Don't retry it unchanged. |
| `404` | Unknown model name (`code: "model_not_found"`) or wrong URL. | Use `qwen3.5-4b` and `/v1/chat/completions`. |
| `503` | The service is busy, or the model is temporarily unavailable (for example while restarting). | Retry after the number of seconds in the `Retry-After` header. OpenAI libraries retry automatically. |
| `504` | No answer within 300 seconds. | Retry, or set a smaller `max_tokens`. |
| `500` / `502` | Unexpected server error. | Retry once. If it persists, report the `X-Request-ID`. |

### Not supported

These parts of OpenAI's API are not available here:
- Image, audio and file input (text only)
- `n` greater than 1, `logprobs`
- The Responses API, the Assistants API, embeddings and other endpoints apart from the ones on this page
- Options specific to llama-server (`id_slot`, `cache_prompt`, `n_predict`, …): these are ignored. The server reuses cached prompt prefixes on its own.

---

## Simple: `POST /chat`

Send a question and get the model's answer back as one string. It's one HTTP request and one reply.

### Quick example

```bash
curl -X POST https://your-server.example.com/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the refund period?", "context": "Refunds are accepted within 30 days of purchase."}'
```

```json
{
  "id": "3f9a1c",
  "response": "The refund period is 30 days from the date of purchase.",
  "model": "qwen3.5-4b",
  "finish_reason": "stop",
  "prompt_tokens": 58,
  "completion_tokens": 13,
  "latency_ms": 412
}
```

### Request body

Only `query` is required. Unknown fields are ignored.

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `query` | string | **yes** | | The user's question. 1 to 16,000 characters. |
| `context` | string | no | none | Reference text the answer should be based on, such as document passages from your search or RAG step. The model answers from this text and says so if the answer isn't in it. Up to 16,000 characters. |
| `system` | string | no | `"You are a helpful assistant."` | Instructions for how the model should behave, for example tone, language or answer format. Up to 16,000 characters. |
| `history` | array of messages | no | `[]` | Earlier turns of the conversation, oldest first, so the model can follow up. Each item is `{"role": "user" \| "assistant", "content": "..."}`. Up to 50 items. |
| `max_tokens` | integer | no | no limit | Maximum length of the answer, in tokens (1 token ≈ ¾ of an English word). If you leave it out, the model writes until its answer is complete. Must be at least 1. |
| `temperature` | number | no | `0.7` | Randomness, from `0` to `2`. Use `0` for the most consistent answers (facts, extraction). Use higher values for more varied wording. |
| `thinking` | boolean | no | `false` | Reasoning mode: the model thinks step by step before answering. It's slower but can help with harder questions. Only the final answer is returned. The thinking also counts toward `max_tokens`. |

### Request examples

**Just a question:**
```json
{ "query": "Explain what an API is in two sentences." }
```

**Question with reference text (RAG):**
```json
{
  "query": "How long do refunds take?",
  "context": "Refund policy: refunds are processed within 5-7 business days after the returned item is received.",
  "temperature": 0
}
```

**Follow-up question in a conversation:**
```json
{
  "query": "And for damaged items?",
  "history": [
    { "role": "user", "content": "What is the refund period?" },
    { "role": "assistant", "content": "The refund period is 30 days from purchase." }
  ],
  "context": "Damaged items can be returned within 60 days."
}
```

### Response body (`200 OK`)

| Field | Type | Description |
|---|---|---|
| `id` | string | Request ID, 6 characters. Also sent in the `X-Request-ID` response header. Quote it when reporting a problem. |
| `response` | string | The model's answer. |
| `model` | string | The model that answered: `"qwen3.5-4b"`. |
| `finish_reason` | string | `"stop"`: the answer is complete. `"length"`: the answer was cut off, either by your `max_tokens` or by the context limit. |
| `prompt_tokens` | integer or null | Size of the input, in tokens. |
| `completion_tokens` | integer or null | Size of the answer, in tokens. |
| `latency_ms` | integer | Time the server took for this request, in milliseconds. |

### Errors

Every `/chat` error has this JSON shape, along with the matching HTTP status code:

```json
{ "id": "9192ca", "error": "Invalid request. query: String should have at least 1 character" }
```

| Status | Meaning | What to do |
|---|---|---|
| `400` | The model couldn't process the input. Usually the prompt is too long for the context. | Send less `context` or `history`. |
| `404` / `405` | Wrong URL or HTTP method. | Use `POST /chat`. |
| `422` | The request body is invalid. The `error` text names the field, for example `"query: Field required"` or `"temperature: Input should be less than or equal to 2"`. | Fix the request. Don't retry it unchanged. |
| `503` | The service is busy, or the model is temporarily unavailable (for example while restarting). | Retry after the number of seconds in the `Retry-After` header (5 to 10). |
| `504` | No answer within 300 seconds. | Retry, or set a smaller `max_tokens`. |
| `500` | Unexpected server error. | Retry once. If it persists, report the `id`. |

### Code examples

**Python (`requests`):**
```python
import requests

r = requests.post(
    "https://your-server.example.com/chat",
    json={"query": "What is the refund period?", "context": "Refunds are accepted within 30 days."},
    timeout=300,
)
data = r.json()
if r.ok:
    print(data["response"])
else:
    print(f"Error {r.status_code} (id {data.get('id')}): {data.get('error')}")
```

**JavaScript (`fetch`):**
```javascript
const res = await fetch("https://your-server.example.com/chat", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ query: "What is the refund period?", context: "Refunds are accepted within 30 days." }),
});
const data = await res.json();
if (res.ok) console.log(data.response);
else console.error(`Error ${res.status} (id ${data.id}): ${data.error}`);
```

---

## `GET /health`

Use it to check that the service can answer, for example in monitoring or before sending traffic.

| Status | Body |
|---|---|
| `200` | `{"status": "ok", "model": "qwen3.5-4b"}` |
| `503` | `{"status": "unavailable", "detail": "..."}` |

---

## Recommended client behaviour

- Set your HTTP client's timeout to at least **300 seconds**. Long answers can take a while.
- On `503` or `504`, retry up to 3 times, waiting a few seconds between tries. Use `Retry-After` when it's present.
- Don't retry `400` or `422` without changing the request.
- Keep prompts within the context limit (`context_length` on `GET /v1/models`), and leave room for the answer.

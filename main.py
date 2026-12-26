# Designed by Jerry Tse
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from typing import Any, AsyncIterator, Dict, Optional

import httpx
import uvicorn
from dotenv import load_dotenv

# Load .env from the same directory if present; existing process env vars take precedence.
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

import anthropic_compat as ac

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("xiaobu-proxy")

# ---------------------------------------------------------------------------
# Configuration (based on APK analysis; override with environment variables)
# ---------------------------------------------------------------------------
BASE_URL = os.getenv("XIAOBU_BASE_URL", "https://bot-adaptor-cn.heytapmobi.com").rstrip("/")
CHAT_PATH = os.getenv("XIAOBU_CHAT_PATH", "/enduser/v1/chat/completions")
RESPONSES_PATH = os.getenv("XIAOBU_RESPONSES_PATH", "/enduser/v1/responses")
QUOTA_PATH = os.getenv("XIAOBU_QUOTA_PATH", "/enduser/v1/ai-gateway/quota/usage")

APP_ID_HEADER = os.getenv("XIAOBU_APP_ID_HEADER", "App-Id breeno-next")
DEFAULT_ACCOUNT_TOKEN = os.getenv("XIAOBU_ACCOUNT_TOKEN", "")
DEFAULT_DUID = os.getenv("XIAOBU_DUID", "")
DEFAULT_ACCOUNT_DEVICE_ID = os.getenv("XIAOBU_ACCOUNT_DEVICE_ID", "")
CLIENT_PACKAGE = os.getenv("XIAOBU_CLIENT_PACKAGE", "com.oplus.claw")
DEVICE_MODEL = os.getenv("XIAOBU_DEVICE_MODEL", "")
AI_FEATURE = os.getenv("XIAOBU_AI_FEATURE", "AgentOS")

DEFAULT_MODEL = os.getenv("XIAOBU_DEFAULT_MODEL", "omarket-mobile-deepseek-v4.1-flash-1017")

# Codex uses /v1/responses; the gateway needs an internal "-resp" model there. Clients only pick
# normal model names and the proxy maps them here automatically; override with XIAOBU_RESPONSES_MODEL if needed.
DEFAULT_RESPONSES_MODEL = os.getenv("XIAOBU_RESPONSES_MODEL", "omarket-mobile-qwen3.8-max-resp")
# Only Bearer values with these prefixes are treated as an X-Account-Token override;
# relay keys such as "sk-xxx" are always ignored.
_ACCOUNT_TOKEN_PREFIXES = ("ACCESS_", "TOKEN_", "ONEPLUS_", "ID_")
_ALLOW_ANY_BEARER_AS_ACCOUNT_TOKEN = os.getenv("XIAOBU_ALLOW_ANY_BEARER", "0") == "1"
# Common Codex / Responses API model names (any name without a slash falls back to DEFAULT_RESPONSES_MODEL).
_CODEX_MODEL_PREFIXES = ("gpt-", "codex", "o1", "o3", "o4")

# Common client model names -> Xiaobu Next gateway model IDs
_BUILTIN_ALIASES: Dict[str, str] = {
    "deepseek": "omarket-mobile-deepseek-v4.1-flash-1017",
    "minimax": "omarket-mobile-minimax-m3",
    "qwen-flash": "omarket-mobile-qwen3.8-flash",
    "qwen-max": "omarket-mobile-qwen3.8-max",
    "qwen-plus": "omarket-mobile-qwen3.7-plus",
}
try:
    _extra = json.loads(os.getenv("XIAOBU_MODEL_MAP", "{}"))
    if isinstance(_extra, dict):
        _BUILTIN_ALIASES.update({str(k): str(v) for k, v in _extra.items()})
except Exception as exc:  # pragma: no cover
    log.warning("Failed to parse XIAOBU_MODEL_MAP, ignoring: %s", exc)

# Upstream chat model IDs known to work on the gateway and exposed to clients via /v1/models
# (from the APK preset table; add or remove as needed). Responses (-resp) models are internal:
# /v1/responses requests are mapped to DEFAULT_RESPONSES_MODEL automatically, so they are not listed here.
# Real gateway model IDs are bare names (no qwen/ or deepseek/ prefix), per the captured HAR:
#   model = "omarket-mobile-deepseek-v4.1-flash-1017"
KNOWN_UPSTREAM_MODELS = [
    "omarket-mobile-qwen3.8-max",
    "omarket-mobile-qwen3.8-flash",
    "omarket-mobile-qwen3.7-max",
    "omarket-mobile-qwen3.7-plus",
    "omarket-mobile-qwen3.6-plus",
    "omarket-mobile-deepseek-v4.1-flash-1017",
    "omarket-mobile-minimax-m3",
    "omarket-mobile-kimi-k2.6-ali",
]

app = FastAPI(title="Xiaobu Next - OpenAI-compatible reverse proxy (PoC)", version="0.1.0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _override_token(auth_header: str) -> str:
    """Allow callers to override the configured account token via Authorization: Bearer <X-Account-Token>.

    Only values starting with ACCESS_/TOKEN_/ONEPLUS_/ID_ are treated as account tokens;
    arbitrary placeholder keys from cc-switch / new-api / Claude Code / Codex (sk-xxx, xiaobu, 123, ...)
    are ignored so a client key is never sent upstream as the account token.
    """
    if auth_header and auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if not token or token.lower() in {"no-key", "none", "null"}:
            return ""
        if _ALLOW_ANY_BEARER_AS_ACCOUNT_TOKEN or token.startswith(_ACCOUNT_TOKEN_PREFIXES):
            return token
    return ""


def _resolve_credentials(request: Request) -> Dict[str, str]:
    token = _override_token(request.headers.get("authorization", "")) or DEFAULT_ACCOUNT_TOKEN
    duid = request.headers.get("x-duid", "").strip() or DEFAULT_DUID
    acct_dev_id = request.headers.get("x-heytap-account-device-id", "").strip() or DEFAULT_ACCOUNT_DEVICE_ID
    package = request.headers.get("x-client-package", "").strip() or CLIENT_PACKAGE
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Missing X-Account-Token: set XIAOBU_ACCOUNT_TOKEN, or pass it via Authorization: Bearer <token>.",
        )
    if not duid or not acct_dev_id:
        raise HTTPException(
            status_code=401,
            detail="Missing X-DUID or X-Heytap-Account-Device-Id; set the corresponding environment variables.",
        )
    return {"token": token, "duid": duid, "account_device_id": acct_dev_id, "package": package}


def _upstream_headers(cred: Dict[str, str], stream: bool) -> Dict[str, str]:
    return {
        "Authorization": APP_ID_HEADER,
        "X-Account-Token": cred["token"],
        "X-DUID": cred["duid"],
        "X-Heytap-Account-Device-Id": cred["account_device_id"],
        "X-Client-Package": cred["package"],
        "recordId": str(uuid.uuid4()),  # one per request, used for gateway-side tracing
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "User-Agent": "okhttp/4.12.0",
    }


# Legacy compatibility: strip vendor prefixes from names like qwen/omarket-mobile-xxx or deepseek/omarket-mobile-xxx
_VENDOR_PREFIXES = ("qwen-resp/", "qwen/", "deepseek/", "minimax/", "kimi/", "omarket/")


def _normalize_model_id(raw: str) -> str:
    s = (raw or "").strip()
    for p in _VENDOR_PREFIXES:
        if s.startswith(p):
            return s[len(p):]
    return s


def _map_model(model: Optional[str]) -> str:
    raw = _normalize_model_id(model or "")
    if not raw:
        return _normalize_model_id(DEFAULT_MODEL)
    if raw.startswith("omarket-mobile-"):
        return raw  # pass real gateway model IDs through untouched
    return _normalize_model_id(_BUILTIN_ALIASES.get(raw, DEFAULT_MODEL))


def _prepare_body(body: Dict[str, Any], model: str, stream: bool) -> Dict[str, Any]:
    payload = dict(body)
    payload["model"] = model
    payload["stream"] = stream
    # Per the captured HAR: deviceModel / aiFeature are not top-level fields, they live inside "extra":
    # {"model":"omarket-mobile-...","stream":true,"thinking":{"type":"disabled"},
    #  "extra":{"deviceModel":"PJX110","aiFeature":"AgentOS"}}
    extra = payload.get("extra") if isinstance(payload.get("extra"), dict) else {}
    merged_extra = {"deviceModel": DEVICE_MODEL, "aiFeature": AI_FEATURE}
    merged_extra.update(extra)
    payload["extra"] = merged_extra
    payload.pop("deviceModel", None)
    payload.pop("aiFeature", None)
    return payload


def _map_responses_model(model: Optional[str]) -> str:
    """Model name mapping for Codex / the Responses API.

    The gateway's /enduser/v1/responses only accepts internal responses models with the -resp suffix.
    Sending a chat model (e.g. omarket-mobile-deepseek-v4.1-flash-1017) yields HTTP 200 with an
    in-stream `event: error` (UnAuthorized model), which Codex reports as
    "stream closed before response.completed".
    Any non -resp name is therefore mapped to XIAOBU_RESPONSES_MODEL.
    """
    raw = _normalize_model_id(model or "")
    if raw.endswith("-resp"):
        return raw
    if raw and raw not in _BUILTIN_ALIASES:
        # Names not in the chat alias table, e.g. omarket-mobile-xxx / gpt-5-codex / claude-*
        return _normalize_model_id(DEFAULT_RESPONSES_MODEL)
    # Chat aliases (deepseek/qwen/gpt-4o...) are not valid on /responses; use the resp model instead.
    return _normalize_model_id(DEFAULT_RESPONSES_MODEL)


# Some fields sent by Codex in Responses requests are likely rejected by the gateway; strip them by default
# (adjustable via env).
_RESPONSES_STRIP_FIELDS = tuple(
    f.strip()
    for f in os.getenv(
        "XIAOBU_RESPONSES_STRIP",
        "store,include,prompt_cache_key,client_metadata,safety_identifier,service_tier,metadata",
    ).split(",")
    if f.strip()
)


def _prepare_responses_body(body: Dict[str, Any], model: str, stream: bool) -> Dict[str, Any]:
    payload = dict(body)
    for field in _RESPONSES_STRIP_FIELDS:
        payload.pop(field, None)
    payload["model"] = model
    payload["stream"] = stream
    # Same as /chat/completions: deviceModel / aiFeature go inside the extra object (real HAR structure)
    extra = payload.get("extra") if isinstance(payload.get("extra"), dict) else {}
    merged_extra = {"deviceModel": DEVICE_MODEL, "aiFeature": AI_FEATURE}
    merged_extra.update(extra)
    payload["extra"] = merged_extra
    payload.pop("deviceModel", None)
    payload.pop("aiFeature", None)
    return payload


def _new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=30.0),
        follow_redirects=False,
    )


async def _open_upstream(
    client: httpx.AsyncClient, path: str, headers: Dict[str, str], payload: Dict[str, Any]
) -> httpx.Response:
    url = f"{BASE_URL}{path}"
    req = client.build_request("POST", url, headers=headers, json=payload)
    return await client.send(req, stream=True)


def _error_response(resp: httpx.Response, raw: bytes) -> Response:
    ctype = resp.headers.get("content-type", "application/json")
    return Response(content=raw, status_code=resp.status_code, media_type=ctype.split(";")[0])


# ---------------------------------------------------------------------------
# SSE pass-through relay
# ---------------------------------------------------------------------------
async def _relay_sse(resp: httpx.Response, client: httpx.AsyncClient) -> AsyncIterator[bytes]:
    try:
        # Must use aiter_bytes() (decompresses gzip/br automatically); aiter_raw() would forward
        # compressed bytes while the response to the client has no Content-Encoding header,
        # causing client parse failures / early disconnects.
        async for chunk in resp.aiter_bytes():
            if chunk:
                yield chunk
    finally:
        await resp.aclose()
        await client.aclose()


# ---------------------------------------------------------------------------
# SSE -> standard JSON (fallback when a non-streaming request gets an SSE stream from upstream)
# ---------------------------------------------------------------------------
def _aggregate_sse(raw_text: str, model: str, chat_id: str) -> Dict[str, Any]:
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: Dict[int, Dict[str, Any]] = {}
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    created = int(time.time())
    upstream_error: Optional[Any] = None

    for line in raw_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except Exception:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("error"):
            upstream_error = event["error"]
            continue
        # Responses API event fallback
        etype = event.get("type")
        if isinstance(etype, str) and etype.startswith("response."):
            if etype == "response.output_text.delta" and event.get("delta"):
                content_parts.append(str(event["delta"]))
            elif etype == "response.reasoning_summary_text.delta" and event.get("delta"):
                reasoning_parts.append(str(event["delta"]))
            elif etype == "response.completed":
                resp_obj = event.get("response") or {}
                if isinstance(resp_obj, dict):
                    usage = resp_obj.get("usage") or usage
            continue
        # Chat Completions chunk
        if event.get("created"):
            created = int(event["created"])
        if isinstance(event.get("usage"), dict):
            usage = event["usage"]
        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
            if delta.get("reasoning_content"):
                reasoning_parts.append(str(delta["reasoning_content"]))
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tool_calls.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

    if upstream_error is not None and not content_parts:
        return {"__error__": upstream_error}

    message: Dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
        if not message["content"]:
            message["content"] = None
    if not usage:
        usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }
    return {
        "id": chat_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason or ("tool_calls" if tool_calls else "stop"),
            }
        ],
        "usage": usage,
    }


def _completion_to_sse(payload: Dict[str, Any], model: str) -> bytes:
    chat_id = payload.get("id") or f"chatcmpl-{uuid.uuid4().hex}"
    created = int(payload.get("created") or time.time())
    message = ((payload.get("choices") or [{}])[0]).get("message") or {}
    finish_reason = ((payload.get("choices") or [{}])[0]).get("finish_reason") or "stop"
    content = message.get("content") or ""
    lines = [
        {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        }
    ]
    if content:
        lines.append(
            {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
            }
        )
    lines.append(
        {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
    )
    out = "".join(f"data: {json.dumps(x, ensure_ascii=False)}\n\n" for x in lines) + "data: [DONE]\n\n"
    return out.encode("utf-8")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "upstream": BASE_URL,
        "chat_path": CHAT_PATH,
        "default_model": DEFAULT_MODEL,
        "credentials_configured": bool(DEFAULT_ACCOUNT_TOKEN and DEFAULT_DUID and DEFAULT_ACCOUNT_DEVICE_ID),
    }


@app.get("/v1/models")
@app.get("/models")
async def list_models():
    # Expose only real gateway model IDs; _BUILTIN_ALIASES is still used for request-time mapping
    # but no longer appears in the model list.
    data = [
        {"id": m, "object": "model", "created": 1788768000, "owned_by": "xiaobu-next"}
        for m in KNOWN_UPSTREAM_MODELS
    ]
    return {"object": "list", "data": data}


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(request: Request):
    cred = _resolve_credentials(request)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body is not valid JSON")
    if not isinstance(body, dict) or not body.get("messages"):
        raise HTTPException(status_code=400, detail="messages must not be empty")

    stream = bool(body.get("stream", False))
    model = _map_model(body.get("model"))
    payload = _prepare_body(body, model, stream)
    headers = _upstream_headers(cred, stream)
    client = _new_client()
    try:
        resp = await _open_upstream(client, CHAT_PATH, headers, payload)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"Failed to connect to upstream: {exc}")

    log.info("POST %s model=%s stream=%s -> upstream %s", CHAT_PATH, model, stream, resp.status_code)

    if resp.status_code >= 400:
        raw = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return _error_response(resp, raw)

    ctype = (resp.headers.get("content-type") or "").lower()
    is_sse = "text/event-stream" in ctype

    if stream:
        if not is_sse:
            raw = await resp.aread()
            await resp.aclose()
            await client.aclose()
            try:
                data = json.loads(raw)
            except Exception:
                return Response(content=raw, status_code=resp.status_code, media_type="application/json")
            return Response(content=_completion_to_sse(data, model), media_type="text/event-stream")
        return StreamingResponse(
            _relay_sse(resp, client),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # Non-streaming
    raw = await resp.aread()
    await resp.aclose()
    await client.aclose()
    if not is_sse:
        return Response(content=raw, status_code=resp.status_code, media_type="application/json")

    chat_id = f"chatcmpl-{uuid.uuid4().hex}"
    result = _aggregate_sse(raw.decode("utf-8", errors="replace"), model, chat_id)
    if "__error__" in result:
        return JSONResponse({"error": result["__error__"]}, status_code=502)
    return JSONResponse(result)


@app.post("/v1/responses")
@app.post("/responses")
async def responses_passthrough(request: Request):
    """Responses API pass-through: the gateway natively exposes /enduser/v1/responses (qwen-responses / deepseek-responses)."""
    cred = _resolve_credentials(request)
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body is not valid JSON")
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    stream = bool(body.get("stream", False))
    model = _map_responses_model(body.get("model"))
    payload = _prepare_responses_body(body, model, stream)
    headers = _upstream_headers(cred, stream)
    client = _new_client()
    try:
        resp = await _open_upstream(client, RESPONSES_PATH, headers, payload)
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(status_code=502, detail=f"Failed to connect to upstream: {exc}")

    log.info("POST %s model=%s stream=%s -> upstream %s", RESPONSES_PATH, model, stream, resp.status_code)

    if resp.status_code >= 400:
        raw = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return _error_response(resp, raw)

    ctype = (resp.headers.get("content-type") or "application/json").split(";")[0]
    if "text/event-stream" in ctype:
        return StreamingResponse(
            _relay_sse(resp, client),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    raw = await resp.aread()
    await resp.aclose()
    await client.aclose()
    return Response(content=raw, status_code=resp.status_code, media_type="application/json")


# ---------------------------------------------------------------------------
# Anthropic Messages compatibility layer (Claude Code / cc-switch direct)
# ---------------------------------------------------------------------------
_ANTHROPIC_ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    529: "overloaded_error",
}


def _anthropic_error(status: int, message: str, error_type: Optional[str] = None) -> JSONResponse:
    etype = error_type or _ANTHROPIC_ERROR_TYPES.get(status, "api_error" if status >= 500 else "invalid_request_error")
    return JSONResponse({"type": "error", "error": {"type": etype, "message": message}}, status_code=status)


def _upstream_error_to_anthropic(status: int, raw: bytes) -> JSONResponse:
    message = raw.decode("utf-8", errors="replace")[:1000] if raw else f"Upstream returned HTTP {status}"
    try:
        data = json.loads(raw)
    except Exception:
        data = None
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("message"):
            message = str(err["message"])
        elif isinstance(err, str):
            message = err
        elif isinstance(data.get("message"), str):
            message = data["message"]
        elif isinstance(data.get("detail"), str):
            message = data["detail"]
    return _anthropic_error(status, message)


async def _anthropic_relay(
    resp: httpx.Response, client: httpx.AsyncClient, model: str, msg_id: str, input_tokens: int
) -> AsyncIterator[bytes]:
    try:
        async for chunk in ac.stream_anthropic(resp.aiter_lines(), model, msg_id, input_tokens):
            yield chunk.encode("utf-8")
    finally:
        try:
            await resp.aclose()
        finally:
            await client.aclose()


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    """Anthropic Messages API: translate to upstream /enduser/v1/chat/completions and translate the response back."""
    try:
        cred = _resolve_credentials(request)
    except HTTPException as exc:
        return _anthropic_error(int(exc.status_code or 401), str(exc.detail))

    try:
        body = await request.json()
    except Exception:
        return _anthropic_error(400, "Request body is not valid JSON")
    if not isinstance(body, dict) or not body.get("messages"):
        return _anthropic_error(400, "messages must not be empty")

    stream = bool(body.get("stream", False))
    requested_model = str(body.get("model") or "")
    model = _map_model(requested_model or None)
    payload = ac.to_openai_request(body, model, stream)
    payload = _prepare_body(payload, model, stream)
    headers = _upstream_headers(cred, stream)
    input_tokens = ac.estimate_tokens(payload)
    msg_id = ac.new_message_id()

    client = _new_client()
    try:
        resp = await _open_upstream(client, CHAT_PATH, headers, payload)
    except httpx.HTTPError as exc:
        await client.aclose()
        return _anthropic_error(502, f"Failed to connect to upstream: {exc}")

    log.info(
        "POST /v1/messages model=%s->%s stream=%s -> upstream %s", requested_model, model, stream, resp.status_code
    )

    if resp.status_code >= 400:
        raw = await resp.aread()
        await resp.aclose()
        await client.aclose()
        return _upstream_error_to_anthropic(resp.status_code, raw)

    ctype = (resp.headers.get("content-type") or "").lower()
    is_sse = "text/event-stream" in ctype
    sse_headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "request-id": msg_id}

    if stream:
        if is_sse:
            return StreamingResponse(
                _anthropic_relay(resp, client, model, msg_id, input_tokens),
                media_type="text/event-stream",
                headers=sse_headers,
            )
        # Upstream did not stream: aggregate first, then emit an equivalent sequence of Anthropic events.
        raw = await resp.aread()
        await resp.aclose()
        await client.aclose()
        try:
            completion = json.loads(raw)
        except Exception:
            return _anthropic_error(502, "Upstream returned unparseable content")
        if isinstance(completion, dict) and completion.get("error"):
            return _upstream_error_to_anthropic(502, raw)
        events = ac.message_to_events(ac.completion_to_message(completion, model, msg_id))

        async def _replay() -> AsyncIterator[bytes]:
            for event in events:
                yield event.encode("utf-8")

        return StreamingResponse(_replay(), media_type="text/event-stream", headers=sse_headers)

    # Non-streaming
    raw = await resp.aread()
    await resp.aclose()
    await client.aclose()
    if is_sse:
        completion = _aggregate_sse(raw.decode("utf-8", errors="replace"), model, f"chatcmpl-{uuid.uuid4().hex}")
        if "__error__" in completion:
            return _anthropic_error(502, f"Upstream returned an error: {completion['__error__']}")
    else:
        try:
            completion = json.loads(raw)
        except Exception:
            return _anthropic_error(502, "Upstream returned unparseable content")
        if isinstance(completion, dict) and completion.get("error"):
            return _upstream_error_to_anthropic(502, raw)
    return JSONResponse(ac.completion_to_message(completion, model, msg_id), headers={"request-id": msg_id})


@app.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(request: Request):
    """Claude Code calls this for /compact and similar; a rough estimate is sufficient."""
    try:
        body = await request.json()
    except Exception:
        return _anthropic_error(400, "Request body is not valid JSON")
    return {"input_tokens": ac.estimate_tokens(body)}


@app.get("/quota")
async def quota(request: Request, pageNumber: int = 1, pageSize: int = 10):
    """Query account quota (GET /enduser/v1/ai-gateway/quota/usage)."""
    cred = _resolve_credentials(request)
    headers = _upstream_headers(cred, stream=False)
    headers["Accept"] = "application/json"
    client = _new_client()
    try:
        resp = await client.get(
            f"{BASE_URL}{QUOTA_PATH}",
            headers=headers,
            params={"pageNumber": pageNumber, "pageSize": pageSize},
        )
        return Response(
            content=resp.content,
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/json").split(";")[0],
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Failed to connect to upstream: {exc}")
    finally:
        await client.aclose()


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8088"))
    uvicorn.run(app, host=host, port=port)

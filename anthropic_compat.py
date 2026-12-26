from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, AsyncIterable, AsyncIterator, Dict, List, Optional, Tuple

THINKING_ENABLED = os.getenv("XIAOBU_ANTHROPIC_THINKING", "0") == "1"

_STOP_MAP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}


def new_message_id() -> str:
    return "msg_" + uuid.uuid4().hex[:24]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def _as_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


def estimate_tokens(value: Any) -> int:
    """Rough token estimate: 1 token per 4 ASCII chars, 1 token per non-ASCII char (CJK, etc.)."""
    try:
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    except Exception:
        text = str(value)
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    other_chars = len(text) - ascii_chars
    return max(1, ascii_chars // 4 + other_chars)


# ---------------------------------------------------------------------------
# Request: Anthropic -> OpenAI chat
# ---------------------------------------------------------------------------
def _map_tool_choice(choice: Any) -> Any:
    if not isinstance(choice, dict):
        return None
    ctype = choice.get("type")
    if ctype == "auto":
        return "auto"
    if ctype == "any":
        return "required"
    if ctype == "none":
        return "none"
    if ctype == "tool" and choice.get("name"):
        return {"type": "function", "function": {"name": choice["name"]}}
    return None


def to_openai_request(body: Dict[str, Any], upstream_model: str, stream: bool) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = []

    system_text = _as_text(body.get("system")).strip()
    if system_text:
        messages.append({"role": "system", "content": system_text})

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role") or "user"
        content = msg.get("content")

        # Plain string content: pass through as-is
        if isinstance(content, str) or content is None:
            messages.append({"role": role, "content": content or ""})
            continue

        blocks = [b for b in content if isinstance(b, dict)]
        if role == "assistant":
            texts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            for block in blocks:
                btype = block.get("type")
                if btype == "text":
                    texts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": block.get("id") or f"toolu_{uuid.uuid4().hex[:16]}",
                            "type": "function",
                            "function": {
                                "name": block.get("name") or "",
                                "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
            out: Dict[str, Any] = {"role": "assistant", "content": "".join(texts) if texts else None}
            if tool_calls:
                out["tool_calls"] = tool_calls
            messages.append(out)
            continue

        # User message: may carry both tool_result blocks (tool output) and regular text/images
        tool_msgs: List[Dict[str, Any]] = []
        parts: List[Dict[str, Any]] = []
        for block in blocks:
            btype = block.get("type")
            if btype == "tool_result":
                raw = block.get("content")
                if isinstance(raw, list):
                    raw = _as_text(raw)
                if raw is None:
                    raw = ""
                elif not isinstance(raw, str):
                    raw = json.dumps(raw, ensure_ascii=False)
                tool_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id") or "",
                        "content": raw,
                    }
                )
            elif btype == "text":
                parts.append({"type": "text", "text": str(block.get("text", ""))})
            elif btype == "image":
                source = block.get("source") or {}
                url = source.get("url") or ""
                if source.get("type") == "base64":
                    media = source.get("media_type") or "image/png"
                    url = f"data:{media};base64,{source.get('data', '')}"
                if url:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
            # Other blocks (thinking / redacted_thinking / document ...) are ignored
        if len(parts) == 1 and parts[0].get("type") == "text":
            content_out: Any = parts[0]["text"]
        elif parts:
            content_out = parts
        else:
            content_out = None

        # OpenAI requires tool messages right after assistant.tool_calls, so emit tool msgs before user text
        messages.extend(tool_msgs)
        if content_out is not None:
            messages.append({"role": "user", "content": content_out})

    payload: Dict[str, Any] = {
        "model": upstream_model,
        "messages": messages,
        "stream": stream,
    }
    if body.get("max_tokens"):
        try:
            payload["max_tokens"] = int(body["max_tokens"])
        except Exception:
            pass
    if body.get("temperature") is not None:
        payload["temperature"] = body["temperature"]
    if body.get("top_p") is not None:
        payload["top_p"] = body["top_p"]
    stops = body.get("stop_sequences")
    if isinstance(stops, list) and stops:
        payload["stop"] = stops

    tools: List[Dict[str, Any]] = []
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        schema = tool.get("input_schema")
        # Tools without input_schema are Anthropic server-hosted tools (web_search/bash, etc.); skip them
        if not name or not isinstance(schema, dict):
            continue
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.get("description") or "",
                    "parameters": schema,
                },
            }
        )
    if tools:
        payload["tools"] = tools
        mapped_choice = _map_tool_choice(body.get("tool_choice"))
        if mapped_choice is not None:
            payload["tool_choice"] = mapped_choice
    return payload


# ---------------------------------------------------------------------------
# Non-streaming: OpenAI completion -> Anthropic message
# ---------------------------------------------------------------------------
def completion_to_message(completion: Dict[str, Any], model: str, msg_id: Optional[str] = None) -> Dict[str, Any]:
    msg_id = msg_id or new_message_id()
    choice = (completion.get("choices") or [{}])[0] or {}
    message = choice.get("message") or {}
    content: List[Dict[str, Any]] = []

    reasoning = message.get("reasoning_content")
    if THINKING_ENABLED and reasoning:
        content.append({"type": "thinking", "thinking": str(reasoning)})
    if message.get("content"):
        content.append({"type": "text", "text": str(message["content"])})

    tool_calls = message.get("tool_calls") or []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        try:
            parsed = json.loads(raw_args) if raw_args else {}
        except Exception:
            parsed = {"_raw": raw_args}
        if not isinstance(parsed, dict):
            parsed = {"value": parsed}
        content.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:20]}",
                "name": fn.get("name") or "",
                "input": parsed,
            }
        )
    if not content:
        content.append({"type": "text", "text": ""})

    finish_reason = choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
    stop_reason = _STOP_MAP.get(finish_reason, "end_turn")
    if tool_calls and stop_reason == "end_turn":
        stop_reason = "tool_use"

    usage = completion.get("usage") or {}
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def message_to_events(message: Dict[str, Any]) -> List[str]:
    """Split a complete Anthropic message into an equivalent sequence of Anthropic SSE events
    (fallback when upstream did not stream)."""
    out: List[str] = []
    usage = message.get("usage") or {}
    out.append(
        _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": message.get("id"),
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": message.get("model"),
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": int(usage.get("input_tokens") or 0), "output_tokens": 0},
                },
            },
        )
    )
    for idx, block in enumerate(message.get("content") or []):
        btype = block.get("type")
        if btype == "text":
            out.append(
                _sse(
                    "content_block_start",
                    {"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}},
                )
            )
            if block.get("text"):
                out.append(
                    _sse(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": block["text"]}},
                    )
                )
        elif btype == "thinking":
            out.append(
                _sse(
                    "content_block_start",
                    {"type": "content_block_start", "index": idx, "content_block": {"type": "thinking", "thinking": ""}},
                )
            )
            if block.get("thinking"):
                out.append(
                    _sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": block["thinking"]},
                        },
                    )
                )
        elif btype == "tool_use":
            out.append(
                _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": block.get("id"),
                            "name": block.get("name"),
                            "input": {},
                        },
                    },
                )
            )
            out.append(
                _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        },
                    },
                )
            )
        out.append(_sse("content_block_stop", {"type": "content_block_stop", "index": idx}))
    out.append(
        _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": message.get("stop_reason") or "end_turn", "stop_sequence": None},
                "usage": {
                    "input_tokens": int(usage.get("input_tokens") or 0),
                    "output_tokens": int(usage.get("output_tokens") or 0),
                },
            },
        )
    )
    out.append(_sse("message_stop", {"type": "message_stop"}))
    return out


# ---------------------------------------------------------------------------
# Streaming: OpenAI chat.completion.chunk -> Anthropic SSE
# ---------------------------------------------------------------------------
class _AnthropicStream:
    def __init__(self, model: str, msg_id: Optional[str] = None, input_tokens: int = 0):
        self.model = model
        self.msg_id = msg_id or new_message_id()
        self.input_tokens = int(input_tokens or 0)
        self.output_tokens = 0
        self.next_index = 0
        self.current: Optional[Tuple[str, int]] = None  # currently open text/thinking block
        self.tool_blocks: Dict[int, int] = {}            # OpenAI tool index -> Anthropic block index
        self.tool_meta: Dict[int, Dict[str, str]] = {}
        self.pending_tool_args: Dict[int, List[str]] = {}
        self.has_tool = False
        self.finish_reason: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None

    def start(self) -> str:
        return _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
                },
            },
        )

    def _close_current(self) -> List[str]:
        if not self.current:
            return []
        _, idx = self.current
        self.current = None
        return [_sse("content_block_stop", {"type": "content_block_stop", "index": idx})]

    def _ensure_block(self, kind: str, start_block: Dict[str, Any]) -> Tuple[List[str], int]:
        if self.current and self.current[0] == kind:
            return [], self.current[1]
        out = self._close_current()
        idx = self.next_index
        self.next_index += 1
        out.append(
            _sse("content_block_start", {"type": "content_block_start", "index": idx, "content_block": start_block})
        )
        self.current = (kind, idx)
        return out, idx

    def on_reasoning(self, text: str) -> List[str]:
        if not THINKING_ENABLED or not text:
            return []
        out, idx = self._ensure_block("thinking", {"type": "thinking", "thinking": ""})
        out.append(
            _sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": text}},
            )
        )
        return out

    def on_text(self, text: str) -> List[str]:
        if not text:
            return []
        out, idx = self._ensure_block("text", {"type": "text", "text": ""})
        out.append(
            _sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": text}},
            )
        )
        return out

    def on_tool_delta(self, tool_idx: int, tid: Optional[str], name: Optional[str], args: Optional[str]) -> List[str]:
        out: List[str] = []
        if tool_idx in self.tool_blocks:
            idx = self.tool_blocks[tool_idx]
            if args:
                out.append(
                    _sse(
                        "content_block_delta",
                        {"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": args}},
                    )
                )
            return out

        meta = self.tool_meta.setdefault(tool_idx, {})
        if tid and not meta.get("id"):
            meta["id"] = tid
        if not name:
            # Function name not received yet: buffer arguments until the name arrives before opening the block
            if args:
                self.pending_tool_args.setdefault(tool_idx, []).append(args)
            return out

        out += self._close_current()
        idx = self.next_index
        self.next_index += 1
        self.tool_blocks[tool_idx] = idx
        self.has_tool = True
        meta["name"] = name
        meta.setdefault("id", f"toolu_{uuid.uuid4().hex[:20]}")
        out.append(
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "tool_use", "id": meta["id"], "name": name, "input": {}},
                },
            )
        )
        buffered = "".join(self.pending_tool_args.pop(tool_idx, [])) + (args or "")
        if buffered:
            out.append(
                _sse(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": idx, "delta": {"type": "input_json_delta", "partial_json": buffered}},
                )
            )
        return out

    def finish(self) -> List[str]:
        out = self._close_current()
        if isinstance(self.usage, dict):
            self.output_tokens = int(self.usage.get("completion_tokens") or self.output_tokens or 0)
            if self.usage.get("prompt_tokens"):
                self.input_tokens = int(self.usage["prompt_tokens"])
        finish_reason = self.finish_reason or ("tool_calls" if self.has_tool else "stop")
        stop_reason = _STOP_MAP.get(finish_reason, "end_turn")
        if self.has_tool and stop_reason == "end_turn":
            stop_reason = "tool_use"
        out.append(
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens},
                },
            )
        )
        out.append(_sse("message_stop", {"type": "message_stop"}))
        return out


async def stream_anthropic(
    lines: AsyncIterable[str], model: str, msg_id: Optional[str] = None, input_tokens: int = 0
) -> AsyncIterator[str]:
    """Translate an upstream SSE line stream into Anthropic SSE text chunks in real time."""
    st = _AnthropicStream(model, msg_id, input_tokens)
    yield st.start()
    upstream_error: Optional[Any] = None

    async for raw_line in lines:
        line = (raw_line or "").strip()
        if not line or not line.startswith("data:"):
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
            break
        if isinstance(event.get("usage"), dict):
            st.usage = event["usage"]

        etype = event.get("type")
        if isinstance(etype, str) and etype.startswith("response."):
            # Fallback: upstream sent a Responses-style event stream
            if etype.endswith(".output_text.delta") and event.get("delta"):
                for chunk in st.on_text(str(event["delta"])):
                    yield chunk
            elif etype.endswith("reasoning_summary_text.delta") and event.get("delta"):
                for chunk in st.on_reasoning(str(event["delta"])):
                    yield chunk
            elif etype == "response.completed":
                resp = event.get("response") or {}
                if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
                    st.usage = {
                        "prompt_tokens": resp["usage"].get("input_tokens", st.input_tokens),
                        "completion_tokens": resp["usage"].get("output_tokens", 0),
                    }
            continue

        for choice in event.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if reasoning:
                for chunk in st.on_reasoning(str(reasoning)):
                    yield chunk
            if delta.get("content"):
                for chunk in st.on_text(str(delta["content"])):
                    yield chunk
            for tc in delta.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                try:
                    tool_idx = int(tc.get("index", 0))
                except Exception:
                    tool_idx = 0
                for chunk in st.on_tool_delta(tool_idx, tc.get("id"), fn.get("name"), fn.get("arguments")):
                    yield chunk
            if choice.get("finish_reason"):
                st.finish_reason = choice["finish_reason"]

    if upstream_error is not None:
        msg = upstream_error.get("message") if isinstance(upstream_error, dict) else str(upstream_error)
        yield _sse("error", {"type": "error", "error": {"type": "api_error", "message": str(msg or "upstream error")}})
        return
    for chunk in st.finish():
        yield chunk

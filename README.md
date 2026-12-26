# 🛡️ xiaobu-ai-proxy

A local reverse proxy that turns Xiaobu Next's on-device model channel into standard APIs:

- **OpenAI-compatible**: `/v1/chat/completions`, `/v1/responses` — for **Codex CLI**, **new-api / one-api**, OpenAI SDKs and any OpenAI-style client.
- **Anthropic-compatible**: `/v1/messages`, `/v1/messages/count_tokens` — for **Claude Code** and **cc-switch**.
- Utilities: `/v1/models`, `/quota`, `/health`.

Streaming (SSE) and non-streaming responses, multi-turn history, tool calling (`tool_use` / `tool_result` / `tool_calls`) and reasoning deltas are all supported.

---

## 🌟 Features

- ⚡ **Standard OpenAI API** — `/v1/chat/completions`, `/v1/responses` and `/v1/models`.
- 🧠 **Anthropic Messages API** — `/v1/messages` for Claude Code, with full streaming event conversion and tool use round-trips.
- 🌊 **Streaming SSE** — text deltas, reasoning deltas, tool call argument deltas, proper `finish_reason` / `stop_reason` and `[DONE]` / `message_stop` termination.
- 🛠️ **Tool calling** — native `tools` support; Claude Code and Codex can actually edit files and run commands.
- 🎯 **Codex ready** — `/v1/responses` endpoint with automatic field filtering for the upstream gateway.

---

## 🔑 Credentials

The upstream gateway authenticates with **three values** issued for your account/device:

| Variable | Value |
|---|---|
| `XIAOBU_ACCOUNT_TOKEN` | The `X-Account-Token` header value (`ACCESS_...`) |
| `XIAOBU_DUID` | The `X-DUID` header value |
| `XIAOBU_ACCOUNT_DEVICE_ID` | The `X-Heytap-Account-Device-Id` header value |
| `XIAOBU_DEVICE_MODEL` | Set it to the `deviceModel` from the captured request (e.g. `PJX110`). |

### How to get them

1. Open Xiaobu Next on the phone and start any AI chat (make sure a reply has been generated at least once).
2. Capture traffic with a proxy tool such as **Reqable**, **Charles**, **Fiddler** or **HttpCanary** on the phone, or export a **HAR** file from the capture tool. Filter requests to `bot-adaptor-cn.heytapmobi.com`.
3. Open the captured `POST .../enduser/v1/chat/completions` (or `/responses`) request and copy:
   - `X-Account-Token` → `XIAOBU_ACCOUNT_TOKEN`
   - `X-DUID` → `XIAOBU_DUID`
   - `X-Heytap-Account-Device-Id` → `XIAOBU_ACCOUNT_DEVICE_ID`
   - `extra.deviceModel` from the request JSON → `XIAOBU_DEVICE_MODEL`
4. Tokens expire. This proxy does **not** refresh them; when the upstream starts returning 401/403, recapture and update `.env`, then restart.

> Keep these values private. Never commit them or share them with others.

---

## 🚀 Quick Start

Requirements: Python 3.10+.

```bash
git clone https://github.com/<your-name>/xiaobu-ai-proxy.git
cd xiaobu-ai-proxy
pip install -r requirements.txt
cp .env.example .env
# edit .env and fill in XIAOBU_ACCOUNT_TOKEN / XIAOBU_DUID / XIAOBU_ACCOUNT_DEVICE_ID
python main.py
```

The proxy listens on `http://127.0.0.1:8088` by default. Change the port with `PORT=9000 python main.py` or `XIAOBU_PORT` / `PORT` in `.env`.

Check it is up:

```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/v1/models
```

---

## 💻 Client Setup

### Claude Code (direct or via cc-switch)

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8088
export ANTHROPIC_AUTH_TOKEN=sk-xiaobu
claude
```

In **cc-switch**: add a Claude Code custom provider — URL `http://127.0.0.1:8088`, API key `sk-xiaobu`, you can fetch available models by get models. Switch to that provider and restart Claude Code.

### Codex CLI

The same as Claude

---

## 🧩 Models

`GET /v1/models` lists the upstream model IDs currently known to work:

| Model ID | Notes |
|---|---|
| `omarket-mobile-qwen3.8-max` | Qwen main model |
| `omarket-mobile-qwen3.8-flash` | Qwen lightweight |
| `omarket-mobile-qwen3.7-max` / `qwen3.7-plus` / `qwen3.6-plus` | Qwen older tiers |
| `omarket-mobile-qwen3.8-max-resp` | Responses model — required by `/v1/responses` (Codex) |
| `omarket-mobile-deepseek-v4.1-flash-1017` | DeepSeek (default for chat) |
| `omarket-mobile-minimax-m3` | MiniMax |
| `omarket-mobile-kimi-k2.6-ali` | Kimi |

---

## 📡 Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Service status and upstream configuration summary |
| `GET /v1/models` | List of upstream model IDs |
| `POST /v1/chat/completions` | OpenAI Chat Completions (stream / non-stream) |
| `POST /v1/responses` | OpenAI Responses (stream / non-stream), forwards to upstream `/enduser/v1/responses` |
| `POST /v1/messages` | Anthropic Messages (stream / non-stream) |
| `POST /v1/messages/count_tokens` | Approximate token count for Anthropic clients |
| `GET /quota` | Pass-through to upstream quota endpoint (currently returns an upstream error) |

### cURL examples

```bash
# OpenAI chat (streaming)
curl -N http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-xiaobu" \
  -d '{"model":"omarket-mobile-deepseek-v4.1-flash-1017","stream":true,"messages":[{"role":"user","content":"Introduce yourself in one sentence."}]}'

# Anthropic Messages (Claude Code)
curl -N http://127.0.0.1:8088/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: sk-xiaobu" \
  -d '{"model":"omarket-mobile-deepseek-v4.1-flash-1017","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"Hello"}]}'

# OpenAI Responses (Codex)
curl -N http://127.0.0.1:8088/v1/responses \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-xiaobu" \
  -d '{"model":"omarket-mobile-deepseek-v4.1-flash-1017","stream":true,"input":"Hello"}'

# Tool calling
curl -N http://127.0.0.1:8088/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-xiaobu" \
  -d '{"model":"omarket-mobile-deepseek-v4.1-flash-1017","stream":true,"messages":[{"role":"user","content":"What is the weather in Beijing?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}'
```

---

## ⚙️ Environment Variables

| Variable | Default | Description |
|---|---|---|
| `XIAOBU_ACCOUNT_TOKEN` | — | Upstream account token |
| `XIAOBU_DUID` | — | Upstream device ID |
| `XIAOBU_ACCOUNT_DEVICE_ID` | — | Upstream account-device ID |
| `XIAOBU_DEVICE_MODEL` | _(empty)_ | Device model sent as `extra.deviceModel`; set it to the captured value (e.g. `PJX110`) |
| `XIAOBU_CLIENT_PACKAGE` | `com.oplus.claw` | Client package header |
| `XIAOBU_BASE_URL` | `https://bot-adaptor-cn.heytapmobi.com` | Upstream gateway |
| `XIAOBU_DEFAULT_MODEL` | `omarket-mobile-deepseek-v4.1-flash-1017` | Default model for chat / Anthropic |
| `XIAOBU_RESPONSES_MODEL` | `omarket-mobile-qwen3.8-max-resp` | Default model for `/v1/responses` |
| `XIAOBU_MODEL_MAP` | `{}` | Extra `alias → model ID` JSON mapping |
| `XIAOBU_RESPONSES_STRIP` | `store,include,prompt_cache_key,client_metadata,safety_identifier,service_tier,metadata` | Fields stripped from Responses requests |
| `XIAOBU_ANTHROPIC_THINKING` | `0` | `1` maps upstream reasoning deltas to Anthropic `thinking` blocks |
| `XIAOBU_ALLOW_ANY_BEARER` | `0` | `1` lets any Bearer value override the account token (not recommended) |
| `HOST` | `127.0.0.1` | Listen host |
| `PORT` | `8088` | Listen port |

---

## ⚠️ Notes & Disclaimer

- This project is for **personal study and research only**. It is not affiliated with, endorsed by, or supported by OPPO / Xiaobu.
- Bind to `127.0.0.1` and keep it local. Do **not** expose this proxy to the public internet and do **not** share your tokens.
- Credentials are bound to your account/device and expire; this proje
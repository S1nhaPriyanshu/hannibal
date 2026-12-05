# Hot-Swap Proxy, Runtime Supervisor & MCP Server

## 1. Zero-Sudo Runtime Installation
```bash
hannibal runtime install --backend auto
```
Downloads the official `ggml-org/llama.cpp` release archive into `~/.local/share/hannibal/runtime/<tag>/` without `sudo`.

## 2. Hot-Swap OpenAI & Anthropic Proxy
```bash
hannibal serve --host 127.0.0.1 --port 8080 --model qwen=/path/to/qwen3.gguf
```
- **Single-slot hot-swap**: Switching `model` in `/v1/chat/completions` or `/v1/messages` cleanly stops the active `llama-server` (`SIGTERM` -> `SIGKILL`) before launching the next, preventing VRAM OOM.
- **Linux guardrails**: `PR_SET_PDEATHSIG` ensures no orphaned `llama-server` processes, optional P-core pinning via `os.sched_setaffinity`, and `/proc/<pid>/stat` `majflt/s` thrash monitoring.
- **Universal reasoning parser**: Extracts `<think>...</think>` and `<|channel>thought...<channel|>` into `reasoning_content` for both streaming and non-streaming responses.

## 3. Stdio MCP Server
```bash
hannibal mcp
```
Exposes `probe_hardware`, `inspect_gguf`, `plan_model`, `start_model`, `stop_model`, `server_status`, and `server_logs`.

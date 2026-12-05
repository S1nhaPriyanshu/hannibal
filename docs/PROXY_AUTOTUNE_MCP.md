# Proxy, Auto-Tuner & MCP Server

## 1. Hot-Swap OpenAI & Anthropic Proxy
```bash
hannibal serve --host 127.0.0.1 --port 8080 --model alias=/path/to/model.gguf
```
- **Single-Slot Hot-Swap:** Switching `model` in `/v1/chat/completions` or `/v1/messages` cleanly stops the active `llama-server` (`SIGTERM` -> `SIGKILL`) before launching the next.
- **Reasoning Parser:** Extracts `<think>...</think>` and `<|channel>thought...<channel|>` into `reasoning_content` for both streaming and non-streaming responses.
- **Unload:** `POST /admin/stop` unloads the active model.

## 2. Closed-Loop Auto-Tuner
```bash
hannibal tune /path/to/model.gguf --ctx 8192 --workload decode
hannibal profiles
```
Sweeps feasible `-ncmoe`, `--moe-cache-mib`, and `-t` trials via `llama-bench`, rejects any trial exceeding `--thrash-threshold` (`50.0` `majflt/s` by default), and saves winning configs to `~/.local/share/hannibal/profiles.json`.

## 3. Stdio MCP Server
```bash
hannibal mcp
```
Exposes `probe_hardware`, `inspect_gguf`, `plan_model`, `start_model`, `stop_model`, `server_status`, `server_logs`, and `list_tuned_profiles`.

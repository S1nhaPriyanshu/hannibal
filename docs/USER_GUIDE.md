# Hannibal User Guide

## Installation

```bash
pipx install hannibal-moe
# or
pip install hannibal-moe
```

From source (for development):
```bash
uv venv .venv --python 3.12
uv pip install -e ".[dev]"
```

---

## 1. Probe Your Hardware
```bash
hannibal probe
hannibal probe --json
hannibal probe --rebench          # force re-running the 200 ms RAM bandwidth test
hannibal probe --llama-server /path/to/llama-server
```

## 2. Inspect Any Model (Local or Hugging Face)
Inspect a local `.gguf` file (or directory of split shards):
```bash
hannibal inspect /path/to/model.gguf --ctx 8192,32768 --ctk q8_0 --ctv q8_0
hannibal inspect /path/to/model.gguf --mmproj /path/to/mmproj.gguf
```

Inspect a Hugging Face repository without downloading the weights:
```bash
hannibal inspect owner/repo-GGUF                  # lists available quants & projectors
hannibal inspect owner/repo-GGUF --quant Q4_K_M   # inspects header + KV via HTTP Range
```

## 3. Plan Offload Strategies
```bash
hannibal plan /path/to/model.gguf --ctx 8192 --workload balanced
hannibal plan owner/repo-GGUF --quant Q4_K_M --workload decode --vram-margin-mib 1024
```
- **Strategies**: Evaluates `Full GPU`, `Layer Split (-ncmoe N)`, and `GPU LRU Cache (--cpu-moe --moe-cache-mib X)`.
- **RAM Verdicts**: `fit` (safe), `tight` (< 1 GiB headroom), `thrash` (exceeds available RAM — triggers quant step-down advice).

## 4. Launch the Interactive Visual Shelf Web UI
```bash
hannibal ui --port 8080
```
Paste any local `.gguf` path or Hugging Face `owner/repo`, toggle between **Layer Split** and **GPU LRU Cache**, inspect the dynamic N-layer shelf, and copy the generated `llama-server` command.

## 5. Install `llama.cpp` & Run the Hot-Swap Proxy
Download official `llama.cpp` binaries (no `sudo` required):
```bash
hannibal runtime install --backend auto
```

Start the OpenAI (`/v1/chat/completions`) + Anthropic (`/v1/messages`) proxy:
```bash
hannibal serve --host 127.0.0.1 --port 8080 --model mymodel=/path/to/model.gguf
```
Unloading the active model:
```bash
curl -X POST http://127.0.0.1:8080/admin/stop
```

## 6. Closed-Loop Auto-Tuning
Benchmark candidate strategies on your hardware with `llama-bench` and `majflt/s` thrash protection:
```bash
hannibal tune /path/to/model.gguf --ctx 8192 --workload decode
hannibal profiles
```

## 7. MCP Server Integration
Start the stdio MCP server:
```bash
hannibal mcp
```
Example MCP client config:
```json
{
  "mcpServers": {
    "hannibal": {
      "command": "hannibal",
      "args": ["mcp"]
    }
  }
}
```
Exposed tools: `probe_hardware`, `inspect_gguf`, `plan_model`, `start_model`, `stop_model`, `server_status`, `server_logs`, `list_tuned_profiles`.

## Environment Variables
| Variable | Purpose |
| --- | --- |
| `HANNIBAL_LLAMA_SERVER` | Explicit path to `llama-server` binary |
| `HANNIBAL_VRAM_MARGIN_MIB` | Comma-separated per-GPU VRAM safety margin in MiB (default: `1024`) |
| `HF_TOKEN` | Optional Hugging Face token for gated/private repos |

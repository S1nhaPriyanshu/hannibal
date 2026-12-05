# CLI Reference

Every command supports `--json` for machine-readable output and `--debug` for full tracebacks.

| Command | Description |
| --- | --- |
| `hannibal probe [--no-bench] [--rebench] [--llama-server PATH] [--json]` | Probe GPUs, CPU P/E cores, RAM, bandwidth, and `llama.cpp` capabilities. |
| `hannibal inspect REF [--quant LABEL] [--mmproj REF] [--ctx 8192,32768] [--ctk f16] [--ctv f16] [--no-cache] [--json]` | Inspect any local `.gguf` or Hugging Face repo via HTTP `Range` requests. |
| `hannibal plan REF [--quant LABEL] [--ctx 8192] [--ctk q8_0] [--ctv q8_0] [--workload balanced\|decode\|prefill] [--vram-margin-mib 1024] [--fit-guard] [--json]` | Solve optimal offloading strategies, VRAM/RAM budgets, and quant step-downs. |
| `hannibal config show \| set-runtime \| add-model \| remove-model \| add-dir` | Manage user-local runtime and model paths in `~/.config/hannibal/config.json`. |
| `hannibal runtime install [--backend auto\|cuda\|vulkan\|rocm\|cpu] [--tag latest] [--json]` | Download official `ggml-org/llama.cpp` release binaries into user data dir. |
| `hannibal serve [--host 127.0.0.1] [--port 8080] [--model ALIAS=PATH ...] [--ctx 8192]` | Start the hot-swap OpenAI + Anthropic proxy server. |
| `hannibal tune MODEL_PATH [--ctx 8192] [--workload balanced\|decode\|prefill] [--thrash-threshold 50.0] [--json]` | Run closed-loop `llama-bench` sweep with `majflt/s` thrash rejection. |
| `hannibal profiles [--json]` | List saved hardware-fingerprinted auto-tune profiles. |
| `hannibal ui [--host 127.0.0.1] [--port 8080] [--browser] [--no-open]` | Launch the standalone desktop window (or browser UI with `--browser`). |
| `hannibal mcp` | Start the stdio MCP server. |
| `hannibal dump-header REF [--quant LABEL] -o FILE [--json]` | Export parsed GGUF header JSON without tensor weights. |

## Environment Variables
| Variable | Purpose |
| --- | --- |
| `HANNIBAL_LLAMA_SERVER` | Explicit path to `llama-server` binary |
| `HANNIBAL_VRAM_MARGIN_MIB` | Comma-separated per-GPU VRAM safety margin in MiB (default: `1024`) |
| `HF_TOKEN` | Optional Hugging Face token for gated/private repositories |

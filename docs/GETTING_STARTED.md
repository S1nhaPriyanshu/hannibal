# Getting Started

## 1. Install Hannibal

For the full standalone desktop application + CLI:
```bash
pipx install "hannibal-moe[desktop]"
```

For headless servers or CLI/MCP-only environments:
```bash
pipx install hannibal-moe
```

## 2. Probe Your Hardware
```bash
hannibal probe
```
This detects your GPUs, available VRAM, host RAM, CPU P/E cores, ISA flags, and measures host RAM bandwidth.

## 3. Configure `llama.cpp` & Local Models
If you don't already have `llama-server` installed, download an official release (no `sudo` required):
```bash
hannibal runtime install --backend auto
```

Or point Hannibal at an existing `llama-server` binary and optional CUDA/ROCm library directories:
```bash
hannibal config set-runtime /path/to/llama-server --lib-dir /path/to/cuda-libs
```

Register your local `.gguf` models or directories (stored per-user in `~/.config/hannibal/config.json`):
```bash
hannibal config add-dir /path/to/models
hannibal config add-model my-moe /path/to/model.gguf --mmproj /path/to/mmproj.gguf
```

## 4. Launch the Desktop Studio
```bash
hannibal ui
```
- **Left Sidebar**: Manage **Conversations**, browse/attach files in **Workspace**, and select or add **My Models**.
- **Center Pane**: **Agent Chatbox** (drag-and-drop files/images, `/` commands, `@terminal`) and **Integrated PTY Terminal** (`Fix Error → Chat`).
- **Right Mission Control**: **Switchboard** (inspect, plan, download GGUF quants), **Orchestrator** (live `llama-server` status & logs), **Rules & Skills**, **Implement** (external plan checklist, diff preview & apply), **Preview**, and **Guide** (searchable tools & glossary).

## 5. Build Standalone Executable
```bash
python scripts/build_standalone.py
./scripts/install_desktop_entry.sh
```

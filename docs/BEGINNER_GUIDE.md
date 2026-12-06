# Beginner's Guide & Model Download Resources

Welcome to **Hannibal Studio**! You do not need to be a software engineer to run large open-weight AI models on your own computer. This guide walks you through every step from installation to chatting.

---

## 1. What Does Hannibal Do?

Large AI models (especially **Mixture-of-Experts / MoE** models) are often too big to fit completely inside a consumer GPU's memory (VRAM). Hannibal inspects any `.gguf` model, measures your GPU + system RAM, and automatically decides how to split the model so it runs smoothly without crashing or lagging.

---

## 2. Step-by-Step Quick Start

### Step 1: Open Guide & Check Your Engine
1. Launch **Hannibal Studio** (`hannibal ui` or the standalone `hannibal` app).
2. Click **Guide & Resources** in the top bar (or open the docked **Guide** tab in **Mission Control** at any time to search what every button, dial, meter, and term means; you can also hover over any control for a quick tooltip).
3. Under **1. Quick Start**, check the **System & Engine Readiness** box:
   - If it says **ENGINE READY**, you are ready to go.
   - If it says **ENGINE MISSING**, click **Install llama.cpp Engine** — Hannibal will download the official `llama.cpp` runtime automatically.

### Step 2: Download or Add a Model
You have two easy ways to get a model into **My Models** (in the left sidebar):
- **Download inside Hannibal:**
  1. In **Mission Control → Switchboard**, paste a Hugging Face GGUF repository (for example, `unsloth/Qwen3-30B-A3B-GGUF`) and click **Plan**.
  2. Pick a quant size from the list and click **Download**.
  3. Watch the progress bar under **Model Downloads**. When it finishes, the model automatically appears in **My Models**.
- **Add a `.gguf` file you already have:**
  1. Click **+ Add** next to **My Models** in the left sidebar.
  2. Paste the path to your `.gguf` file (or a folder containing `.gguf` files) and click **Save**.

### Step 3: Plan & Launch
1. Click any model in **My Models**.
2. Hannibal calculates the best GPU + RAM split and shows green/amber/red memory meters.
3. Click **Launch**. Wait until the chat header changes from `LOADING MODEL...` to `READY`.

### Step 4: Chat with Files, Images & Terminal
- **Attach files or images:** Drag-and-drop into the chatbox or click **+ Media/File**.
- **Open a project folder:** Enter a folder path in **Workspace** in the left sidebar to browse and attach files.
- **Share terminal output:** Type `@terminal` in your message to include recent output from the integrated terminal.

---

## 3. Where to Find & Download GGUF Models

You can use any GGUF repository on Hugging Face. These trusted publishers provide clean, well-tested GGUF quantizations:

| Publisher / Portal | URL | Why Use It |
| --- | --- | --- |
| **Hugging Face GGUF Search** | https://huggingface.co/models?library=gguf&sort=trending | Browse trending open-weight GGUF models |
| **Unsloth** | https://huggingface.co/unsloth | Dynamic 2.0 quants (`UD-Q3_K_XL`, `UD-Q4_K_XL`, `UD-IQ2_M`) great for MoE |
| **Bartowski** | https://huggingface.co/bartowski | High-quality imatrix-calibrated GGUF quantizations |
| **ggml-org** | https://huggingface.co/ggml-org | Official reference GGUFs from the `llama.cpp` team |
| **mradermacher** | https://huggingface.co/mradermacher | Wide catalog of community GGUF quantizations |
| **llama.cpp Releases** | https://github.com/ggml-org/llama.cpp/releases | Upstream inference engine binaries |

### Great Starter Models
- `unsloth/Qwen3-30B-A3B-GGUF` — 30B MoE (3B active parameters); fast on 8–16 GB GPUs with 16–32 GB RAM.
- `ggml-org/gpt-oss-20b-GGUF` — 20B MoE; compact reasoning model for 8–12 GB GPUs.
- `unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF` — 7B dense starter; fits comfortably on 6–8 GB GPUs.

---

## 4. Quantization Cheat Sheet

| Your Hardware | Recommended Quants | Notes |
| --- | --- | --- |
| **6–8 GB VRAM + 16 GB RAM** | `IQ2_M`, `UD-Q3_K_XL`, `Q3_K_M` | Best balance for 20B–30B MoE or 7B dense models |
| **8–16 GB VRAM + 32 GB RAM** | `Q4_K_M`, `UD-Q4_K_XL` | Sweet spot for quality and speed |
| **16+ GB VRAM / Multi-GPU** | `Q6_K`, `Q8_0` | Near-lossless quality when memory allows |

- **Green (`FIT`)**: Fits comfortably in memory.
- **Amber (`TIGHT`)**: Fits, but close to your RAM limit.
- **Red (`THRASH`)**: Too large for your RAM — pick a smaller quant.
- **Vision (`mmproj`)**: Some multimodal models include an `mmproj-*.gguf` file. Check **Include Vision (mmproj)** before downloading if you want to send images in chat.

---

## 5. Using Rules, Skills & External Plans (Claude / Gemini → Local Executor)

You can use a larger external model (such as Claude or Gemini) for architecture and planning, while using your local MoE model inside Hannibal strictly to implement edits and run checks:

1. **Set Rules & Skills (`Mission Control → Rules & Skills`)**:
   - **Rules** (e.g. `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.agents/rules/*.md`) stay active on every message.
   - **Skills** (`.agents/skills/*/SKILL.md`) stay off until you toggle them ON for a specific task.
   - Click **+ Strict Executor Rule** to install a preset rule that keeps the local model focused on implementing steps and outputting complete files in fenced code blocks.
2. **Execute Plans (`Mission Control → Implement`)**:
   - Paste a plan or checklist from Claude or Gemini and click **Parse Checklist**.
   - Click **Run Next ▶** (or **Run ▶** on any step) to execute it locally with **Implement Mode** enabled.
   - Review proposed file edits with **Diff**, click **Apply** to write them to your workspace, and click **Run in Terminal** on suggested commands.
   - Use **Fix Error → Chat** in the terminal bar if a command fails, or **Copy Handoff ↗** to copy your progress and terminal output back to Claude or Gemini.

---

## 6. Quick Troubleshooting

- **Chat says `LOADING MODEL...`**: The model is still loading into GPU/RAM. Wait a few seconds until it turns `READY`.
- **Out of memory / slow generation**: Pick a smaller quant (e.g., `Q3_K_M` instead of `Q4_K_M`) or lower **Ctx** from `16K` to `8K` or `4K`.
- **Missing `llama-server`**: Open **Guide & Resources → 1. Quick Start** and click **Install llama.cpp Engine**.

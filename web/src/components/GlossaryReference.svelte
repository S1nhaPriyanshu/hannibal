<script>
  let { compact = false } = $props();

  let query = $state('');

  const sections = [
    {
      group: 'Switchboard Controls & Dials',
      items: [
        {
          term: 'HF repo or local .gguf + Quant + Plan',
          badge: 'Control',
          desc: 'Paste any Hugging Face GGUF repository (e.g. unsloth/Qwen3-30B-A3B-GGUF) or pick a local .gguf file, then click Plan to inspect memory requirements before downloading or launching.',
        },
        {
          term: 'Ctx (4K / 8K / 16K / 32K)',
          badge: 'Dial',
          desc: 'Context Window — how much conversation, code, and attached text the model remembers at once (in tokens; ~1,000 tokens ≈ 750 words). Larger Ctx uses more GPU VRAM.',
        },
        {
          term: 'Margin (512M / 1024M / 1536M)',
          badge: 'Dial',
          desc: 'VRAM Safety Margin — graphics memory kept free for your OS, display, and browser so your screen does not stutter or run out of memory. Default 1024M is safest.',
        },
        {
          term: 'Split vs LRU',
          badge: 'Switch',
          desc: 'Two ways to fit a large MoE model across GPU + CPU RAM. Split (-ncmoe) keeps entire expert layers in GPU VRAM or CPU RAM (default, most reliable). LRU (--moe-cache-mib) dynamically caches active experts in GPU VRAM when supported and faster.',
        },
        {
          term: 'Layer Shelf (L0, L1, ...) & Loupe',
          badge: 'Visual',
          desc: 'Visual map of every neural-network layer in the model. Click any tile to see its type, expert weight size in MiB, and whether it sits on GPU, CPU, or Cache.',
        },
        {
          term: 'Copy / Launch / Download to My Models',
          badge: 'Action',
          desc: 'Copy copies the exact llama-server command; Launch starts the local model; Download to My Models downloads a Hugging Face quant and registers it in your sidebar.',
        },
      ],
    },
    {
      group: 'Memory, Speed & Orchestrator Metrics',
      items: [
        {
          term: 'GPU VRAM & RAM (FIT / TIGHT / THRASH)',
          badge: 'Meter',
          desc: 'Live memory budget bars. FIT (green) = fits comfortably; TIGHT (amber) = near your RAM limit; THRASH (red) = exceeds available RAM and will swap to disk very slowly — pick a smaller quant or lower Ctx.',
        },
        {
          term: 'tok/s (Odometer)',
          badge: 'Metric',
          desc: 'Estimated or live generation speed in tokens per second (~10–20 tok/s feels comfortable to read; >30 tok/s is very fast).',
        },
        {
          term: 'Orchestrator (RUNNING / STOPPED, PID, Port, Logs)',
          badge: 'Pane',
          desc: 'Controls the running llama-server background engine and displays its live diagnostic logs.',
        },
        {
          term: 'majflt/s',
          badge: 'Metric',
          desc: 'Major Page Faults per second — measures if your computer is forced to swap model data from SSD/disk because RAM is full. Near 0 is healthy; sustained high values mean memory thrashing.',
        },
      ],
    },
    {
      group: 'Chatbox, Workspace & Terminal',
      items: [
        {
          term: 'Sidebar (Conversations, Workspace, My Models)',
          badge: 'Pane',
          desc: 'Manage saved chat history, open a project folder to browse/attach files, and register (+ Add) or switch local .gguf models.',
        },
        {
          term: '+ Media/File & Drag-and-Drop',
          badge: 'Action',
          desc: 'Attach code, text files, or images directly to your prompt (images require a multimodal model with mmproj).',
        },
        {
          term: '/ Slash Commands',
          badge: 'Shortcut',
          desc: 'Type / in chat for quick actions: /guide, /clear, /terminal, /switchboard, /stop.',
        },
        {
          term: '@terminal',
          badge: 'Shortcut',
          desc: 'Type @terminal in your message (or click Send to Chat in the terminal bar) to attach recent terminal output to your question.',
        },
        {
          term: 'Thought Process',
          badge: 'UI',
          desc: 'Collapsible reasoning trace produced by thinking/reasoning models before their final answer.',
        },
        {
          term: 'Preview Tab',
          badge: 'Pane',
          desc: 'Displays code, text, or images clicked in the Workspace Explorer.',
        },
        {
          term: 'Rules & Skills Tab',
          badge: 'Pane',
          desc: 'Add Antigravity-compatible Rules (always-on guidelines like AGENTS.md) and Skills (on-demand SKILL.md workflows) that the local model follows.',
        },
        {
          term: 'Implement Tab (External Planner -> Local Executor)',
          badge: 'Pane',
          desc: 'Paste a plan from Claude or Gemini, parse it into a checklist, run steps locally, preview unified Diffs, Apply edits to your workspace, Run commands in Terminal, or Copy Handoff back to your planner.',
        },
      ],
    },
    {
      group: 'AI & Model Glossary',
      items: [
        {
          term: 'MoE (Mixture-of-Experts)',
          badge: 'Term',
          desc: 'An AI architecture with many specialist sub-networks ("experts"), where only a small fraction activate per word (e.g. 30B-A3B = 30B total parameters, 3B active), giving big-model quality at small-model speed.',
        },
        {
          term: 'GGUF',
          badge: 'Term',
          desc: 'The standard portable file format used by llama.cpp to store quantized local AI models (either a single .gguf file or split shards).',
        },
        {
          term: 'Quantization (IQ2 / Q3 / Q4 / Q6 / Q8 / UD-*)',
          badge: 'Term',
          desc: 'Compression level of model weights. Lower numbers (IQ2, Q3) use less memory; Q4_K_M / UD-Q4_K_XL is the quality-vs-size sweet spot; Q6_K / Q8_0 is near-lossless.',
        },
        {
          term: 'VRAM vs System RAM',
          badge: 'Term',
          desc: 'VRAM is ultra-fast memory on your graphics card (GPU); System RAM is larger main computer memory. Hannibal splits MoE layers across both automatically.',
        },
        {
          term: 'mmproj',
          badge: 'Term',
          desc: 'Optional multimodal projector file (mmproj-*.gguf) required only when sending images to vision-capable models.',
        },
        {
          term: 'KV Cache',
          badge: 'Term',
          desc: 'Temporary working memory holding the active conversation state; grows as you raise Ctx.',
        },
        {
          term: 'llama-server (llama.cpp)',
          badge: 'Term',
          desc: 'The open-source local AI inference engine Hannibal configures and runs under the hood.',
        },
        {
          term: 'SFX & Theme',
          badge: 'UI',
          desc: 'Toggle subtle retro mechanical sound effects and switch between Cartographer (dark academia brass) and Minimalist Dark themes.',
        },
      ],
    },
  ];

  let filteredSections = $derived.by(() => {
    const q = query.trim().toLowerCase();
    if (!q) return sections;
    return sections
      .map((sec) => ({
        group: sec.group,
        items: sec.items.filter(
          (it) =>
            it.term.toLowerCase().includes(q) ||
            it.badge.toLowerCase().includes(q) ||
            it.desc.toLowerCase().includes(q),
        ),
      }))
      .filter((sec) => sec.items.length > 0);
  });
</script>

<div class="glossary-wrap" class:compact>
  <input
    class="glossary-search"
    bind:value={query}
    placeholder="Filter tools, options, or terms (e.g. Ctx, LRU, MoE, majflt)..."
  />

  {#if !filteredSections.length}
    <p class="empty-msg">No matching tools or terms for "{query}".</p>
  {/if}

  {#each filteredSections as sec}
    <div class="recessed-box">
      <span class="group-lbl">{sec.group}</span>
      <div class="items-col">
        {#each sec.items as item}
          <div class="g-item">
            <div class="g-head">
              <strong class="g-term">{item.term}</strong>
              <span class="g-badge">{item.badge}</span>
            </div>
            <p class="g-desc">{item.desc}</p>
          </div>
        {/each}
      </div>
    </div>
  {/each}
</div>

<style>
  .glossary-wrap {
    display: flex;
    flex-direction: column;
    gap: 0.65rem;
  }
  .glossary-wrap.compact {
    gap: 0.5rem;
  }
  .glossary-search {
    width: 100%;
    background: var(--panel-recessed);
    color: var(--parchment);
    border: 1.5px solid var(--brass-dark);
    border-radius: 4px;
    padding: 0.4rem 0.6rem;
    font-size: 0.84rem;
  }
  .recessed-box {
    background: var(--panel-recessed);
    border: 1.5px solid var(--brass-dark);
    padding: 0.55rem 0.7rem;
    border-radius: 5px;
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }
  .group-lbl {
    font-family: var(--font-pixel);
    font-size: 0.74rem;
    color: var(--brass);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .items-col {
    display: flex;
    flex-direction: column;
    gap: 0.45rem;
  }
  .g-item {
    border-top: 1px solid rgba(212, 175, 90, 0.16);
    padding-top: 0.35rem;
    display: flex;
    flex-direction: column;
    gap: 0.15rem;
  }
  .g-item:first-child {
    border-top: 0;
    padding-top: 0;
  }
  .g-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
  }
  .g-term {
    font-size: 0.85rem;
    color: var(--parchment);
  }
  .g-badge {
    font-family: var(--font-pixel);
    font-size: 0.66rem;
    color: var(--mint);
    border: 1px solid var(--brass-dark);
    padding: 0.05rem 0.35rem;
    border-radius: 3px;
    flex-shrink: 0;
  }
  .g-desc {
    margin: 0;
    font-size: 0.81rem;
    color: var(--parchment-dim);
    line-height: 1.4;
  }
  .empty-msg {
    margin: 0;
    font-size: 0.82rem;
    color: var(--parchment-dim);
  }
</style>

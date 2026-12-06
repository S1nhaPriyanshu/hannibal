<script>
  import { playMechanicalClick } from '../lib/sfx.js';
  import GlossaryReference from './GlossaryReference.svelte';

  let {
    open = false,
    probe = null,
    runtimeInstall = { status: 'idle', error: null, path: null },
    onClose = () => {},
    onInstallRuntime = () => {},
    onInspectRepo = () => {},
    onOpenExternal = () => {},
  } = $props();

  let tab = $state('quickstart'); // 'quickstart' | 'resources' | 'cheatsheet'

  const resources = [
    {
      name: 'Hugging Face GGUF Search',
      url: 'https://huggingface.co/models?library=gguf&sort=trending',
      desc: 'Trending open-weight GGUF models across all sizes and architectures.',
    },
    {
      name: 'Unsloth Dynamic GGUFs',
      url: 'https://huggingface.co/unsloth',
      desc: 'High-accuracy Dynamic 2.0 quants (UD-Q3_K_XL, UD-Q4_K_XL, UD-IQ2_M) ideal for hybrid MoE.',
    },
    {
      name: 'Bartowski GGUF Hub',
      url: 'https://huggingface.co/bartowski',
      desc: 'Trusted imatrix-calibrated GGUF quantizations for popular open models.',
    },
    {
      name: 'ggml-org Official GGUFs',
      url: 'https://huggingface.co/ggml-org',
      desc: 'Official reference GGUFs maintained by the llama.cpp team.',
    },
    {
      name: 'mradermacher GGUF Hub',
      url: 'https://huggingface.co/mradermacher',
      desc: 'Broad catalog of community and specialist GGUF quantizations.',
    },
    {
      name: 'llama.cpp Official Releases',
      url: 'https://github.com/ggml-org/llama.cpp/releases',
      desc: 'Upstream inference engine binaries (CUDA, Vulkan, ROCm, Metal, CPU).',
    },
  ];

  const starters = [
    {
      repo: 'unsloth/Qwen3-30B-A3B-GGUF',
      tag: '30B MoE (3B active)',
      desc: 'Fast hybrid MoE model; great for 8–16 GB GPUs with 16–32 GB RAM.',
    },
    {
      repo: 'ggml-org/gpt-oss-20b-GGUF',
      tag: '20B MoE',
      desc: 'Compact reasoning MoE model suited for 8–12 GB GPUs.',
    },
    {
      repo: 'unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF',
      tag: '7B Dense Starter',
      desc: 'Lightweight reasoning starter that fits comfortably on 6–8 GB GPUs.',
    },
  ];

  function switchTab(next) {
    playMechanicalClick();
    tab = next;
  }
</script>

{#if open}
  <div class="guide-backdrop" role="dialog" aria-modal="true" aria-label="Beginner Guide and Model Resources">
    <div class="guide-modal switchboard-panel">
      <div class="guide-head">
        <div>
          <h2>Beginner's Guide &amp; Model Resources</h2>
          <p class="guide-sub">Everything you need to install the engine, download GGUF models, and start chatting.</p>
        </div>
        <button class="btn-keycap sm" onclick={onClose}>Close ×</button>
      </div>

      <div class="guide-tabs">
        <button class="btn-keycap sm" class:active={tab === 'quickstart'} onclick={() => switchTab('quickstart')}>
          1. Quick Start
        </button>
        <button class="btn-keycap sm" class:active={tab === 'resources'} onclick={() => switchTab('resources')}>
          2. Where to Get Models
        </button>
        <button class="btn-keycap sm" class:active={tab === 'cheatsheet'} onclick={() => switchTab('cheatsheet')}>
          3. Quant Cheat Sheet
        </button>
        <button class="btn-keycap sm" class:active={tab === 'glossary'} onclick={() => switchTab('glossary')}>
          4. Tools &amp; Glossary
        </button>
      </div>

      <div class="guide-body">
        {#if tab === 'quickstart'}
          <div class="recessed-box">
            <div class="row between">
              <strong>System &amp; Engine Readiness</strong>
              {#if probe?.runtime?.found || runtimeInstall.status === 'done'}
                <span class="badge-ok">ENGINE READY</span>
              {:else}
                <span class="badge-warn">ENGINE MISSING</span>
              {/if}
            </div>
            {#if probe}
              <small>
                GPU: {probe.gpus?.[0]?.name || 'CPU Only'}
                {#if probe.gpus?.[0]}({Math.round(probe.gpus[0].total_vram_mib / 1024)} GiB VRAM){/if}
                · RAM: {Math.round((probe.cpu?.total_ram_mib || 0) / 1024)} GiB
              </small>
            {/if}
            {#if !probe?.runtime?.found && runtimeInstall.status !== 'done'}
              <div class="row between">
                <small>llama-server is needed to run models locally.</small>
                <button
                  class="btn-arcade sm-btn"
                  onclick={onInstallRuntime}
                  disabled={runtimeInstall.status === 'installing'}
                >
                  {runtimeInstall.status === 'installing' ? 'Installing...' : 'Install llama.cpp Engine'}
                </button>
              </div>
              {#if runtimeInstall.error}
                <small class="err-txt">{runtimeInstall.error}</small>
              {/if}
            {:else if runtimeInstall.path || probe?.runtime?.server_path}
              <small class="ok-txt">Runtime: {runtimeInstall.path || probe.runtime.server_path}</small>
            {/if}
          </div>

          <div class="step-list">
            <div class="recessed-box">
              <strong>Step 1 — Check Your Engine</strong>
              <p>If the banner above says <em>ENGINE READY</em>, you are set. Otherwise click <strong>Install llama.cpp Engine</strong> to download it automatically with zero terminal commands.</p>
            </div>
            <div class="recessed-box">
              <strong>Step 2 — Download or Add a Model</strong>
              <p>Paste any Hugging Face GGUF repo (like <code>unsloth/Qwen3-30B-A3B-GGUF</code>) into <strong>Switchboard</strong> and click <strong>Plan</strong>, or pick one from the <strong>Where to Get Models</strong> tab. Click <strong>Download</strong> next to a quant, or click <strong>+ Add</strong> under <strong>My Models</strong> to register an existing <code>.gguf</code> file.</p>
            </div>
            <div class="recessed-box">
              <strong>Step 3 — Plan &amp; Launch</strong>
              <p>Click any model in <strong>My Models</strong>. Hannibal automatically calculates how many layers fit in GPU VRAM vs system RAM so you don't crash or lag. Click <strong>Launch</strong> and wait until the chat header says <em>READY</em>.</p>
            </div>
            <div class="recessed-box">
              <strong>Step 4 — Chat with Files, Images &amp; Terminal</strong>
              <p>Drag-and-drop code, text, or images into the chatbox, open a project folder in <strong>Workspace</strong>, or type <code>@terminal</code> to share recent terminal output with the model.</p>
            </div>
          </div>

        {:else if tab === 'resources'}
          <div class="recessed-box">
            <strong>Starter Models (Click to Inspect &amp; Download)</strong>
            <div class="starter-list">
              {#each starters as s}
                <div class="res-row">
                  <div>
                    <div class="res-title">{s.repo} <span class="tag">{s.tag}</span></div>
                    <small>{s.desc}</small>
                  </div>
                  <button
                    class="btn-arcade sm-btn"
                    onclick={() => {
                      onInspectRepo(s.repo);
                      onClose();
                    }}
                  >
                    Inspect &amp; Download
                  </button>
                </div>
              {/each}
            </div>
          </div>

          <div class="recessed-box">
            <strong>Trusted GGUF Model Hubs</strong>
            <div class="starter-list">
              {#each resources as r}
                <div class="res-row">
                  <div>
                    <div class="res-title">{r.name}</div>
                    <small>{r.desc}</small>
                  </div>
                  <button class="btn-keycap sm" onclick={() => onOpenExternal(r.url)}>
                    Open Website ↗
                  </button>
                </div>
              {/each}
            </div>
          </div>

        {:else if tab === 'cheatsheet'}
          <div class="recessed-box">
            <strong>Which Quant Size Should I Pick?</strong>
            <table class="cheat-table">
              <thead>
                <tr>
                  <th>Your Hardware</th>
                  <th>Recommended Quants</th>
                  <th>Notes</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>6–8 GB VRAM + 16 GB RAM</td>
                  <td><code>IQ2_M</code>, <code>UD-Q3_K_XL</code>, <code>Q3_K_M</code></td>
                  <td>Best balance for 20B–30B MoE or 7B dense models.</td>
                </tr>
                <tr>
                  <td>8–16 GB VRAM + 32 GB RAM</td>
                  <td><code>Q4_K_M</code>, <code>UD-Q4_K_XL</code></td>
                  <td>Sweet spot for quality and speed.</td>
                </tr>
                <tr>
                  <td>16+ GB VRAM / Multi-GPU</td>
                  <td><code>Q6_K</code>, <code>Q8_0</code></td>
                  <td>Near-lossless quality when memory allows.</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="recessed-box">
            <strong>Reading the Memory Meters &amp; Vision Files</strong>
            <p><strong>Green (FIT):</strong> Fits comfortably in memory. <strong>Amber (TIGHT):</strong> Fits, but close to the limit. <strong>Red (THRASH):</strong> Too large for your RAM — pick a smaller quant.</p>
            <p><strong>mmproj (Optional):</strong> Some models include a separate <code>mmproj-*.gguf</code> file. Check <em>Include Vision (mmproj)</em> before downloading if you want to send images in chat.</p>
          </div>
        {:else if tab === 'glossary'}
          <GlossaryReference />
        {/if}
      </div>
    </div>
  </div>
{/if}

<style>
  .guide-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(4, 8, 6, 0.78);
    display: flex;
    align-items: center;
    justify-content: center;
    z-index: 100;
    padding: 1rem;
  }
  .guide-modal {
    width: min(820px, 96vw);
    max-height: 88vh;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
    padding: 1rem;
  }
  .guide-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; }
  h2 { margin: 0; font-family: var(--font-display); color: var(--brass); font-size: 1.35rem; }
  .guide-sub { margin: 0.15rem 0 0; color: var(--parchment-dim); font-size: 0.84rem; }
  .guide-tabs { display: flex; gap: 0.45rem; flex-wrap: wrap; }
  .guide-body { overflow-y: auto; display: flex; flex-direction: column; gap: 0.65rem; padding-right: 0.25rem; }
  .step-list, .starter-list { display: flex; flex-direction: column; gap: 0.55rem; }
  .recessed-box {
    background: var(--panel-recessed);
    border: 1.5px solid var(--brass-dark);
    padding: 0.65rem 0.8rem;
    border-radius: 5px;
    display: flex;
    flex-direction: column;
    gap: 0.35rem;
  }
  .recessed-box p { margin: 0; font-size: 0.84rem; color: var(--parchment-dim); line-height: 1.45; }
  .row { display: flex; gap: 0.5rem; align-items: center; flex-wrap: wrap; }
  .between { justify-content: space-between; }
  .res-row { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; border-top: 1px solid rgba(212, 175, 90, 0.18); padding-top: 0.45rem; }
  .res-row:first-child { border-top: 0; padding-top: 0; }
  .res-title { font-weight: 600; font-size: 0.88rem; color: var(--parchment); }
  .tag { font-family: var(--font-pixel); font-size: 0.72rem; color: var(--brass); margin-left: 0.35rem; }
  .badge-ok { font-family: var(--font-pixel); font-size: 0.72rem; color: var(--mint); }
  .badge-warn { font-family: var(--font-pixel); font-size: 0.72rem; color: var(--tangerine); }
  .ok-txt { color: var(--mint); }
  .err-txt { color: var(--crimson); }
  .sm { padding: 0.25rem 0.55rem; font-size: 0.76rem; }
  .sm-btn { padding: 0.32rem 0.68rem; font-size: 0.78rem; white-space: nowrap; }
  .cheat-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  .cheat-table th, .cheat-table td { text-align: left; padding: 0.4rem 0.45rem; border-bottom: 1px solid rgba(212, 175, 90, 0.2); }
  .cheat-table th { color: var(--brass); font-family: var(--font-pixel); font-size: 0.74rem; }
</style>

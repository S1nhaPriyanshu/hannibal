<script>
  import { onMount, tick } from 'svelte';
  import gsap from 'gsap';

  let theme = $state('dark-academia');
  let probe = $state(null);
  let sourceTab = $state('ref');
  let refInput = $state('unsloth/Qwen3-30B-A3B-GGUF');
  let quantInput = $state('');
  let scanDirInput = $state('');
  let scannedFiles = $state([]);
  let scanning = $state(false);

  let ctx = $state(8192);
  let kvType = $state('q8_0');
  let workload = $state('balanced');
  let vramMargin = $state(1024);
  let strategyMode = $state('layer_split');

  let listing = $state(null);
  let geometry = $state(null);
  let planResult = $state(null);
  let loading = $state(false);
  let errorMsg = $state('');
  let copied = $state(false);

  let mascotState = $derived.by(() => {
    if (errorMsg) return 'panic';
    if (loading || scanning) return 'reading';
    const cand = activeCandidate();
    if (cand?.ram_budget?.verdict === 'thrash') return 'panic';
    if (!geometry && !listing) return 'sleep';
    return 'idle';
  });

  $effect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  });

  onMount(async () => {
    try {
      const res = await fetch('/api/probe');
      if (res.ok) probe = await res.json();
    } catch (e) {
      errorMsg = String(e);
    }
  });

  async function scanLocalFolder() {
    if (!scanDirInput.trim()) return;
    scanning = true;
    errorMsg = '';
    try {
      const res = await fetch('/api/scan-dir', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: scanDirInput.trim() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Folder scan failed');
      scannedFiles = data.files || [];
    } catch (e) {
      errorMsg = e.message || String(e);
    } finally {
      scanning = false;
    }
  }

  async function runInspectAndPlan(selectedQuant = quantInput) {
    loading = true;
    errorMsg = '';
    listing = null;
    try {
      const inspRes = await fetch('/api/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ref: refInput,
          quant: selectedQuant || null,
          ctx,
          ctk: kvType,
          ctv: kvType,
        }),
      });
      const inspData = await inspRes.json();
      if (!inspRes.ok) throw new Error(inspData.detail || 'Inspect failed');

      if (inspData.listing) {
        listing = inspData.listing;
        geometry = null;
        planResult = null;
        return;
      }

      geometry = inspData.geometry;
      const planRes = await fetch('/api/plan', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ref: refInput,
          quant: selectedQuant || null,
          ctx,
          ctk: kvType,
          ctv: kvType,
          workload,
          vram_margin_mib: [Number(vramMargin) || 1024],
        }),
      });
      const planData = await planRes.json();
      if (!planRes.ok) throw new Error(planData.detail || 'Plan failed');
      planResult = planData.plan;
      strategyMode =
        planResult?.recommended?.strategy === 'lru_cache' ? 'lru_cache' : 'layer_split';

      await tick();
      gsap.from('.shelf-tile', {
        y: 12,
        opacity: 0,
        duration: 0.28,
        stagger: 0.012,
        ease: 'power2.out',
        clearProps: 'all',
      });
    } catch (e) {
      errorMsg = e.message || String(e);
    } finally {
      loading = false;
    }
  }

  function activeCandidate() {
    if (!planResult?.candidates?.length) return null;
    return (
      planResult.candidates.find((c) => c.strategy === strategyMode) ||
      planResult.recommended ||
      planResult.candidates[0]
    );
  }

  async function copyCmd(args) {
    await navigator.clipboard.writeText(`llama-server ${args.join(' ')}`);
    copied = true;
    setTimeout(() => (copied = false), 1500);
  }

  function mib(bytes) {
    return (bytes / (1024 * 1024)).toFixed(0);
  }

  function pct(used, total) {
    if (!total || total <= 0) return 0;
    return Math.min(100, Math.max(0, Math.round((used / total) * 100)));
  }
</script>

<svg width="0" height="0" style="position:absolute">
  <filter id="ink-bleed">
    <feTurbulence type="fractalNoise" baseFrequency="0.04" numOctaves="3" result="noise" />
    <feDisplacementMap in="SourceGraphic" in2="noise" scale="2.2" />
  </filter>
</svg>

<div class="study-backdrop">
  <main class="container">
    <header class="topbar">
      <div class="brand">
        <img
          class="mascot"
          src="/assets/mascot/owl_{mascotState}@4x.png"
          alt="Hannibal Owl ({mascotState})"
        />
        <div>
          <h1>Hannibal</h1>
          <p class="subtitle">Universal MoE Inspector &amp; Hybrid Offload Study</p>
        </div>
      </div>
      <div class="theme-box">
        <img class="pixel-icon" src="/assets/icons/pixelarticons/moon.svg" alt="" />
        <select bind:value={theme} aria-label="Theme">
          <option value="dark-academia">Dark Academia</option>
          <option value="minimalist-dark">Minimalist Dark</option>
        </select>
      </div>
    </header>

    {#if probe}
      <section class="oak-panel hw-strip">
        {#each probe.gpus as g}
          <span class="pill">
            <img class="pixel-icon" src="/assets/icons/pixelarticons/gpu.svg" alt="" />
            GPU {g.index}: {g.name} ({g.total_mib ?? '?'} MiB)
          </span>
        {/each}
        <span class="pill">
          <img class="pixel-icon" src="/assets/icons/pixelarticons/memory-stick.svg" alt="" />
          RAM: {probe.memory.available_mib} / {probe.memory.total_mib} MiB
        </span>
        <span class="pill">
          <img class="pixel-icon" src="/assets/icons/pixelarticons/cpu.svg" alt="" />
          CPU: {probe.cpu.physical}P / {probe.cpu.logical}L
        </span>
        {#if probe.bandwidth}
          <span class="pill">
            <img class="pixel-icon" src="/assets/icons/pixelarticons/zap.svg" alt="" />
            RAM BW: {probe.bandwidth.multi_thread_gbps} GB/s
          </span>
        {/if}
      </section>
    {/if}

    <section class="oak-panel card">
      <div class="row tabs">
        <button
          class="btn-retro"
          class:active={sourceTab === 'ref'}
          onclick={() => (sourceTab = 'ref')}
        >
          <img class="pixel-icon" src="/assets/icons/pixelarticons/search.svg" alt="" />
          HF Repo / Local File
        </button>
        <button
          class="btn-retro"
          class:active={sourceTab === 'dir'}
          onclick={() => (sourceTab = 'dir')}
        >
          <img class="pixel-icon" src="/assets/icons/pixelarticons/folder.svg" alt="" />
          Scan Local Folder
        </button>
      </div>

      {#if sourceTab === 'ref'}
        <div class="row">
          <input
            class="grow"
            bind:value={refInput}
            placeholder="Paste HF repo (owner/repo), HF URL, or local .gguf path"
          />
          <input class="short" bind:value={quantInput} placeholder="Quant (optional)" />
          <button
            class="btn-wax"
            onclick={() => runInspectAndPlan(quantInput)}
            disabled={loading}
          >
            {loading ? 'Analyzing...' : 'Inspect & Plan'}
          </button>
        </div>
      {:else}
        <div class="row">
          <input
            class="grow"
            bind:value={scanDirInput}
            placeholder="Enter local folder path containing .gguf models (e.g. ~/models)"
          />
          <button class="btn-retro" onclick={scanLocalFolder} disabled={scanning}>
            {scanning ? 'Scanning...' : 'Scan Folder'}
          </button>
        </div>
        {#if scannedFiles.length}
          <div class="scan-list">
            {#each scannedFiles.filter((f) => !f.is_mmproj) as f}
              <button
                class="btn-retro scan-item"
                onclick={() => {
                  refInput = f.path;
                  quantInput = '';
                  sourceTab = 'ref';
                  runInspectAndPlan('');
                }}
              >
                <span>{f.name}</span>
                <small>{(f.size_bytes / 1024 ** 3).toFixed(2)} GiB</small>
              </button>
            {/each}
          </div>
        {/if}
      {/if}

      <div class="row opts">
        <label>Ctx <input type="number" bind:value={ctx} step="1024" min="512" /></label>
        <label>
          KV
          <select bind:value={kvType}>
            <option value="q8_0">q8_0</option>
            <option value="f16">f16</option>
            <option value="q4_0">q4_0</option>
          </select>
        </label>
        <label>
          Workload
          <select bind:value={workload}>
            <option value="balanced">balanced</option>
            <option value="decode">decode</option>
            <option value="prefill">prefill</option>
          </select>
        </label>
        <label>Margin (MiB) <input type="number" bind:value={vramMargin} step="128" /></label>
      </div>
    </section>

    {#if errorMsg}
      <div class="parchment-card error-card">{errorMsg}</div>
    {/if}

    {#if listing}
      <section class="parchment-card card">
        <h2>Available Quants in {listing.repo_id}</h2>
        <table>
          <thead>
            <tr><th>Quant</th><th>Size</th><th>Shards</th><th></th></tr>
          </thead>
          <tbody>
            {#each listing.quants as q}
              <tr>
                <td><strong>{q.label}</strong></td>
                <td>{(q.total_bytes / 1024 ** 3).toFixed(2)} GiB</td>
                <td>{q.shards}</td>
                <td>
                  <button
                    class="btn-retro"
                    onclick={() => {
                      quantInput = q.label;
                      runInspectAndPlan(q.label);
                    }}
                  >
                    Select
                  </button>
                </td>
              </tr>
            {/each}
          </tbody>
        </table>
      </section>
    {/if}

    {#if geometry && planResult}
      {@const cand = activeCandidate()}
      <section class="leather-panel card">
        <div class="row between">
          <div>
            <h2>{geometry.arch} · {geometry.display_name}</h2>
            <p class="subtitle">
              {geometry.is_moe
                ? `MoE ${geometry.n_expert}E / ${geometry.n_expert_used}A`
                : 'Dense'} · {geometry.n_layers} layers · Active decode set: {planResult.active_decode_set_mib} MiB
            </p>
          </div>
          <div class="row">
            <button
              class="btn-retro"
              class:active={strategyMode === 'layer_split'}
              onclick={() => (strategyMode = 'layer_split')}
            >
              Layer Split
            </button>
            <button
              class="btn-retro"
              class:active={strategyMode === 'lru_cache'}
              onclick={() => (strategyMode = 'lru_cache')}
            >
              GPU LRU Cache
            </button>
          </div>
        </div>

        {#if cand}
          <div class="metrics">
            <div class="oak-panel metric">
              <span class="label">Est. Decode</span>
              <strong>{cand.roofline.decode_tok_s} tok/s</strong>
              <small>bottleneck: {cand.roofline.bottleneck}</small>
            </div>
            <div class="oak-panel metric">
              <span class="label">RAM ({cand.ram_budget.verdict.toUpperCase()})</span>
              <strong>{cand.ram_budget.required_mib} / {cand.ram_budget.available_mib} MiB</strong>
              <div class="meter-track">
                <div
                  class="meter-fill {cand.ram_budget.verdict === 'thrash'
                    ? 'danger'
                    : cand.ram_budget.verdict === 'tight'
                      ? 'warn'
                      : ''}"
                  style="width: {pct(cand.ram_budget.required_mib, cand.ram_budget.available_mib)}%"
                ></div>
              </div>
            </div>
            {#each cand.gpu_allocations as g}
              <div class="oak-panel metric">
                <span class="label">GPU {g.index} VRAM</span>
                <strong>{g.used_vram_mib} / {g.usable_mib} MiB</strong>
                <div class="meter-track">
                  <div
                    class="meter-fill {g.headroom_mib < 0 ? 'danger' : ''}"
                    style="width: {pct(g.used_vram_mib, g.usable_mib)}%"
                  ></div>
                </div>
              </div>
            {/each}
          </div>

          <div class="crt-screen cmd-box">
            <code>$ llama-server {cand.cli_args.join(' ')}</code>
            <button class="btn-retro" onclick={() => copyCmd(cand.cli_args)}>
              <img class="pixel-icon" src="/assets/icons/pixelarticons/copy.svg" alt="" />
              {copied ? 'Copied' : 'Copy'}
            </button>
          </div>

          <h3>Dynamic {geometry.n_layers}-Layer Bookshelf</h3>
          <div class="shelf">
            {#each geometry.layers as layer}
              {@const isCpu =
                cand.strategy === 'lru_cache'
                  ? true
                  : cand.n_cpu_moe !== null && layer.index < cand.n_cpu_moe}
              <div
                class="shelf-tile {cand.strategy === 'lru_cache'
                  ? 'cache'
                  : isCpu
                    ? 'cpu'
                    : 'gpu'}"
              >
                <span class="idx">L{layer.index}</span>
                <span class="kind">{layer.kind.replace('attn_', '').toUpperCase()}</span>
                <span class="sz">{mib(layer.expert_bytes)}M</span>
              </div>
            {/each}
          </div>
        {/if}

        {#if planResult.quant_advice?.length}
          <div class="parchment-card advice">
            {#each planResult.quant_advice as adv}
              <div><strong>Quant Advice:</strong> {adv.suggested_label} — {adv.reason}</div>
            {/each}
          </div>
        {/if}
      </section>
    {/if}
  </main>
</div>

<style>
  .container { max-width: 1140px; margin: 0 auto; padding: 1.5rem; }
  .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; }
  .brand { display: flex; align-items: center; gap: 0.85rem; }
  .mascot { width: 56px; height: 56px; image-rendering: pixelated; }
  h1 { margin: 0; font-family: var(--font-display); font-size: 2rem; color: var(--brass); letter-spacing: 0.04em; }
  h2 { margin: 0 0 0.25rem; font-family: var(--font-display); font-size: 1.35rem; }
  h3 { margin: 1.25rem 0 0.5rem; font-family: var(--font-display); font-size: 1.1rem; color: var(--brass); }
  .subtitle { margin: 0; color: var(--parchment-dim); font-size: 0.92rem; }
  .theme-box { display: flex; align-items: center; gap: 0.5rem; }
  .hw-strip { display: flex; flex-wrap: wrap; gap: 0.5rem; padding: 0.7rem 1rem; margin-bottom: 1rem; }
  .pill { display: inline-flex; align-items: center; gap: 0.35rem; background: rgba(15, 12, 9, 0.55); border: 1px solid var(--brass-dark); padding: 0.25rem 0.6rem; border-radius: 4px; font-size: 0.85rem; }
  .card { padding: 1.1rem; margin-bottom: 1rem; }
  .tabs { margin-bottom: 0.75rem; }
  .row { display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; }
  .between { justify-content: space-between; }
  .opts { margin-top: 0.85rem; font-size: 0.88rem; color: var(--parchment-dim); }
  .grow { flex: 1; min-width: 260px; }
  .short { width: 150px; }
  input, select { background: #14100d; color: var(--parchment); border: 1px solid var(--brass-dark); border-radius: 4px; padding: 0.45rem 0.65rem; font-family: var(--font-body); }
  .scan-list { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.75rem; }
  .scan-item { flex-direction: column; align-items: flex-start; font-size: 0.82rem; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 0.75rem; margin: 1rem 0; }
  .metric { padding: 0.75rem; display: flex; flex-direction: column; gap: 0.35rem; }
  .metric .label { font-size: 0.8rem; color: var(--parchment-dim); }
  .cmd-box { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; padding: 0.7rem 0.9rem; overflow-x: auto; }
  .shelf { display: grid; grid-template-columns: repeat(auto-fill, minmax(72px, 1fr)); gap: 0.45rem; }
  .shelf-tile { padding: 0.45rem 0.3rem; border-radius: 4px; font-family: var(--font-pixel); font-size: 0.74rem; display: flex; flex-direction: column; align-items: center; border: 2px solid transparent; box-shadow: 2px 2px 0 #0b0907; }
  .shelf-tile.gpu { background: color-mix(in srgb, var(--sage) 28%, var(--oak)); border-color: var(--sage); }
  .shelf-tile.cpu { background: color-mix(in srgb, var(--slate-cpu) 32%, var(--oak)); border-color: var(--slate-cpu); }
  .shelf-tile.cache { background: color-mix(in srgb, var(--candle) 22%, var(--oak)); border-color: var(--candle); }
  .error-card { padding: 0.8rem 1rem; margin-bottom: 1rem; border-color: var(--oxblood-bright); color: var(--oxblood); font-weight: 700; }
  .advice { margin-top: 1rem; padding: 0.8rem 1rem; font-size: 0.92rem; }
  table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
  th, td { text-align: left; padding: 0.45rem; border-bottom: 1px solid rgba(140, 109, 50, 0.35); }
</style>

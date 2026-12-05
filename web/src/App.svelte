<script>
  import { onMount } from 'svelte';

  let theme = $state('obsidian-gold');
  let probe = $state(null);
  let refInput = $state('unsloth/Qwen3-30B-A3B-GGUF');
  let quantInput = $state('');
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
      if (planResult?.recommended?.strategy === 'lru_cache') {
        strategyMode = 'lru_cache';
      } else {
        strategyMode = 'layer_split';
      }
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
</script>

<main class="container">
  <header class="topbar">
    <div>
      <h1>Hannibal</h1>
      <p class="subtitle">Universal MoE Inspector &amp; Hybrid Offload Solver</p>
    </div>
    <div class="theme-box">
      <label for="theme-sel">Theme</label>
      <select id="theme-sel" bind:value={theme}>
        <option value="obsidian-gold">Obsidian Gold</option>
        <option value="minimalist-dark">Minimalist Dark</option>
      </select>
    </div>
  </header>

  {#if probe}
    <section class="hw-strip">
      {#each probe.gpus as g}
        <span class="pill">GPU {g.index}: {g.name} ({g.total_mib ?? '?'} MiB)</span>
      {/each}
      <span class="pill">RAM: {probe.memory.available_mib} / {probe.memory.total_mib} MiB</span>
      <span class="pill">CPU: {probe.cpu.physical}P / {probe.cpu.logical}L</span>
      {#if probe.bandwidth}
        <span class="pill">RAM BW: {probe.bandwidth.multi_thread_gbps} GB/s</span>
      {/if}
    </section>
  {/if}

  <section class="card controls">
    <div class="row">
      <input
        class="grow"
        bind:value={refInput}
        placeholder="Paste HF repo (owner/repo), HF URL, or local .gguf path"
      />
      <input class="short" bind:value={quantInput} placeholder="Quant (optional)" />
      <button onclick={() => runInspectAndPlan(quantInput)} disabled={loading}>
        {loading ? 'Analyzing...' : 'Inspect & Plan'}
      </button>
    </div>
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
    <div class="error">{errorMsg}</div>
  {/if}

  {#if listing}
    <section class="card">
      <h2>Available Quants in {listing.repo_id}</h2>
      <table>
        <thead>
          <tr><th>Quant</th><th>Size</th><th>Shards</th><th></th></tr>
        </thead>
        <tbody>
          {#each listing.quants as q}
            <tr>
              <td>{q.label}</td>
              <td>{(q.total_bytes / 1024 ** 3).toFixed(2)} GiB</td>
              <td>{q.shards}</td>
              <td>
                <button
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
    <section class="card">
      <div class="row between">
        <div>
          <h2>{geometry.arch} · {geometry.display_name}</h2>
          <p class="subtitle">
            {geometry.is_moe
              ? `MoE ${geometry.n_expert}E / ${geometry.n_expert_used}A`
              : 'Dense'} · {geometry.n_layers} layers · Active decode set: {planResult.active_decode_set_mib} MiB
          </p>
        </div>
        <div class="toggle">
          <button
            class:active={strategyMode === 'layer_split'}
            onclick={() => (strategyMode = 'layer_split')}
          >
            Layer Split
          </button>
          <button
            class:active={strategyMode === 'lru_cache'}
            onclick={() => (strategyMode = 'lru_cache')}
          >
            GPU LRU Cache
          </button>
        </div>
      </div>

      {#if cand}
        <div class="metrics">
          <div class="metric">
            <span class="label">Est. Decode</span>
            <strong>{cand.roofline.decode_tok_s} tok/s</strong>
            <small>bottleneck: {cand.roofline.bottleneck}</small>
          </div>
          <div class="metric">
            <span class="label">RAM Verdict</span>
            <strong class="verdict-{cand.ram_budget.verdict}">
              {cand.ram_budget.verdict.toUpperCase()}
            </strong>
            <small>{cand.ram_budget.required_mib} / {cand.ram_budget.available_mib} MiB</small>
          </div>
          {#each cand.gpu_allocations as g}
            <div class="metric">
              <span class="label">GPU {g.index} VRAM</span>
              <strong>{g.used_vram_mib} / {g.usable_mib} MiB</strong>
              <small>headroom: {g.headroom_mib} MiB</small>
            </div>
          {/each}
        </div>

        <div class="cmd-box">
          <code>llama-server {cand.cli_args.join(' ')}</code>
          <button onclick={() => copyCmd(cand.cli_args)}>{copied ? 'Copied' : 'Copy'}</button>
        </div>

        <h3>Dynamic {geometry.n_layers}-Layer Shelf</h3>
        <div class="shelf">
          {#each geometry.layers as layer}
            {@const isCpu =
              cand.strategy === 'lru_cache'
                ? true
                : cand.n_cpu_moe !== null && layer.index < cand.n_cpu_moe}
            <div class="tile {cand.strategy === 'lru_cache' ? 'cache' : isCpu ? 'cpu' : 'gpu'}">
              <span class="idx">L{layer.index}</span>
              <span class="kind">{layer.kind.replace('attn_', '').toUpperCase()}</span>
              <span class="sz">{mib(layer.expert_bytes)}M</span>
            </div>
          {/each}
        </div>
      {/if}

      {#if planResult.quant_advice?.length}
        <div class="advice">
          {#each planResult.quant_advice as adv}
            <div>Quant advice: <strong>{adv.suggested_label}</strong> — {adv.reason}</div>
          {/each}
        </div>
      {/if}
    </section>
  {/if}
</main>

<style>
  .container { max-width: 1120px; margin: 0 auto; padding: 1.5rem; }
  .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; }
  h1 { margin: 0; font-size: 1.6rem; color: var(--accent); }
  h2 { margin: 0 0 0.25rem; font-size: 1.2rem; }
  h3 { margin: 1.25rem 0 0.5rem; font-size: 1rem; }
  .subtitle { margin: 0; color: var(--muted); font-size: 0.9rem; }
  .hw-strip { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1rem; }
  .pill { background: var(--surface); border: 1px solid var(--border); padding: 0.3rem 0.65rem; border-radius: 999px; font-size: 0.82rem; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 1rem; margin-bottom: 1rem; }
  .row { display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; }
  .between { justify-content: space-between; }
  .opts { margin-top: 0.75rem; font-size: 0.85rem; color: var(--muted); }
  .grow { flex: 1; min-width: 260px; }
  .short { width: 150px; }
  input, select, button { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 0.45rem 0.7rem; }
  button { cursor: pointer; font-weight: 600; }
  button.active { border-color: var(--accent); color: var(--accent); }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; margin: 1rem 0; }
  .metric { background: var(--surface-2); padding: 0.75rem; border-radius: 8px; display: flex; flex-direction: column; }
  .metric .label { font-size: 0.78rem; color: var(--muted); }
  .verdict-fit { color: var(--ok); }
  .verdict-tight { color: var(--tight); }
  .verdict-thrash { color: var(--thrash); }
  .cmd-box { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; background: var(--bg); border: 1px solid var(--border); padding: 0.6rem 0.8rem; border-radius: 6px; font-size: 0.82rem; overflow-x: auto; }
  .shelf { display: grid; grid-template-columns: repeat(auto-fill, minmax(72px, 1fr)); gap: 0.4rem; }
  .tile { padding: 0.4rem; border-radius: 6px; font-size: 0.72rem; display: flex; flex-direction: column; align-items: center; border: 1px solid transparent; }
  .tile.gpu { background: color-mix(in srgb, var(--gpu) 25%, var(--surface-2)); border-color: var(--gpu); }
  .tile.cpu { background: color-mix(in srgb, var(--cpu) 25%, var(--surface-2)); border-color: var(--cpu); }
  .tile.cache { background: color-mix(in srgb, var(--cache) 22%, var(--surface-2)); border-color: var(--cache); }
  .error { background: color-mix(in srgb, var(--thrash) 20%, var(--surface)); border: 1px solid var(--thrash); padding: 0.75rem; border-radius: 8px; margin-bottom: 1rem; }
  .advice { margin-top: 1rem; padding: 0.75rem; border-radius: 8px; background: color-mix(in srgb, var(--tight) 15%, var(--surface-2)); border: 1px solid var(--tight); font-size: 0.88rem; }
  table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
  th, td { text-align: left; padding: 0.45rem; border-bottom: 1px solid var(--border); }
</style>

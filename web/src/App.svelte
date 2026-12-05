<script>
  import { onMount, tick } from 'svelte';
  import gsap from 'gsap';
  import HannibalCrest from './components/HannibalCrest.svelte';
  import RotaryDial from './components/RotaryDial.svelte';
  import RockerSwitch from './components/RockerSwitch.svelte';
  import LedVuMeter from './components/LedVuMeter.svelte';
  import Odometer from './components/Odometer.svelte';
  import TacticalLayerCard from './components/TacticalLayerCard.svelte';
  import {
    playArcadeThump,
    playMechanicalClick,
    playSuccessChime,
    playThrashBuzz,
    setMuted,
  } from './lib/sfx.js';

  let theme = $state('cartographer');
  let themeMenuOpen = $state(false);
  let sfxMuted = $state(false);
  let probe = $state(null);
  let sourceTab = $state('ref');
  let localModels = $state([]);
  let selectedMmproj = $state(null);
  let serverStatus = $state(null);
  let launching = $state(false);
  let refInput = $state('unsloth/Qwen3-30B-A3B-GGUF');
  let quantInput = $state('');
  let scanDirInput = $state('');
  let scannedFiles = $state([]);
  let scanning = $state(false);

  let ctx = $state(8192);
  let kvType = $state('q8_0');
  let workload = $state('balanced');
  let vramMargin = $state(1024);
  let useLruCache = $state(false);

  let listing = $state(null);
  let geometry = $state(null);
  let planResult = $state(null);
  let selectedLayer = $state(null);
  let loading = $state(false);
  let errorMsg = $state('');
  let copied = $state(false);
  let sparkActive = $state(false);

  const ctxOptions = [
    { label: '4K', value: 4096 },
    { label: '8K', value: 8192 },
    { label: '16K', value: 16384 },
    { label: '32K', value: 32768 },
  ];
  const marginOptions = [
    { label: '512M', value: 512 },
    { label: '1024M', value: 1024 },
    { label: '1536M', value: 1536 },
  ];

  let strategyMode = $derived(useLruCache ? 'lru_cache' : 'layer_split');

  let crestStatus = $derived.by(() => {
    if (loading || scanning) return 'busy';
    if (errorMsg) return 'thrash';
    const cand = activeCandidate();
    if (cand?.ram_budget?.verdict === 'thrash') return 'thrash';
    return 'idle';
  });

  $effect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  });

  function toggleMute() {
    sfxMuted = !sfxMuted;
    setMuted(sfxMuted);
    if (!sfxMuted) playMechanicalClick();
  }

  onMount(async () => {
    try {
      const [probeRes, localRes, statusRes] = await Promise.all([
        fetch('/api/probe'),
        fetch('/api/local-models'),
        fetch('/api/status'),
      ]);
      if (probeRes.ok) probe = await probeRes.json();
      if (localRes.ok) {
        const ldata = await localRes.json();
        localModels = ldata.models || [];
        if (localModels.length > 0) sourceTab = 'local';
      }
      if (statusRes.ok) serverStatus = await statusRes.json();
    } catch (e) {
      errorMsg = String(e);
    }
  });

  async function launchModel(cand) {
    if (!cand) return;
    playArcadeThump();
    launching = true;
    errorMsg = '';
    try {
      const res = await fetch('/api/launch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: geometry?.display_name || refInput,
          gguf_path: refInput,
          mmproj_path: selectedMmproj,
          cli_args: cand.cli_args,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Launch failed');
      serverStatus = data;
      playSuccessChime();
    } catch (e) {
      errorMsg = e.message || String(e);
      playThrashBuzz();
    } finally {
      launching = false;
    }
  }

  async function stopServer() {
    playMechanicalClick();
    const res = await fetch('/api/stop', { method: 'POST' });
    if (res.ok) serverStatus = await res.json();
  }

  async function scanLocalFolder() {
    if (!scanDirInput.trim()) return;
    playMechanicalClick();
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
      playThrashBuzz();
    } finally {
      scanning = false;
    }
  }

  async function runInspectAndPlan(selectedQuant = quantInput) {
    playArcadeThump();
    sparkActive = true;
    setTimeout(() => (sparkActive = false), 360);

    loading = true;
    errorMsg = '';
    listing = null;
    selectedLayer = null;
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
        playSuccessChime();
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
      useLruCache = planResult?.recommended?.strategy === 'lru_cache';
      selectedLayer = geometry?.layers?.[0] ?? null;

      if (activeCandidate()?.ram_budget?.verdict === 'thrash') {
        playThrashBuzz();
      } else {
        playSuccessChime();
      }

      await tick();
      gsap.from('.shelf-tile', {
        y: 14,
        opacity: 0,
        duration: 0.25,
        stagger: 0.01,
        ease: 'back.out(1.4)',
        clearProps: 'all',
      });
    } catch (e) {
      errorMsg = e.message || String(e);
      playThrashBuzz();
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
    playSuccessChime();
    copied = true;
    setTimeout(() => (copied = false), 1500);
  }
</script>

<div class="carto-backdrop">
  <main class="container">
    <header class="topbar">
      <div class="brand">
        <HannibalCrest status={crestStatus} />
        <div>
          <h1>Hannibal</h1>
          <p class="subtitle">Universal MoE Switchboard</p>
        </div>
      </div>

      <div class="row">
        <button class="btn-keycap" onclick={toggleMute} title="Toggle mechanical SFX">
          <img class="pixel-icon" src="/assets/icons/pixelarticons/zap.svg" alt="" />
          {sfxMuted ? 'SFX: OFF' : 'SFX: ON'}
        </button>
        <div class="theme-dropdown">
          <button
            type="button"
            class="btn-keycap"
            onclick={() => {
              playMechanicalClick();
              themeMenuOpen = !themeMenuOpen;
            }}
          >
            <span>{theme === 'cartographer' ? 'Cartographer' : 'Minimalist Dark'}</span>
            <span class="caret">▾</span>
          </button>
          {#if themeMenuOpen}
            <div class="theme-menu">
              <button
                type="button"
                class="theme-opt"
                class:active={theme === 'cartographer'}
                onclick={() => {
                  theme = 'cartographer';
                  themeMenuOpen = false;
                  playMechanicalClick();
                }}
              >
                Cartographer
              </button>
              <button
                type="button"
                class="theme-opt"
                class:active={theme === 'minimalist-dark'}
                onclick={() => {
                  theme = 'minimalist-dark';
                  themeMenuOpen = false;
                  playMechanicalClick();
                }}
              >
                Minimalist Dark
              </button>
            </div>
          {/if}
        </div>
      </div>
    </header>

    {#if probe}
      <section class="switchboard-panel hw-strip">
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
            BW: {probe.bandwidth.multi_thread_gbps} GB/s
          </span>
        {/if}
      </section>
    {/if}

    <section class="switchboard-panel card">
      <div class="row tabs">
        <button
          class="btn-keycap"
          class:active={sourceTab === 'local'}
          onclick={() => {
            playMechanicalClick();
            sourceTab = 'local';
          }}
        >
          <img class="pixel-icon" src="/assets/icons/pixelarticons/server.svg" alt="" />
          My Local Models ({localModels.length})
        </button>
        <button
          class="btn-keycap"
          class:active={sourceTab === 'ref'}
          onclick={() => {
            playMechanicalClick();
            sourceTab = 'ref';
          }}
        >
          <img class="pixel-icon" src="/assets/icons/pixelarticons/search.svg" alt="" />
          HF Repo / Local File
        </button>
        <button
          class="btn-keycap"
          class:active={sourceTab === 'dir'}
          onclick={() => {
            playMechanicalClick();
            sourceTab = 'dir';
          }}
        >
          <img class="pixel-icon" src="/assets/icons/pixelarticons/folder.svg" alt="" />
          Scan Local Folder
        </button>
      </div>

      {#if sourceTab === 'local'}
        {#if localModels.length}
          <div class="scan-list">
            {#each localModels as m}
              <button
                class="btn-keycap scan-item"
                onclick={() => {
                  refInput = m.path;
                  selectedMmproj = m.mmproj || null;
                  quantInput = '';
                  runInspectAndPlan('');
                }}
              >
                <span>{m.alias}</span>
                <small>{(m.size_bytes / 1024 ** 3).toFixed(2)} GiB {m.exists ? '' : '(missing)'}</small>
              </button>
            {/each}
          </div>
        {:else}
          <p class="subtitle">
            No local models configured yet. Register models with <code>hannibal config add-model</code> or use <strong>Scan Local Folder</strong>.
          </p>
        {/if}
      {:else if sourceTab === 'ref'}
        <div class="row">
          <input
            class="grow"
            bind:value={refInput}
            placeholder="Paste HF repo (owner/repo), HF URL, or local .gguf path"
          />
          <input class="short" bind:value={quantInput} placeholder="Quant (optional)" />
          <div class="arcade-wrap">
            <button
              class="btn-arcade"
              onclick={() => runInspectAndPlan(quantInput)}
              disabled={loading}
            >
              {loading ? 'Probing...' : 'Inspect & Plan'}
            </button>
            {#if sparkActive}
              <span class="spark s1"></span>
              <span class="spark s2"></span>
              <span class="spark s3"></span>
              <span class="spark s4"></span>
            {/if}
          </div>
        </div>
      {:else}
        <div class="row">
          <input
            class="grow"
            bind:value={scanDirInput}
            placeholder="Enter local folder path containing .gguf models"
          />
          <button class="btn-arcade" onclick={scanLocalFolder} disabled={scanning}>
            {scanning ? 'Scanning...' : 'Scan Folder'}
          </button>
        </div>
        {#if scannedFiles.length}
          <div class="scan-list">
            {#each scannedFiles.filter((f) => !f.is_mmproj) as f}
              <button
                class="btn-keycap scan-item"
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

      <div class="dial-deck">
        <RotaryDial label="Context" options={ctxOptions} bind:value={ctx} />
        <RotaryDial label="VRAM Margin" options={marginOptions} bind:value={vramMargin} />

        <div class="keycap-group">
          <span class="group-lbl">KV Cache</span>
          <div class="row">
            {#each ['q8_0', 'f16', 'q4_0'] as k}
              <button
                class="btn-keycap"
                class:active={kvType === k}
                onclick={() => {
                  playMechanicalClick();
                  kvType = k;
                }}
              >
                {k}
              </button>
            {/each}
          </div>
        </div>

        <div class="keycap-group">
          <span class="group-lbl">Workload</span>
          <div class="row">
            {#each ['balanced', 'decode', 'prefill'] as w}
              <button
                class="btn-keycap"
                class:active={workload === w}
                onclick={() => {
                  playMechanicalClick();
                  workload = w;
                }}
              >
                {w}
              </button>
            {/each}
          </div>
        </div>
      </div>
    </section>

    {#if errorMsg}
      <div class="ledger-card error-card">{errorMsg}</div>
    {/if}

    {#if listing}
      <section class="ledger-card card">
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
                    class="btn-keycap"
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
      <section class="switchboard-panel card">
        <div class="row between">
          <div>
            <h2>{geometry.arch} · {geometry.display_name}</h2>
            <p class="subtitle">
              {geometry.is_moe
                ? `MoE ${geometry.n_expert}E / ${geometry.n_expert_used}A`
                : 'Dense'} · {geometry.n_layers} layers · Active decode set: {planResult.active_decode_set_mib} MiB
            </p>
          </div>
          <RockerSwitch
            leftLabel="Layer Split"
            rightLabel="LRU Cache"
            bind:checked={useLruCache}
          />
        </div>

        {#if cand}
          <div class="metrics">
            <div class="recessed-box">
              <span class="group-lbl">Est. Decode ({cand.roofline.bottleneck})</span>
              <Odometer value={cand.roofline.decode_tok_s} unit="tok/s" />
            </div>

            <div class="recessed-box">
              <div class="row between">
                <span class="group-lbl">Host RAM ({cand.ram_budget.verdict.toUpperCase()})</span>
                <small>{cand.ram_budget.required_mib} / {cand.ram_budget.available_mib} MiB</small>
              </div>
              <LedVuMeter
                used={cand.ram_budget.required_mib}
                total={cand.ram_budget.available_mib}
                verdict={cand.ram_budget.verdict}
              />
            </div>

            {#each cand.gpu_allocations as g}
              <div class="recessed-box">
                <div class="row between">
                  <span class="group-lbl">GPU {g.index} VRAM</span>
                  <small>{g.used_vram_mib} / {g.usable_mib} MiB</small>
                </div>
                <LedVuMeter
                  used={g.used_vram_mib}
                  total={g.usable_mib}
                  verdict={g.headroom_mib < 0 ? 'thrash' : 'fit'}
                />
              </div>
            {/each}
          </div>

          <div class="crt-strip cmd-box">
            <code>$ llama-server {cand.cli_args.join(' ')}</code>
            <div class="row">
              <button class="btn-keycap" onclick={() => copyCmd(cand.cli_args)}>
                <img class="pixel-icon" src="/assets/icons/pixelarticons/copy.svg" alt="" />
                {copied ? 'Copied' : 'Copy'}
              </button>
              {#if refInput.endsWith('.gguf') || refInput.includes('/')}
                {#if serverStatus?.running}
                  <button class="btn-keycap" onclick={stopServer}>
                    Stop (PID {serverStatus.pid})
                  </button>
                {:else}
                  <button class="btn-arcade" onclick={() => launchModel(cand)} disabled={launching}>
                    {launching ? 'Starting...' : 'Launch'}
                  </button>
                {/if}
              {/if}
            </div>
          </div>

          <h3>Dynamic {geometry.n_layers}-Layer Tactical Deck</h3>
          <div class="shelf">
            {#each geometry.layers as layer}
              {@const isCpu =
                cand.strategy === 'lru_cache'
                  ? true
                  : cand.n_cpu_moe !== null && layer.index < cand.n_cpu_moe}
              <TacticalLayerCard
                {layer}
                placement={cand.strategy === 'lru_cache' ? 'cache' : isCpu ? 'cpu' : 'gpu'}
                selected={selectedLayer?.index === layer.index}
                onselect={(l) => (selectedLayer = l)}
              />
            {/each}
          </div>

          {#if selectedLayer}
            <div class="recessed-box loupe">
              <strong>Cartographer's Loupe — Layer {selectedLayer.index}</strong>
              <span>Kind: {selectedLayer.kind}</span>
              <span>Experts: {(selectedLayer.expert_bytes / 1048576).toFixed(1)} MiB</span>
              <span>Attn: {(selectedLayer.attn_bytes / 1048576).toFixed(1)} MiB</span>
              <span>k_dim/v_dim: {selectedLayer.k_dim}/{selectedLayer.v_dim}</span>
              <span>k_eq_v: {selectedLayer.k_eq_v ? 'yes' : 'no'}</span>
            </div>
          {/if}
        {/if}

        {#if planResult.quant_advice?.length}
          <div class="ledger-card advice">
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
  .container { max-width: 1160px; margin: 0 auto; padding: 1.5rem; }
  .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem; gap: 1rem; flex-wrap: wrap; }
  .brand { display: flex; align-items: center; gap: 0.9rem; }
  h1 { margin: 0; font-family: var(--font-display); font-size: 2.1rem; color: var(--brass); letter-spacing: 0.04em; }
  h2 { margin: 0 0 0.25rem; font-family: var(--font-display); font-size: 1.35rem; }
  h3 { margin: 1.25rem 0 0.6rem; font-family: var(--font-display); font-size: 1.12rem; color: var(--brass); }
  .subtitle { margin: 0; color: var(--parchment-dim); font-size: 0.9rem; }
  .hw-strip { display: flex; flex-wrap: wrap; gap: 0.5rem; padding: 0.65rem 1rem; margin-bottom: 1rem; }
  .pill { display: inline-flex; align-items: center; gap: 0.35rem; background: var(--panel-recessed); border: 1px solid var(--brass-dark); padding: 0.25rem 0.6rem; border-radius: 4px; font-size: 0.84rem; }
  .card { padding: 1.1rem; margin-bottom: 1rem; }
  .tabs { margin-bottom: 0.85rem; }
  .row { display: flex; gap: 0.55rem; flex-wrap: wrap; align-items: center; }
  .between { justify-content: space-between; }
  .grow { flex: 1; min-width: 260px; }
  .short { width: 150px; }
  input { background: var(--panel-recessed); color: var(--parchment); border: 1.5px solid var(--brass-dark); border-radius: 4px; padding: 0.45rem 0.65rem; font-family: var(--font-body); }
  .dial-deck { display: flex; flex-wrap: wrap; gap: 1.5rem; align-items: center; margin-top: 1rem; padding-top: 0.85rem; border-top: 1px solid var(--brass-dark); }
  .keycap-group { display: flex; flex-direction: column; gap: 0.35rem; }
  .group-lbl { font-family: var(--font-pixel); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--parchment-dim); }
  .scan-list { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.75rem; }
  .scan-item { flex-direction: column; align-items: flex-start; font-size: 0.82rem; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 0.75rem; margin: 1rem 0; }
  .recessed-box { background: var(--panel-recessed); border: 1.5px solid var(--brass-dark); padding: 0.7rem 0.85rem; border-radius: 5px; display: flex; flex-direction: column; gap: 0.45rem; }
  .cmd-box { display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; padding: 0.65rem 0.9rem; overflow-x: auto; }
  .shelf { display: grid; grid-template-columns: repeat(auto-fill, minmax(74px, 1fr)); gap: 0.45rem; }
  .loupe { margin-top: 0.85rem; flex-direction: row; flex-wrap: wrap; gap: 1rem; align-items: center; font-size: 0.88rem; }
  .theme-dropdown { position: relative; }
  .caret { font-size: 0.75rem; opacity: 0.8; }
  .theme-menu { position: absolute; right: 0; top: calc(100% + 6px); min-width: 165px; background: var(--panel-recessed); border: 2px solid var(--brass); border-radius: 5px; box-shadow: 4px 4px 0 #040806; z-index: 50; display: flex; flex-direction: column; overflow: hidden; }
  .theme-opt { background: transparent; color: var(--parchment); border: 0; padding: 0.5rem 0.75rem; text-align: left; font-family: var(--font-pixel); font-size: 0.84rem; cursor: pointer; }
  .theme-opt:hover { background: rgba(212, 175, 90, 0.16); }
  .theme-opt.active { background: var(--brass); color: #09100e; }
  .error-card { padding: 0.8rem 1rem; margin-bottom: 1rem; border-color: var(--crimson); color: #7f1d1d; font-weight: 700; }
  .advice { margin-top: 1rem; padding: 0.8rem 1rem; font-size: 0.92rem; }
  table { width: 100%; border-collapse: collapse; margin-top: 0.5rem; }
  th, td { text-align: left; padding: 0.45rem; border-bottom: 1px solid rgba(122, 100, 50, 0.35); }

  .arcade-wrap { position: relative; display: inline-flex; }
  .spark { position: absolute; width: 6px; height: 6px; border-radius: 50%; background: var(--tangerine); pointer-events: none; animation: spark-pop 0.35s ease-out forwards; }
  .s1 { top: -4px; left: 10%; --tx: -14px; --ty: -16px; }
  .s2 { top: -4px; right: 10%; --tx: 14px; --ty: -16px; }
  .s3 { bottom: -4px; left: 15%; --tx: -12px; --ty: 14px; }
  .s4 { bottom: -4px; right: 15%; --tx: 12px; --ty: 14px; }
  @keyframes spark-pop {
    from { transform: translate(0, 0) scale(1); opacity: 1; }
    to { transform: translate(var(--tx), var(--ty)) scale(0); opacity: 0; }
  }
</style>

<script>
  import { onMount, tick } from 'svelte';
  import gsap from 'gsap';
  import HannibalCrest from './components/HannibalCrest.svelte';
  import RotaryDial from './components/RotaryDial.svelte';
  import RockerSwitch from './components/RockerSwitch.svelte';
  import LedVuMeter from './components/LedVuMeter.svelte';
  import Odometer from './components/Odometer.svelte';
  import TacticalLayerCard from './components/TacticalLayerCard.svelte';
  import Sidebar from './components/Sidebar.svelte';
  import ChatCanvas from './components/ChatCanvas.svelte';
  import TerminalPane from './components/TerminalPane.svelte';
  import GuideModal from './components/GuideModal.svelte';
  import GlossaryReference from './components/GlossaryReference.svelte';
  import RulesSkillsPane from './components/RulesSkillsPane.svelte';
  import ImplementPane from './components/ImplementPane.svelte';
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

  // Panel visibility
  let showSidebar = $state(true);
  let showTerminal = $state(true);
  let showMission = $state(true);
  let showGuide = $state(false);
  let missionTab = $state('switchboard'); // 'switchboard' | 'orchestrator' | 'preview'

  // Hardware, Models & Downloads
  let probe = $state(null);
  let localModels = $state([]);
  let serverStatus = $state(null);
  let serverLogs = $state([]);
  let launching = $state(false);
  let downloadJobs = $state([]);
  let includeMmproj = $state(false);
  let runtimeInstall = $state({ status: 'idle', error: null, path: null });

  // Customizations & External-Planner -> Local-Executor
  let customItems = $state([]);
  let activeRulesCount = $state(0);
  let activeSkillsCount = $state(0);
  let customTokens = $state(0);
  let implementationMode = $state(false);
  let planText = $state('');
  let planSteps = $state([]);
  let proposedFiles = $state([]);
  let shellCommands = $state([]);
  let pendingPrompt = $state(null);

  // Chat & Workspace
  let chats = $state([]);
  let activeChatId = $state(`chat-${Date.now()}`);
  let chatMessages = $state([]);
  let chatAttachments = $state([]);
  let workspaceRoot = $state('');
  let workspaceTree = $state([]);
  let previewData = $state(null);

  // Switchboard / Solver
  let refInput = $state('unsloth/Qwen3-30B-A3B-GGUF');
  let quantInput = $state('');
  let selectedMmproj = $state(null);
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
    if (loading || launching) return 'busy';
    if (errorMsg || serverStatus?.thrashing) return 'thrash';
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
      const [probeRes, localRes, statusRes, chatsRes, dlRes] = await Promise.all([
        fetch('/api/probe'),
        fetch('/api/local-models'),
        fetch('/api/status'),
        fetch('/api/chats'),
        fetch('/api/models/downloads'),
      ]);
      if (probeRes.ok) probe = await probeRes.json();
      if (localRes.ok) {
        const ldata = await localRes.json();
        localModels = ldata.models || [];
      }
      if (statusRes.ok) serverStatus = await statusRes.json();
      if (chatsRes.ok) chats = await chatsRes.json();
      if (dlRes.ok) downloadJobs = (await dlRes.json()).jobs || [];
      await refreshCustomizations();
    } catch (e) {
      errorMsg = String(e);
    }

    const timer = setInterval(async () => {
      if (missionTab === 'orchestrator' || serverStatus?.running) {
        const [stRes, lgRes] = await Promise.all([fetch('/api/status'), fetch('/api/logs?tail=80')]);
        if (stRes.ok) serverStatus = await stRes.json();
        if (lgRes.ok) serverLogs = (await lgRes.json()).lines || [];
      }
      if (downloadJobs.some((j) => j.status === 'queued' || j.status === 'downloading')) {
        const prevActive = downloadJobs.filter((j) => j.status === 'queued' || j.status === 'downloading').map((j) => j.job_id);
        const dlRes = await fetch('/api/models/downloads');
        if (dlRes.ok) {
          downloadJobs = (await dlRes.json()).jobs || [];
          const newlyDone = downloadJobs.some((j) => prevActive.includes(j.job_id) && j.status === 'done');
          if (newlyDone) {
            playSuccessChime();
            await refreshLocalModels();
          }
        }
      }
      if (runtimeInstall.status === 'installing') {
        const rtRes = await fetch('/api/runtime/install-status');
        if (rtRes.ok) {
          runtimeInstall = await rtRes.json();
          if (runtimeInstall.status === 'done') {
            playSuccessChime();
            const pRes = await fetch('/api/probe');
            if (pRes.ok) probe = await pRes.json();
          }
        }
      }
    }, 1200);
    return () => clearInterval(timer);
  });

  function isLocalRef(ref) {
    const s = (ref || '').trim();
    if (!s) return false;
    if (s.includes('://')) return false;
    return (
      s.startsWith('/') ||
      s.startsWith('~') ||
      s.startsWith('./') ||
      s.startsWith('../') ||
      /^[A-Za-z]:\\/.test(s) ||
      s.toLowerCase().endsWith('.gguf')
    );
  }

  async function refreshLocalModels() {
    const localRes = await fetch('/api/local-models');
    if (localRes.ok) {
      localModels = (await localRes.json()).models || [];
    }
  }

  async function addLocalModel(path, alias) {
    playMechanicalClick();
    errorMsg = '';
    const res = await fetch('/api/local-models/add', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path, alias }),
    });
    const data = await res.json();
    if (!res.ok) {
      errorMsg = data.detail || 'Failed to add model';
      playThrashBuzz();
      return;
    }
    await refreshLocalModels();
    playSuccessChime();
  }

  async function removeLocalModel(alias) {
    playMechanicalClick();
    await fetch(`/api/local-models/${encodeURIComponent(alias)}`, { method: 'DELETE' });
    await refreshLocalModels();
  }

  async function startModelDownload(repoId, quant, files = null, totalBytes = 0) {
    playArcadeThump();
    errorMsg = '';
    const mmprojFile =
      includeMmproj && listing?.projectors?.length
        ? listing.projectors[0].files[0]
        : null;
    const res = await fetch('/api/models/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        repo_id: repoId,
        quant,
        files,
        total_bytes: totalBytes,
        mmproj_file: mmprojFile,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      errorMsg = data.detail || 'Download failed to start';
      playThrashBuzz();
      return;
    }
    downloadJobs = [...downloadJobs, data];
  }

  async function cancelDownload(jobId) {
    playMechanicalClick();
    await fetch(`/api/models/downloads/${jobId}/cancel`, { method: 'POST' });
    const dlRes = await fetch('/api/models/downloads');
    if (dlRes.ok) downloadJobs = (await dlRes.json()).jobs || [];
  }

  async function installRuntime() {
    playArcadeThump();
    const res = await fetch('/api/runtime/install', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ backend: 'auto' }),
    });
    if (res.ok) runtimeInstall = await res.json();
  }

  async function openExternalUrl(url) {
    playMechanicalClick();
    await fetch('/api/open-url', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ url }),
    });
  }

  async function refreshCustomizations() {
    const q = workspaceRoot ? `?workspace=${encodeURIComponent(workspaceRoot)}` : '';
    const res = await fetch(`/api/customizations${q}`);
    if (res.ok) {
      const d = await res.json();
      customItems = d.items || [];
      activeRulesCount = d.active_rules || 0;
      activeSkillsCount = d.active_skills || 0;
      customTokens = d.estimated_tokens || 0;
    }
  }

  async function toggleCustomization(id, kind, enabled) {
    playMechanicalClick();
    await fetch('/api/customizations/toggle', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id, kind, enabled }),
    });
    await refreshCustomizations();
  }

  async function saveCustomization(payload) {
    playArcadeThump();
    const res = await fetch('/api/customizations/save', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...payload, workspace_root: workspaceRoot || null }),
    });
    if (res.ok) {
      await refreshCustomizations();
      playSuccessChime();
    } else {
      errorMsg = (await res.json()).detail || 'Failed to save customization';
      playThrashBuzz();
    }
  }

  async function deleteCustomization(path) {
    playMechanicalClick();
    await fetch('/api/customizations/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path, workspace_root: workspaceRoot || null }),
    });
    await refreshCustomizations();
  }

  async function installExecutorPreset() {
    playArcadeThump();
    const res = await fetch('/api/customizations/install-executor-preset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scope: workspaceRoot ? 'workspace' : 'global',
        workspace_root: workspaceRoot || null,
      }),
    });
    if (res.ok) {
      await refreshCustomizations();
      playSuccessChime();
    }
  }

  function extractProposedFromText(text) {
    const files = [];
    const cmds = [];
    const fenceRe = /```([^\n`]*)\n([\s\S]*?)```/g;
    let m;
    while ((m = fenceRe.exec(text)) !== null) {
      const info = m[1].trim();
      let body = m[2];
      let lang = '';
      let relPath = '';
      if (info) {
        if (info.includes(':') && !info.startsWith('http:') && !info.startsWith('https:')) {
          const [l, p] = info.split(':', 2);
          lang = l.trim();
          relPath = p.trim();
        } else {
          const toks = info.split(/\s+/);
          if (toks.length >= 2) {
            lang = toks[0].trim();
            relPath = toks[1].trim();
          } else if (toks.length === 1) {
            if (toks[0].includes('/') || toks[0].includes('.')) relPath = toks[0];
            else lang = toks[0];
          }
        }
      }
      if (!relPath) {
        const lines = body.split('\n');
        const fm = lines[0]?.match(/^\s*(?:#|\/\/|--|<!--)\s*file:\s*([^\s>]+)(?:\s*-->)?\s*$/i);
        if (fm) {
          relPath = fm[1].trim();
          body = lines.slice(1).join('\n');
        }
      }
      if (relPath) {
        files.push({ path: relPath.replace(/^\.\//, ''), language: lang || 'text', content: body.replace(/\n+$/, '') + '\n' });
      } else if (['bash', 'sh', 'shell', 'zsh'].includes(lang.toLowerCase()) && body.trim()) {
        cmds.push(body.trim());
      }
    }
    proposedFiles = files;
    shellCommands = cmds;
  }

  function executePlanStep(step) {
    implementationMode = true;
    const bodyPart = step.body ? `\n\nDetails:\n${step.body}` : '';
    pendingPrompt = `Implement this step from the active plan:\n- ${step.title}${bodyPart}\n\nOutput complete updated files in fenced code blocks with their relative paths.`;
  }

  async function applyProposedFile(file) {
    if (!workspaceRoot) return;
    playArcadeThump();
    const res = await fetch('/api/workspace/apply', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root: workspaceRoot, rel_path: file.path, content: file.content }),
    });
    if (res.ok) {
      playSuccessChime();
      await loadWorkspace(workspaceRoot);
    } else {
      errorMsg = (await res.json()).detail || 'Failed to apply file';
      playThrashBuzz();
    }
  }

  async function runTerminalCommand(cmd) {
    showTerminal = true;
    playMechanicalClick();
    const res = await fetch('/api/terminal/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ command: cmd }),
    });
    if (!res.ok) {
      errorMsg = (await res.json()).detail || 'Terminal not ready';
      playThrashBuzz();
    }
  }

  async function copyPlannerHandoff() {
    const activeRules = customItems.filter((it) => it.kind === 'rule' && it.enabled).map((it) => it.name);
    const res = await fetch('/api/plan/handoff', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        workspace_root: workspaceRoot || null,
        plan_text: planText,
        steps: planSteps,
        rules_summary: activeRules,
      }),
    });
    if (res.ok) {
      const md = (await res.json()).markdown;
      await navigator.clipboard.writeText(md);
      playSuccessChime();
    }
  }

  async function loadWorkspace(dirPath) {
    if (!dirPath.trim()) return;
    playMechanicalClick();
    const res = await fetch('/api/workspace/tree', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: dirPath.trim() }),
    });
    if (res.ok) {
      const data = await res.json();
      workspaceRoot = data.root;
      workspaceTree = data.tree || [];
      await refreshCustomizations();
    } else {
      errorMsg = (await res.json()).detail || 'Failed to open workspace';
    }
  }

  async function createEntry(relPath, isDir) {
    if (!workspaceRoot) return;
    const res = await fetch('/api/workspace/create', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root: workspaceRoot, rel_path: relPath, is_dir: isDir }),
    });
    if (res.ok) await loadWorkspace(workspaceRoot);
  }

  async function previewFile(relPath) {
    const res = await fetch('/api/workspace/read', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root: workspaceRoot, rel_path: relPath }),
    });
    if (res.ok) {
      previewData = await res.json();
      showMission = true;
      missionTab = 'preview';
    }
  }

  async function attachWorkspaceFile(relPath) {
    const res = await fetch('/api/workspace/read', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root: workspaceRoot, rel_path: relPath }),
    });
    if (res.ok) {
      const data = await res.json();
      const att =
        data.kind === 'image'
          ? { name: data.name, kind: 'image', content: data.data_uri }
          : { name: data.name, kind: 'text', content: data.content };
      chatAttachments = [...chatAttachments, att];
      playSuccessChime();
    }
  }

  async function saveCurrentChat() {
    if (!chatMessages.length) return;
    const firstUser = chatMessages.find((m) => m.role === 'user')?.content || 'New Chat';
    const record = {
      id: activeChatId,
      title: String(firstUser).slice(0, 42),
      model: serverStatus?.active_model || '',
      created_at: Date.now() / 1000,
      updated_at: Date.now() / 1000,
      messages: chatMessages,
    };
    const res = await fetch('/api/chats', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(record),
    });
    if (res.ok) {
      const listRes = await fetch('/api/chats');
      if (listRes.ok) chats = await listRes.json();
    }
  }

  function newChat() {
    playMechanicalClick();
    activeChatId = `chat-${Date.now()}`;
    chatMessages = [];
    chatAttachments = [];
  }

  function selectChat(c) {
    playMechanicalClick();
    activeChatId = c.id;
    chatMessages = c.messages || [];
  }

  async function deleteChat(id) {
    await fetch(`/api/chats/${id}`, { method: 'DELETE' });
    chats = chats.filter((c) => c.id !== id);
    if (id === activeChatId) newChat();
  }

  async function runInspectAndPlan(selectedQuant = quantInput) {
    playArcadeThump();
    loading = true;
    errorMsg = '';
    listing = null;
    selectedLayer = null;
    try {
      const inspRes = await fetch('/api/inspect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ref: refInput, quant: selectedQuant || null, ctx, ctk: kvType, ctv: kvType }),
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
          mmproj: selectedMmproj,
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
      showMission = true;
      missionTab = 'switchboard';
      playSuccessChime();

      await tick();
      gsap.from('.shelf-tile', {
        y: 12,
        opacity: 0,
        duration: 0.22,
        stagger: 0.008,
        ease: 'back.out(1.3)',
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
      missionTab = 'orchestrator';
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

  async function copyCmd(args) {
    await navigator.clipboard.writeText(`llama-server ${args.join(' ')}`);
    playSuccessChime();
    copied = true;
    setTimeout(() => (copied = false), 1500);
  }

  function handleSlash(cmd) {
    if (cmd === '/clear') newChat();
    else if (cmd === '/guide') showGuide = true;
    else if (cmd === '/terminal') showTerminal = !showTerminal;
    else if (cmd === '/switchboard') {
      showMission = true;
      missionTab = 'switchboard';
    } else if (cmd === '/stop') stopServer();
  }
</script>

<div class="carto-backdrop studio-root">
  <header class="topbar switchboard-panel">
    <div class="brand">
      <HannibalCrest status={crestStatus} />
      <div>
        <h1>Hannibal Studio</h1>
        <p class="subtitle">Universal MoE Workbench</p>
      </div>
    </div>

    <div class="row">
      <button class="btn-keycap" class:active={showSidebar} onclick={() => (showSidebar = !showSidebar)} title="Show or hide Conversations, Workspace, and My Models">
        Sidebar
      </button>
      <button class="btn-keycap" class:active={showTerminal} onclick={() => (showTerminal = !showTerminal)} title="Show or hide the integrated terminal">
        Terminal
      </button>
      <button class="btn-keycap" class:active={showMission} onclick={() => (showMission = !showMission)} title="Show or hide Switchboard, Orchestrator, Preview, and Guide">
        Mission Control
      </button>
      <button
        class="btn-keycap"
        class:active={showGuide}
        onclick={() => {
          playMechanicalClick();
          showGuide = true;
        }}
        title="Open Quick Start, Model Download Resources, Quant Cheat Sheet, and Glossary"
      >
        Guide &amp; Resources
      </button>
      <button class="btn-keycap" onclick={toggleMute} title="Toggle retro mechanical sound effects">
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
          title="Switch visual theme"
        >
          <span>{theme === 'cartographer' ? 'Cartographer' : 'Minimalist Dark'}</span>
          <span>▾</span>
        </button>
        {#if themeMenuOpen}
          <div class="theme-menu">
            <button
              class="theme-opt"
              class:active={theme === 'cartographer'}
              onclick={() => {
                theme = 'cartographer';
                themeMenuOpen = false;
              }}
            >
              Cartographer
            </button>
            <button
              class="theme-opt"
              class:active={theme === 'minimalist-dark'}
              onclick={() => {
                theme = 'minimalist-dark';
                themeMenuOpen = false;
              }}
            >
              Minimalist Dark
            </button>
          </div>
        {/if}
      </div>
    </div>
  </header>

  <div class="workbench">
    {#if showSidebar}
      <Sidebar
        {chats}
        {activeChatId}
        {localModels}
        activeModelPath={refInput}
        bind:workspaceRoot
        {workspaceTree}
        onNewChat={newChat}
        onSelectChat={selectChat}
        onDeleteChat={deleteChat}
        onLoadWorkspace={loadWorkspace}
        onCreateEntry={createEntry}
        onPreviewFile={previewFile}
        onAttachFile={attachWorkspaceFile}
        onAddLocalModel={addLocalModel}
        onRemoveLocalModel={removeLocalModel}
        onOpenGuide={() => (showGuide = true)}
        onSelectModel={(m) => {
          refInput = m.path;
          selectedMmproj = m.mmproj || null;
          quantInput = '';
          runInspectAndPlan('');
        }}
      />
    {/if}

    <div class="center-pane">
      <ChatCanvas
        bind:messages={chatMessages}
        bind:attachments={chatAttachments}
        bind:implementationMode={implementationMode}
        bind:pendingPrompt={pendingPrompt}
        serverRunning={Boolean(serverStatus?.running)}
        serverHealthy={Boolean(serverStatus?.healthy)}
        activeModel={serverStatus?.active_model}
        {workspaceRoot}
        activePlan={planText}
        {activeRulesCount}
        {activeSkillsCount}
        onSaveChat={saveCurrentChat}
        onSlashCommand={handleSlash}
        onAssistantDone={extractProposedFromText}
        onRequestAttachTerminal={async () => {
          const r = await fetch('/api/terminal/recent');
          if (r.ok) {
            const d = await r.json();
            if (d.output) {
              chatAttachments = [...chatAttachments, { name: 'terminal.log', kind: 'text', content: d.output }];
            }
          }
        }}
      />
      {#if showTerminal}
        <TerminalPane
          cwd={workspaceRoot}
          onSendToChat={(att) => {
            chatAttachments = [...chatAttachments, att];
            playSuccessChime();
          }}
          onFixError={(att) => {
            chatAttachments = [...chatAttachments, att];
            implementationMode = true;
            pendingPrompt = 'Fix the error shown in the attached terminal output and provide the updated file.';
          }}
        />
      {/if}
    </div>

    {#if showMission}
      <aside class="mission-pane switchboard-panel">
        <div class="row tabs">
          <button class="btn-keycap sm" class:active={missionTab === 'switchboard'} onclick={() => (missionTab = 'switchboard')} title="Inspect GGUF models, plan GPU/RAM split, and download">
            Switchboard
          </button>
          <button class="btn-keycap sm" class:active={missionTab === 'orchestrator'} onclick={() => (missionTab = 'orchestrator')} title="Monitor running llama-server status, memory faults, and logs">
            Orchestrator
          </button>
          <button class="btn-keycap sm" class:active={missionTab === 'rules'} onclick={() => (missionTab = 'rules')} title="Manage Rules and Skills that guide the local model">
            Rules &amp; Skills
          </button>
          <button class="btn-keycap sm" class:active={missionTab === 'implement'} onclick={() => (missionTab = 'implement')} title="Paste external Claude/Gemini plans, review diffs, and apply edits">
            Implement{proposedFiles.length ? ` (${proposedFiles.length})` : ''}
          </button>
          <button class="btn-keycap sm" class:active={missionTab === 'preview'} onclick={() => (missionTab = 'preview')} title="Preview files or images clicked in Workspace">
            Preview
          </button>
          <button class="btn-keycap sm" class:active={missionTab === 'guide'} onclick={() => (missionTab = 'guide')} title="Searchable guide for every tool, option, and AI term">
            Guide
          </button>
        </div>

        {#if errorMsg}
          <div class="ledger-card error-card">{errorMsg}</div>
        {/if}

        {#if missionTab === 'switchboard'}
          <div class="row">
            <input class="grow" bind:value={refInput} placeholder="HF repo or local .gguf" />
            <input class="short" bind:value={quantInput} placeholder="Quant" />
            <button class="btn-arcade sm-btn" onclick={() => runInspectAndPlan(quantInput)} disabled={loading} title="Inspect model header and calculate GPU/RAM memory plan">
              {loading ? '...' : 'Plan'}
            </button>
          </div>

          <div class="dial-deck">
            <RotaryDial
              label="Ctx"
              options={ctxOptions}
              bind:value={ctx}
              tooltip="Context Window: how much conversation & attached text the model remembers at once"
            />
            <RotaryDial
              label="Margin"
              options={marginOptions}
              bind:value={vramMargin}
              tooltip="VRAM Safety Margin: GPU memory reserved for your OS & display (1024M recommended)"
            />
            <RockerSwitch
              leftLabel="Split"
              rightLabel="LRU"
              bind:checked={useLruCache}
              tooltip="MoE Strategy: Split (-ncmoe) places whole layers on GPU/CPU; LRU caches active experts in VRAM"
            />
          </div>

          {#if listing}
            <div class="recessed-box">
              <div class="row between">
                <span class="group-lbl">{listing.repo_id}</span>
                {#if listing.projectors?.length}
                  <label class="mmproj-chk">
                    <input type="checkbox" bind:checked={includeMmproj} />
                    Include Vision (mmproj)
                  </label>
                {/if}
              </div>
              <div class="quants-table">
                {#each listing.quants as q}
                  <div class="quant-row">
                    <span class="quant-lbl">{q.label} <small>({(q.total_bytes / 1024 ** 3).toFixed(1)}G)</small></span>
                    <div class="row">
                      <button class="btn-keycap sm" onclick={() => { quantInput = q.label; runInspectAndPlan(q.label); }}>
                        Plan
                      </button>
                      <button class="btn-arcade sm" onclick={() => startModelDownload(listing.repo_id, q.label, q.files, q.total_bytes)}>
                        Download
                      </button>
                    </div>
                  </div>
                {/each}
              </div>
            </div>
          {/if}

          {#if downloadJobs.length}
            <div class="recessed-box">
              <span class="group-lbl">Model Downloads</span>
              {#each downloadJobs as job}
                <div class="dl-item">
                  <div class="row between">
                    <small><strong>{job.repo_id.split('/').pop()}</strong> · {job.quant}</small>
                    <small>{job.status.toUpperCase()} ({job.pct}%)</small>
                  </div>
                  <div class="dl-bar"><div class="dl-fill" style="width: {job.pct}%"></div></div>
                  <div class="row between">
                    <small>{(job.bytes_downloaded / 1024 ** 3).toFixed(2)} / {(job.total_bytes / 1024 ** 3).toFixed(2)} GiB</small>
                    {#if job.status === 'queued' || job.status === 'downloading'}
                      <button class="btn-keycap sm" onclick={() => cancelDownload(job.job_id)}>Cancel</button>
                    {:else if job.status === 'done' && job.saved_path}
                      <button
                        class="btn-arcade sm"
                        onclick={() => {
                          refInput = job.saved_path;
                          selectedMmproj = job.saved_mmproj || null;
                          quantInput = '';
                          runInspectAndPlan('');
                        }}
                      >
                        Select
                      </button>
                    {/if}
                  </div>
                </div>
              {/each}
            </div>
          {/if}

          {#if geometry && planResult}
            {@const cand = activeCandidate()}
            {#if cand}
              <div class="recessed-box">
                <div class="row between">
                  <span class="group-lbl">{geometry.arch} · {geometry.n_layers}L</span>
                  <Odometer value={cand.roofline.decode_tok_s} unit="tok/s" />
                </div>
                <div class="row between" title="FIT (green) = comfortable, TIGHT (amber) = near limit, THRASH (red) = too large for RAM">
                  <span class="group-lbl">RAM ({cand.ram_budget.verdict.toUpperCase()})</span>
                  <small>{cand.ram_budget.required_mib} / {cand.ram_budget.available_mib} MiB</small>
                </div>
                <LedVuMeter
                  used={cand.ram_budget.required_mib}
                  total={cand.ram_budget.available_mib}
                  verdict={cand.ram_budget.verdict}
                />
                {#each cand.gpu_allocations as g}
                  <div class="row between">
                    <span class="group-lbl">GPU {g.index} VRAM</span>
                    <small>{g.used_vram_mib} / {g.usable_mib} MiB</small>
                  </div>
                  <LedVuMeter used={g.used_vram_mib} total={g.usable_mib} verdict={g.headroom_mib < 0 ? 'thrash' : 'fit'} />
                {/each}
              </div>

              <div class="crt-strip cmd-box">
                <code>llama-server {cand.cli_args.join(' ')}</code>
                <div class="row">
                  <button class="btn-keycap sm" onclick={() => copyCmd(cand.cli_args)}>{copied ? 'Copied' : 'Copy'}</button>
                  {#if isLocalRef(refInput)}
                    <button class="btn-arcade sm-btn" onclick={() => launchModel(cand)} disabled={launching}>
                      {launching ? '...' : 'Launch'}
                    </button>
                  {:else if quantInput}
                    <button class="btn-arcade sm-btn" onclick={() => startModelDownload(refInput, quantInput)}>
                      Download to My Models
                    </button>
                  {/if}
                </div>
              </div>

              <div class="shelf">
                {#each geometry.layers as layer}
                  {@const isCpu = cand.strategy === 'lru_cache' ? true : cand.n_cpu_moe !== null && layer.index < cand.n_cpu_moe}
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
                  <strong>L{selectedLayer.index}</strong>
                  <span>{selectedLayer.kind}</span>
                  <span>Exp {(selectedLayer.expert_bytes / 1048576).toFixed(1)}M</span>
                </div>
              {/if}
            {/if}
          {/if}
        {:else if missionTab === 'orchestrator'}
          <div class="recessed-box">
            <div class="row between">
              <strong>Status: {serverStatus?.running ? 'RUNNING' : 'STOPPED'}</strong>
              {#if serverStatus?.running}
                <button class="btn-keycap sm" onclick={stopServer}>Stop PID {serverStatus.pid}</button>
              {/if}
            </div>
            {#if serverStatus?.running}
              <small>Model: {serverStatus.active_model} · Port: {serverStatus.backend_port} · Uptime: {serverStatus.uptime_s}s</small>
              <small title="Major page faults/sec: near 0 is healthy; high values mean RAM is full and swapping to disk">majflt/s: {serverStatus.majflt_per_sec} (peak {serverStatus.peak_majflt_per_sec})</small>
            {/if}
          </div>
          <div class="crt-strip logs-box">
            {#each serverLogs as ln}
              <div>{ln}</div>
            {/each}
            {#if !serverLogs.length}
              <div>No server logs yet.</div>
            {/if}
          </div>
        {:else if missionTab === 'rules'}
          <RulesSkillsPane
            items={customItems}
            estimatedTokens={customTokens}
            {workspaceRoot}
            onRefresh={refreshCustomizations}
            onToggle={toggleCustomization}
            onSave={saveCustomization}
            onDelete={deleteCustomization}
            onInstallExecutorPreset={installExecutorPreset}
          />
        {:else if missionTab === 'implement'}
          <ImplementPane
            {workspaceRoot}
            bind:planText={planText}
            bind:steps={planSteps}
            {proposedFiles}
            {shellCommands}
            serverReady={Boolean(serverStatus?.running && serverStatus?.healthy)}
            onExecuteStep={executePlanStep}
            onApplyFile={applyProposedFile}
            onRunCommand={runTerminalCommand}
            onCopyHandoff={copyPlannerHandoff}
          />
        {:else if missionTab === 'preview'}
          {#if previewData}
            <div class="recessed-box">
              <strong>{previewData.name}</strong>
              {#if previewData.kind === 'image'}
                <img class="prev-img" src={previewData.data_uri} alt={previewData.name} />
              {:else}
                <pre class="prev-text">{previewData.content}</pre>
              {/if}
            </div>
          {:else}
            <p class="subtitle">Click any file in the Workspace Explorer to preview it.</p>
          {/if}
        {:else if missionTab === 'guide'}
          <div class="recessed-box">
            <div class="row between">
              <span class="group-lbl">Tools, Options &amp; Terms</span>
              <button class="btn-arcade sm" onclick={() => (showGuide = true)}>
                Setup &amp; Downloads
              </button>
            </div>
            <small class="subtitle">Hover any button or dial for a quick tip, or search below.</small>
          </div>
          <GlossaryReference compact={true} />
        {/if}
      </aside>
    {/if}
  </div>

  <GuideModal
    open={showGuide}
    {probe}
    {runtimeInstall}
    onClose={() => (showGuide = false)}
    onInstallRuntime={installRuntime}
    onOpenExternal={openExternalUrl}
    onInspectRepo={(repoId) => {
      refInput = repoId;
      quantInput = '';
      selectedMmproj = null;
      showMission = true;
      missionTab = 'switchboard';
      runInspectAndPlan('');
    }}
  />
</div>

<style>
  .studio-root { height: 100vh; display: flex; flex-direction: column; padding: 0.5rem; gap: 0.5rem; overflow: hidden; }
  .topbar { display: flex; justify-content: space-between; align-items: center; padding: 0.4rem 0.85rem; flex-shrink: 0; }
  .brand { display: flex; align-items: center; gap: 0.75rem; }
  h1 { margin: 0; font-family: var(--font-display); font-size: 1.55rem; color: var(--brass); }
  .subtitle { margin: 0; color: var(--parchment-dim); font-size: 0.8rem; }
  .workbench { flex: 1; display: flex; gap: 0.5rem; min-height: 0; }
  .center-pane { flex: 1; display: flex; flex-direction: column; gap: 0.5rem; min-width: 0; min-height: 0; }
  .mission-pane { width: 390px; flex-shrink: 0; padding: 0.75rem; display: flex; flex-direction: column; gap: 0.65rem; overflow-y: auto; height: calc(100vh - 82px); }
  .mission-pane > * { flex-shrink: 0; }
  .row { display: flex; gap: 0.45rem; flex-wrap: wrap; align-items: center; }
  .between { justify-content: space-between; }
  .sm { padding: 0.22rem 0.5rem; font-size: 0.74rem; }
  .sm-btn { padding: 0.35rem 0.75rem; font-size: 0.8rem; }
  .grow { flex: 1; min-width: 120px; }
  .short { width: 85px; }
  input { background: var(--panel-recessed); color: var(--parchment); border: 1.5px solid var(--brass-dark); border-radius: 4px; padding: 0.35rem 0.5rem; font-size: 0.85rem; }
  .dial-deck { display: flex; gap: 0.85rem; align-items: center; flex-wrap: wrap; }
  .quants-table { display: flex; flex-direction: column; gap: 0.35rem; max-height: 220px; overflow-y: auto; }
  .quant-row { display: flex; justify-content: space-between; align-items: center; gap: 0.4rem; padding: 0.25rem 0; border-bottom: 1px solid rgba(212, 175, 90, 0.14); }
  .quant-lbl { font-size: 0.8rem; color: var(--parchment); }
  .mmproj-chk { font-size: 0.75rem; display: flex; align-items: center; gap: 0.3rem; color: var(--parchment-dim); }
  .dl-item { display: flex; flex-direction: column; gap: 0.25rem; border-top: 1px solid rgba(212, 175, 90, 0.18); padding-top: 0.35rem; }
  .dl-bar { height: 6px; background: #070d0b; border: 1px solid var(--brass-dark); border-radius: 3px; overflow: hidden; }
  .dl-fill { height: 100%; background: var(--mint); transition: width 0.2s ease; }
  .recessed-box { background: var(--panel-recessed); border: 1.5px solid var(--brass-dark); padding: 0.55rem 0.7rem; border-radius: 5px; display: flex; flex-direction: column; gap: 0.4rem; }
  .group-lbl { font-family: var(--font-pixel); font-size: 0.74rem; color: var(--brass); }
  .cmd-box { display: flex; flex-direction: column; align-items: stretch; gap: 0.55rem; padding: 0.65rem 0.75rem; font-size: 0.88rem; }
  .cmd-box code { white-space: pre-wrap; word-break: break-word; line-height: 1.35; }
  .shelf { display: grid; grid-template-columns: repeat(auto-fill, minmax(62px, 1fr)); gap: 0.35rem; }
  .loupe { flex-direction: row; justify-content: space-between; font-size: 0.82rem; }
  .logs-box { flex: 1; padding: 0.55rem; font-size: 0.85rem; overflow-y: auto; max-height: 420px; }
  .prev-img { max-width: 100%; border-radius: 4px; }
  .prev-text { white-space: pre-wrap; font-size: 0.78rem; max-height: 480px; overflow-y: auto; margin: 0; }
  .error-card { padding: 0.55rem 0.75rem; border-color: var(--crimson); color: #7f1d1d; font-weight: 700; font-size: 0.85rem; }
  .theme-dropdown { position: relative; }
  .theme-menu { position: absolute; right: 0; top: calc(100% + 6px); min-width: 155px; background: var(--panel-recessed); border: 2px solid var(--brass); border-radius: 5px; box-shadow: 4px 4px 0 #040806; z-index: 50; display: flex; flex-direction: column; overflow: hidden; }
  .theme-opt { background: transparent; color: var(--parchment); border: 0; padding: 0.45rem 0.7rem; text-align: left; font-family: var(--font-pixel); font-size: 0.82rem; cursor: pointer; }
  .theme-opt:hover { background: rgba(212, 175, 90, 0.16); }
  .theme-opt.active { background: var(--brass); color: #09100e; }
</style>

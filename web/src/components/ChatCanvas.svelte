<script>
  import { playArcadeThump, playMechanicalClick, playSuccessChime, playThrashBuzz } from '../lib/sfx.js';

  let {
    messages = $bindable([]),
    attachments = $bindable([]),
    serverRunning = false,
    serverHealthy = false,
    activeModel = null,
    workspaceRoot = '',
    implementationMode = $bindable(false),
    activePlan = '',
    activeRulesCount = 0,
    activeSkillsCount = 0,
    pendingPrompt = $bindable(null),
    onSaveChat = () => {},
    onSlashCommand = () => {},
    onRequestAttachTerminal = () => {},
    onAssistantDone = () => {},
  } = $props();

  let inputText = $state('');
  let streaming = $state(false);
  let abortCtrl = null;
  let lastTokS = $state(null);
  let showSlash = $derived(inputText.startsWith('/'));

  $effect(() => {
    if (pendingPrompt) {
      const prompt = pendingPrompt;
      pendingPrompt = null;
      inputText = prompt;
      sendMessage();
    }
  });
  const slashCmds = [
    { cmd: '/guide', desc: 'Open Beginner Guide & Model Resources' },
    { cmd: '/clear', desc: 'Clear current conversation' },
    { cmd: '/terminal', desc: 'Toggle integrated terminal' },
    { cmd: '/switchboard', desc: 'Open Switchboard pane' },
    { cmd: '/stop', desc: 'Stop running llama-server' },
  ];

  function handleFileInput(ev) {
    const files = Array.from(ev.target.files || []);
    readFiles(files);
    ev.target.value = '';
  }

  function handleDrop(ev) {
    ev.preventDefault();
    const files = Array.from(ev.dataTransfer?.files || []);
    readFiles(files);
  }

  function readFiles(files) {
    for (const f of files) {
      const reader = new FileReader();
      if (f.type.startsWith('image/')) {
        reader.onload = () => {
          attachments = [...attachments, { name: f.name, kind: 'image', content: String(reader.result) }];
        };
        reader.readAsDataURL(f);
      } else {
        reader.onload = () => {
          attachments = [...attachments, { name: f.name, kind: 'text', content: String(reader.result) }];
        };
        reader.readAsText(f);
      }
    }
  }

  function removeAtt(idx) {
    attachments = attachments.filter((_, i) => i !== idx);
  }

  async function sendMessage() {
    const txt = inputText.trim();
    if (!txt && !attachments.length) return;

    if (txt.startsWith('/')) {
      playMechanicalClick();
      onSlashCommand(txt.split(/\s+/)[0]);
      inputText = '';
      return;
    }

    if (txt.includes('@terminal')) {
      await onRequestAttachTerminal();
    }

    playArcadeThump();
    const userMsg = {
      role: 'user',
      content: txt,
      attachments: [...attachments],
    };
    messages = [...messages, userMsg];
    const reqAttachments = [...attachments];
    inputText = '';
    attachments = [];

    const assistantMsg = { role: 'assistant', content: '', reasoning: '' };
    messages = [...messages, assistantMsg];
    const aIdx = messages.length - 1;

    streaming = true;
    abortCtrl = new AbortController();
    try {
      const apiMsgs = messages.slice(0, -1).map((m) => ({ role: m.role, content: m.content }));
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: apiMsgs,
          attachments: reqAttachments,
          workspace_root: workspaceRoot || null,
          use_customizations: true,
          implementation_mode: implementationMode,
          active_plan: activePlan || null,
        }),
        signal: abortCtrl.signal,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const ln of lines) {
          if (!ln.startsWith('data: ')) continue;
          const ev = JSON.parse(ln.slice(6));
          if (ev.type === 'reasoning') {
            messages[aIdx].reasoning += ev.text;
            messages = [...messages];
          } else if (ev.type === 'content') {
            messages[aIdx].content += ev.text;
            messages = [...messages];
          } else if (ev.type === 'stats') {
            lastTokS = ev.tok_s;
          } else if (ev.type === 'error') {
            throw new Error(ev.detail);
          }
        }
      }
      playSuccessChime();
      onSaveChat();
      onAssistantDone(messages[aIdx].content);
    } catch (e) {
      if (e.name !== 'AbortError') {
        messages[aIdx].content += `\n[Error: ${e.message}]`;
        messages = [...messages];
        playThrashBuzz();
      }
    } finally {
      streaming = false;
      abortCtrl = null;
    }
  }

  function stopStream() {
    if (abortCtrl) abortCtrl.abort();
  }
</script>

<section
  class="chat-canvas switchboard-panel"
  aria-label="Chat dropzone"
  ondragover={(e) => e.preventDefault()}
  ondrop={handleDrop}
>
  <div class="chat-head">
    <div>
      <span class="chat-title">Agent Chatbox</span>
      <span class="chat-sub">
        {#if serverRunning && serverHealthy}
          <span class="st-ready">READY: {activeModel}</span>
        {:else if serverRunning}
          <span class="st-loading">LOADING MODEL...</span>
        {:else}
          OFFLINE — launch a model from Mission Control
        {/if}
      </span>
    </div>
    <div class="row-head">
      {#if activeRulesCount || activeSkillsCount}
        <span class="ctx-pill" title="Active Rules and Skills injected into every message">
          {activeRulesCount}R · {activeSkillsCount}S
        </span>
      {/if}
      <button
        class="btn-keycap xs"
        class:active={implementationMode}
        onclick={() => {
          playMechanicalClick();
          implementationMode = !implementationMode;
        }}
        title="Enforce strict plan-execution & file-block output for diff/apply"
      >
        {implementationMode ? 'Implement: ON' : 'Implement: OFF'}
      </button>
      {#if lastTokS !== null}
        <span class="tok-badge">{lastTokS} tok/s</span>
      {/if}
    </div>
  </div>

  <div class="chat-scroll">
    {#if !messages.length}
      <div class="chat-empty">
        <p>Drop files or images here, type <code>/</code> for commands, or <code>@terminal</code> to include shell output.</p>
      </div>
    {/if}

    {#each messages as msg}
      <div class="msg-row {msg.role}">
        <div class="msg-bubble">
          <div class="msg-role">{msg.role === 'user' ? 'You' : activeModel || 'Assistant'}</div>
          {#if msg.attachments?.length}
            <div class="att-row">
              {#each msg.attachments as att}
                {#if att.kind === 'image'}
                  <img class="att-img" src={att.content} alt={att.name} />
                {:else}
                  <span class="att-chip">{att.name}</span>
                {/if}
              {/each}
            </div>
          {/if}
          {#if msg.reasoning}
            <details class="thought-box">
              <summary>Thought Process</summary>
              <pre>{msg.reasoning}</pre>
            </details>
          {/if}
          <div class="msg-text">{msg.content}</div>
        </div>
      </div>
    {/each}
  </div>

  {#if attachments.length}
    <div class="att-bar">
      {#each attachments as att, idx}
        <span class="att-chip">
          {att.name}
          <button onclick={() => removeAtt(idx)}>×</button>
        </span>
      {/each}
    </div>
  {/if}

  {#if showSlash}
    <div class="slash-pop switchboard-panel">
      {#each slashCmds as sc}
        <button
          class="slash-opt"
          onclick={() => {
            onSlashCommand(sc.cmd);
            inputText = '';
          }}
        >
          <strong>{sc.cmd}</strong>
          <span>{sc.desc}</span>
        </button>
      {/each}
    </div>
  {/if}

  <div class="chat-input-bar">
    <label class="btn-keycap attach-btn" title="Attach file or image">
      + Media/File
      <input type="file" multiple onchange={handleFileInput} hidden />
    </label>
    <textarea
      rows="2"
      bind:value={inputText}
      placeholder="Ask anything... (/ for commands, @terminal for shell)"
      onkeydown={(e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendMessage();
        }
      }}
    ></textarea>
    {#if streaming}
      <button class="btn-keycap" onclick={stopStream}>Stop</button>
    {:else}
      <button
        class="btn-arcade"
        onclick={sendMessage}
        disabled={serverRunning && !serverHealthy}
      >
        Send
      </button>
    {/if}
  </div>
</section>

<style>
  .chat-canvas { flex: 1; display: flex; flex-direction: column; min-height: 0; position: relative; overflow: hidden; }
  .chat-head { display: flex; justify-content: space-between; align-items: center; padding: 0.55rem 0.9rem; background: var(--panel-recessed); border-bottom: 1px solid var(--brass-dark); }
  .chat-title { font-family: var(--font-display); font-size: 1.1rem; color: var(--brass); font-weight: 700; margin-right: 0.6rem; }
  .chat-sub { font-size: 0.82rem; color: var(--parchment-dim); }
  .st-ready { color: var(--mint); font-weight: 700; }
  .st-loading { color: var(--tangerine); font-weight: 700; }
  .tok-badge { font-family: var(--font-crt); font-size: 1.05rem; color: var(--mint); background: #070c0a; border: 1px solid var(--brass-dark); padding: 0.1rem 0.5rem; border-radius: 4px; }
  .chat-scroll { flex: 1; overflow-y: auto; padding: 0.9rem; display: flex; flex-direction: column; gap: 0.75rem; }
  .chat-empty { margin: auto; text-align: center; color: var(--parchment-dim); max-width: 420px; }
  .msg-row { display: flex; }
  .msg-row.user { justify-content: flex-end; }
  .msg-bubble { max-width: 82%; background: var(--panel-recessed); border: 1.5px solid var(--brass-dark); border-radius: 6px; padding: 0.6rem 0.85rem; }
  .msg-row.user .msg-bubble { border-color: var(--brass); background: #162620; }
  .msg-role { font-family: var(--font-pixel); font-size: 0.7rem; color: var(--brass); margin-bottom: 0.25rem; text-transform: uppercase; }
  .msg-text { white-space: pre-wrap; word-break: break-word; font-size: 0.95rem; }
  .thought-box { margin-bottom: 0.45rem; background: #060b09; border: 1px solid var(--brass-dark); border-radius: 4px; padding: 0.3rem 0.5rem; font-size: 0.82rem; color: var(--parchment-dim); }
  .thought-box pre { white-space: pre-wrap; margin: 0.35rem 0 0; font-family: monospace; font-size: 0.78rem; }
  .att-row, .att-bar { display: flex; flex-wrap: wrap; gap: 0.4rem; padding: 0.35rem 0.75rem; }
  .att-img { max-height: 110px; border-radius: 4px; border: 1px solid var(--brass-dark); }
  .att-chip { display: inline-flex; align-items: center; gap: 0.3rem; background: #09100e; border: 1px solid var(--brass); color: var(--parchment); padding: 0.15rem 0.45rem; border-radius: 4px; font-size: 0.76rem; }
  .att-chip button { background: transparent; border: 0; color: var(--tangerine); cursor: pointer; }
  .slash-pop { position: absolute; bottom: 70px; left: 16px; width: 300px; padding: 0.35rem; z-index: 20; display: flex; flex-direction: column; gap: 0.2rem; }
  .slash-opt { display: flex; justify-content: space-between; background: transparent; border: 0; color: var(--parchment); padding: 0.4rem 0.6rem; cursor: pointer; text-align: left; border-radius: 4px; font-size: 0.84rem; }
  .slash-opt:hover { background: rgba(212, 175, 90, 0.16); }
  .chat-input-bar { display: flex; gap: 0.5rem; align-items: flex-end; padding: 0.65rem; background: var(--panel-recessed); border-top: 1px solid var(--brass-dark); }
  .chat-input-bar textarea { flex: 1; resize: none; background: var(--bg-forest); color: var(--parchment); border: 1.5px solid var(--brass-dark); border-radius: 5px; padding: 0.45rem 0.65rem; font-family: var(--font-body); font-size: 0.94rem; }
  .attach-btn { font-size: 0.78rem; padding: 0.45rem 0.65rem; }
</style>

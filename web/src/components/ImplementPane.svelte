<script>
  import { playMechanicalClick } from '../lib/sfx.js';

  let {
    workspaceRoot = '',
    planText = $bindable(''),
    steps = $bindable([]),
    proposedFiles = [],
    shellCommands = [],
    serverReady = false,
    onExecuteStep = () => {},
    onApplyFile = async () => {},
    onRunCommand = async () => {},
    onCopyHandoff = async () => {},
  } = $props();

  let diffs = $state({});
  let appliedMap = $state({});
  let copiedHandoff = $state(false);

  async function parsePlan() {
    if (!planText.trim()) return;
    playMechanicalClick();
    const res = await fetch('/api/plan/parse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ markdown: planText }),
    });
    if (res.ok) {
      steps = (await res.json()).steps || [];
    }
  }

  function runNextStep() {
    const next = steps.find((s) => s.status !== 'done');
    if (next) onExecuteStep(next);
  }

  async function toggleDiff(file) {
    playMechanicalClick();
    if (diffs[file.path]) {
      const copy = { ...diffs };
      delete copy[file.path];
      diffs = copy;
      return;
    }
    if (!workspaceRoot) return;
    const res = await fetch('/api/workspace/diff', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ root: workspaceRoot, rel_path: file.path, content: file.content }),
    });
    if (res.ok) {
      diffs = { ...diffs, [file.path]: await res.json() };
    }
  }

  async function applyFile(file) {
    await onApplyFile(file);
    appliedMap = { ...appliedMap, [file.path]: true };
  }

  async function handleCopyHandoff() {
    await onCopyHandoff();
    copiedHandoff = true;
    setTimeout(() => (copiedHandoff = false), 1500);
  }
</script>

<div class="impl-wrap">
  <div class="recessed-box">
    <div class="row between">
      <span class="group-lbl">External Plan (Claude / Gemini)</span>
      <button class="btn-keycap sm" onclick={handleCopyHandoff} title="Copy workspace, progress, and terminal output to paste back into Claude or Gemini">
        {copiedHandoff ? 'Copied!' : 'Copy Handoff ↗'}
      </button>
    </div>
    <textarea
      rows="5"
      bind:value={planText}
      placeholder="Paste a step-by-step plan or checklist from Claude, Gemini, or ChatGPT..."
    ></textarea>
    <div class="row between">
      <button class="btn-keycap sm" onclick={parsePlan}>Parse Checklist</button>
      {#if steps.length}
        <button class="btn-arcade sm" onclick={runNextStep} disabled={!serverReady}>
          Run Next ▶
        </button>
      {/if}
    </div>
  </div>

  {#if steps.length}
    <div class="recessed-box">
      <span class="group-lbl">Execution Checklist ({steps.filter((s) => s.status === 'done').length}/{steps.length})</span>
      {#each steps as st}
        <div class="step-row">
          <label class="chk-lbl">
            <input
              type="checkbox"
              checked={st.status === 'done'}
              onchange={(e) => {
                st.status = e.currentTarget.checked ? 'done' : 'pending';
                steps = [...steps];
              }}
            />
            <span class:done={st.status === 'done'}>{st.title}</span>
          </label>
          <button class="btn-keycap xs" onclick={() => onExecuteStep(st)} disabled={!serverReady}>
            Run ▶
          </button>
        </div>
      {/each}
    </div>
  {/if}

  {#if proposedFiles.length}
    <div class="recessed-box">
      <span class="group-lbl">Proposed File Edits ({proposedFiles.length})</span>
      {#each proposedFiles as f}
        <div class="file-card">
          <div class="row between">
            <code class="fpath">{f.path}</code>
            <div class="row">
              {#if workspaceRoot}
                <button class="btn-keycap xs" onclick={() => toggleDiff(f)}>
                  {diffs[f.path] ? 'Hide Diff' : 'Diff'}
                </button>
                <button class="btn-arcade xs" onclick={() => applyFile(f)}>
                  {appliedMap[f.path] ? 'Applied ✓' : 'Apply'}
                </button>
              {/if}
            </div>
          </div>
          {#if diffs[f.path]}
            <pre class="diff-box">{diffs[f.path].diff || '(No changes)'}</pre>
          {/if}
        </div>
      {/each}
      {#if !workspaceRoot}
        <small class="dim">Open a Workspace folder in the Sidebar to preview diffs and apply edits.</small>
      {/if}
    </div>
  {/if}

  {#if shellCommands.length}
    <div class="recessed-box">
      <span class="group-lbl">Suggested Commands</span>
      {#each shellCommands as cmd}
        <div class="cmd-item">
          <code class="cmd-txt">{cmd}</code>
          <button class="btn-keycap xs" onclick={() => onRunCommand(cmd)}>Run in Terminal</button>
        </div>
      {/each}
    </div>
  {/if}
</div>

<style>
  .impl-wrap { display: flex; flex-direction: column; gap: 0.6rem; }
  .recessed-box { background: var(--panel-recessed); border: 1.5px solid var(--brass-dark); padding: 0.55rem 0.7rem; border-radius: 5px; display: flex; flex-direction: column; gap: 0.4rem; }
  .row { display: flex; gap: 0.35rem; align-items: center; flex-wrap: wrap; }
  .between { justify-content: space-between; }
  .group-lbl { font-family: var(--font-pixel); font-size: 0.74rem; color: var(--brass); text-transform: uppercase; }
  .sm { padding: 0.22rem 0.5rem; font-size: 0.74rem; }
  .xs { padding: 0.12rem 0.4rem; font-size: 0.7rem; }
  textarea { background: #070d0b; color: var(--parchment); border: 1px solid var(--brass-dark); border-radius: 4px; padding: 0.35rem 0.45rem; font-size: 0.8rem; resize: vertical; }
  .step-row { display: flex; justify-content: space-between; align-items: center; gap: 0.4rem; border-top: 1px solid rgba(212, 175, 90, 0.14); padding-top: 0.3rem; }
  .chk-lbl { display: flex; align-items: center; gap: 0.35rem; font-size: 0.8rem; color: var(--parchment); flex: 1; cursor: pointer; }
  .done { text-decoration: line-through; color: var(--parchment-dim); }
  .file-card { border-top: 1px solid rgba(212, 175, 90, 0.16); padding-top: 0.35rem; display: flex; flex-direction: column; gap: 0.3rem; }
  .fpath { font-size: 0.78rem; color: var(--mint); word-break: break-all; }
  .diff-box { margin: 0; background: #050a08; border: 1px solid var(--brass-dark); padding: 0.4rem; font-size: 0.72rem; max-height: 200px; overflow: auto; white-space: pre-wrap; color: var(--parchment); }
  .cmd-item { display: flex; justify-content: space-between; align-items: center; gap: 0.4rem; border-top: 1px solid rgba(212, 175, 90, 0.14); padding-top: 0.3rem; }
  .cmd-txt { font-size: 0.75rem; color: var(--parchment); white-space: pre-wrap; word-break: break-word; flex: 1; }
  .dim { color: var(--parchment-dim); font-size: 0.76rem; }
</style>

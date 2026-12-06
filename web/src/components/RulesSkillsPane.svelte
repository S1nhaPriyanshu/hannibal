<script>
  import { playMechanicalClick } from '../lib/sfx.js';

  let {
    items = [],
    estimatedTokens = 0,
    workspaceRoot = '',
    onRefresh = () => {},
    onToggle = async () => {},
    onSave = async () => {},
    onDelete = async () => {},
    onInstallExecutorPreset = async () => {},
  } = $props();

  let showForm = $state(false);
  let formKind = $state('rule');
  let formScope = $state('global');
  let formName = $state('');
  let formDesc = $state('');
  let formContent = $state('');

  let rules = $derived(items.filter((it) => it.kind === 'rule'));
  let skills = $derived(items.filter((it) => it.kind === 'skill'));
  let activeRulesCount = $derived(rules.filter((r) => r.enabled).length);
  let activeSkillsCount = $derived(skills.filter((s) => s.enabled).length);

  function openNew(kind = 'rule') {
    playMechanicalClick();
    formKind = kind;
    formScope = workspaceRoot ? 'workspace' : 'global';
    formName = '';
    formDesc = '';
    formContent = '';
    showForm = true;
  }

  function editItem(item) {
    playMechanicalClick();
    formKind = item.kind;
    formScope = item.scope;
    formName = item.name;
    formDesc = item.description || '';
    formContent = item.content || '';
    showForm = true;
  }

  async function submitForm() {
    if (!formName.trim() || !formContent.trim()) return;
    await onSave({
      kind: formKind,
      scope: formScope,
      name: formName.trim(),
      description: formDesc.trim(),
      content: formContent,
    });
    showForm = false;
  }
</script>

<div class="rs-wrap">
  <div class="recessed-box">
    <div class="row between">
      <span class="group-lbl">{activeRulesCount} Rules · {activeSkillsCount} Skills</span>
      <span class="tok-pill" class:warn={estimatedTokens > 2500} title="Estimated system prompt tokens injected into local model">
        ~{estimatedTokens} tok
      </span>
    </div>
    <div class="row">
      <button class="btn-keycap sm" onclick={() => openNew('rule')}>+ Rule</button>
      <button class="btn-keycap sm" onclick={() => openNew('skill')}>+ Skill</button>
      <button
        class="btn-arcade sm"
        onclick={onInstallExecutorPreset}
        title="Install the strict-local-executor rule for following external Claude/Gemini plans"
      >
        + Strict Executor Rule
      </button>
      <button class="btn-keycap sm" onclick={onRefresh} title="Rescan workspace and global rules/skills">↻</button>
    </div>
  </div>

  {#if showForm}
    <div class="recessed-box">
      <div class="row between">
        <span class="group-lbl">{formKind === 'rule' ? 'Rule' : 'Skill'} Editor</span>
        <button class="btn-keycap sm" onclick={() => (showForm = false)}>Cancel</button>
      </div>
      <div class="row">
        <select bind:value={formKind}>
          <option value="rule">Rule (Always-On)</option>
          <option value="skill">Skill (On-Demand)</option>
        </select>
        <select bind:value={formScope}>
          <option value="global">Global (~/.config/hannibal)</option>
          <option value="workspace" disabled={!workspaceRoot}>Workspace (.agents/)</option>
        </select>
      </div>
      <input bind:value={formName} placeholder="Name (e.g. strict-python, fastapi-tests)" />
      {#if formKind === 'skill'}
        <input bind:value={formDesc} placeholder="When should this skill be used?" />
      {/if}
      <textarea rows="6" bind:value={formContent} placeholder="Write Markdown instructions for the local model..."></textarea>
      <button class="btn-arcade sm" onclick={submitForm}>Save {formKind}</button>
    </div>
  {/if}

  <div class="recessed-box">
    <span class="group-lbl">Rules (Always-On)</span>
    {#if !rules.length}
      <small class="dim">No rules found. Add a rule or place AGENTS.md / .agents/rules/*.md in your workspace.</small>
    {/if}
    {#each rules as r}
      <div class="rs-item">
        <div class="row between">
          <label class="chk-lbl">
            <input type="checkbox" checked={r.enabled} onchange={(e) => onToggle(r.id, 'rule', e.currentTarget.checked)} />
            <strong>{r.name}</strong>
          </label>
          <div class="row">
            <span class="scope-tag">{r.scope.toUpperCase()}</span>
            <button class="btn-keycap xs" onclick={() => editItem(r)}>Edit</button>
            <button class="btn-keycap xs" onclick={() => onDelete(r.path)}>×</button>
          </div>
        </div>
      </div>
    {/each}
  </div>

  <div class="recessed-box">
    <span class="group-lbl">Skills (Toggle ON when needed)</span>
    {#if !skills.length}
      <small class="dim">No skills found. Create one or add .agents/skills/&lt;name&gt;/SKILL.md.</small>
    {/if}
    {#each skills as s}
      <div class="rs-item">
        <div class="row between">
          <label class="chk-lbl">
            <input type="checkbox" checked={s.enabled} onchange={(e) => onToggle(s.id, 'skill', e.currentTarget.checked)} />
            <strong>{s.name}</strong>
          </label>
          <div class="row">
            <span class="scope-tag">{s.scope.toUpperCase()}</span>
            <button class="btn-keycap xs" onclick={() => editItem(s)}>Edit</button>
            <button class="btn-keycap xs" onclick={() => onDelete(s.path)}>×</button>
          </div>
        </div>
        {#if s.description}
          <small class="dim">{s.description}</small>
        {/if}
      </div>
    {/each}
  </div>
</div>

<style>
  .rs-wrap { display: flex; flex-direction: column; gap: 0.6rem; }
  .recessed-box { background: var(--panel-recessed); border: 1.5px solid var(--brass-dark); padding: 0.55rem 0.7rem; border-radius: 5px; display: flex; flex-direction: column; gap: 0.4rem; }
  .row { display: flex; gap: 0.35rem; align-items: center; flex-wrap: wrap; }
  .between { justify-content: space-between; }
  .group-lbl { font-family: var(--font-pixel); font-size: 0.74rem; color: var(--brass); text-transform: uppercase; }
  .tok-pill { font-family: var(--font-pixel); font-size: 0.72rem; color: var(--mint); border: 1px solid var(--brass-dark); padding: 0.08rem 0.4rem; border-radius: 3px; }
  .tok-pill.warn { color: var(--tangerine); border-color: var(--tangerine); }
  .sm { padding: 0.22rem 0.5rem; font-size: 0.74rem; }
  .xs { padding: 0.1rem 0.35rem; font-size: 0.68rem; }
  .rs-item { border-top: 1px solid rgba(212, 175, 90, 0.16); padding-top: 0.35rem; display: flex; flex-direction: column; gap: 0.15rem; }
  .rs-item:first-of-type { border-top: 0; padding-top: 0; }
  .chk-lbl { display: flex; align-items: center; gap: 0.35rem; font-size: 0.82rem; color: var(--parchment); cursor: pointer; }
  .scope-tag { font-family: var(--font-pixel); font-size: 0.64rem; color: var(--parchment-dim); }
  .dim { color: var(--parchment-dim); font-size: 0.76rem; }
  input, select, textarea { background: #070d0b; color: var(--parchment); border: 1px solid var(--brass-dark); border-radius: 4px; padding: 0.3rem 0.45rem; font-size: 0.8rem; }
  textarea { font-family: monospace; resize: vertical; }
</style>

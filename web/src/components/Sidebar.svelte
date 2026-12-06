<script>
  import { playMechanicalClick } from '../lib/sfx.js';

  let {
    chats = [],
    activeChatId = null,
    localModels = [],
    activeModelPath = '',
    workspaceRoot = $bindable(''),
    workspaceTree = [],
    onNewChat = () => {},
    onSelectChat = () => {},
    onDeleteChat = () => {},
    onLoadWorkspace = () => {},
    onCreateEntry = () => {},
    onPreviewFile = () => {},
    onAttachFile = () => {},
    onSelectModel = () => {},
    onAddLocalModel = async () => {},
    onRemoveLocalModel = async () => {},
    onOpenGuide = () => {},
  } = $props();

  let newEntryName = $state('');
  let newEntryDir = $state(false);
  let showCreate = $state(false);
  let showAddModel = $state(false);
  let newModelPath = $state('');
  let newModelAlias = $state('');

  async function submitAddModel() {
    if (!newModelPath.trim()) return;
    await onAddLocalModel(newModelPath.trim(), newModelAlias.trim() || null);
    newModelPath = '';
    newModelAlias = '';
    showAddModel = false;
  }

  function submitCreate() {
    if (!newEntryName.trim()) return;
    onCreateEntry(newEntryName.trim(), newEntryDir);
    newEntryName = '';
    showCreate = false;
  }
</script>

<aside class="sidebar switchboard-panel">
  <div class="sb-section">
    <div class="sb-head">
      <span class="sb-title">Conversations</span>
      <button class="btn-keycap sm" onclick={onNewChat}>+ New</button>
    </div>
    <div class="sb-list">
      {#each chats as c}
        <div class="sb-item" class:active={c.id === activeChatId}>
          <button class="sb-link" onclick={() => onSelectChat(c)}>{c.title || 'Untitled'}</button>
          <button class="sb-del" onclick={() => onDeleteChat(c.id)} title="Delete">×</button>
        </div>
      {/each}
      {#if !chats.length}
        <p class="sb-empty">No saved chats yet.</p>
      {/if}
    </div>
  </div>

  <div class="sb-section">
    <div class="sb-head">
      <span class="sb-title">Workspace</span>
      <button
        class="btn-keycap sm"
        onclick={() => {
          playMechanicalClick();
          showCreate = !showCreate;
        }}
      >
        +
      </button>
    </div>
    <div class="ws-bar">
      <input bind:value={workspaceRoot} placeholder="/path/to/project" />
      <button class="btn-keycap sm" onclick={() => onLoadWorkspace(workspaceRoot)}>Open</button>
    </div>

    {#if showCreate}
      <div class="ws-create">
        <input bind:value={newEntryName} placeholder="path/file.py or folder" />
        <label class="chk">
          <input type="checkbox" bind:checked={newEntryDir} /> Folder
        </label>
        <button class="btn-keycap sm" onclick={submitCreate}>Create</button>
      </div>
    {/if}

    <div class="tree-scroll">
      {#each workspaceTree as node}
        <div class="tree-node">
          {#if node.is_dir}
            <div class="tree-dir">▸ {node.name}/</div>
            {#each node.children || [] as child}
              <div class="tree-child">
                {#if child.is_dir}
                  <span class="tree-dir">▸ {child.name}/</span>
                {:else}
                  <button class="tree-file" onclick={() => onPreviewFile(child.path)}>
                    {child.name}
                  </button>
                  <button
                    class="tree-att"
                    onclick={() => onAttachFile(child.path)}
                    title="Attach to chat"
                  >
                    +@
                  </button>
                {/if}
              </div>
            {/each}
          {:else}
            <div class="tree-row">
              <button class="tree-file" onclick={() => onPreviewFile(node.path)}>
                {node.name}
              </button>
              <button
                class="tree-att"
                onclick={() => onAttachFile(node.path)}
                title="Attach to chat"
              >
                +@
              </button>
            </div>
          {/if}
        </div>
      {/each}
    </div>
  </div>

  <div class="sb-section">
    <div class="sb-head">
      <span class="sb-title">My Models ({localModels.length})</span>
      <button
        class="btn-keycap sm"
        onclick={() => {
          playMechanicalClick();
          showAddModel = !showAddModel;
        }}
        title="Register local .gguf file or folder"
      >
        + Add
      </button>
    </div>

    {#if showAddModel}
      <div class="ws-create">
        <input bind:value={newModelPath} placeholder="/path/to/model.gguf or folder" />
        <input bind:value={newModelAlias} placeholder="Alias (optional)" />
        <button class="btn-keycap sm" onclick={submitAddModel}>Save</button>
      </div>
    {/if}

    <div class="sb-list">
      {#each localModels as m}
        <div class="sb-model-row" class:active={m.path === activeModelPath}>
          <button class="sb-model" onclick={() => onSelectModel(m)}>
            <span class="sb-model-name">{m.alias}</span>
            <small>{(m.size_bytes / 1024 ** 3).toFixed(1)}G</small>
          </button>
          <button
            class="sb-del"
            onclick={() => onRemoveLocalModel(m.alias)}
            title="Remove from My Models (keeps file on disk)"
          >
            ×
          </button>
        </div>
      {/each}
      {#if !localModels.length}
        <p class="sb-empty">
          No local models yet.
          <button class="sb-inline-link" onclick={onOpenGuide}>Open Guide &amp; Download</button>
        </p>
      {/if}
    </div>
  </div>
</aside>

<style>
  .sidebar {
    width: 265px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
    padding: 0.75rem;
    height: calc(100vh - 82px);
    overflow-y: auto;
  }
  .sb-section { display: flex; flex-direction: column; gap: 0.4rem; border-bottom: 1px solid var(--brass-dark); padding-bottom: 0.65rem; }
  .sb-head { display: flex; justify-content: space-between; align-items: center; }
  .sb-title { font-family: var(--font-pixel); font-size: 0.75rem; text-transform: uppercase; color: var(--brass); letter-spacing: 0.05em; }
  .sm { padding: 0.2rem 0.45rem; font-size: 0.72rem; }
  .sb-list { display: flex; flex-direction: column; gap: 0.25rem; max-height: 150px; overflow-y: auto; }
  .sb-item { display: flex; align-items: center; justify-content: space-between; border-radius: 4px; padding: 0.2rem 0.35rem; }
  .sb-item.active { background: rgba(212, 175, 90, 0.16); border: 1px solid var(--brass-dark); }
  .sb-link { background: transparent; border: 0; color: var(--parchment); text-align: left; font-size: 0.84rem; cursor: pointer; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sb-del { background: transparent; border: 0; color: var(--parchment-dim); cursor: pointer; font-size: 0.9rem; }
  .sb-empty { margin: 0; font-size: 0.78rem; color: var(--parchment-dim); }
  .ws-bar { display: flex; gap: 0.3rem; }
  .ws-bar input, .ws-create input { flex: 1; min-width: 0; background: var(--panel-recessed); color: var(--parchment); border: 1px solid var(--brass-dark); border-radius: 3px; padding: 0.25rem 0.4rem; font-size: 0.8rem; }
  .ws-create { display: flex; gap: 0.3rem; align-items: center; flex-wrap: wrap; }
  .chk { font-size: 0.75rem; display: flex; align-items: center; gap: 0.2rem; }
  .tree-scroll { max-height: 210px; overflow-y: auto; font-size: 0.8rem; }
  .tree-dir { color: var(--brass); font-family: var(--font-pixel); font-size: 0.75rem; padding: 0.12rem 0; }
  .tree-child { padding-left: 0.75rem; display: flex; align-items: center; justify-content: space-between; }
  .tree-row { display: flex; align-items: center; justify-content: space-between; }
  .tree-file { background: transparent; border: 0; color: var(--parchment-dim); cursor: pointer; text-align: left; font-size: 0.8rem; padding: 0.12rem 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .tree-file:hover { color: var(--parchment); }
  .tree-att { background: transparent; border: 1px solid var(--brass-dark); color: var(--tangerine); border-radius: 3px; font-size: 0.65rem; padding: 0 0.25rem; cursor: pointer; }
  .sb-model-row { display: flex; align-items: center; gap: 0.25rem; }
  .sb-model-row.active .sb-model { border-color: var(--brass); background: rgba(212, 175, 90, 0.14); }
  .sb-model { flex: 1; min-width: 0; display: flex; justify-content: space-between; align-items: center; background: var(--panel-recessed); border: 1px solid var(--brass-dark); color: var(--parchment); padding: 0.3rem 0.5rem; border-radius: 4px; cursor: pointer; font-size: 0.8rem; }
  .sb-model:hover { border-color: var(--brass); }
  .sb-model-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sb-inline-link { background: transparent; border: 0; color: var(--brass); text-decoration: underline; cursor: pointer; padding: 0; font-size: 0.78rem; }
</style>

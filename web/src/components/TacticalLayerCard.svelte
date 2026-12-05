<script>
  import { playDialTick } from '../lib/sfx.js';

  let { layer, placement = 'gpu', selected = false, onselect = () => {} } = $props();
  let rx = $state(0);
  let ry = $state(0);

  function onMove(e) {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width - 0.5;
    const py = (e.clientY - rect.top) / rect.height - 0.5;
    rx = -py * 16;
    ry = px * 16;
  }

  function onLeave() {
    rx = 0;
    ry = 0;
  }

  function handleClick() {
    playDialTick();
    onselect(layer);
  }

  let mibText = $derived((layer.expert_bytes / (1024 * 1024)).toFixed(0));
</script>

<button
  type="button"
  class="shelf-tile layer-card {placement}"
  class:selected
  style="transform: perspective(400px) rotateX({rx}deg) rotateY({ry}deg);"
  onmousemove={onMove}
  onmouseleave={onLeave}
  onclick={handleClick}
>
  <span class="pip-dot"></span>
  <span class="idx">L{layer.index}</span>
  <span class="kind">{layer.kind.replace('attn_', '').toUpperCase()}</span>
  <span class="sz">{mibText}M</span>
</button>

<style>
  .layer-card {
    position: relative;
    padding: 0.45rem 0.3rem;
    border-radius: 5px;
    font-family: var(--font-pixel);
    font-size: 0.74rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.1rem;
    border: 2px solid var(--brass-dark);
    background: #0d1714;
    color: var(--parchment);
    box-shadow: 3px 3px 0 #040806;
    cursor: pointer;
    transition: transform 0.12s ease, border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .layer-card:hover {
    border-color: var(--brass);
    box-shadow: 4px 5px 0 #040806, 0 0 12px rgba(212, 175, 90, 0.25);
    z-index: 2;
  }
  .layer-card.selected {
    border-color: var(--tangerine);
    box-shadow: 0 0 0 2px var(--tangerine), 3px 3px 0 #040806;
  }
  .pip-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    margin-bottom: 2px;
  }
  .layer-card.gpu .pip-dot { background: var(--mint); box-shadow: 0 0 6px var(--mint); }
  .layer-card.cpu .pip-dot { background: var(--cobalt); box-shadow: 0 0 6px var(--cobalt); }
  .layer-card.cache .pip-dot { background: var(--tangerine); box-shadow: 0 0 6px var(--tangerine); }
  .kind { font-size: 0.65rem; color: var(--parchment-dim); }
  .sz { font-family: var(--font-crt); font-size: 0.92rem; color: var(--brass); }
</style>

<script>
  import { playDialTick } from '../lib/sfx.js';

  let { label = '', options = [], value = $bindable(), tooltip = '' } = $props();

  let currentIndex = $derived(
    Math.max(
      0,
      options.findIndex((o) => o.value === value),
    ),
  );

  let angle = $derived.by(() => {
    if (options.length <= 1) return 0;
    const ratio = currentIndex / (options.length - 1);
    return -120 + ratio * 240;
  });

  function step(delta) {
    if (!options.length) return;
    const next = (currentIndex + delta + options.length) % options.length;
    value = options[next].value;
    playDialTick();
  }

  function onWheel(e) {
    e.preventDefault();
    step(e.deltaY > 0 ? 1 : -1);
  }
</script>

<div class="dial-unit" title={tooltip}>
  <span class="dial-label">{label}</span>
  <button
    type="button"
    class="dial-knob"
    onclick={() => step(1)}
    onwheel={onWheel}
    title={tooltip ? `${tooltip} (Click or scroll to adjust)` : 'Click or scroll to rotate'}
  >
    <span class="dial-ring"></span>
    <span class="dial-pointer" style="transform: rotate({angle}deg)">
      <span class="dial-notch"></span>
    </span>
  </button>
  <span class="dial-readout">{options[currentIndex]?.label ?? value}</span>
</div>

<style>
  .dial-unit {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 0.3rem;
  }
  .dial-label {
    font-family: var(--font-pixel);
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--parchment-dim);
  }
  .dial-knob {
    position: relative;
    width: 48px;
    height: 48px;
    border-radius: 50%;
    background: radial-gradient(circle at 32% 28%, #26322d, #0a100d 75%);
    border: 2px solid var(--brass);
    box-shadow: 3px 3px 0 #040806, inset 0 0 6px rgba(0, 0, 0, 0.8);
    cursor: pointer;
    padding: 0;
  }
  .dial-knob:active {
    transform: scale(0.95);
  }
  .dial-pointer {
    position: absolute;
    inset: 0;
    transition: transform 0.18s cubic-bezier(0.175, 0.885, 0.32, 1.275);
  }
  .dial-notch {
    position: absolute;
    top: 5px;
    left: 50%;
    width: 4px;
    height: 11px;
    margin-left: -2px;
    background: var(--tangerine);
    border-radius: 2px;
    box-shadow: 0 0 6px var(--tangerine);
  }
  .dial-readout {
    font-family: var(--font-crt);
    font-size: 1rem;
    color: var(--mint);
    background: #070c0a;
    border: 1px solid var(--brass-dark);
    padding: 0.05rem 0.45rem;
    border-radius: 3px;
  }
</style>

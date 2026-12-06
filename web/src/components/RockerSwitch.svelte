<script>
  import { playMechanicalClick } from '../lib/sfx.js';

  let {
    leftLabel = 'A',
    rightLabel = 'B',
    checked = $bindable(false),
    tooltip = '',
  } = $props();

  function toggle() {
    checked = !checked;
    playMechanicalClick();
  }
</script>

<button
  type="button"
  class="rocker-wrap"
  role="switch"
  aria-checked={checked}
  title={tooltip}
  onclick={toggle}
>
  <span class="side" class:lit={!checked}>
    <span class="pip" class:on={!checked}></span>
    {leftLabel}
  </span>
  <span class="track">
    <span class="lever" class:right={checked}></span>
  </span>
  <span class="side" class:lit={checked}>
    <span class="pip" class:on={checked}></span>
    {rightLabel}
  </span>
</button>

<style>
  .rocker-wrap {
    display: inline-flex;
    align-items: center;
    gap: 0.6rem;
    background: #09100e;
    border: 2px solid var(--brass-dark);
    padding: 0.35rem 0.65rem;
    border-radius: 6px;
    box-shadow: 3px 3px 0 #040806;
    cursor: pointer;
    color: var(--parchment-dim);
    font-family: var(--font-pixel);
    font-size: 0.82rem;
  }
  .side {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    transition: color 0.15s ease;
  }
  .side.lit {
    color: var(--parchment);
  }
  .pip {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #232c28;
  }
  .pip.on {
    background: var(--tangerine);
    box-shadow: 0 0 8px var(--tangerine);
  }
  .track {
    position: relative;
    width: 44px;
    height: 22px;
    background: #141c19;
    border: 2px solid var(--brass);
    border-radius: 4px;
  }
  .lever {
    position: absolute;
    top: 2px;
    left: 2px;
    width: 18px;
    height: 14px;
    background: linear-gradient(180deg, #e5c67a, var(--brass-dark));
    border-radius: 2px;
    transition: transform 0.16s cubic-bezier(0.175, 0.885, 0.32, 1.275);
  }
  .lever.right {
    transform: translateX(18px);
  }
</style>

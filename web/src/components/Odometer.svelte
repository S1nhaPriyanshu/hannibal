<script>
  let { value = 0, unit = 'tok/s' } = $props();
  let formatted = $derived(Number(value || 0).toFixed(1));
</script>

<div class="odo-box">
  <div class="odo-digits">
    {#each formatted.split('') as ch, i (i + '-' + ch)}
      <span class="odo-cell" class:dot={ch === '.'}>{ch}</span>
    {/each}
  </div>
  <span class="odo-unit">{unit}</span>
</div>

<style>
  .odo-box {
    display: inline-flex;
    align-items: baseline;
    gap: 0.4rem;
  }
  .odo-digits {
    display: inline-flex;
    gap: 2px;
  }
  .odo-cell {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 19px;
    height: 28px;
    background: linear-gradient(180deg, #070b09 0%, #15211c 50%, #070b09 100%);
    border: 1px solid var(--brass-dark);
    border-radius: 3px;
    font-family: var(--font-crt);
    font-size: 1.4rem;
    color: var(--tangerine);
    text-shadow: 0 0 8px rgba(255, 107, 43, 0.45);
    animation: flip-in 0.2s ease-out;
  }
  .odo-cell.dot {
    min-width: 8px;
    background: transparent;
    border-color: transparent;
  }
  .odo-unit {
    font-family: var(--font-pixel);
    font-size: 0.78rem;
    color: var(--parchment-dim);
  }
  @keyframes flip-in {
    from { transform: translateY(-6px); opacity: 0.4; }
    to { transform: translateY(0); opacity: 1; }
  }
</style>

<script>
  let { used = 0, total = 1, verdict = 'fit', segments = 20 } = $props();

  let ratio = $derived(total > 0 ? Math.min(1, Math.max(0, used / total)) : 0);
  let litCount = $derived(Math.round(ratio * segments));
</script>

<div class="vu-row" class:thrash={verdict === 'thrash'}>
  {#each Array(segments) as _, idx}
    {@const active = idx < litCount}
    {@const zone =
      idx >= Math.floor(segments * 0.85)
        ? 'red'
        : idx >= Math.floor(segments * 0.65)
          ? 'amber'
          : 'green'}
    <span class="led-pip {zone}" class:active></span>
  {/each}
</div>

<style>
  .vu-row {
    display: grid;
    grid-template-columns: repeat(20, 1fr);
    gap: 3px;
    padding: 4px;
    background: #070c0a;
    border: 1.5px solid var(--brass-dark);
    border-radius: 3px;
  }
  .vu-row.thrash {
    border-color: var(--crimson);
    background: repeating-linear-gradient(
      -45deg,
      #1a0909,
      #1a0909 6px,
      #090505 6px,
      #090505 12px
    );
  }
  .led-pip {
    height: 11px;
    border-radius: 1px;
    background: #1a2420;
    transition: background-color 0.15s ease, box-shadow 0.15s ease;
  }
  .led-pip.green.active {
    background: var(--mint);
    box-shadow: 0 0 6px rgba(77, 255, 145, 0.55);
  }
  .led-pip.amber.active {
    background: var(--tangerine);
    box-shadow: 0 0 6px rgba(255, 107, 43, 0.65);
  }
  .led-pip.red.active {
    background: var(--crimson);
    box-shadow: 0 0 7px rgba(239, 68, 68, 0.75);
  }
</style>

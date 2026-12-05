<script>
  let { status = 'idle' } = $props();
</script>

<div class="crest-wrap" title="Hannibal Status: {status}">
  <svg viewBox="0 0 80 80" class="crest-svg" aria-hidden="true">
    <!-- Outer Brass Astrolabe Ring -->
    <circle cx="40" cy="40" r="36" fill="#09100e" stroke="var(--brass)" stroke-width="2.5" />
    <circle
      cx="40"
      cy="40"
      r="30"
      fill="none"
      stroke="var(--brass-dark)"
      stroke-width="1"
      stroke-dasharray="3 3"
    />

    <!-- Compass Rose Points -->
    <polygon points="40,6 43,22 40,26 37,22" fill="var(--brass)" />
    <polygon points="40,74 43,58 40,54 37,58" fill="var(--brass-dark)" />
    <polygon points="6,40 22,37 26,40 22,43" fill="var(--brass-dark)" />
    <polygon points="74,40 58,37 54,40 58,43" fill="var(--brass-dark)" />

    <!-- Stylized War-Elephant Silhouette -->
    <path
      d="M27 46 C27 36, 33 31, 41 31 C47 31, 52 34, 53 40 C54 44, 56 47, 54 50 C52 52, 50 50, 50 47 L49 44 L47 52 L42 52 L42 46 L36 46 L36 52 L31 52 L31 45 C29 45, 27 46, 27 46 Z"
      fill="var(--parchment)"
      opacity="0.92"
    />
    <!-- Tusk -->
    <path d="M51 42 Q58 44 57 38" fill="none" stroke="var(--brass)" stroke-width="2" stroke-linecap="round" />

    <!-- Spinning Compass Needle (rotates when busy) -->
    <g class="needle" class:spinning={status === 'busy'}>
      <line x1="40" y1="40" x2="40" y2="14" stroke="var(--tangerine)" stroke-width="2" stroke-linecap="round" />
      <circle cx="40" cy="40" r="3" fill="var(--tangerine)" />
    </g>
  </svg>

  <span class="status-led led-{status}"></span>
</div>

<style>
  .crest-wrap {
    position: relative;
    width: 64px;
    height: 64px;
    flex-shrink: 0;
  }
  .crest-svg {
    width: 100%;
    height: 100%;
    filter: drop-shadow(3px 3px 0 #050a08);
  }
  .needle {
    transform-origin: 40px 40px;
    transition: transform 0.4s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .needle.spinning {
    animation: spin-needle 1.1s linear infinite;
  }
  @keyframes spin-needle {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
  }
  .status-led {
    position: absolute;
    bottom: 2px;
    right: 2px;
    width: 12px;
    height: 12px;
    border-radius: 50%;
    border: 2px solid #09100e;
  }
  .led-idle { background: var(--mint); box-shadow: 0 0 8px var(--mint); }
  .led-busy { background: var(--tangerine); box-shadow: 0 0 10px var(--tangerine); animation: pulse-led 0.6s infinite alternate; }
  .led-thrash { background: var(--crimson); box-shadow: 0 0 10px var(--crimson); animation: pulse-led 0.35s infinite alternate; }
  @keyframes pulse-led {
    from { opacity: 0.55; }
    to { opacity: 1; }
  }
</style>

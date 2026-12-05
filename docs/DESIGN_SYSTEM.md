# Design System: The Brass Cartographer's Switchboard

Hannibal's desktop UI pairs **Alpine Forest Dark Academia** (`#0c1512` slate, antique brass `#d4af5a` coordinate grids, `Cormorant Garamond` + `EB Garamond` typography) with **Retro-Playful Hardware Controls** (Signal Tangerine `#ff6b2b`, Mint Phosphor `#4dff91`, `Pixelify Sans`, `VT323`):

- **Emblem (`HannibalCrest`):** Custom inline SVG Carthaginian Compass-Rose + War-Elephant Crest with a spinning compass needle during inspection and a recessed status LED.
- **Tactile Controls:**
  - `RotaryDial`: Click or scroll to step Context (`4K`–`32K`) and VRAM Margin (`512`–`1536` MiB).
  - `RockerSwitch`: Spring-overshoot mechanical toggle between **Layer Split** and **GPU LRU Cache**.
  - `LedVuMeter`: 20-segment discrete LED VU meters for Host RAM and per-GPU VRAM.
  - `Odometer`: Split-flap rolling `tok/s` readout.
  - `TacticalLayerCard`: 3D-tilting MoE layer cards with a clickable **Cartographer's Loupe** inspector.
- **Procedural Web Audio (`sfx.js`):** Synthesizes mechanical switch clicks, dial ticks, and arcade thumps via the Web Audio API with a physical **SFX: ON/OFF** toggle.
- **Accessibility:** Respects `prefers-reduced-motion` and includes a **Minimalist Dark** theme option.

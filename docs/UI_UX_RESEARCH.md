# Hannibal UI/UX Research & Design System: "The Brass Cartographer's Switchboard"

## 1. Research Archives & Inspiration
- **Retro-Playful Hardware & Micro-Interactions** ([Codrops](https://tympanus.net/codrops/), [Interface In Game](https://interfaceingame.com/), [Game UI Database](https://gameuidatabase.com/)): Teenage Engineering discrete LED pips and monospace grids; Balatro 3D-tilting cards with holographic foil sheen and celebratory micro-feedback.
- **Tactile CSS Controls** ([Uiverse.io](https://uiverse.io/), [ButtonCraft](https://buttoncraft.co/), [CARI Institute](https://cari.institute/)): Hard-shadow 3D arcade push-buttons, spring-overshoot mechanical rocker switches, rotary dials, and split-flap odometers.
- **Dark Academia Editorial & Cartography** ([Awwwards](https://www.awwwards.com/), [Dribbble](https://dribbble.com/)): Deep Alpine Forest Slate (`#0c1512`), antique brass (`#d4af5a`) coordinate grids, and high-contrast serifs (`Cormorant Garamond`, `EB Garamond`).
- **Procedural Audio** (Web Audio API): Zero-asset synthesized mechanical switch clicks, dial ticks, and arcade thumps with a physical mute toggle.

## 2. Hannibal Design System
- **Emblem**: Custom inline SVG Carthaginian Compass-Rose + War-Elephant Crest with a spinning needle during inspection and a recessed status LED.
- **Controls**: `RotaryDial` (Context & VRAM Margin), `RockerSwitch` (Layer Split vs. GPU LRU Cache), `LedVuMeter` (20-segment discrete LEDs), `Odometer` (rolling `tok/s` readout), and `TacticalLayerCard` (3D-tilting MoE layer cards + Cartographer's Loupe).

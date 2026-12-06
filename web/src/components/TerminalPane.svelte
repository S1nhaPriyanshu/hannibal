<script>
  import { onMount } from 'svelte';
  import { Terminal } from '@xterm/xterm';
  import { FitAddon } from '@xterm/addon-fit';
  import '@xterm/xterm/css/xterm.css';
  import { playMechanicalClick } from '../lib/sfx.js';

  let { cwd = '', onSendToChat = () => {}, onFixError = () => {} } = $props();

  let container = $state(null);
  let term = null;
  let fitAddon = null;
  let socket = null;

  function connect() {
    if (!term) return;
    if (socket) socket.close();
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const q = cwd ? `?cwd=${encodeURIComponent(cwd)}` : '';
    socket = new WebSocket(`${proto}//${window.location.host}/ws/terminal${q}`);
    socket.binaryType = 'arraybuffer';

    socket.onopen = () => {
      fitAddon.fit();
      socket.send(JSON.stringify({ type: 'resize', rows: term.rows, cols: term.cols }));
    };
    socket.onmessage = (ev) => {
      if (ev.data instanceof ArrayBuffer) {
        term.write(new Uint8Array(ev.data));
      } else {
        term.write(ev.data);
      }
    };
  }

  async function fixErrorInChat() {
    playMechanicalClick();
    const res = await fetch('/api/terminal/recent');
    if (res.ok) {
      const data = await res.json();
      if (data.output) {
        onFixError({ name: 'terminal.log', kind: 'text', content: data.output });
      }
    }
  }

  async function sendRecentToChat() {
    playMechanicalClick();
    const res = await fetch('/api/terminal/recent');
    if (res.ok) {
      const data = await res.json();
      if (data.output) {
        onSendToChat({ name: 'terminal.log', kind: 'text', content: data.output });
      }
    }
  }

  onMount(() => {
    term = new Terminal({
      cursorBlink: true,
      fontSize: 13,
      fontFamily: 'monospace',
      theme: {
        background: '#060b09',
        foreground: '#4dff91',
        cursor: '#ff6b2b',
      },
    });
    fitAddon = new FitAddon();
    term.loadAddon(fitAddon);
    term.open(container);
    fitAddon.fit();
    connect();

    term.onData((data) => {
      if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(data);
      }
    });

    const onResize = () => {
      fitAddon.fit();
      if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ type: 'resize', rows: term.rows, cols: term.cols }));
      }
    };
    window.addEventListener('resize', onResize);

    return () => {
      window.removeEventListener('resize', onResize);
      if (socket) socket.close();
      if (term) term.dispose();
    };
  });
</script>

<div class="term-wrap switchboard-panel">
  <div class="term-bar">
    <span class="term-title">Integrated Terminal</span>
    <div class="row">
      <button class="btn-keycap sm" onclick={fixErrorInChat} title="Attach terminal output and ask the local model to fix the error">Fix Error → Chat</button>
      <button class="btn-keycap sm" onclick={sendRecentToChat}>@terminal → Chat</button>
      <button class="btn-keycap sm" onclick={connect}>Reconnect</button>
    </div>
  </div>
  <div class="term-body" bind:this={container}></div>
</div>

<style>
  .term-wrap { display: flex; flex-direction: column; height: 220px; overflow: hidden; }
  .term-bar { display: flex; justify-content: space-between; align-items: center; padding: 0.35rem 0.65rem; background: var(--panel-recessed); border-bottom: 1px solid var(--brass-dark); }
  .term-title { font-family: var(--font-pixel); font-size: 0.76rem; color: var(--brass); text-transform: uppercase; }
  .row { display: flex; gap: 0.4rem; }
  .sm { padding: 0.18rem 0.5rem; font-size: 0.72rem; }
  .term-body { flex: 1; padding: 4px; background: #060b09; overflow: hidden; }
</style>

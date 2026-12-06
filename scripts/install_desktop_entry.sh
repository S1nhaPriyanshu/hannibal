#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${1:-$ROOT/dist/hannibal/hannibal}"

if [ ! -x "$BIN" ]; then
  echo "Standalone binary not found at $BIN. Run scripts/build_standalone.py first." >&2
  exit 1
fi

APP_DIR="$HOME/.local/share/applications"
ICON_DIR="$HOME/.local/share/icons/hicolor/scalable/apps"
mkdir -p "$APP_DIR" "$ICON_DIR"

cat > "$ICON_DIR/hannibal.svg" << 'EOF'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <circle cx="32" cy="32" r="30" fill="#0c1512" stroke="#d4af5a" stroke-width="3"/>
  <polygon points="32,8 35,22 32,26 29,22" fill="#ff6b2b"/>
  <circle cx="32" cy="32" r="5" fill="#d4af5a"/>
</svg>
EOF

cat > "$APP_DIR/hannibal.desktop" << EOF
[Desktop Entry]
Type=Application
Name=Hannibal Studio
Comment=Universal MoE GGUF Inspector, Solver & Agent Workbench
Exec=$BIN
Icon=hannibal
Terminal=false
Categories=Development;Utility;
EOF

echo "Installed desktop entry at $APP_DIR/hannibal.desktop"

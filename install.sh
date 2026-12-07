#!/usr/bin/env bash
set -euo pipefail

# One-command installer & updater for Monarch CLI (`arise`).
# Usage:
#   ./install.sh              # build release, install arise, fetch tiny helper GGUF
#   ./install.sh --update     # git pull (if git repo), rebuild & reinstall
#   ./install.sh --no-helper  # skip downloading Qwen2.5-0.5B-Instruct helper GGUF

BIN_DIR="${MONARCH_BIN_DIR:-$HOME/.local/bin}"
DATA_DIR="${AISURA_DATA_DIR:-$HOME/.local/share/aisura}"
HELPER_DIR="$DATA_DIR/helper"
HELPER_FILE="$HELPER_DIR/qwen2.5-0.5b-instruct-q4_k_m.gguf"
HELPER_URL="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v cargo >/dev/null 2>&1; then
  echo "Error: Rust toolchain (cargo) is required."
  echo "Install it via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
  exit 1
fi

cd "$SCRIPT_DIR"

if [ "${1:-}" = "--update" ] && [ -d ".git" ]; then
  echo "Updating repository..."
  git pull --ff-only
fi

echo "Building monarch-cli (release)..."
cargo build --release

mkdir -p "$BIN_DIR"
install -m 755 "$SCRIPT_DIR/target/release/arise" "$BIN_DIR/arise"
echo "Installed: $BIN_DIR/arise"

if [ "${1:-}" != "--no-helper" ] && [ ! -f "$HELPER_FILE" ]; then
  mkdir -p "$HELPER_DIR"
  echo "Fetching tiny helper model (Qwen2.5-0.5B-Instruct Q4_K_M) for /session-title..."
  if command -v curl >/dev/null 2>&1; then
    if ! curl -fL --progress-bar "$HELPER_URL" -o "$HELPER_FILE.part" || [ ! -s "$HELPER_FILE.part" ]; then
      rm -f "$HELPER_FILE.part"
      echo "Warning: helper download failed (offline?); main model will be used instead."
    else
      mv "$HELPER_FILE.part" "$HELPER_FILE"
      echo "Installed helper: $HELPER_FILE"
    fi
  elif command -v wget >/dev/null 2>&1; then
    if ! wget -q --show-progress "$HELPER_URL" -O "$HELPER_FILE.part" || [ ! -s "$HELPER_FILE.part" ]; then
      rm -f "$HELPER_FILE.part"
      echo "Warning: helper download failed (offline?); main model will be used instead."
    else
      mv "$HELPER_FILE.part" "$HELPER_FILE"
      echo "Installed helper: $HELPER_FILE"
    fi
  else
    echo "Warning: neither curl nor wget found; skipping helper download."
  fi
fi

case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *)
    echo ""
    echo "Add $BIN_DIR to your PATH:"
    echo "  export PATH=\"$BIN_DIR:\$PATH\""
    ;;
esac

echo ""
echo "Summon Monarch with: arise"

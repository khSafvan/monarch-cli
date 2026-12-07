#!/usr/bin/env bash
set -euo pipefail

# One-command installer & updater for Monarch CLI (`arise`).
# Usage:
#   ./install.sh            # build release & install to ~/.local/bin/arise
#   ./install.sh --update   # git pull (if git repo), rebuild & reinstall

BIN_DIR="${MONARCH_BIN_DIR:-$HOME/.local/bin}"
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

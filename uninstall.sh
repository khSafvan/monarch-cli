#!/usr/bin/env bash
set -euo pipefail

# One-command uninstaller for Monarch CLI (`arise`).
# Usage:
#   ./uninstall.sh          # remove installed binary
#   ./uninstall.sh --purge  # remove binary + local config/sessions/RAG data

BIN_DIR="${MONARCH_BIN_DIR:-$HOME/.local/bin}"
DATA_DIR="${AISURA_DATA_DIR:-$HOME/.local/share/aisura}"

rm -f "$BIN_DIR/arise" "$BIN_DIR/arise-alfred"
echo "Removed binary from $BIN_DIR"

if [ "${1:-}" = "--purge" ]; then
  rm -rf "$DATA_DIR"
  echo "Purged data directory: $DATA_DIR"
else
  echo "Kept user data at: $DATA_DIR (pass --purge to remove)"
fi

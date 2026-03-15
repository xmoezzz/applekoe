#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHELL_DIR="$ROOT_DIR/xcode_shell/ShellSources"
CONFIG_DIR="$ROOT_DIR/xcode_shell/Config"
DEST_ROOT="${1:-}"

if [[ -z "$DEST_ROOT" ]]; then
  echo "usage: $0 /absolute/path/to/xcode/project-root" >&2
  exit 1
fi

mkdir -p "$DEST_ROOT/ShellSources/Extension" "$DEST_ROOT/ShellSources/Host" "$DEST_ROOT/ShellSources/Shared" "$DEST_ROOT/Config"
cp "$SHELL_DIR/Extension/"*.swift "$DEST_ROOT/ShellSources/Extension/"
cp "$SHELL_DIR/Host/"*.swift "$DEST_ROOT/ShellSources/Host/"
cp "$SHELL_DIR/Shared/"*.swift "$DEST_ROOT/ShellSources/Shared/"
cp "$CONFIG_DIR/"* "$DEST_ROOT/Config/"

echo "Copied AUv3 shell scaffold into $DEST_ROOT"

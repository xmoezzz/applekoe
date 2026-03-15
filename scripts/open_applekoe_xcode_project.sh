#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT="$ROOT_DIR/applekoe_macos_au.xcodeproj"
XCFRAMEWORK="$ROOT_DIR/build/applekoe/ApplekoeCore.xcframework"
if [[ ! -d "$XCFRAMEWORK" ]]; then
  echo "[applekoe] XCFramework not found, building it first"
  "$ROOT_DIR/scripts/build_applekoe.sh"
fi
open "$PROJECT"

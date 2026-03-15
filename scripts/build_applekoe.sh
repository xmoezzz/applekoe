#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CRATE_DIR="${APPLEKOE_CRATE_DIR:-$ROOT_DIR}"
CRATE_NAME="${APPLEKOE_CRATE_NAME:-applekoe}"
FRAMEWORK_NAME="${APPLEKOE_FRAMEWORK_NAME:-ApplekoeCore}"
TARGET_TRIPLE="${APPLEKOE_TARGET_TRIPLE:-aarch64-apple-darwin}"
CARGO_PROFILE="${APPLEKOE_CARGO_PROFILE:-release}"
FEATURES="${APPLEKOE_FEATURES:-ffi accelerate amx-experimental}"
BUILD_DIR="${APPLEKOE_BUILD_DIR:-$CRATE_DIR/build/applekoe}"
INCLUDE_DIR="${APPLEKOE_INCLUDE_DIR:-$CRATE_DIR/include}"
HEADER_PATH="${APPLEKOE_HEADER_PATH:-$INCLUDE_DIR/applekoe_core.h}"
MODULEMAP_PATH="${APPLEKOE_MODULEMAP_PATH:-$INCLUDE_DIR/module.modulemap}"
MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-13.0}"

RUST_STATICLIB_PATH="$CRATE_DIR/target/$TARGET_TRIPLE/$CARGO_PROFILE/lib${CRATE_NAME}.a"
FRAMEWORK_DIR="$BUILD_DIR/${FRAMEWORK_NAME}.framework"
XCFRAMEWORK_DIR="$BUILD_DIR/${FRAMEWORK_NAME}.xcframework"
DERIVED_DATA_DIR="$BUILD_DIR/DerivedData"

APPLEKOE_XCODE_PROJECT="${APPLEKOE_XCODE_PROJECT:-}"
APPLEKOE_XCODE_WORKSPACE="${APPLEKOE_XCODE_WORKSPACE:-}"
APPLEKOE_XCODE_SCHEME="${APPLEKOE_XCODE_SCHEME:-}"
APPLEKOE_XCODE_CONFIGURATION="${APPLEKOE_XCODE_CONFIGURATION:-Release}"
APPLEKOE_XCODE_DESTINATION="${APPLEKOE_XCODE_DESTINATION:-generic/platform=macOS}"

log() {
  printf '[applekoe-build] %s\n' "$*"
}

die() {
  printf '[applekoe-build][ERROR] %s\n' "$*" >&2
  exit 1
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "Missing required command: $1"
}

ensure_inputs() {
  [[ -f "$CRATE_DIR/Cargo.toml" ]] || die "Cargo.toml not found in $CRATE_DIR"
  [[ -f "$HEADER_PATH" ]] || die "Header not found: $HEADER_PATH"
  [[ -f "$MODULEMAP_PATH" ]] || die "module.modulemap not found: $MODULEMAP_PATH"
}

build_rust_core() {
  log "Building Rust core"
  require_cmd cargo
  export MACOSX_DEPLOYMENT_TARGET
  cargo build \
    --manifest-path "$CRATE_DIR/Cargo.toml" \
    --target "$TARGET_TRIPLE" \
    --profile "$CARGO_PROFILE" \
    --features "$FEATURES"

  [[ -f "$RUST_STATICLIB_PATH" ]] || die "Rust static library not found: $RUST_STATICLIB_PATH"
}

stage_framework() {
  log "Staging framework at $FRAMEWORK_DIR"
  rm -rf "$FRAMEWORK_DIR"
  mkdir -p "$FRAMEWORK_DIR/Headers" "$FRAMEWORK_DIR/Modules"

  cp "$RUST_STATICLIB_PATH" "$FRAMEWORK_DIR/$FRAMEWORK_NAME"
  cp "$HEADER_PATH" "$FRAMEWORK_DIR/Headers/"
  cp "$MODULEMAP_PATH" "$FRAMEWORK_DIR/Modules/module.modulemap"

  cat > "$FRAMEWORK_DIR/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleExecutable</key>
  <string>$FRAMEWORK_NAME</string>
  <key>CFBundleIdentifier</key>
  <string>com.applekoe.$FRAMEWORK_NAME</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>$FRAMEWORK_NAME</string>
  <key>CFBundlePackageType</key>
  <string>FMWK</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>MinimumOSVersion</key>
  <string>$MACOSX_DEPLOYMENT_TARGET</string>
</dict>
</plist>
PLIST
}

create_xcframework() {
  log "Creating XCFramework at $XCFRAMEWORK_DIR"
  require_cmd xcodebuild
  rm -rf "$XCFRAMEWORK_DIR"
  xcodebuild -create-xcframework \
    -framework "$FRAMEWORK_DIR" \
    -output "$XCFRAMEWORK_DIR" >/dev/null
  [[ -d "$XCFRAMEWORK_DIR" ]] || die "Failed to create XCFramework"
}

build_xcode_project_if_requested() {
  if [[ -z "$APPLEKOE_XCODE_SCHEME" ]]; then
    log "No Xcode scheme specified, skipping app build"
    return 0
  fi

  require_cmd xcodebuild
  mkdir -p "$DERIVED_DATA_DIR"

  local xcode_args=()
  if [[ -n "$APPLEKOE_XCODE_WORKSPACE" ]]; then
    [[ -d "$APPLEKOE_XCODE_WORKSPACE" ]] || die "Workspace not found: $APPLEKOE_XCODE_WORKSPACE"
    xcode_args+=( -workspace "$APPLEKOE_XCODE_WORKSPACE" )
  elif [[ -n "$APPLEKOE_XCODE_PROJECT" ]]; then
    [[ -d "$APPLEKOE_XCODE_PROJECT" ]] || die "Project not found: $APPLEKOE_XCODE_PROJECT"
    xcode_args+=( -project "$APPLEKOE_XCODE_PROJECT" )
  else
    log "No Xcode project/workspace specified, skipping app build"
    return 0
  fi

  log "Building Xcode scheme: $APPLEKOE_XCODE_SCHEME"
  xcodebuild \
    "${xcode_args[@]}" \
    -scheme "$APPLEKOE_XCODE_SCHEME" \
    -configuration "$APPLEKOE_XCODE_CONFIGURATION" \
    -destination "$APPLEKOE_XCODE_DESTINATION" \
    -derivedDataPath "$DERIVED_DATA_DIR" \
    build
}

print_summary() {
  cat <<EOF

Build completed.

Artifacts:
  Static library:  $RUST_STATICLIB_PATH
  Framework:       $FRAMEWORK_DIR
  XCFramework:     $XCFRAMEWORK_DIR

To use in Xcode:
  1. Drag $XCFRAMEWORK_DIR into your project.
  2. Link it to the AU extension target.
  3. In Swift, import: $FRAMEWORK_NAME
EOF
}

main() {
  ensure_inputs
  build_rust_core
  stage_framework
  create_xcframework
  build_xcode_project_if_requested
  print_summary
}

main "$@"

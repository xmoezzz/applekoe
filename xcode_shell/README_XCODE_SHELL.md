# applekoe Xcode AUv3 shell scaffold

This scaffold is meant to be dropped into an Xcode project created with the **Audio Unit Extension App** template on macOS.

## Suggested target layout

- `applekoeHost` target
  - `ShellSources/Host/*`
- `applekoeAU` target
  - `ShellSources/Extension/*`
  - `ShellSources/Shared/ApplekoeDSP.swift`
- Shared framework import
  - `ApplekoeCore.xcframework`

## What to do in Xcode

1. Create a new macOS **Audio Unit Extension App** project.
2. Build `ApplekoeCore.xcframework` with `./scripts/build_applekoe.sh`.
3. Drag `ApplekoeCore.xcframework` into the project and link it to the AU extension target.
4. Copy the Swift files from `xcode_shell/ShellSources` into the matching targets.
5. Copy the entitlements templates from `xcode_shell/Config` if your template did not create them.
6. In the extension target, confirm the principal class points at `$(PRODUCT_MODULE_NAME).ApplekoeAudioUnitFactory`.
7. Run the host app target and instantiate the extension.

## Notes

- The shell assumes `Float32` non-interleaved audio buffers.
- The shell uses sample-major shuffling before calling the Rust fused-cascade ABI.
- Backend parameter values:
  - 0 = Auto
  - 1 = ScalarRecursive
  - 2 = Accelerate
  - 3 = AMX Experimental

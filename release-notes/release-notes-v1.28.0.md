AudioForge 1.28.0 moves the remaining analysis, Auto-EQ, Auto Voice Setup,
live-route latency measurement, preview playback, telemetry, configuration, and
platform code into the native Rust core, removes NumPy, OpenBLAS,
`QtMultimedia`, and runtime `pywin32` from shipped packages, updates Windows
audio I/O to `cpal` 0.18.2 with realtime thread priority, and surfaces live
engine WASAPI RAW-mode diagnostics.

**Settings and presets.** Existing settings (`config.json` schema 4) and
presets from 1.12.0 through 1.27.0 open unchanged. Neither the config schema
nor the preset format version changed in this release, so switching between
1.27.0 and 1.28.0 keeps your configuration and presets intact.

## Downloads

Windows, choose one:

- **Installer:** [AudioForge-v1.28.0-win64.msi](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.28.0/AudioForge-v1.28.0-win64.msi)
- **Portable:** [AudioForge-v1.28.0-win64-ultra.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.28.0/AudioForge-v1.28.0-win64-ultra.7z)

Linux:

- **Tarball:** [AudioForge-v1.28.0-linux-x86_64.tar.gz](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.28.0/AudioForge-v1.28.0-linux-x86_64.tar.gz)
- **AUR package (Arch):** `audioforge-bin` repackages the tarball after the
  release is published.

Verification files, not needed to run the app:

- [CORRESPONDING-SOURCE.json](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.28.0/CORRESPONDING-SOURCE.json)
  lists the source archives of the bundled LGPL components, with download links
  and SHA-256 digests hosted on the
  [third-party-sources-2026-12](https://github.com/FueledByRedBull/audio-forge/releases/tag/third-party-sources-2026-12)
  release.
- [SHA256SUMS.txt](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.28.0/SHA256SUMS.txt)
  verifies the downloaded files (`Get-FileHash` on Windows, `sha256sum` on Linux).

AudioForge remains unsigned. Windows still uses a virtual audio cable such as
VB-CABLE to feed Discord, OBS, or Zoom; setup steps are in the
[README](https://github.com/FueledByRedBull/audio-forge#download--quick-setup-windows).

## Changes

- **Native Rust core and smaller packages.** Auto-EQ fitting, Auto Voice Setup,
  spectral and noise-reference analysis, WASAPI live-route latency measurement,
  60 Hz meter and EQ-curve telemetry, preset and config persistence, UI state
  logic, and OS platform integration now run in Rust. Removing NumPy, bundled
  OpenBLAS, `QtMultimedia`, and runtime `pywin32` shrinks the Windows and Linux
  downloads and cuts startup memory commit by avoiding OpenBLAS arena
  reservations.
- **Native preview playback for Compare Recording.** Listening comparison after
  calibration now runs through a dedicated Rust CPAL player with click-free
  crossfade switching between original, current, and proposed takes, live
  volume and level-match toggling without re-rendering, and automatic
  resampling to your output device rate.
- **Windows audio I/O and live RAW-mode diagnostics.** Windows capture and
  output streams now use `cpal` 0.18.2 with MMCSS realtime thread priority,
  opening capture at the microphone's native mix rate and resampling inside
  AudioForge. **Health** and **Export diagnostics** now report live engine
  WASAPI RAW-mode status and HRESULT codes for both input and output streams,
  matching **Measure live route** reporting.
- **Updated ONNX Runtime bindings and shortcut focus fixes.** Updated the
  in-process ONNX Runtime binding (`ort` 2.0.0-rc.15) to match the pinned ONNX
  Runtime 1.23.2 engine, gated **Compact window** keyboard shortcuts on real
  window focus so child dialogs do not trigger background shortcuts, and
  unified shared button, toggle, and status badge styling across the QML shell.

## Limits

- Exclusive microphone capture locks the microphone to AudioForge while running;
  turn it off if another app needs direct mic access, and close the Windows
  Sound Control Panel recording tab if Windows reports the mic is in use.
  (**Measure live route** automatically switches to shared mode during
  measurement and restores Exclusive mode when finished.)
- Lowering VB-CABLE's own internal buffer (`Max Latency` in
  `VBCABLE_ControlPanel.exe`) is still controlled outside AudioForge; the
  default 7168-sample cable setting adds roughly 40 to 50 ms on top of
  AudioForge's engine delay.
- On Linux, Hold to mute requires the desktop's GlobalShortcuts portal; desktops
  without it fall back to toggling via `--toggle-mute`.

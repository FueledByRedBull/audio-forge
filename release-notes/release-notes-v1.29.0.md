AudioForge 1.29.0 cuts audio latency across Windows and Linux with OS event
wakeups, 128-frame resampling and PipeWire defaults, and low-period WASAPI
headphone monitoring. It also speeds up real-time DSP, Auto-EQ, and Auto Voice
Setup, lowers idle UI CPU use, and fixes playback, DeepFilterNet3, and Windows
icon-handle bugs.

**Settings and presets.** Existing settings (`config.json` schema 4) and
presets from 1.12.0 through 1.27.0 open unchanged. Neither the config schema
nor the preset format version changed in this release, so switching between
1.28.0 and 1.29.0 keeps your configuration and presets intact.

## Downloads

Windows, choose one:

- **Installer:** [AudioForge-v1.29.0-win64.msi](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.29.0/AudioForge-v1.29.0-win64.msi)
- **Portable:** [AudioForge-v1.29.0-win64-ultra.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.29.0/AudioForge-v1.29.0-win64-ultra.7z)

Linux:

- **Tarball:** [AudioForge-v1.29.0-linux-x86_64.tar.gz](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.29.0/AudioForge-v1.29.0-linux-x86_64.tar.gz)
- **AUR package (Arch):** `audioforge-bin` repackages the tarball after the
  release is published.

Verification files, not needed to run the app:

- [CORRESPONDING-SOURCE.json](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.29.0/CORRESPONDING-SOURCE.json)
  lists the source archives of the bundled LGPL components, with download links
  and SHA-256 digests hosted on the
  [third-party-sources-2026-12](https://github.com/FueledByRedBull/audio-forge/releases/tag/third-party-sources-2026-12)
  release.
- [SHA256SUMS.txt](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.29.0/SHA256SUMS.txt)
  verifies the downloaded files (`Get-FileHash` on Windows, `sha256sum` on Linux).

AudioForge remains unsigned. Windows still uses a virtual audio cable such as
VB-CABLE to feed Discord, OBS, or Zoom; setup steps are in the
[README](https://github.com/FueledByRedBull/audio-forge#download--quick-setup-windows).

## Changes

- **Lower audio latency and event-driven threads.** Capture, DSP, and
  DeepFilterNet threads now wake on Windows auto-reset events and Linux futexes
  instead of polling loops. The resampler chunk size drops from 256 to 128
  frames, Windows startup priming drops from 14 ms to 11 ms, shared 48 kHz
  capture prefers 2.0 ms (96-frame) periods when supported, and Linux PipeWire
  now requests a 128-sample (2.67 ms) quantum instead of 480 samples (10 ms).
- **Lower-delay headphone monitoring.** **Listen to myself** now uses Windows
  low-period shared WASAPI output (4 ms target backlog) and taps the signal at
  48 kHz ahead of output-rate resampling.
- **Faster real-time DSP and neural sessions.** True-peak oversampling adds an
  AVX2/FMA path that skips idle silence, loudness metering runs in constant
  time with zero allocations, EQ and de-esser processing runs in a single pass,
  and DeepFilterNet3 and Silero VAD pool ONNX Runtime sessions with
  spin-waiting turned off.
- **Faster Auto-EQ, Voice Setup, and UI.** Auto-EQ fitting, Auto Voice Setup,
  and **Measure live route** finish faster while a lock-free cancel token keeps
  the window responsive during calibration. Cached EQ graph curves and skipped
  no-op meter, gate, and summary updates lower idle UI CPU usage and startup
  disk I/O.
- **Bug fixes and dependency updates.** Fixed DeepFilterNet3 silence-skip
  resume artifacts and full-attenuation-limit overlap alignment, wired the 5 ms
  pause and stop fade-out and atomic gain updates in **Compare Recording**,
  fixed a Windows `HICON` handle leak and a Linux GlobalShortcuts portal
  shutdown race, tightened WASAPI capture/render event-handle and stall
  handling, and updated `pyo3` to 0.30.1 alongside `libc`, `rustix`, and
  development tools.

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

AudioForge 1.30.0 adds optional Windows Direct APO processing (no virtual cable
required), pure-Rust WebRTC AEC3 speaker echo cancellation, opt-in VoiceGuard
and DeepFilter protection controls, a two-process Windows close-to-tray split,
Windows desktop automation, and a refined interface across every page.

**Settings and presets.** `config.json` moves to schema version 5 for the new
transport, echo cancellation, VoiceGuard, and desktop automation settings.
Existing schema 2 through 4 configs carry over unchanged, and older builds
leave schema-5 files untouched. Presets remain at format `1.27.0`, so presets
from `1.12.0` through `1.27.0` open unchanged.

## Downloads

Windows, choose one:

- **Installer:** [AudioForge-v1.30.0-win64.msi](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.30.0/AudioForge-v1.30.0-win64.msi)
- **Portable:** [AudioForge-v1.30.0-win64-ultra.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.30.0/AudioForge-v1.30.0-win64-ultra.7z)

Linux:

- **Tarball:** [AudioForge-v1.30.0-linux-x86_64.tar.gz](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.30.0/AudioForge-v1.30.0-linux-x86_64.tar.gz)
- **AUR package (Arch):** `audioforge-bin` repackages the tarball after the
  release is published.

Verification files, not needed to run the app:

- [CORRESPONDING-SOURCE.json](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.30.0/CORRESPONDING-SOURCE.json)
  lists the source archives of the bundled LGPL components, with download links
  and SHA-256 digests hosted on the
  [third-party-sources-2026-12](https://github.com/FueledByRedBull/audio-forge/releases/tag/third-party-sources-2026-12)
  release.
- [SHA256SUMS.txt](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.30.0/SHA256SUMS.txt)
  verifies the downloaded files (`Get-FileHash` on Windows, `sha256sum` on Linux).

AudioForge remains unsigned. On Windows, Virtual Cable (such as VB-CABLE) stays
the zero-admin default, and Direct APO can be enabled in **Settings** if you
prefer to process your microphone directly without a virtual cable; setup steps
are in the
[README](https://github.com/FueledByRedBull/audio-forge#download--quick-setup-windows).

## Changes

- **Optional Windows Direct APO mode.** Process your microphone directly inside
  Windows Audio without VB-CABLE. One-time UAC setup in **Settings** keeps
  existing vendor APOs in composite endpoint lists, runs a post-install canary
  with automatic EFX/MFX/SFX fallback, and writes an admin-protected rollback
  journal. Direct APO supports 44.1 kHz and 48 kHz endpoints with full DSP
  parity, click-free live transitions, lazy ONNX Runtime loading, an opt-in
  RAW-mode bypass fix, and a 2-second live self-test.
- **Speaker echo cancellation (WebRTC AEC3).** Pure-Rust WebRTC AEC3 runs in
  both Virtual Cable mode (WASAPI speaker loopback) and Windows 11 Direct APO
  MFX mode, with Conservative, Moderate, and Aggressive presets, optional fixed
  delay, live ERLE and delay status in the **Input cleanup** inspector, and an
  echo-probe self-test.
- **VoiceGuard and DeepFilter controls.** Added opt-in click ducking, plosive
  pop guard, speech protection, DeepFilter Voice Hold, and an adaptive CPU
  ladder inside the **Noise suppression** inspector.
- **Two-process close-to-tray and desktop automation.** Closing to the tray on
  Windows exits the QML window process completely and leaves a lightweight tray
  host running. Added Windows **Mic volume lock**, **Per-app preset rules**,
  **Game mode** UI pause, an optional floating **Status pill**, **Auto-mute on
  screen lock**, and headless CLI commands (`--mute`, `--unmute`,
  `--toggle-mute`, `--toggle-aec`, `--preset <name>`, `--status-json`).
- **Interface refresh, diagnostics, and dependencies.** Refined the Equalizer,
  Overview, Inspector, Settings, and Health screens with clearer focus rings,
  inline AEC3 and VoiceGuard controls, two-column Settings and Health layouts,
  lower stopped UI memory and idle CPU usage, a restart circuit breaker and
  event-delta trace in **Export diagnostics**, `rubato` upgraded to 5.2.0, and
  `sonora` 0.3.0 (BSD-3-Clause) added for AEC3.

## Limits

- Direct APO registration requires one-time Windows Administrator approval (UAC)
  and is not enabled during silent per-user MSI installs. Some apps open capture
  streams in RAW mode and bypass standard APOs unless the optional RAW-bypass
  setting is enabled in **Settings**.
- Direct APO MFX echo cancellation depends on Windows 11 auxiliary loopback
  support and on no vendor AEC already sitting closer to hardware; otherwise
  Virtual Cable mode provides AEC3 over WASAPI speaker loopback.
- Exclusive microphone capture locks the microphone to AudioForge while running;
  turn it off if another app needs direct mic access, and close the Windows
  Sound Control Panel recording tab if Windows reports the mic is in use.
  (**Measure live route** automatically switches to shared mode during
  measurement and restores Exclusive mode when finished.)
- Lowering VB-CABLE's own internal buffer (`Max Latency` in
  `VBCABLE_ControlPanel.exe`) is still controlled outside AudioForge; the
  default 7168-sample cable setting adds roughly 40 to 50 ms on top of
  AudioForge's engine delay.
- On Linux, Direct APO and Windows-only desktop automation do not apply, and
  Hold to mute requires the desktop's GlobalShortcuts portal (desktops without
  it fall back to toggling via `--toggle-mute`).

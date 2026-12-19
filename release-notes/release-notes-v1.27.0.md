AudioForge 1.27.0 moves DeepFilterNet3 onto the built-in ONNX Runtime engine,
upgrades Silero VAD to 6.3, adds Dynamic EQ, Nyquist-matched EQ filters, an
opt-in tube/console Warmth stage, and a DeepFilter attenuation limit, cuts
Windows audio latency with RAW WASAPI streams and opt-in Exclusive capture,
adds cable-free live route latency measurement, and introduces a guided Windows
MSI installer wizard.

**Settings and presets.** Existing settings and presets from 1.24.x through
1.26.0 load without conversion. Your settings carry over when you upgrade and
save in `config.json` schema version 4 the next time a setting changes (adding
the opt-in Exclusive microphone capture toggle). If you roll back to an earlier
version afterwards, it leaves that file untouched, runs on defaults, and does
not overwrite it. Presets saved by 1.27.0 are stamped `1.27.0` for the new
DeepFilter attenuation limit, per-band Dynamic EQ fields, and Warmth settings;
older presets open unchanged with a 30 dB attenuation limit, static EQ bands,
and Warmth off.

## Downloads

Windows, choose one:

- **Installer:** [AudioForge-v1.27.0-win64.msi](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.27.0/AudioForge-v1.27.0-win64.msi)
- **Portable:** [AudioForge-v1.27.0-win64-ultra.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.27.0/AudioForge-v1.27.0-win64-ultra.7z)

Linux:

- **Tarball:** [AudioForge-v1.27.0-linux-x86_64.tar.gz](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.27.0/AudioForge-v1.27.0-linux-x86_64.tar.gz)
- **AUR package (Arch):** `audioforge-bin` repackages the tarball after the
  release is published.

Verification files, not needed to run the app:

- [CORRESPONDING-SOURCE.json](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.27.0/CORRESPONDING-SOURCE.json)
  lists the source archives of the bundled LGPL and GPL components, with
  download links and SHA-256 digests hosted on the
  [third-party-sources-2026-12](https://github.com/FueledByRedBull/audio-forge/releases/tag/third-party-sources-2026-12)
  release.
- [SHA256SUMS.txt](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.27.0/SHA256SUMS.txt)
  verifies the downloaded files (`Get-FileHash` on Windows, `sha256sum` on Linux).

AudioForge remains unsigned. Windows still uses a virtual audio cable such as
VB-CABLE to feed Discord, OBS, or Zoom; setup steps are in the
[README](https://github.com/FueledByRedBull/audio-forge#download--quick-setup-windows).

## Changes

- **Native ONNX DeepFilterNet3 and Silero VAD 6.3.** DeepFilterNet3 Standard and
  Low Latency now run directly inside the Rust engine on CPU ONNX Runtime,
  retiring the separate `df.dll` C library, with LSNR stage hysteresis to
  prevent boundary chatter. A new **Attenuation limit** control (6 to 30 dB,
  default 30 dB) lets you keep natural room ambience under heavy suppression.
  Speech detection now uses Silero VAD 6.3.
- **Dynamic EQ and Nyquist-matched EQ filters.** Bell, Low Shelf, and High Shelf
  bands now support dynamic threshold, range, attack, and release controls on
  the Equalizer page, backed by Cytomic zero-delay-feedback state-variable
  filter (ZDF SVF) EQ sections with Vicanek Nyquist-matched filter design so
  high-frequency curves stay accurate near Nyquist without adding latency. Also
  adds smooth soft-knee movement, amplitude-calibrated envelope ballistics, live
  animated excursion curves on the EQ graph, and a one-click **Tame mud (160
  Hz)** helper for lowering boominess only when it builds up.
- **Warmth stage.** An opt-in **Warmth** stage (off by default, between
  Compressor and Limiter) adds subtle tube or console harmonics using a 2x
  oversampled polyphase half-band IIR filter and 1st-order antiderivative
  anti-aliasing (`Drive`, `Character`, and `Mix`), followed by a 10 Hz DC
  blocker. Dry/wet blending is phase-aligned for zero comb filtering, turning
  it off or setting `Mix` to `0` crossfades cleanly to bit-exact passthrough
  (0 ms delay), and running it active adds roughly 0.04 ms of minimum-phase
  group delay with no lookahead buffering.
- **Lower Windows latency and Exclusive mic capture.** Windows low-period shared
  streams now request RAW audio processing, allowing 2 ms periods on VB-CABLE
  and opening low-period mode across general endpoints with automatic fallback.
  **Settings > Audio** adds an opt-in **Exclusive microphone capture** toggle for
  microphones that support low-period exclusive mode. Drift correction now uses
  a PI controller with Hermite interpolation, and reported engine latency
  accounts for real stream buffer delay.
- **Cable-free live route calibration.** **Latency Calibration** adds **Measure
  live route** on Windows: clap or speak four to five short words while unmuted
  and AudioForge measures end-to-end mic-to-cable or mic-to-headphone delay
  using WASAPI QPC timestamps, without needing a physical loopback cable. The
  microphone reference stream requests WASAPI RAW mode to match the live engine
  path, and if Exclusive microphone capture is on, AudioForge temporarily
  switches to shared mode for the measurement and restores Exclusive mode
  afterward. Analysis rejects echo-dominated peaks and outlier claps, and saved
  latency profiles track capture mode cleanly.
- **Auto-EQ and Voice Setup accuracy.** Adaptive Auto-EQ now centers on speech
  reference medians with smooth saturation and log-frequency weighting so real
  voices stay in range instead of hitting ceilings, and can propose a
  conservative, pitch-aware Dynamic EQ mud band when bursty low-mid boom builds
  up away from the speaker's vocal fundamental. Voice Setup also uses
  log-frequency weighted tonal checks, crest-factor-aware compressor timing, and
  aligned speech-probability interpolation.
- **Windows installer wizard and UI fixes.** The MSI installer now opens an
  interactive setup wizard with an optional Desktop shortcut (persisted across
  repairs and upgrades), live progress bar, Launch AudioForge checkbox on
  completion, and Repair/Uninstall maintenance screens (silent `/qn` installs
  continue to skip UI and auto-launch). Fixed missing window, dialog,
  compact-window, tray, and shortcut icons in packaged Windows builds,
  tightened the Latency Calibration dialog so it opens without scrolling, and
  wired the Noise Gate threshold bar directly to the engine's live effective
  threshold.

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

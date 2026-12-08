AudioForge 1.26.0 cuts processing latency and CPU usage, adds live headphone
monitoring ("Listen to myself") and a configurable noise-gate depth range,
starts audio automatically on open once setup is done, and trims the Windows
package size.

**Settings and presets.** Existing settings and presets from 1.24.x and 1.25.0
load without conversion, and `config.json` stays at schema version 2. Older
presets default to the full `36 dB` gate range. Presets saved by 1.26.0 are
stamped `1.26.0` because they include the new `gate.range_db` field.
**Start audio when AudioForge opens** now defaults to on after First-Run Setup
completes; if you previously turned it off, your opt-out stays off.

## Downloads

Windows, choose one:

- **Installer:** [AudioForge-v1.26.0-win64.msi](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.26.0/AudioForge-v1.26.0-win64.msi)
- **Portable:** [AudioForge-v1.26.0-win64-ultra.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.26.0/AudioForge-v1.26.0-win64-ultra.7z)

Linux:

- **Tarball:** [AudioForge-v1.26.0-linux-x86_64.tar.gz](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.26.0/AudioForge-v1.26.0-linux-x86_64.tar.gz)
- **AUR package (Arch):** `audioforge-bin` repackages the tarball after the
  release is published.

Verification files, not needed to run the app:

- [CORRESPONDING-SOURCE.json](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.26.0/CORRESPONDING-SOURCE.json)
  pins the upstream source URLs and SHA-256 digests for bundled third-party
  components.
- [SHA256SUMS.txt](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.26.0/SHA256SUMS.txt)
  verifies the downloaded files (`Get-FileHash` on Windows, `sha256sum` on Linux).

AudioForge remains unsigned. Windows still uses a virtual audio cable such as
VB-CABLE to feed Discord, OBS, or Zoom; setup steps are in the
[README](https://github.com/FueledByRedBull/audio-forge#download--quick-setup-windows).

## Changes

- **Lower latency and CPU.** Replaced the dual 16x/4095-tap true-peak limiter
  with a single 8x/767-tap FIR (cutting limiter lookahead from 6.67 ms to 2.0 ms
  and stage CPU cost by ~6.6x while staying within 0.05 dB of the 16x reference).
  Shortened resampler chunks from 1024 to 256 frames, tightened Windows startup
  priming and backlog drain, added a scoped Windows 1 ms timer with
  `ProcessPowerThrottling` opt-out while audio runs so sound stays smooth in the
  tray, and stopped feeding Silero VAD when the gate is in Threshold Only, Bypass,
  or Raw Monitor mode.
- **Listen to myself (live headphone monitoring).** The Overview page now has a
  **Listen to myself** toggle, headphone picker, and monitor volume slider. It
  opens an independent post-limiter output stream with cross-rate drift
  resampling, mutes itself when your mic is muted or during Voice Setup, refuses
  to route onto your primary virtual cable output, and isolates failures so
  unplugging headphones never interrupts your call.
- **Noise gate depth range.** Added a **Range / Depth (`6–36 dB`, default `36 dB`)**
  control in the Noise Gate inspector so you can soften background noise instead
  of hard-chopping silence between words.
- **Auto-start and daily workflow.** **Start audio when AudioForge opens** now
  defaults to on once First-Run Setup completes. Overview includes a **Compact
  window** shortcut, Windows First-Run Setup detects VB-CABLE with a direct link
  and Refresh button, Auto Voice Setup lets you skip the second verification
  take with **Keep & Finish**, and non-blocking GitHub update checks run at most
  once every 24 hours (with an opt-out toggle in **Settings > Help**).
- **Interface polish and live accessibility sync.** Refined motion with
  critically damped springs (inspector, command palette, switches, buttons, EQ
  band connector), immediate pointer-down press states, high-contrast press
  outlines, overshoot scroll with soft edge fades, optical display headings and
  calibrated line leading, a grounded EQ band card, glass blur materialization,
  origin-anchored menu pop-ins, unified wizard step headers, and 600 ms tooltip
  chaining. Reduced motion, reduced transparency, and high-contrast desktop
  changes now apply live on Windows and Linux without restarting.
- **Leaner Windows package and lower memory reserve.** Capped OpenBLAS threads
  to 1 (cutting Windows virtual commit reserve), pruned the unused Mesa
  `opengl32sw.dll` fallback, and moved Windows update checks to Qt Network over
  Windows' own TLS (Schannel), which follows Windows proxy settings, so OpenSSL
  is no longer bundled on Windows.
- **Release format.** Dropped the Linux AppImage and the large source mirror
  archive from GitHub Releases in favor of the Linux `.tar.gz` tarball and
  `CORRESPONDING-SOURCE.json`.

## Limits

- Live headphone monitoring and the updated Windows WASAPI path still rely on
  your local audio hardware and VB-CABLE routing; test with headphones before
  enabling monitoring so your speakers do not feed back into your microphone.
- On Linux, Hold to mute requires the desktop's GlobalShortcuts portal; desktops
  without it fall back to toggling via `--toggle-mute`.

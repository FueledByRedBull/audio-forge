# AudioForge

**Remove background noise and polish your voice for calls, streams, and
recordings. Everything is processed on your own Windows or Linux PC.**

[![Download the latest release](https://img.shields.io/github/v/release/FueledByRedBull/audio-forge?label=download&color=287dba)](https://github.com/FueledByRedBull/audio-forge/releases/latest)
[![CI on master](https://github.com/FueledByRedBull/audio-forge/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/FueledByRedBull/audio-forge/actions/workflows/ci.yml?query=branch%3Amaster)
[![Windows 10 and 11, 64-bit](https://img.shields.io/badge/Windows_10%20%7C%2011-x64-287dba)](#compatibility)
[![Linux x86_64 with PipeWire](https://img.shields.io/badge/Linux-x86__64-287dba)](#linux)
[![License: MIT](https://img.shields.io/badge/license-MIT-287dba)](LICENSE)

AudioForge sits between your microphone and the apps you talk in. It cuts
background noise, evens out your level, tames harsh "s" sounds and sudden
peaks, and lets you shape your tone. A guided setup tunes your mic from one
short recording (with an optional verification check). No account and no cloud
service: your audio never leaves your PC.

**[Download for Windows](https://github.com/FueledByRedBull/audio-forge/releases/latest)** · [Linux](#linux) · [Set up in five steps](#download--quick-setup-windows) · [What it does](#what-it-does) · [No sound?](#no-sound)

![AudioForge Equalizer page for a studio microphone routed to the CABLE Input virtual cable, drawing each band's curve, the Auto-EQ correction, the input filter and their total over the microphone's input spectrum, with the editor for the selected band and level meters.](docs/images/audioforge-routing-eq.png)

> [!IMPORTANT]
> **On Windows, Virtual Cable is the zero-admin default and Direct APO is an
> optional zero-cable alternative.** Using Virtual Cable mode in Discord, OBS,
> Zoom, or Teams requires a virtual audio cable (tested with the free
> [VB-CABLE](https://vb-audio.com/Cable/); other virtual cables should work but
> haven't been tested). If you prefer not to install a virtual cable, you can
> enable optional **Direct APO** mode under **Settings > Audio transport** with
> a one-time administrator prompt. You don't need either to monitor yourself on
> headphones. On Linux, AudioForge creates its own microphone instead; see
> [Linux](#linux).

## What It Does

| Your goal | What AudioForge gives you |
| --- | --- |
| Remove background noise | RNNoise or native ONNX DeepFilterNet3 (with a 6–30 dB attenuation limit, Voice Hold, and adaptive CPU ladder), a speech-aware noise gate with adjustable depth (6–36 dB), hum cleanup, and opt-in **VoiceGuard** click, pop, and speech protection. |
| Cancel speaker echo | Pure-Rust WebRTC **Echo cancellation (AEC3)** in both Virtual Cable mode (WASAPI speaker loopback) and Windows 11 Direct APO MFX mode. |
| Sound consistent | A compressor with speech-aware automatic makeup gain, plus peak protection that stops clipping. |
| Shape your voice | A ten-band Nyquist-matched EQ with per-band Dynamic EQ, a one-click mud tamer, an opt-in Warmth stage, Auto-EQ, and guided Auto Voice Setup. |
| Tame harshness | A de-esser for sharp "s" and "sh" sounds and persistent harshness. |
| Stay in control | Optional Windows Direct APO (no virtual cable), lightweight two-process close-to-tray, live headphone monitoring ("Listen to myself"), cable-free live route latency calibration, opt-in Windows Exclusive mic capture, mic volume lock, per-app preset rules, game-mode UI pause, status pill, screen-lock auto-mute, CLI commands, presets, undo/redo, mute shortcuts, and health advice. |

<details>
<summary>More screenshots: Overview and Auto Voice Setup</summary>

### Overview

![AudioForge Overview page while audio runs, with the live status, the last ten seconds of input and output level, an equalizer summary with buttons for Auto Voice Setup, Test my sound and Auto-EQ, and keyboard hints, beside a sidebar listing the signal chain with an on/off switch on each stage from noise gate to limiter.](docs/images/audioforge-overview.png)

### Auto Voice Setup

![AudioForge Auto Voice Setup on its Review step, listing the recommended settings in plain language.](docs/images/audioforge-auto-voice-setup.png)

</details>

Screenshots use example devices and settings.

## Download & Quick Setup (Windows)

Open the [latest release](https://github.com/FueledByRedBull/audio-forge/releases/latest) and download **`AudioForge-v<version>-win64.msi`** (recommended installer) or `AudioForge-v<version>-win64-ultra.7z` (portable folder). Both bundle all AI models and runtimes, so you do not need Python or Rust. AudioForge also checks GitHub for newer releases automatically (or manually under **Settings > Help > Check for updates**).

1. **Choose Virtual Cable (default) or Direct APO.** For the zero-admin Virtual Cable path, download and install the free [VB-CABLE](https://vb-audio.com/Cable/) virtual audio cable (restart if asked). Skip this if you only listen on headphones, or if you plan to enable **Direct APO** under **Settings > Audio transport** (one-time administrator prompt, processes your real microphone directly inside Windows Audio with a 2-second self-test and clean rollback).
2. **Pick devices in AudioForge.** Set **Input** to your real microphone and **Output** to **CABLE Input (VB-Audio Virtual Cable)** (or select your microphone under **Direct APO**). First-run setup warns you if VB-CABLE is missing and has a Refresh button once installed.
3. **Point Discord / OBS / Zoom at the cable (Virtual Cable mode).** In your call or streaming app, set the microphone (Input Device) to **CABLE Output (VB-Audio Virtual Cable)**. In Direct APO mode, pick your real microphone directly in Discord or OBS.
   > **Quick check:** In Virtual Cable mode, AudioForge Output is **CABLE Input**, and Discord Input is **CABLE Output**. Those two names are easy to swap!
4. **Press Start and speak.** Check that both AudioForge's meters and Discord's mic test bar move.
5. **Tune your voice.** Run **Auto Voice Setup** (one short room-noise and speech recording, then click **Keep & Finish**; `Ctrl+Z` always undoes), or pick **DeepFilterNet** under **Noise suppression** for stronger background noise removal. Use **Compact window** on Overview (or `Ctrl+Shift+A`) for a small always-on-top call widget.

<details>
<summary>Startup, quit, tray, and desktop automation</summary>

- **Auto-start audio on open:** On by default for new setups, once Guided Setup completes; an upgrade keeps your saved setting (toggle anytime under **Settings > Tray and background > Start audio when AudioForge opens**).
- **Listen to myself:** Use the **Listen to myself** bar on Overview to hear your processed voice live in headphones (with its own volume slider) while keeping **Output** routed to **CABLE Input** / **AudioForge Mic Input**.
- **Two-process close-to-tray (Windows):** Turn on **Close to tray** under **Settings > Tray and background**. Closing the window exits the QML interface process completely and leaves a lightweight resident tray host running until you re-open the window.
- **Desktop automation (Windows):** Under **Settings**, you can lock your Windows microphone level (**Mic volume lock**), switch presets automatically by active app (**Per-app preset rules**), pause UI animations during fullscreen games (**Game mode**), show a small floating **Status pill**, and mute automatically when Windows locks (**Auto-mute on screen lock**).
- **Launch at Windows login:** Turn on **Configure login shortcut for this copy** under **Settings > Tray and background**. If a USB mic moved ports and changed IDs, AudioForge waits briefly for the exact device, falls back to a unique name match, and shows a tray notification if audio still couldn't start.

</details>

### No sound?

- Check that processing is started and **Mute** is off.
- Check the pair: AudioForge's **Output** is **CABLE Input**, and your app's
  microphone is **CABLE Output**. The two names are easy to swap.
- In Windows Settings, microphone privacy must allow desktop apps to use your
  microphone.
- Watch the meters to see where the signal stops. If AudioForge's input meter
  stays still, check the microphone. If AudioForge's output moves but your
  app's meter doesn't, check the cable selection in your app. While the output
  is muted, its meter is labelled **MUTE**, and any level it shows is from
  before the mute.
- Still stuck? [Open an issue](https://github.com/FueledByRedBull/audio-forge/issues/new/choose)
  and attach the file from **Settings > Help > Export diagnostics**. The export
  excludes audio and real device names; check it before you share it.

## Linux

AudioForge runs natively on 64-bit Linux desktops that use PipeWire: Ubuntu 24.04
or later, Fedora 40 or later, Debian 13, Arch, and distributions based on them.
It is developed on Arch Linux with the COSMIC desktop, which is the only setup
tested by hand so far; the Ubuntu 24.04 build runs the automated tests.

**Download** the Linux tarball from the
[latest release](https://github.com/FueledByRedBull/audio-forge/releases/latest):

- **Tarball:** `AudioForge-v<version>-linux-x86_64.tar.gz`. Extract it anywhere
  and run `AudioForge/AudioForge`. Run `./install.sh` in the extracted folder to
  add AudioForge to your application menu, and `./install.sh --uninstall` to
  take it off again before you move or delete the folder.

On Arch, the `audioforge-bin` AUR package repackages the tarball: it installs
AudioForge under `/opt/audioforge` with an `audioforge` command and a menu
entry, so pacman manages it. It follows final releases, is updated shortly
after each one, and is not one of the release files.

Check a download with `sha256sum <file>` against `SHA256SUMS.txt`.

**No virtual cable.** While AudioForge runs, it adds a microphone called
**AudioForge Mic** to PipeWire. AudioForge's **Output** is **AudioForge Mic
Input**, which setup picks for you. In Discord, OBS, your browser, or any other
app, choose **AudioForge Mic** as the microphone. The device goes away when
AudioForge quits, even after a crash, and comes back on its own if PipeWire
restarts. AudioForge doesn't make it your default
microphone, but with no other microphone connected your desktop may. An
**Input** set to **Follow system default** would then record AudioForge's own
output, so AudioForge refuses: Start says no microphone is available, and a
running session stops. Connect a microphone or pick one in the **Input** list,
then press Start.

**Global mute.** Turning the global shortcut on under **Settings > Tray and
background** asks your desktop for Ctrl+Alt+M, or the combination you
recorded, through its global shortcuts service. KDE Plasma, GNOME 48 and later, and Hyprland have one; the desktop
may ask you to confirm the key or pick another, and its own settings can
change it later. Desktops without the service, COSMIC among them, don't let
an app take over a key for itself: bind a shortcut in your desktop's keyboard
settings to the command `audioforge --toggle-mute` instead. AudioForge shows
the exact command for your copy in the status bar. The command mutes or
unmutes the running AudioForge and never starts a second copy; it can't hold
to mute, only toggle. The application
menu entry has the same **Toggle Output Mute** action, and the running app
answers `gapplication action io.github.FueledByRedBull.AudioForge toggle-mute`.

**Login startup** writes an XDG autostart entry,
`~/.config/autostart/io.github.FueledByRedBull.AudioForge.desktop`, under the
same rules as the Windows shortcut: it's off until you turn it on, and an entry
another copy wrote is left alone. Move the extracted bundle to its final folder
first and turn the option on afterwards.

**Realtime audio.** The processing thread and the DeepFilterNet worker ask RTKit
for realtime priority, the way PipeWire's own threads get it. If RTKit isn't
running or says no, AudioForge keeps working at normal priority, and DeepFilterNet
may then drop audio on a busy system.

**Latency.** AudioForge asks PipeWire for a 128-sample (`2.67 ms`) quantum while it runs,
matching the 48 kHz resampler chunk size instead of PipeWire's 1024-sample default.
From a PipeWire microphone node to an app recording AudioForge Mic, earlier 512-sample runs measured
about 52 ms in Bypass and 67 ms with RNNoise. `AUDIOFORGE_FIXED_INPUT_BUFFER_FRAMES`
and `AUDIOFORGE_FIXED_OUTPUT_BUFFER_FRAMES` change the request: with RNNoise, 256
gave about 53 ms and 1024 about 99 ms, and 0 leaves the choice to PipeWire. A real
microphone's own capture buffer, about one quantum, and the recording app's
buffering come on top. The latency in the app counts the same path.

**Tray.** The tray icon needs a panel that shows StatusNotifierItem icons. If
the panel starts after AudioForge, for example at login, the icon shows up as
soon as the panel is ready. Close-to-tray is only offered while the icon is
there.

## Everyday Controls

- **Processing mode:** **Normal** runs the full chain. **Bypass** skips voice
  effects, adaptive input cleanup and the lookahead limiter, and keeps the fixed
  80 Hz high-pass and, while the limiter is on, the final true-peak limiter and
  ceiling. **Raw** also skips the input filter, for troubleshooting.
- **Compare Recording:** after calibration, hear the same passage as original,
  current, and proposed processing with click-free crossfade switching before
  you apply anything. The Review page also draws the proposed EQ over the
  current one.
- **EQ graph:** hover to read the frequency and gain of the total curve.
  Double-click a band handle, or press **Delete** on the selected band, to reset
  that band as one undo step. In Bypass and Raw the graph says "EQ not running".
  While audio runs, the graph also draws the microphone's input spectrum as a
  blue fill behind the curves, before any processing, on a fixed scale from
  -90 dBFS to -18 dBFS at the 0 dB line. It shows only on the Equalizer page.
  **Hold to hear original** plays your voice without the EQ while you hold the
  button or **B**.
- **Listen to myself:** turn on the live headphone monitor bar on Overview to
  hear your processed voice through headphones with its own volume slider while
  **Output** stays routed to your virtual cable or **AudioForge Mic Input**. It
  mutes automatically when your mic is muted or during setup dialogs, refuses to
  route onto your primary output device, and isolates headphone disconnects so
  your call stays uninterrupted.
- **Command palette and compact window:** **Ctrl+K** opens a palette that
  starts or stops processing, mutes, runs Auto Voice Setup or Test my sound,
  switches a stage, loads a built-in preset and nudges key settings.
  **Ctrl+Shift+A**, the **Compact window** button on Overview, or **Compact
  window** in the tray menu opens a small always-on-top window with the status,
  meters, Mute and Presets to keep beside a call.
- **Accessibility preferences:** AudioForge follows your desktop's reduced
  motion, reduced transparency, and high-contrast settings live on Windows and
  Linux (XDG settings portal, GTK, and Qt), switching sliding and spring motion
  to short fades and frosted glass to solid surfaces without restarting.
- **Shortcuts:** **Ctrl+S** saves your preset, **Ctrl+Shift+S** saves a copy,
  and **Ctrl+Z** / **Ctrl+Shift+Z** undo and redo. **Ctrl+Return** starts and
  **Ctrl+.** stops processing, and stopping live audio asks first.
  **Ctrl+K** opens the command palette and **Ctrl+Shift+A** the compact call
  window. **Ctrl+M** mutes while the window has focus;
  **Ctrl+Alt+M** mutes from anywhere once you enable it under **Settings >
  Tray and background**. There you can record a different key combination
  (which turns the shortcut on), reset it (which leaves it on or off), and choose **Toggle mute** (each press) or **Hold to mute** (muted
  while the keys are held). If another app already holds the combination, the
  setting says so and keeps the previous key.
- **Echo cancellation (AEC3) and VoiceGuard:** Turn on **Echo cancellation (AEC3)**
  in the **Input cleanup** inspector when talking over desk speakers or open-back
  headphones (Conservative, Moderate, or Aggressive modes, optional fixed delay,
  and an echo-probe self-test). Open the **Noise suppression** inspector for
  opt-in **VoiceGuard** (click ducking, plosive pop guard, speech protection),
  **DeepFilter Voice Hold**, and the **Adaptive CPU ladder**.
- **Headless CLI commands:** Control a running AudioForge session from scripts,
  Stream Decks, or OS keybinds without opening the window using `--mute`,
  `--unmute`, `--toggle-mute`, `--toggle-aec`, `--preset <name>`, and
  `--status-json`.
- **Unsaved changes:** quitting or switching presets offers Save, Discard, or
  Cancel.

<details>
<summary>How Auto-EQ and Auto Voice Setup make their suggestions</summary>

- **Two EQ stages.** Calibration writes a correction stage. Your own edits go
  in a separate tone stage, so changing gains, templates, filter types, or
  slopes keeps the calibration. A preset with its EQ in an older layout (one
  combined stage or plain band arrays, from before 1.13.0) is refused; open
  and re-save it in AudioForge 1.23.0 first. The graph draws each band as a thin curve, the correction stage as a
  dashed line and the fixed input filter (the DC blocker and an 80 Hz
  high-pass, which Gentle and Strong cleanup keep) as a dotted line. The thick
  curve is what the signal really gets: the input filter plus the EQ, or the
  input filter alone while the EQ is off. Adaptive cleanup also follows the
  signal beyond that: it raises the high-pass to 100 or 120 Hz when it detects
  rumble and notches hum, and neither is drawn.
- **Your voice stays yours.** Speech alone can't reveal a microphone's exact
  frequency response, so automatic targets keep the recorded voice and apply
  bounded tonal preferences. Natural / No Added Tone stays neutral. Warm / Full
  Voice adds low-mid body with restrained upper presence. **Subtle** aims for
  small tone changes, never more than 2 dB from flat; **Full strength** aims for
  the tone preset's whole curve, up to 5 dB.
- **A level check comes first.** Voice Setup and Auto-EQ listen for three
  seconds before any take and say whether the microphone is too hot, too quiet
  or silent. For a hot or quiet voice they give the level they heard and, where
  a level change helps, the change to make. A good level continues with one
  click. A hot or quiet level can be checked again or continued anyway; silence
  can only be checked again. One stray full-scale sample doesn't reject a take;
  clipping needs a flat top of about 125 microseconds or more, or more than 20
  separate hits.
- **Results in plain words.** Each reason a recording was not used says what
  was withheld and what to do. If a hot microphone leaves no full-size
  correction within the headroom rule, Auto-EQ offers the largest correction
  that is no worse than your current EQ, or says by about how much to lower the
  microphone level. When the correction's own boost is most of the excess, that
  amount counts only your recording's part, and the advice says so.
  A questionable room-noise recording no longer refuses the whole setup: the
  gate and noise suppression keep your current settings and the rest is judged
  as usual. An invalid recording, a weak voice-to-noise ratio, a low capture
  score, the headroom check, or a silent recording with no pauses to measure
  the room from still refuse.
- **Suggestions have to earn a change.** Auto Voice Setup tries gate and noise
  suppression options before calibrating compression. It tests speech followed
  by noise without resetting the processing, so pause noise is checked too.
  It keeps your current settings unless a candidate passes safety and
  speech-preservation checks and improves a separate part of the recording.
  DeepFilterNet settings stay within DeepFilterNet, because automatic switches
  back to RNNoise failed clean-speech checks. CPU timing is only a pass/fail
  limit; it never ranks sound quality.
- **Compression and loudness.** EQ is fitted first. Compression calibration
  then tunes the compressor with your requested automatic makeup gain. If peaks
  at that loudness leave too little headroom, Voice Setup lowers the target by
  whole decibels until the final check passes and says so in the review. With
  the limiter on, automatic makeup and a voice that is not too hot, the check
  lets the limiter take up to 3 dB off the loudest peaks. If no allowed loudness
  keeps headroom, the result stays advisory; for a microphone that is too hot,
  lower its input gain by the amount shown and run it again.
- **Optional verification take.** After the first recording, you can click
  **Keep & Finish** to apply the recommended settings right away (recorded as
  unverified) or run a second verification passage through the full chain before
  committing. Adjustments reuse a valid take, and your previous sound comes back
  if verification can't succeed. Recorded checks can't reproduce live device
  dropouts, so confirm the result in your destination app.

</details>

<details>
<summary>Full feature reference</summary>

Sound processing:

- Noise suppression with RNNoise or native ONNX DeepFilterNet3 (with a
  configurable 6–30 dB attenuation limit, opt-in Voice Hold, and an adaptive CPU
  ladder; both models included).
- Pure-Rust WebRTC **Echo cancellation (AEC3)** in Virtual Cable mode (WASAPI
  speaker loopback) and Windows 11 Direct APO MFX mode.
- Opt-in **VoiceGuard** stage with transient click ducking, adaptive plosive pop
  guard, and VAD-backed speech attenuation protection.
- Optional Windows **Direct APO** mode processing 44.1 kHz, 48 kHz, and other
  capture sample rates directly inside Windows Audio with vendor-APO
  preservation, post-install canary slot fallback, protected rollback journal,
  lazy ONNX loading, click-free live transitions, and fault-isolated
  passthrough.
- Noise gate with Threshold Only, VAD Assisted, and VAD Only modes, configurable
  attenuation depth (**Range**, 6–36 dB, default 36 dB), smooth
  speech-confidence gain control, and an automatic threshold that tracks the
  room's noise floor in the VAD modes.
- Ten-band Nyquist-matched ZDF SVF EQ with bell, notch, shelf, and pass
  filters, 12–48 dB/octave pass slopes, per-band Dynamic EQ (threshold, range,
  attack, release) and a one-click Tame mud (160 Hz) helper, click-free bypass,
  drag or keyboard editing on the graph, a readout under the pointer, and
  per-band reset.
- Auto-EQ that uses speech detection, rejects unreliable parts of a capture,
  and declines to correct when a safe correction isn't supported.
- Dynamic-EQ de-esser, compressor with speech-aware automatic makeup gain,
  opt-in Warmth stage (2x oversampled ADAA1 tube or console saturation with
  Drive, Character, and Mix; bit-exact 0 ms passthrough when off or at Mix 0),
  and lookahead limiter.
- True-peak protection with 96 samples of lookahead (2.0 ms at 48 kHz), in
  addition to other processing and device delays. Turning the limiter off
  keeps that delay, so toggling it never shifts your timing, while skipping
  oversampling CPU. Turning it back on while audio is above the ceiling applies
  the ceiling immediately without a gain dip.
- Mono alignment for stereo microphones and adaptive 50/60 Hz hum removal.
- Latency calibration for each input/output pair, including cable-free live
  route measurement on Windows (WASAPI QPC timestamps) alongside opt-in
  Exclusive microphone capture. Calibration measures your route and improves
  the reported estimate; it can't reduce physical delay.
- Undo and redo for manual edits, presets, Auto-EQ, and Auto Voice Setup.

Reliability and diagnostics:

- Input/output peak lines that catch the highest sample between updates
  (output: before the limiter) and show a CLIP tag once six samples at full scale arrive within three
  seconds. One touch of full scale only warns that peaks are too high. The
  output tag stays dark while the limiter is on, because the output is held at
  its ceiling, and lights when the limiter is off. Bypass and Raw monitor skip
  the lookahead limiter, but the final true-peak limiter and the ceiling still
  apply there.
- Health indicators that give the number and the action, for example how many
  decibels to lower the microphone level, plus technical counters behind
  **Technical details**.
- A Gate note, not a warning, when voice detection hears no speech in a loud
  input and the gate holds it down; if you are talking, it says what to change.
- Automatic recovery. Only the audio engine watches the streams and restarts
  them: after a device error, a stalled callback, or about 1.5 seconds of exact
  digital silence at the output while the input is above -35 dB. Restarts wait
  0, 2, 5, 10, 20, then 30 seconds, and the wait resets after 10 seconds of
  healthy streams. Recovery pauses while the latency, Auto-EQ or Voice Setup
  dialog is open.
- DeepFilterNet runs on its own thread. If its model or inference fails, audio
  passes through unsuppressed and the reason appears in diagnostics instead of
  closing the app.
- Device refresh keeps your selection when the device is still available.
  Streams prefer 48 kHz when the device supports it.
- **Settings > Help > Export diagnostics** writes a size-limited support file. It
  includes configuration, health fields (including Windows WASAPI RAW-mode
  status, HRESULT codes, restart circuit breaker state, and a rolling
  event-delta trace), and the last setup result, replaces device names
  with report-specific codes, and excludes audio, environment variables,
  secrets, and arbitrary paths.

</details>

## Compatibility

AudioForge is built for Windows 10 (version 1809 or later) and Windows 11,
64-bit, and for 64-bit Linux with PipeWire (see [Linux](#linux)). macOS isn't
supported.

Hardware testing so far covers Windows 11 at 48 kHz with USB microphones and
VB-CABLE, including 30-minute runs and model switching, on earlier release
candidates. Windows 10, analog inputs, 44.1 kHz live endpoints, Direct APO on
third-party vendor driver stacks, device unplug and replug, sleep recovery, and
physical Linux PipeWire runs aren't hardware-tested yet. Automated CI,
extracted-archive smoke checks, and Windows MSI install/upgrade smoke checks
run on every release build; see [RELEASING.md](RELEASING.md#cutting-a-release).
Measured sound-processing decisions are indexed in [evaluation/README.md](evaluation/README.md).

## How It Works

Audio passes through these stages in order (in both Virtual Cable mode and
Windows Direct APO mode):

1. Input cleanup: DC removal, fixed 80 Hz high-pass filter, and optional adaptive hum/rumble cleanup
2. Echo cancellation (WebRTC AEC3, optional, off by default)
3. Noise gate
4. Noise suppression (RNNoise or DeepFilterNet3)
5. VoiceGuard (optional click ducking, pop guard, and speech protection, off by default)
6. De-esser
7. Ten-band EQ (correction + tone layers, with per-band Dynamic EQ)
8. Compressor
9. Warmth (optional, off by default)
10. Limiter and true-peak protection

The noise gate runs before suppression: with the default threshold gate,
moving it after suppression clipped the starts of phrases in testing. See
**Processing mode** above for Bypass and Raw. The latency shown in the app
includes engine and noise-suppression delay (about 15 ms for DeepFilterNet LL
and 35 ms for standard DeepFilterNet) and, on Windows, the output device's
buffer. Until you measure your route it reads as a lower bound; with a measured
route it adds that route in place of the device buffer. End-to-end latency
still depends on your devices, driver, buffer sizes, and routing. On Windows, low-period shared streams (including the Listen to myself headphone
monitor) request WASAPI RAW mode and a shorter audio engine period when the
device offers one (down to 2 ms on VB-CABLE, with automatic fallback on other
endpoints), and that shared period applies to every app using that device.

## Help and Contributing

- **Report a bug or request a feature:** [open an issue](https://github.com/FueledByRedBull/audio-forge/issues/new/choose)
  with your app version, what you expected, and steps to reproduce.
- **Report a security issue:** follow [SECURITY.md](SECURITY.md).
- **Contribute:** follow [CONTRIBUTING.md](CONTRIBUTING.md).
- **See what changed:** read the [changelog](CHANGELOG.md).

## Quick Start From Source

These steps are for building AudioForge, not for running the download. The
audio engine, analysis, configuration, and platform code run in Rust, and the
interface is a thin PySide6 QML shell with no runtime NumPy dependency. You
need Windows 10 (1809+) or 11 x64, PowerShell 7+, Git, CPython 3.13 x64 (exact
version in `.python-version`), uv, rustup with the toolchain selected by
`rust-toolchain.toml`, MSVC C++ Build Tools, GitHub CLI (`gh`), and 7-Zip.
Install these prerequisites separately; `dev.ps1` does not install system tools
or download Python.

```powershell
git clone https://github.com/FueledByRedBull/audio-forge.git
cd audio-forge

.\dev.ps1 bootstrap -PythonPath (py -3.13 -c "import sys; print(sys.executable)")
.\dev.ps1 doctor
.\dev.ps1 run
```

Without the Python Launcher (`py`), pass your existing Python executable's
path to `-PythonPath`. For an existing `.venv313` checkout, add
`-VenvPath .venv313` to each command, and add `-DryRun` to print a command's
steps without running them.

The fallback release is pinned once in `release-assets.json`; it supplies
runtime assets independently of the application version. Hydration verifies
each asset against the manifest.

RNNoise is the default suppression backend. `dev.ps1 run` verifies the bundled
assets and enables DeepFilterNet for that process, then restores the shell's
environment. Direct source launches can set `AUDIOFORGE_ENABLE_DEEPFILTER=1`
after hydrating assets. Packaged builds enable verified bundled DeepFilter assets
automatically. External DLL/model paths require an explicit opt-in; see
[runtime configuration](CONTRIBUTING.md#runtime-assets-and-configuration).

[CONTRIBUTING.md](CONTRIBUTING.md) explains what bootstrap and doctor do and
covers development checks and runtime configuration,
[RELEASING.md](RELEASING.md) covers packaging and publication, and
[evaluation/README.md](evaluation/README.md) records the measured DSP
decisions.

### On Linux

You need Python 3.13, Git, rustup (it picks the toolchain in
`rust-toolchain.toml`), the GitHub CLI (`gh`), and the development files for
PipeWire, D-Bus, ALSA, PulseAudio and libclang. On Ubuntu 24.04:

```sh
sudo apt install libasound2-dev libclang-dev libdbus-1-dev libpipewire-0.3-dev libpulse-dev pkg-config
```

On Arch: `sudo pacman -S --needed alsa-lib clang dbus libpipewire libpulse pkgconf`.
Then:

```sh
git clone https://github.com/FueledByRedBull/audio-forge.git
cd audio-forge
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --require-hashes -r requirements/runtime.txt -r requirements/dev.txt
python python/tools/fetch_release_assets.py
maturin develop --release
AUDIOFORGE_ENABLE_DEEPFILTER=1 python -m mic_eq
```

`fetch_release_assets.py` downloads the pinned ONNX Runtime and models (and
derives the `.afdf` DeepFilterNet3 streaming bundles from the pinned upstream
archives). `./build_linux.sh` builds
the bundle in `dist/AudioForge`, and `python python/tools/linux_package.py`
turns it into the release `.tar.gz` tarball (optional local `--appimagetool`
packaging remains supported for developers, though GitHub Releases ship the
tarball). The build
needs `patchelf` only when the venv's Python names its own lib directory in its
libraries' RUNPATH, as the actions/setup-python one does. A distribution's
Python doesn't; if patchelf is needed and missing, the script stops and names
the file.

## Roadmap

Planned work is tracked in issues labeled
[`roadmap`](https://github.com/FueledByRedBull/audio-forge/issues?q=is%3Aissue+label%3Aroadmap),
and each release's changes are in the [changelog](CHANGELOG.md). Bug reports
and requests go to
[issues](https://github.com/FueledByRedBull/audio-forge/issues).

## License

AudioForge's original source is MIT-licensed; see [LICENSE](LICENSE). This
source checkout uses PySide6 and LGPLv3 Qt modules. Complete component terms
and library replacement instructions are available under Settings > Help >
Licenses and in [third-party notices](licenses/THIRD_PARTY_NOTICES.md).
Previously published portable and MSI packages containing PyQt6 retain their
GPLv3 distribution terms; this source migration does not relicense them.

## Acknowledgments

- RNNoise by Jean-Marc Valin
- DeepFilterNet by Hendrik Schroter and contributors
- Silero VAD contributors
- sonora (pure-Rust WebRTC AEC3 port, BSD-3-Clause)

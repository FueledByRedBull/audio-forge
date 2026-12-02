AudioForge 1.25.0 lets you change the mute shortcut and hold it to mute, can
start audio when it opens, and shows what the noise gate and compressor are
doing while you talk. Every window and dialog now uses the app's own look.

**Settings and presets.** Nothing to convert: settings and presets from 1.24.0
and 1.24.1 load as they are, and the settings file (`config.json`) stays at
schema version 2. Two new settings, the mute shortcut mode and Start audio when
AudioForge opens, take their defaults (Toggle mute, off). Presets saved by 1.25.0
are still stamped 1.24.0, so 1.24.0 and 1.24.1 open them.

## Downloads

Windows, choose one:

- **Installer:** [AudioForge-v1.25.0-win64.msi](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.25.0/AudioForge-v1.25.0-win64.msi)
- **Portable:** [AudioForge-v1.25.0-win64-ultra.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.25.0/AudioForge-v1.25.0-win64-ultra.7z)

Linux, choose one:

- **AppImage:** [AudioForge-v1.25.0-x86_64.AppImage](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.25.0/AudioForge-v1.25.0-x86_64.AppImage)
- **Tarball:** [AudioForge-v1.25.0-linux-x86_64.tar.gz](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.25.0/AudioForge-v1.25.0-linux-x86_64.tar.gz)
- **AUR package (Arch):** `audioforge-bin`. It is not a release file; it
  repackages the tarball and is updated after the release is published.

The AppImage is one file with nothing to unpack: make it executable and run it.
Take the tarball if you want a plain folder, or want `./install.sh` to add
AudioForge to your application menu. On Arch, the AUR package installs the
tarball's contents under `/opt/audioforge`, with an `audioforge` command and a
menu entry, and lets pacman manage them.

Verification files, not needed to run the app:

- [AudioForge-v1.25.0-source.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.25.0/AudioForge-v1.25.0-source.7z)
  and
  [AudioForge-v1.25.0-evidence.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.25.0/AudioForge-v1.25.0-evidence.7z)
  support redistribution and verification.
- [AudioForge-v1.25.0-SHA256SUMS.txt](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.25.0/AudioForge-v1.25.0-SHA256SUMS.txt)
  checks the downloaded files (`Get-FileHash` on Windows, `sha256sum` on Linux).

AudioForge remains unsigned. Windows still needs a virtual audio cable to feed
other apps; setup is described in the
[README](https://github.com/FueledByRedBull/audio-forge#set-up). Linux setup
is in the [Linux section](https://github.com/FueledByRedBull/audio-forge#linux).

## Changes

- **Mute shortcut.** Settings > Tray and background records a new key
  combination (Esc cancels) and offers Toggle mute or Hold to mute, which mutes
  while the keys are down. The default stays Ctrl+Alt+M, toggle. Holding never
  changes or saves your own mute. A combination another app owns keeps the old
  one and says why. On Linux, hold needs the GlobalShortcuts portal; the
  `--toggle-mute` command can only toggle, and the row says so.
- **Start audio when AudioForge opens.** Off by default. It runs the same checks
  as login startup, so a missing microphone or output leaves audio stopped and
  says which one. It never starts during unfinished Guided Setup.
- **Noise gate.** The inspector shows the gate's level as a live bar, the
  threshold as a line you can drag, and whether the gate is open or how far down
  it holds the sound. A speech-only gate has no level threshold, so it says
  voice detection decides instead.
- **Compressor.** The gain-reduction meter leads the card and is taller.
- **Health.** "Gate: NO SPEECH HEARD" appears when a voice-detection gate holds
  a loud input at least 30 dB down for 3 seconds. That is what a speech-only gate
  does with loud sound that isn't speech. If you are talking, choose Threshold
  Only or lower the voice threshold. Presets and the gate itself are unchanged.
- **Windows and dialogs.** Menus, message boxes, the preset-name prompt and the
  file pickers are drawn in the app's own look, and menus fit their longest
  entry. File pickers still open the system picker. Quitting from the tray
  closes any dialog that is open. Help no longer has an "About Qt" entry; About
  and Help > Licenses name Qt and PySide6 and their licences.
- **Command palette.** Clicking outside closes it, focus goes back where it
  was, a screen reader announces it as "Command palette", and it stays centred
  after the window is resized.

## Limits

The new shortcut's hold on Linux has only automated tests so far: it hasn't been
tried on a real KDE Plasma or GNOME session. COSMIC has no portal, so there the
shortcut can only toggle, through `--toggle-mute`.

The windows were checked at 100, 125, 150 and 200 % scaling and in the Windows
contrast themes. They haven't been tried by hand on Linux desktops.

VB-CABLE's shorter output period (added in 1.21.0) hasn't been tried on routes
that resample, on a driver that fails it while running, or on Windows 10. The
silence at start (1.21.0) hasn't been tried on real Linux hardware.

Linux has had little hands-on testing. The only setup tried by hand is Arch
Linux with the COSMIC desktop. Ubuntu 24.04 runs the automated tests, and no
other distribution on the supported list has been run. No Linux release has had
a hardware qualification run.

Not tried yet on Linux:

- The GlobalShortcuts portal on a real KDE Plasma or GNOME session, including
  the rebind after `xdg-desktop-portal --replace`.
- The D-Bus address escaping and the late RTKit diagnostics on a Linux desktop;
  both are covered by tests only.
- Realtime behaviour at small PipeWire buffers: PipeWire quantum 128, 64 and 32
  passed on COSMIC with PipeWire 1.6.10 in the 1.20.0 retest; smaller quanta and
  other hardware are untried.
- How the window groups with its launcher entry in an X11 dock.
- Python 3.14 source builds; CI and the packaged app use 3.13.17.

Voice Setup still refuses an invalid room-noise recording and a weak
voice-to-noise ratio, for example TV or music close to the level of your voice.
Retaking the recording does not help while the sound keeps playing. It can also
refuse a setup that would have been no worse than the settings it would
replace. Its 35 ms latency budget compares the offline engine, not the live
DeepFilterNet worker.

Windows 10 (1809 or later) and Windows 11, 64-bit. Linux: 64-bit x86_64 with
PipeWire, Ubuntu 24.04 or later or a distribution of similar age.

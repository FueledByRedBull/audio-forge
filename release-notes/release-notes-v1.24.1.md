AudioForge 1.24.1 opens the presets that 1.24.0 refused for their version stamp
alone, removes the notice that came up at every launch, and stops the click when
RNNoise is turned off.

**Presets and settings.** Presets saved by 1.13.0 to 1.22.0 open again as they
are. You still need 1.23.0 for a preset whose EQ is plain band arrays or one
combined stage, or one stamped before 1.12.0 or not stamped: open it there, save
it again, then open it here. Settings older than 1.23.0 are still not converted;
the [1.24.0 notes](https://github.com/FueledByRedBull/audio-forge/releases/tag/v1.24.0)
say what to do with those. The settings file (`config.json`) stays at schema
version 2. Presets saved by 1.24.1 are stamped 1.24.0, so 1.24.0 opens them, and
1.23.0 and older refuse them as newer.

## Downloads

Windows, choose one:

- **Installer:** [AudioForge-v1.24.1-win64.msi](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.24.1/AudioForge-v1.24.1-win64.msi)
- **Portable:** [AudioForge-v1.24.1-win64-ultra.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.24.1/AudioForge-v1.24.1-win64-ultra.7z)

Linux, choose one:

- **AppImage:** [AudioForge-v1.24.1-x86_64.AppImage](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.24.1/AudioForge-v1.24.1-x86_64.AppImage)
- **Tarball:** [AudioForge-v1.24.1-linux-x86_64.tar.gz](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.24.1/AudioForge-v1.24.1-linux-x86_64.tar.gz)
- **AUR package (Arch):** `audioforge-bin`. It is not a release file; it
  repackages the tarball and is updated after the release is published.

The AppImage is one file with nothing to unpack: make it executable and run it.
Take the tarball if you want a plain folder, or want `./install.sh` to add
AudioForge to your application menu. On Arch, the AUR package installs the
tarball's contents under `/opt/audioforge`, with an `audioforge` command and a
menu entry, and lets pacman manage them.

Verification files, not needed to run the app:

- [AudioForge-v1.24.1-source.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.24.1/AudioForge-v1.24.1-source.7z)
  and
  [AudioForge-v1.24.1-evidence.7z](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.24.1/AudioForge-v1.24.1-evidence.7z)
  support redistribution and verification.
- [AudioForge-v1.24.1-SHA256SUMS.txt](https://github.com/FueledByRedBull/audio-forge/releases/download/v1.24.1/AudioForge-v1.24.1-SHA256SUMS.txt)
  checks the downloaded files (`Get-FileHash` on Windows, `sha256sum` on Linux).

AudioForge remains unsigned. Windows still needs a virtual audio cable to feed
other apps; setup is described in the
[README](https://github.com/FueledByRedBull/audio-forge#set-up). Linux setup
is in the [Linux section](https://github.com/FueledByRedBull/audio-forge#linux).

## Changes

- **Old presets.** A preset's stamp now names the preset format instead of the
  app version. 1.24.0 refused every stamp before 1.23.0, although the EQ in
  presets saved since 1.13.0 is already in the current format. The stamp stays
  1.24.0 until the format changes.
- **Launch notice.** The notice about presets an older AudioForge saved is gone.
  While there are presets that can't be opened, the Presets menu shows "Presets
  That Can't Be Opened (N)...", which lists them by name and says what to do. A
  startup, last-used or route-bound preset that is refused still says why.
- **RNNoise.** Turning it off no longer clicks. The stage runs 10 ms behind its
  input, and the switch dropped those 10 ms and restarted the output from
  silence; they now blend into the live input over 10 ms. On a 110 Hz tone the
  largest step at the switch falls from 0.078 to less than 1.5 times the tone's
  own 0.003. The sound while the stage stays on or off is unchanged.

## Limits

Switching RNNoise back on, or changing its model, within the 10 ms blend cuts
the blend short. DeepFilter keeps its existing reset and fade when it is turned
off.

The new window in 1.24.0 is covered by offscreen scene tests and was tried by
hand on Windows 11, with Narrator and the contrast themes. It hasn't been tried
on Linux desktops by hand, or with Windows transparency on every renderer; where
transparency is off or unsupported the inspector draws a solid surface. Restart
audio and Choose another microphone are covered by automated tests; a real
device lost mid-call hasn't been tried.

VB-CABLE's shorter output period (added in 1.21.0) hasn't been tried on routes
that resample, on a driver that fails it while running, or on Windows 10. The
silence at start (1.21.0) hasn't been tried on real Linux hardware.

Linux has had little hands-on testing. The only setup tried by hand is Arch
Linux with the COSMIC desktop. Ubuntu 24.04 runs the automated tests, and no
other distribution on the supported list has been run. No Linux release has had
a hardware qualification run.

Not tried yet on Linux:

- The GlobalShortcuts portal on a real KDE Plasma or GNOME session, including
  the rebind after `xdg-desktop-portal --replace`. COSMIC has no portal, so the
  global shortcut there needs the `--toggle-mute` command.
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

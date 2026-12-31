# Changelog

## v1.30.0

### Windows Direct APO and speaker echo cancellation

- Added optional **Direct APO** mode on Windows 10 and 11 (x64) so AudioForge can process your microphone directly in Windows Audio without VB-CABLE. Virtual Cable stays the zero-admin default.
- Added a one-time elevated APO installer and manager that stages binaries into an administrator-owned folder, keeps existing vendor APOs in composite endpoint lists, probes EFX/MFX/SFX slots with a post-install canary, and writes a protected rollback journal for clean uninstall and Windows-update repair.
- Added an opt-in RAW-mode bypass fix and a 2-second live APO verification test in **Settings**.
- Matched Virtual Cable DSP parity in Direct APO across 44.1 kHz, 48 kHz, and other host sample rates via internal sinc resampling: 80 Hz high-pass, adaptive cleanup, noise gate wet compensation, VAD-gated compressor auto-makeup, warmth, and lookahead/true-peak limiters.
- Added click-free mute, bypass, and suppressor transitions across arbitrary host block sizes, lazy background ONNX Runtime loading (only when DeepFilterNet or Silero VAD is active), and fault-isolated passthrough that still keeps output mute silent.
- Added pure-Rust **Echo cancellation (AEC3)** in both Virtual Cable mode (WASAPI speaker loopback) and Windows 11 Direct APO MFX mode, with Conservative, Moderate, and Aggressive presets, optional fixed delay, live echo-reduction status in the **Input cleanup** inspector, and an echo-probe self-test.

### VoiceGuard, DeepFilter controls, and desktop automation

- Added opt-in **VoiceGuard** controls in the **Noise suppression** inspector: click ducking for sharp transients, pop guard for plosives, and speech protection to cap attenuation while you speak.
- Added opt-in **DeepFilter Voice Hold** and an **Adaptive CPU ladder** that scales back DeepFilter load automatically if processing nears the real-time budget.
- Split close-to-tray on Windows into two processes so closing the window exits the QML interface completely and leaves a lightweight resident tray host running, cutting background memory and stopped idle CPU.
- Added Windows desktop controls in **Settings**: **Mic volume lock**, **Per-app preset rules** (automatic preset switching with restore on exit), **Game mode** UI pause during fullscreen games, an optional floating **Status pill**, **Auto-mute on screen lock**, and headless CLI commands (`--mute`, `--unmute`, `--toggle-mute`, `--toggle-aec`, `--preset <name>`, `--status-json`).

### Interface, diagnostics, and dependencies

- Refined the Equalizer, Overview, Inspector, Settings, and Health pages with keyboard-only canvas focus rings, a clearer anchored band inspector and labeled Undo button, a dotted 80 Hz high-pass trace with right-side dBFS input-analyser labels, inline AEC3 and VoiceGuard inspector sections, two-column Settings and Health layouts, and lower stopped UI memory and CPU usage.
- Added a restart circuit breaker and rolling event-delta trace to **Export diagnostics**.
- Upgraded `rubato` from 0.14.1 to 5.2.0 and added `sonora` 0.3.0 (BSD-3-Clause) for WebRTC AEC3.
- `config.json` moves to schema version 5 for the new transport, AEC3, VoiceGuard, and desktop automation settings; existing schema 2–4 configs carry over unchanged, older builds leave schema-5 files untouched, and presets stay at format `1.27.0` (`1.12.0`–`1.27.0` open unchanged).

## v1.29.0

### Lower audio latency and faster real-time processing

- Replaced busy polling between the capture, DSP, and DeepFilterNet threads with OS event wakeups (auto-reset events on Windows and futexes on Linux). Idle audio threads use less CPU and wake with lower jitter.
- Shortened internal buffering on both platforms: reduced the resampler chunk size from 256 to 128 frames, lowered Windows startup priming from 14 ms to 11 ms, preferred 2.0 ms (96-frame) shared capture periods at 48 kHz when the driver offers them, and moved Linux PipeWire's default quantum from 480 samples (10 ms) to 128 samples (2.67 ms) with a 6 ms low-quantum queue target (7.5 ms with DeepFilterNet).
- Enabled Windows low-period shared WASAPI output on **Listen to myself** headphone monitoring (4 ms target backlog) and moved the monitor tap ahead of output-rate resampling so sidetone stays at 48 kHz with less delay.
- Accelerated the real-time DSP chain with AVX2/FMA true-peak oversampling (skipping idle silence), a constant-time zero-allocation K-weighted loudness meter, single-pass EQ and de-esser updates, and pooled ONNX Runtime sessions with spin-waiting off for DeepFilterNet3 and Silero VAD.
- Fixed DeepFilterNet3 silence-skip resume artifacts and full-attenuation-limit overlap alignment, tightened WASAPI event-handle lifetime and zero-frame stall handling, and wired the 5 ms pause/stop fade-out and atomic gain updates in **Compare Recording** playback.

### Faster analysis, lighter UI, and bug fixes

- Sped up Auto-EQ fitting, Auto Voice Setup, and **Measure live route** WASAPI latency analysis, and moved analysis cancellation onto a lock-free token so the interface stays responsive while calibration runs.
- Cached EQ graph curves and skipped unchanged 60 Hz meter, gate, and 4 Hz calibration-summary updates. Idle UI CPU use and startup disk reads both drop.
- Fixed a Windows icon handle (`HICON`) leak when updating window and tray icons, and fixed a shutdown cleanup race in the Linux GlobalShortcuts portal thread.

### Dependencies and compatibility

- Updated Rust bindings (`pyo3` 0.30.1, `libc` 0.2.192, `rustix` 1.1.7) and development tooling.
- Settings (`config.json` schema 4) and presets (`1.12.0`–`1.27.0`) carry over unchanged with no migration required.

## v1.28.0

### Native Rust core and smaller footprint

- Moved the Auto-EQ solver, Auto Voice Setup, spectral and noise-reference analysis, live-route WASAPI latency measurement, listening comparison playback, live meter and EQ-curve telemetry, configuration and preset persistence, UI state logic, and OS platform helpers into the native Rust core.
- Removed NumPy, bundled OpenBLAS, `QtMultimedia`, and runtime `pywin32` from shipped packages, shrinking the installer and portable downloads and cutting startup memory use.
- Replaced Qt preview playback in **Compare Recording** with a native Rust CPAL player that crossfades cleanly between original, current, and proposed clips, toggles level matching and volume live without re-rendering, and resamples automatically to the output device rate.

### Windows audio, diagnostics, and dependencies

- Upgraded Windows audio I/O to `cpal` 0.18.2 with MMCSS realtime thread priority and native-rate microphone capture resampled inside AudioForge.
- Surfaced live engine WASAPI RAW-mode status and HRESULT codes for input and output streams in **Health** and **Export diagnostics**, matching **Measure live route** reporting.
- Updated the ONNX Runtime Rust binding (`ort` 2.0.0-rc.15) to match the pinned ONNX Runtime 1.23.2 engine.
- Settings (`config.json` schema 4) and presets (`1.12.0`–`1.27.0`) carry over unchanged with no migration required.

### Interface and shortcuts

- Gated **Compact window** keyboard shortcuts on actual window focus so open child dialogs do not trigger background shortcuts.
- Unified shared button, toggle, and status badge styling across the QML shell.

## v1.27.0

### Noise suppression, speech detection, and Dynamic EQ

- Moved DeepFilterNet3 Standard and Low Latency onto a native in-process Rust ONNX Runtime engine using pinned `AFDF` model bundles, retiring the external `df.dll` library and dynamic loader, and added 1.5 dB LSNR stage-transition hysteresis to stop boundary chatter.
- Added a DeepFilter **Attenuation limit (`6–30 dB`, default `30 dB`)** control across the DSP engine, UI, preset schema, and diagnostics so users can soften heavy suppression without leaving DeepFilterNet.
- Upgraded Silero VAD to **6.3** for speech-aware gating and offline Voice Setup analysis.
- Added real-time **Dynamic EQ** (threshold, range, attack, and release) built on Cytomic zero-delay-feedback state-variable filter (ZDF SVF) EQ sections with Vicanek Nyquist-matched filter design across all seven filter types (matching the Python Auto-EQ response model), a range-aware C2 soft knee, amplitude-calibrated power-envelope ballistics, live animated excursion curves and range brackets on the EQ graph, and a **Tame mud (160 Hz)** action for Bell, Low Shelf, and High Shelf bands.
- Added an opt-in **Warmth** stage (off by default, placed between Compressor and Limiter) using a 2x oversampled polyphase half-band allpass IIR filter and 1st-order antiderivative anti-aliasing (ADAA1) biased triode saturation (`Drive` `0–18 dB`, `Character` `0–1`, `Mix` `0–1`), a 10 Hz DC blocker, phase-aligned dry/wet blending, and a 5 ms bypass crossfade (bit-exact 0 ms passthrough when off or at `Mix = 0`, ~0.04 ms minimum-phase group delay when active), wired across presets, undo history, headroom simulation, Voice Setup, listening comparison, and diagnostics.
- Exposed the engine's live effective Noise Gate threshold directly to the gate level bar so auto-tracked threshold movement stays exact.

### Windows latency, Exclusive capture, and live route calibration

- Enabled Windows WASAPI RAW audio mode on low-period shared render and capture paths, cutting VB-CABLE output periods down to 2 ms (96 frames at 48 kHz) and extending low-period shared mode to non-VB-CABLE endpoints with automatic fallback.
- Added opt-in **Exclusive microphone capture** in **Settings > Audio** with zero-allocation real-time format conversion (32-bit float, 24-in-32, 32-bit integer, and 16-bit PCM). `config.json` moves to schema version 4 for this setting; existing configs carry over and older builds leave schema-4 files untouched.
- Replaced fixed drift trimming with a PI drift controller and Hermite interpolation, added high-resolution Windows wait timers, and included capture/output stream buffer latency in engine latency reporting and diagnostics.
- Added **Measure live route** in **Latency Calibration** on Windows to measure end-to-end mic-to-virtual-cable or mic-to-headphone delay from four to five claps or short words using WASAPI QPC timestamps, with no physical loopback cable required. The mic reference stream requests WASAPI RAW mode to match the live engine path (recording RAW vs fallback status). When Exclusive microphone capture is on, AudioForge temporarily switches to shared mode for the measurement and restores Exclusive mode afterward. Analysis rejects echo-dominated peaks and outlier claps, reports ambiguity, and tags saved latency profiles by capture mode.

### Voice Setup and Auto-EQ

- Centered Adaptive Auto-EQ offsets on long-term average speech spectrum medians with smooth `tanh` compression and log-frequency quadrature weighting so real voices no longer saturate adaptive limits.
- Added conservative, detector-matched, pitch-aware Dynamic EQ low-mid mud proposals in Auto-EQ and Voice Setup when bursty proximity boom builds up away from the speaker's vocal fundamental, leaving edited or already-dynamic tone bands untouched and simulating dynamic bands in headroom verification.
- Switched Voice Setup tonal verification to log-frequency weighted error, added crest-factor-aware compressor timing, fixed sample-rate scaling across gate, de-esser, and health thresholds, and aligned VAD probability interpolation during noise-reference analysis.
- Presets saved by 1.27.0 are stamped `1.27.0` for `rnnoise.attenuation_limit_db`, per-band Dynamic EQ settings, and optional `warmth` settings; older `1.12.0`–`1.26.0` presets load unchanged (with Warmth off).

### Installer, icons, and maintenance

- Added an interactive setup wizard to the Windows MSI installer (Welcome with optional Desktop shortcut that persists across repairs and upgrades, Progress, Finish with Launch AudioForge checkbox, and Repair/Uninstall maintenance dialogs) while keeping `/qn` silent installs unattended.
- Fixed missing window, dialog, compact-window, tray, and shortcut icons in packaged Windows builds by shipping `AudioForge.ico` inside the bundle and applying it across all secondary windows.
- Compacted the Latency Calibration dialog layout so it opens cleanly without a vertical scrollbar and kept `Ctrl+M` mute available even if the main window falls back to the error screen.
- Updated Rust and build dependencies (`ringbuf` 0.6.0, `thiserror` 2.0.21, `realfft` 3.5.1, `ebur128` 0.1.11, `maturin` 1.16.0, and the pinned `dtolnay/rust-toolchain` workflow SHA).

## v1.26.0

### Latency, CPU, and real-time audio

- Replaced the dual 16x/4095+2047-tap true-peak limiter (320-sample / 6.67 ms lookahead) with a single 8x/767-tap Kaiser-windowed FIR (96-sample / 2.0 ms lookahead at 48 kHz — ~8x fewer MACs while remaining within 0.05 dB of a 16x/4095 reference and keeping true-peak output telemetry active across limiter toggles). Skipping the limiter FIR when limiting is off saves CPU, and a pre-delay history ring prevents gain dips on re-enable. The gain hold is now 10 ms at every sample rate (it was 384 samples, 8 ms at 48 kHz) and no longer follows the shorter lookahead, so a steady tone down to 50 Hz is limited with a constant gain.
- Added a scoped Windows 1 ms multimedia timer (`timeBeginPeriod(1)`) with refcounted Windows 11 `ProcessPowerThrottling` opt-out (restoring the OS default when audio stops) so audio stays smooth while minimized to the tray.
- Reduced resampler chunk size from 1024 to 256 frames (enabling shorter resampled Windows callback queues), aligned PipeWire defaults to 480 frames (`10 ms`), added 200-callback hysteresis decay for `sustained_request_frames`, tightened Windows startup priming to 14 ms and input backlog drain to 20 ms, capped normal drift catchup at 1.2%, and bounded WASAPI low-period opens to 5 s with a concurrent-open guard.
- Gated Silero VAD enqueueing when Threshold Only, Bypass, or Raw Monitor is active (with exact sample-boundary resume resets, unified generation validation, parked worker idle with immediate unpark on resume, and separate backend-health reporting) and cached DeepFilterNet library/model availability probes without instantiating ONNX sessions on model listing.

### Noise Gate Range, onboarding, and daily usability

- Added configurable **Noise Gate Range / Depth (`6–36 dB`, default `36 dB`)** downward-expander attenuation across the DSP engine, UI, diagnostics export, Voice Setup simulation, and preset schema (older `1.24.0` presets default cleanly to `36 dB`).
- Improved Windows First-Run Setup with VB-CABLE detection, direct download link, Refresh devices (with running-audio, name-fallback, and missing-device guards), and step-aware speaker-feedback warnings across both device selection and route check.
- Added a **Compact Window** shortcut on Overview, **Listen to myself** live headphone monitoring (independent secondary output tap with headphone picker, volume fader, drift-safe cross-rate resampling, automatic mute during Voice Setup/mute, and failure isolation so unplugging headphones never interrupts Discord), non-blocking 24-hour-throttled GitHub Release update checks (with periodic re-checks for long-running tray sessions, tray/un-minimize replay, and an opt-out toggle in **Settings > Help**), **Start audio when AudioForge opens** (**Settings > Tray and background**) on by default for new setups (an existing saved setting is kept), and login-startup unique friendly-name fallback with tray notifications.
- `config.json` moves to settings schema 3 for the headphone-monitor and update-check settings. Settings from 1.24.x and 1.25.0 carry over unchanged and are saved in the new format the next time a setting changes. An older build that then opens the file keeps it untouched, runs on defaults and does not save over it.
- Headphone monitoring faults are no longer silent: a failed volume change or a failed stop shows a status message, and the diagnostics export gains `monitor_callback_error_count`, `monitor_dropped_samples` and, on Windows, `dsp_timer_period_active` (whether the 1 ms timer period took effect).
- Streamlined Auto Voice Setup with collapsible Advanced dynamics, optional second verification take (**Keep & Finish** with truthful unverified calibration persistence), and specific Auto-EQ retake hints.

### Interface feel, motion, and accessibility

- Added critically damped spring motion to the inspector drawer, command palette, switch knobs, button press feedback, and EQ band connector line (interruptible on rapid re-press, snapping immediately on drag, and releasing inspector pointer input as soon as closing starts).
- Added immediate pointer-down press states across buttons, switches, pickers, nav rows, and palette items, 2 px high-contrast inset press outlines (in both full and reduced motion), and grab cursor / halo cues on EQ band handles and the Noise Gate threshold line.
- Added overshoot scroll physics, interruptible programmatic glides (`GlideY`), and soft scroll-edge fades (GPU `MultiEffect` alpha mask with matched software-renderer edge fades).
- Refined typography with optical display headings, size-tiered letter spacing, and fixed-height line leading, and added live desktop accessibility syncing on Windows and Linux (XDG settings portal for GNOME/KDE, GTK settings, and Qt hints) for reduced motion, reduced transparency, and high contrast without restarting.
- Replaced the inactive glass wrapper on the docked EQ band strip with an elevated grounded card, animated glass blur/saturation materialization on the inspector and command palette, added origin-anchored pop-in transitions on action menus and choice pickers, unified wizard step headers into `StepStrip`, upgraded dialog toggles to `Disclosure` chevrons, fixed the double-primary CTA in Latency Calibration, removed redundant in-page close controls from OS-framed dialogs, and unified 600 ms tooltip hover chaining.
- Polished daily UI details: inspector sliders and the gate level bar now snap drags to each control's own step while preserving typed or saved fractional values, the sidebar compacts at shorter heights and larger fonts so the full signal chain stays in view, **Listen to myself** rests as a plain button with an accessible toggle state (so it no longer competes with **Run Auto Voice Setup**), the Auto-EQ action button is now labelled **Run Auto-EQ** (distinct from the **Auto-EQ** graph view tab), Voice Setup and Auto-EQ review chips pair colour with distinct non-colour status marks, and the Health and Settings pages gain top headings with 760 px Settings cards and consistent sentence-case labels.

### CI and release pipeline

- Simplified CI and releases into a hash-locked 3-job `.github/workflows/ci.yml` (with Silero VAD hydration, `pip-audit` on runtime and dev locks, and `cargo audit` on both the app and DeepFilterNet Cargo locks) and a single `.github/workflows/release.yml` (with extracted portable archive smoke tests, Windows MSI install/uninstall and in-place `--upgrade-from` smoke checks, Linux extracted tarball smoke tests, `verify-release`, and a SHA-256-pinned `CORRESPONDING-SOURCE.json`).
- A manual `release.yml` run on `master` now puts the built files in a draft release, and pushing the annotated tag publishes that draft without rebuilding, so the files people download are the files that were tested. The tag message names the SHA-256 of the tested `SHA256SUMS.txt`, and a draft that does not match it is not published. A tag push used to build again and publish the new build.
- The source archives of the LGPL and GPL components (Qt for Python, the Qt modules and, for the Linux bundle, the GCC runtimes in NumPy's wheel) are hosted on the project's `third-party-sources-2026-12` release, and the release check downloads each one and compares it with its pinned SHA-256; it used to check only that the upstream links answered. The Qt notices gain the SVG and Wayland modules, `THIRD_PARTY_NOTICES.md` covers the GCC runtimes and says how to replace the LGPL libraries, and Linux packaging fails on a Qt, Qt for Python or GCC runtime library that no source entry covers.
- Dropped the Linux AppImage release artifact from GitHub Releases in favor of the standalone `.tar.gz` bundle (developers can still build local AppImages with `python/tools/linux_package.py --appimagetool`).
- Trimmed the Windows portable and MSI payloads by pruning the unused Mesa `opengl32sw.dll` fallback (Windows 10+ uses Direct3D 11 and WARP) and switching Windows update checks to Qt Network over Windows' Schannel TLS (following Windows proxy settings) so OpenSSL is no longer bundled on Windows.

## v1.25.0

### Mute shortcut and startup

- The global mute shortcut can be changed. Settings > Tray and background has a row that records the next key combination (Esc cancels), and a choice between **Toggle mute** (each press) and **Hold to mute** (muted while the keys are down). The default stays Ctrl+Alt+M, toggle. Hold uses its own temporary mute, so it never changes or saves your own mute. A combination another app already owns keeps the old shortcut and says why. Reset goes back to Ctrl+Alt+M and leaves the shortcut on or off as it was.
- On Linux, Hold to mute follows the GlobalShortcuts portal's key release, and pressing the shortcut again ends a hold the desktop never released. The `--toggle-mute` command can't hold, and the Settings row says so.
- New setting, off by default: **Start audio when AudioForge opens**. A normal launch starts the saved route once the window is up, with the same checks as login startup: both devices saved and present, and the route's preset applied first. It does not start during unfinished Guided Setup or on a login launch, which starts audio itself. A missing device leaves audio stopped and says which one.
- When your saved input follows the Windows default microphone, there is no other microphone and the saved output is missing, login startup now says "Login waiting for a microphone" instead of "Login waiting for saved audio endpoints".

### Noise gate and compressor

- The Noise gate inspector shows a live level bar with the threshold as a line you can drag, and the gate's state in words, such as "Open" or "Closed, 36 dB down". In speech-only mode there is no level threshold, so the line goes and the state adds "voice detection decides".
- The Compressor inspector's gain-reduction meter now leads the card and is taller.
- Health notes when a voice-detection gate holds a loud input (-40 dBFS or more) at least 30 dB down for 3 seconds: "Gate: NO SPEECH HEARD". It is information, not a warning, and suggests Threshold Only or a lower voice threshold if you are talking. This is what a speech-only gate does with a loud sound that isn't speech; presets and gate behaviour are unchanged.

### Windows and dialogs

- Every window and dialog is now drawn by Qt Quick. Menus, message boxes, the preset-name prompt and the file pickers use the app's own look; menus size to their widest entry. File pickers still open the Windows picker.
- Quitting from the tray closes any dialog that is open, file pickers included.
- The Help menu's "About Qt" entry is gone. About and Help > Licenses already name Qt, PySide6 and their licences.
- The command palette is a modal dialog: clicking outside closes it, focus returns to where it was, and a screen reader announces it as "Command palette". It stays centred on the page after the window is resized.
- Health advice no longer points to cards that 1.24.0 removed.

## v1.24.1

### Noise suppression

- Turning RNNoise off no longer clicks. The stage runs 10 ms behind its input, and the switch dropped those 10 ms and restarted the output from silence. They now blend into the live input over 10 ms. On a 110 Hz tone at 0.2 through the whole chain, the largest step at the switch drops from 0.078 to less than 1.5 times the tone's own 0.003. Nothing changes while the stage stays on or off.

### Presets

- Presets saved by 1.13.0 to 1.22.0 open again: their EQ is already in the current format. 1.24.0 refused them for the version stamp alone, although nothing in them needed converting. A preset whose EQ is plain band arrays or one combined stage (EQ schema 2), or that is stamped before 1.12.0 or not stamped, still has to be opened and saved in 1.23.0 first.
- The banner at every launch about presets an older AudioForge saved is gone. The Presets menu shows "Presets That Can't Be Opened (N)..." while there are any, which lists them by name and says what to do. A startup, last-used or route-bound preset that is refused still says why when AudioForge tries to load it.
- A preset's version stamp now names the preset format instead of the app version, so it stays 1.24.0 until the format changes. A preset saved by this version opens in 1.24.0.

## v1.24.0

### Upgrading

- 1.24.0 no longer converts settings and presets saved before 1.23.0, as the 1.23.0 note announced. Anything 1.23.0 or newer wrote loads as before, and the audio path is unchanged. If you are on an older version, install 1.23.0 first, start it once and quit it so it saves your settings in the current format, and open and re-save each preset you want to keep. Then update.
- A preset stamped before 1.23.0, or not stamped at all, does not open. It shows "This preset was saved by AudioForge X, which this version no longer converts. Open it in AudioForge 1.23.0, save it again, then open it here." and stays on disk. A preset that stores its EQ as plain band arrays or as one combined stage (EQ schema 2) is refused the same way.
- A `config.json` with no `schema_version`, or one below 2, is not converted. AudioForge starts on default settings, keeps the old file as `config.json.corrupt` and shows a warning that says to run 1.23.0 once.
- A config that predates the setup wizard no longer counts as an existing install. It starts first-run setup like a fresh install, where it used to be marked completed with every step skipped.
- Calibration records at version 1 and latency profiles saved without a route latency are dropped on load, so those results are gone until you run the calibration again.
- Device preset bindings saved as a bare string and input preferences keyed by a plain friendly name are dropped.
- The `MicEq` folder used by 1.8.2 and older is no longer copied into the `AudioForge` folder.
- A startup, last-used or route-bound preset that is refused for its age keeps its reference, so it opens again once you re-save it, and the status message says why. One notice per launch counts the refused files in the presets and imports folders: "N presets were saved by an older AudioForge and can't be opened here. Open and re-save them in AudioForge 1.23.0."
- Saving is no longer held back by a pending conversion, and AudioForge no longer logs to the temp folder while one is pending, because neither state exists any more.

### Main window

- The tab rail and the old Mic page are replaced by a toolbar, a sidebar and an inspector. The pages are now Overview, Health, Settings and Equalizer, and "Mic" is called Overview. Stage headings are in sentence case, and "Auto Voice Setup" on the Overview button reads "Run Auto Voice Setup". Dialog titles and menus keep "Auto Voice Setup".
- The toolbar is one row: the AudioForge name, the input and output pickers (a microphone and a speaker icon instead of the In and Out captions), Mode, Mute, IN and OUT level bars with a CLIP tag, the latency and Start or Stop. The latency reads `~12 ms` when measured and `≥ 12 ms` when estimated. When the row does not fit, the name, the Mode caption, the meter readings and the latency caption drop out in turn. It fits at 900 px at every font size from 9 to 14 pt.
- The sidebar holds the preset picker, an Overview row and a Signal chain list: Input cleanup, Noise gate, Noise suppression, De-esser, Equalizer, Compressor and Limiter. Each row shows the stage's current setting (`-40 dB`, `RNNoise · 100%`, `Cut 4.0 dB`, `Idle`) and carries the stage's on/off switch. Health, calibration status, Measure latency and Settings sit in the footer. The de-esser, compressor and limiter rows also show a small level bar. The sidebar is 220 px wide below 1200 px and 256 px from 1200.
- Clicking a stage row opens its settings in an inspector panel beside the page, in place of the stage cards. Esc, the close button or a second click closes it and returns focus to the row. From 1200 px the panel docks beside the page; below that it lies over it. It is frosted glass where Windows transparency is on and the renderer supports it, and a solid surface otherwise. With reduced motion it fades instead of sliding.
- The Overview shows one status sentence with a mark (an open ring when idle, a disc when fine, a triangle for an issue, a diamond for a fault or lost callers, a square when muted), a 10-second level ribbon, an EQ preview, a route check and a row of the window's shortcuts (Ctrl+Enter to start, Ctrl+. to stop, Ctrl+M to mute and Ctrl+K to search). Muted ranks above clipping in the sentence, because callers hear silence then.
- A mute the engine refuses is no longer shown as muted. The Overview says "Mute pending: the mute did not apply, so callers still hear your microphone." A refused unmute says "Unmute pending: the unmute did not apply, so callers may still hear silence."
- With no microphone, Start is disabled with "No microphone to start from" beside it, the input picker says "Nothing to select yet", and the Overview lists what AudioForge checked, with Refresh audio devices. The old "no audio devices" banner is gone; a missing output now shows only in that list. A login start with no microphone says "Login waiting for a microphone" and, at the 60 s limit, "Login stopped: no microphone is available". Before, both lines spoke of saved endpoints.
- "Your callers can't hear you" (device lost) has its own pink colour, so it no longer shares red with clipping. While stopped, Health reads "Health: not running", and the level card says "Starts when you press Start".
- The theme is darker, with one amber accent for selection and the primary action. Mute is violet, and the muted tray badge is a violet disc crossed by a dark slash. Stop is a neutral button and Start is the amber one, with a play and a stop mark so they differ by shape too. The level meters run blue-grey, yellow, red instead of green, yellow, red, and the IN and OUT bars are drawn as lit steps. The focus ring has its own colour. Text is at least 12 px (11 px for axis ticks and keycaps), and every text pair measures at least 4.5:1, every control edge at least 3:1.
- Message boxes, input and file dialogs and menus use the new look, with rounded menus and 36 px items. The tray menu keeps its items and its Mute check. Under reduced motion anything that moves takes 0 ms, colour and opacity changes keep a 100 ms fade, and the busy bar stops its sweep.

### Equalizer

- The page header reads "Equalizer" with the layer status under it (`Auto-EQ: <n> · Tone: <n>`; the `|` separator is now a middle dot). Show picks what the graph draws, Total, Tone or Auto-EQ, as one Tab stop moved with the arrow keys. The legend lists only what the chosen view draws. The Auto-EQ view draws no band handles and takes no presses or drags. Auto-EQ is an accent button, and Tone preset and the graph's help moved into More.
- The EQ on/off switch is now only on the Equalizer row in the sidebar.
- The graph draws the total as a bright line with a soft glow over a faint gradient, and the dashed line for each band is gone. The high-pass corner is named on the curve ("High-pass 80 Hz") with a dotted line. The selected band's handle has a ring instead of a number, and Auto-EQ bands show as open rings. Band colours are a softer set of ten, each at least 20 degrees of hue from its neighbour. Region names carry a hint under them when the plot is at least 560 px wide: rumble, warmth, boxiness, body, clarity, air / hiss. The duplicate frequency caption under the graph is gone.
- The band settings sit in a panel docked under the graph, with a line in the band's colour from the selected handle to the panel. Its first row has the band number, Prev and Next and the band switch; the second has Type, Gain, Freq, "Width (Q)" and Slope. The band strip is one row when it fits and two near 900 px. One sentence describes the selected band, for example "Bell at 640 Hz · boosted, so it adds body around here."
- A footer under the strip shows the calibration status and the legend, which wraps under the status when the line is short.
- **Hold to hear original** plays your voice without the equalizer (tone and Auto-EQ) for as long as you hold the button, Space on the button, or B with the button or the graph focused. A note over the graph says "Hearing your original voice · callers hear it too · release to return", because there is one output. The equalizer comes back on release, when focus or the window moves away, on Stop, when the device is lost, when Voice Setup or Test my sound takes the audio, and before anything is saved on quit. A hold adds no undo step, does not change the unsaved-changes count and is never written to a preset. Any edit during a hold ends it and keeps the edit. The button is disabled while the audio is stopped, the device is lost or the equalizer is off, and its tooltip says why.
- Undo is in the page header, with its tooltip naming the step (`Undo <step> (Ctrl+Z)`). Beside it a chip counts the edits since the last save ("1 change since saved", "N changes since saved"), hidden at zero. It returns to zero after a save and when an edit, undo or redo brings the sound back to what was saved. A caption describes the latest edit when it is one band value or one stage switch, for example "Band 1 gain -3.0 → -5.0 dB · 12 s ago" or "Noise gate off · 2 min ago".

### Input analyser

- While the stream runs, the Equalizer graph shows the microphone's spectrum as a blue fill behind the EQ curves, so you can see where your voice sits against the bands you are shaping. The legend adds "Input analyser" in every view while it shows.
- The fill is the input before any processing. It rises at once and falls 20 dB in about 300 ms. The scale is fixed, with -90 dBFS at the bottom of the plot and -18 dBFS at the 0 dB line, so a quiet take looks quieter than a loud one.
- It shows only on the Equalizer page while the stream runs. On another page, in the compact window, while minimized and after Stop, nothing is read and the fill is cleared.
- The engine copies each input block into a 16384-sample ring and a worker thread runs a 2048-point FFT into 96 log-spaced bands from 20.7 Hz to 19.3 kHz. The copy does not allocate or lock, and a test checks that the output is bit for bit the same with the tap on, off and stalled, in the normal, bypass and raw-monitor paths.
- Two new diagnostics: `input_spectrum_dropped_blocks` counts blocks dropped because the worker fell behind (shown as `ISD` in the Health counters), and `input_spectrum_worker_failed` is set when the worker panics or cannot start. The stream keeps running either way. Both are in the diagnostics export.

### Command palette

- Ctrl+K opens a command palette over the page: a search field above a list of commands. Typing filters, Up and Down move, Enter runs the row and Esc closes it. It works from a text field on the page and does nothing while a dialog is open.
- Rows cover Start processing, Stop processing, Mute or Unmute, Run Auto Voice Setup and Test my sound; each stage switch; each built-in preset; and the gate threshold, compressor threshold, ratio and makeup gain, and limiter ceiling. For a setting, Left and Right change a draft by the setting's own step, Enter applies it as one undoable edit and Esc drops it.
- Each row says what callers hear: "Callers hear this." for changes to the sound, and "Callers hear nothing while it runs." for Test my sound and Auto Voice Setup, which mute the live output. A row that cannot run now stays greyed out. With no match the list says "No matching commands".

### Compact window

- A small window to keep beside a call opens from the tray menu ("Compact window") or with Ctrl+Shift+A in the main window. It shows the status, the health summary, the input and output meters, Mute, Presets, Expand and the latency. It has no Stop button.
- It stays on top of other windows; its "Keep on top" switch turns that off until you quit. While it shows, the main window hides without the "running in the background" notice, and the compact window has its own taskbar button and Alt+Tab entry.
- Closing it, or pressing Ctrl+Shift+A inside it, returns the main window to how it was: shown, minimized or in the tray. Without a tray icon it always brings the main window back. Expand closes it and shows the main window. Esc does nothing, so a stray key during a call moves nothing.

### Device loss and recovery

- When the audio runs but its callbacks have stalled, the Overview offers **Restart audio** ("Stops the audio and starts it again with the same microphone and output."). It is not offered while the engine waits to retry on its own, and it is not held back by the half-second lockout after a Stop.
- The device-lost Overview also offers **Choose another microphone**, a menu of the Input list with the current one ticked. Picking one stops the audio, selects that input as a pick in the Input list would, so it is saved the same way, and starts on it. It is offered while the engine retries, too. If the picked device is no longer listed, nothing stops and the status bar says "<name> is no longer in the Input list; refresh the audio devices".
- If the start on the new device fails, the page stays on the device-lost state with "AudioForge could not start on <device>, so the audio is stopped. Choose another microphone, or check that this one is connected and press Restart audio." and the sidebar reads "Stopped · microphone failed". The page also says "Callers hear nothing until the audio is back."

### Start and Stop

- Stopping live audio from the Stop button, File > Stop Processing or Ctrl+. asks first: "Callers will hear nothing until audio is started again." The choices are Stop audio (the default) and Keep running (Esc). It asks only when audio is running, no start or stop is in progress and the output is not muted. Quitting, ending the session, the automatic stop when AudioForge would record its own output, a lost device and its recovery, and Restart audio never ask.
- When the input clips, the Overview notice has two buttons. **Show me how** opens Windows Sound settings (`ms-settings:sound`); if it does not open, the notice says "Windows Sound settings did not open. Open Settings > System > Sound." **Remind me later** hides the notice until processing next stops or starts, and is not saved. Off Windows only Remind me later shows.

### Dialogs

- Auto Voice Setup, first-run setup, Auto-EQ Voice Tone, Latency Calibration and the listening comparison share one header: a glyph tile, the title, a subtitle that says where you are, an Esc keycap and a close cross. Esc and the cross run the dialog's existing cancel.
- Voice Setup reads "Step N of 5: <step>", and each step says Done, This step (or Recording now) or Next. While a take records it shows "N s of 10 s recorded", the input level and peak, and three checks: too quiet, clipped and too short. The checks only describe the take; the same analysis as before decides whether setup refuses it. "Your settings stay as they were until you apply the review." shows until the review. The reading prompt is now "Read for the full 10 seconds".
- First-run setup has a step rail that says This step, Done, Skipped or Not started, and the step names lose their numbers. "Optional. Also on the Settings page." sits under the advanced latency link.
- Voice Setup, Auto-EQ, the listening comparison and the recording window share one muted banner that starts with "Live output muted." The comparison's mute now starts a moment before its window opens, where it used to start when the window opened.

### Accessibility

- In the Windows contrast themes the selected sidebar row's name and focus ring use the highlighted-text colour on the highlight fill (14.4:1 in High Contrast Black and 15.1:1 in High Contrast White; both were 1.0 to 1.5:1). Selected and hovered command palette rows do the same. The check in a step mark and the CLIP tag use a new `text_on_mark` colour, which was 1.1:1 in High Contrast White. The meter colours follow system colours and measure at least 14:1 on their track, where they fell to 1.5 to 2.8:1.
- In the level history the output line is dashed and the input line stays solid, with matching legend swatches, so the two no longer differ by colour alone.
- Hold to hear original can be latched for a screen reader or a switch: one activation starts the original and the next returns to the processed voice. The button says which voice is playing and announces the change. A latch ends on Stop, on leaving the page, when the button is disabled and on any pointer, Space or B press.
- Voice Setup, first-run setup, Auto-EQ calibration and latency calibration announce each phase and status change once, a refused take is spoken, and warning banners announce when they appear.
- The main pages scroll with the arrow keys, Page Up, Page Down, Home and End. Arrows stay with the controls and text fields that use them.
- Health rows are Tab stops with a focus ring and show their tip on focus. The hint now reads "Point at or Tab to Drops or Recovery" instead of "Hover". Progress tracks expose their value as a percentage, and with animations off the busy track shows "Working". Card titles have the Heading role, and command palette rows have a press action.

### Internal

- CVE-2026-126360, quadratic-time `traceparent` parsing in `opentelemetry-api` 1.37.0, is added to the pip-audit ignore table beside CVE-2026-114603. Semgrep 1.186.0 still pins `opentelemetry-api~=1.37.0`, so the development lock cannot move to the fixed 1.45.2. Semgrep reads `traceparent` only from its own environment with tracing on, which `run_semgrep.py` never enables.
- CVE-2026-132276, backtracking in `wcmatch` 8.5.2 when an attacker-controlled name meets a multi-star pattern, is added to the same table. Semgrep 1.186.0 pins `wcmatch~=8.3`, so the development lock cannot move to the fixed 11.2, and Semgrep matches only this repository's own paths.
- The DeepFilter build lock moves `rustix` from 1.1.4 to 1.1.6 for RUSTSEC-2026-0486, which the Linux library pulls in through `tar` and `xattr`. Both build recipes replace a cached workspace lockfile whose hash `provenance.json` lists as superseded, as they already did for the manifest.
- The pinned ONNX Runtime 1.23.2 CPU files now download from Microsoft's signed `Microsoft.ML.OnnxRuntime` NuGet package, because the `microsoft/onnxruntime` GitHub repository returns 404. The files are byte-identical to the existing pins, and `api.nuget.org` is the only host allowed for pinned runtime archives.
- The source bundle fetches the ONNX Runtime 1.23.2 source archive from the project's `third-party-sources` release, because GitHub no longer serves it from the original repository. The file came out of the v1.23.0 source bundle and matches the existing SHA-256 pin.

## v1.23.0

### Upgrading

- 1.23.0 is the last release that converts old settings and preset formats; 1.24.0 removes those conversions and opens only presets saved by 1.23.0 or newer. If you are on an older version, install 1.23.0 first, start it once and quit it so it saves your settings in the current format, and open and re-save each preset you want to keep. The conversions cover the `MicEq` config folder used by 1.8.2 and older, `config.json` files older than schema 2, presets saved before 1.23.0 (down to unversioned ones), presets that store the EQ as plain band arrays or as a single combined stage, and latency profiles saved before route-aware calibration.

### Linux

- Linux streams ask PipeWire for a 512-frame quantum when neither `AUDIOFORGE_FIXED_INPUT_BUFFER_FRAMES` nor `AUDIOFORGE_FIXED_OUTPUT_BUFFER_FRAMES` is set, instead of leaving PipeWire at its 1024 default. The variables still override it, and an out-of-range value such as 0 leaves the choice to PipeWire. On one laptop with a loopback stand-in for the microphone, the delay from input to AudioForge Mic dropped from about 119 ms to about 67 ms with RNNoise, and from about 104 ms to about 52 ms in bypass. A real microphone adds its own capture buffer.
- The output queue is shorter. PipeWire runs the input and output callbacks in one cycle, so Linux now centers the queue on 15 ms instead of 35 ms. Windows is unchanged.
- The latency Health reports now includes PipeWire's own stream delay, two cycles of the callback size, which the queues never held. It read 7 to 41 ms low before; in the same runs it is now 2 to 8 ms above the measurement.
- A saved Linux latency calibration records the buffer size in its engine signature. On the first Start after the upgrade AudioForge refreshes the engine part and the signature and keeps the measured route latency, as it does for any engine change.
- The DeepFilterNet worker runs at realtime priority, requested the same way as the DSP thread: RTKit is asked from a helper thread for at most 100 ms, so a slow answer never looks like a stalled worker. `dsp_scheduling_degraded` also reads true while a worker waits for RTKit or was refused, and a grant that arrives late clears it.
- Device lists leave out other apps' PipeWire streams. The query gives up after 2 s, so a PipeWire daemon that never answers can't hang the list.
- SIGTERM and SIGHUP in the frozen build end the session cleanly, without the "Stop Audio and Quit?" question. Other signals, Ctrl+C included, do not. A SIGHUP that was already ignored, as under `nohup`, stays ignored.
- The frozen build no longer passes `LD_LIBRARY_PATH`, `QT_PLUGIN_PATH` and `QML2_IMPORT_PATH` to the programs it opens; a file manager launched from AudioForge used to load the bundle's Qt and fail. The QML import path the bundle sets now reaches each Qt Quick scene before the variable is removed.
- The native module and the bundled CPython libraries no longer carry the RPATH or RUNPATH of the machine that built them. The module is built with `maturin build` instead of `maturin develop`, whose editable build added the build directories to its RPATH; the release build clears the CPython libraries' RUNPATH with patchelf; and the bundle check now reads the RPATH and RUNPATH of every ELF file and fails on any entry that isn't relative to the bundle or points outside it.

### Sound

- Turning RNNoise back on while audio flows no longer clicks. The first frame after re-enabling used to be exact silence; it is now built from the current input, and the frame after it fades from dry to wet. Disabling RNNoise mid-stream still skips one frame.
- Auto makeup gain no longer steps. It changed once per block (about 4 dB at a block edge, 0.6 dB per loudness window) and held that value across the block; it now ramps toward each new target per sample, as the manual gain does.
- Auto makeup gain holds in digital silence. An all-zero window used to count as a loudness reading and could push makeup to its headroom cap; it now counts as no measurement, the gain holds, and the meter shows -100 LUFS.
- An input gap or a switch of processing path no longer resets the gate's chatter count, so Health and diagnostics keep earlier chatter. Only Start zeroes it.
- The limiter and true-peak limiter ignore a non-finite ceiling instead of treating NaN as 0 dB. The app never passed one.
- Steady-state output is otherwise unchanged. The compressor's gain reduction moves by at most 9e-15 dB.

### Audio recovery and diagnostics

- The Windows output-buffer probe has a 2 s limit. A probe stuck in the driver leaves the buffer unknown with code 0x800705B4 instead of blocking Start, and later Starts report the timeout at once. The probe opens the stream's real sample format instead of assuming 32-bit float.
- An output is refused for the rest of the session only if its short-period stream fails before it has filled 1 s of audio. A stream that ran longer and then failed is retried on the next Start. A stopped audio service counts as the device being gone.
- The low-period renderer waits for its render thread to report ready. If the thread fails to start or set up, the standard path takes over.
- A noise suppressor error no longer overwrites an input or output stream error. Before, a non-finite block during a restart back-off could replace the stream error, and recovery then rebuilt the suppressor and dropped the stream restart.
- A silent-output restart request is kept only while the current error code still asks for one.
- Stop and Start zero the per-run readings (latency, DSP time, levels, buffer lengths, noise floor, meters, VAD probabilities) instead of showing the last run's numbers.
- Start no longer writes a 0 ms engine latency into a route's saved latency profile.
- Diagnostics read the output-device buffer once per export, so `total_latency_ms` and `output_device_latency_ms` come from the same reading.
- Input clipping is counted once per block with the block's loudest peak, as the output side already was.
- On Linux, creating AudioForge Mic no longer waits more than 2 s on a failed create.
- `AUDIOFORGE_ENABLE_DEEPFILTER` and `AUDIOFORGE_ALLOW_EXTERNAL_DF` both accept 1, true, yes and on, in any case. The first rejected "on".

### Start and Stop

- Start from the File menu or Ctrl+Return right after a Stop is no longer ignored. The 0.5 s lockout now applies only to the Start/Stop button, from the last click on Stop.
- Latency calibration, Auto-EQ, Voice Setup and Test my sound borrow audio through one owner. If one of them can't stop the engine when it finishes, the window shows "Stopping audio failed: ..." and the next release tries again, where the dialogs used to drop the error and forget they owned the audio.
- Auto-EQ and Voice Setup stop audio at the end only if it still runs or a restart is pending.
- A dialog opened while a Start, Stop, refresh or recovery is in progress says "Audio is starting, stopping or recovering. Wait a moment and try again." Before, a dialog opened during a Start could start the engine a second time, and the window's Start then failed with "Already running".
- An error reading the route when a dialog borrows audio now shows the same message in all four dialogs; only Test my sound handled it before.
- Closing the "Stop Audio and Quit?" box without choosing a button cancels the quit. With no tray button it used to fail on the missing tray icon.
- An exception while the window redraws after Start or Stop goes to the app's exception hook instead of showing "Error Starting Processing".
- Guided Setup's stops no longer cancel a pending login start.
- While stopped, the window no longer re-syncs its controls every 250 ms tick. It does so when the stopped state changes, and after a failed start left Start disabled.

### Presets and settings

- Cancel on "Save your sound changes?" while loading a route-bound preset is now a cancel. The window used to say "The preset bound to this route is unavailable".
- A last-used preset that the engine refused once, or that hit an unexpected error while loading, is kept for the next launch. Before, one bad launch cleared `last_preset` and saved that. Only a missing or invalid preset clears it.
- A preset loaded at startup counts as restored, so its status is no longer replaced by "Ready".
- Edits and changes to the modified flag also redraw the undo and redo actions.
- Undo and redo that fail while committing a pending edit show the "could not be restored" warning instead of an uncaught error.
- A float in `config.json` that is outside its range is clamped into the range instead of being reset to the default and saved that way. A hand-edited `voice_setup_custom_p95_db` of 9.0 used to become 3.5. Non-numeric, boolean and non-finite values still take the default.
- The de-esser keeps its current values for any setting a call leaves out, as the other stages do. Preset loading passes everything, so presets are unaffected.
- The settings format and preset format are unchanged; presets saved by 1.23.0 are stamped 1.23.0, so 1.22.0 and older refuse them as newer.

### Voice Setup and Auto-EQ

- The headroom check refuses a band or chain setting that is present but not a finite number, instead of replacing it with a default and certifying settings other than the ones being checked. The message reads "The settings being checked hold an invalid value. Reset the affected controls and try again."
- Voice Setup refuses filtered noise or speech captures that contain NaN or infinity ("invalid data"). Before they slipped through and the clamp turned NaN into the upper bound, recommending a gate of -10 dB and similar.
- The noise reference measures RMS, peak and crest factor with the DC offset removed, so an offset no longer inflates the noise level.
- The spectrum's VAD window is exactly the samples that 512 at 16 kHz span. 48 kHz is unchanged; at 44.1 kHz the probabilities no longer drift.

### Health

- Health reads Rust's diagnostics through one parser, so the window, the export and the setup dialogs agree on a badly typed value. A boolean in a numeric field is no longer read as a number: `input_crest_factor_db: True` used to show as 1.0 dB and "Input: ALREADY COMPRESSED". The engine always sends the right types, so nothing changes in normal use.

### Dialogs

- The Auto-EQ calibration dialog, Voice Setup, the listening comparison and the Test my sound window are Qt Quick scenes, like the latency calibration and Guided Setup in 1.22.0. Voice Setup was the last setup dialog built with Widgets. Recording, analysis, applying, reports and the audio borrowing are unchanged, and so are the settings they recommend.
- The step header in Auto-EQ and Voice Setup is a row with an underline under the current step, read as "Step N of 3: name" and "Step N of 5: name". The groups are cards with uppercase titles, read as named groups, and the page spacing is 16 px instead of 10 px.
- Each picker has its caption above it and is read with its choice ("Tone preset: <choice>", "Output device: <choice>"), where it used to be read with a trailing colon and no choice. Row captions are no longer read on their own.
- Voice Setup's three number fields (Typical evening-out, Strongest squeeze allowed, Target loudness) have the caption above, a minus and a plus button at the sides and the unit after the number, and are read as "<name>: <value> <unit>". Up and Down step by 1, a typed number is taken on Enter or when the field is left, and the ranges (1 to 8 dB, 1.5 to 12 dB, -24 to -12 LUFS, two decimals) are kept. The two limits are still available only with Custom compression.
- The level-match option in the listening comparison is an on/off switch whose caption also toggles it. Enter on the focused switch flips it; before, Enter there pressed Keep.
- The progress bar is the shared bordered track, read as "N percent". While the Auto-EQ analysis runs it shows a block sliding along the track, where the Widgets bar showed Qt's busy bar.
- The level meter is as wide as its card and 120 px high. The time line ("Time remaining: 4s", "Complete") is the page's lead text size, and "Complete" is green. Voice Setup's phase line ("Capturing speech", "Recommendations ready") is the first line of the Recording card, centred and bold.
- Voice Setup's review lines and the lines for a weak capture are chips in the Recommended Settings card, with the same colours and hover text. The EQ comparison graph is drawn by the same code as before.
- Cancel, Retake, Compare Recording, Continue Anyway, Reject, Close and the recording window's Cancel use the plain button look instead of the semi-bold secondary style. The main button keeps the primary look.
- The passage can no longer be selected with the mouse.
- Tab goes first to the scrollable page, which shows a focus ring and scrolls with the arrow keys, Page Up, Page Down, Home and End, and then to the controls. A focused control scrolls into view.
- Enter outside a button (on the page, on a closed picker or in a number field) does what the main button says when it is available, where it used to press whichever button the dialog made default. A typed number is taken first. Enter in an open picker list only chooses.
- A button, picker or number field that hides or disables itself while it has the keyboard passes the keyboard to the page, so Tab keeps working.
- Tooltips also show on keyboard focus, and each is the control's accessible description, as are the hover texts of the warning, result and review lines.
- The minimum width of each dialog follows the text size; it was fixed (480, 500 and 480 px). The recording window grows to fit its prompt at large text sizes instead of wrapping.
- A scene that fails to load no longer leaves a half-built window. The dialog says "This window could not open." with the reason and closes as cancelled; nothing is recorded and no audio is borrowed or muted. "Test my sound" shows its usual "Recording did not work" message.
- In Voice Setup's final comparison, a comparison window that could not open now says "Final comparison could not open; previous settings put back" instead of reporting a declined comparison. The settings are still put back, and the report reason is `final_comparison_unavailable`.

### Window and dialogs

- On Windows the app no longer quits at launch with `OverflowError: int too long to convert` when the window icon's handle doesn't fit in 32 bits (issue 239, reported on 1.19.0 to 1.22.0).
- A device refresh that fails with any exception reaches the warning instead of escaping.
- The listening comparison's "No playback device" notice clears when a device appears.
- A window shown again after its shutdown ran, for example when a software-rendering relaunch fails, resumes the virtual-microphone watch.
- Calibration logs a warning when it can't read the processor's sample rate and assumes 48 kHz.
- `python -m mic_eq` shows the traceback of an ImportError raised while the app runs. A missing native core still prints the "Build the Rust core" steps and exits 1.

### Internal

- Start, Stop, recovery and mute, configuration apply and preset identity, the six stage states' write protocol, and the runtime diagnostics parser each moved out of the main window into their own module. Behaviour is as described above and saved formats are unchanged.
- Unused code is gone (the compressor calibration's leftover search machinery, an unused card widget, unused native methods), and some DSP per-sample work is cheaper.
- The release workflows re-check the tag before publishing, authorize dispatch in one shared action, and download assets through one bounded downloader; an asset already on disk is re-verified and fetched again if it fails. Nothing in the app changes.
- A Silero test fixture was updated for the per-sample makeup ramp.
- The Widgets stylesheet and layout helpers the setup dialogs used are gone (the step header, the progress, description, subdued, primary-button, step and status-chip styles, the accessibility helpers, the Widgets level meter and EQ comparison widget), along with the secondary button style. The dialogs share `Chip.qml`, `ProgressTrack.qml`, `NumberBox.qml` and one focus hand-off component. Nothing else in the app changes.
- The numeric ranges of the gate, noise suppression, de-esser, compressor and limiter settings live in one table in the Rust core (`rust-core/src/config_ranges.rs`). The live setters clamp to it, and Python reads it to validate saved presets and bound the controls, where the numbers were kept in `processor.rs` and in a Python dictionary. No range changed, and a preset can't be validated without the native core, as nothing else in the app runs without it.
- The shared analysis helpers (`clamp`, `band_mean`, `resample_poly`, peak finding), the offline VAD and the latency calibration analysis run in the Rust core instead of NumPy, step for step; results are bit for bit the same on every CPU (NumPy still designs the resampling filter and orders tied peaks), except the latency correlation, which goes through `realfft` and matches to rounding. Importing those analysis modules without the extension now raises ImportError.
- Chain-settings flattening and the headroom verdict that Auto-EQ, Voice Setup and compressor calibration use run in the Rust core, with the same thresholds, messages and return shapes.

## v1.22.0

### Latency display

- On Windows the latency in Health now includes the output device's own buffer and half a callback period, which the old figure left out (about 27 ms on the one output it was measured on). The output queue's share is averaged, so the figure no longer jumps by several milliseconds between readings.
- Until you measure the route, Health reads "at least N ms" and its tooltip says the figure is a lower bound; Measure Route Latency in Settings gives the full delay. With a saved route in use it still reads "about N ms", and saved route measurements are unaffected. Audio is unchanged.
- Exports gain `output_device_latency_ms`, `output_device_buffer_frames`, `output_device_period_frames`, `output_device_buffer_known`, `output_device_buffer_failure_code` and `latency_compensation_ms`. A zero buffer with a failure code means the device buffer could not be read and counts as 0.
- On Linux the figure has no output device term yet, since the buffer can't be read there. The tooltip says the buffer is not included.

### Health

- Right after a restart, Health could report "Gate: CHATTERING (0 times)", because a counter falling back to 0 counted as a recent event. A counter that goes down now ends its old event, and whatever the new stream has already counted is treated as new.

### Start and Stop

- Start is ignored for 0.5 s after a click on Stop. The single button swaps to Start about 120 ms after a stop, so a double-click on Stop used to restart audio. Login startup, first-run setup and the device-recovery start are not affected.

### Noise suppression

- With noise suppression off, a DeepFilterNet worker woke about 1000 times a second. After 500 ms without a frame it now polls every 3 ms, and the next frame puts it back on the fast poll, so the first frame after a pause is picked up up to 3 ms later.
- Turning RNNoise back on no longer replays audio from before it was bypassed. The first frame after re-enabling is silent, then output resumes. Before, the old audio came through the dry delay at partial strength and through the model's overlap frame at any strength.

### Dialogs

- The latency calibration dialog and Guided Setup are rebuilt in QML, the toolkit the main window uses. Their steps, order, saved progress and wording are unchanged.
- The minimum width grows with the text, so readings and labels are not cut off at large font sizes; the old fixed widths (440 px for Guided Setup, 460 px for calibration) stay the smallest size.
- Tab goes first to the scrollable page, which shows a focus ring and scrolls with the arrow keys, Page Up, Page Down, Home and End, and then to the controls. A focused control scrolls into view.
- Enter on a focused button presses it. With no button focused, Enter in the calibration dialog presses Accept when it is enabled and Run otherwise, and in Guided Setup it presses the main button when that is enabled.
- Screen readers read each reading once, for example "Total latency: 12.00 ms". The device pickers' names carry the current choice ("Setup microphone: <device>"), and the progress text sits under the bar and is read as its description.
- The tip on Guided Setup's mute switch also shows when the switch has keyboard focus. In Guided Setup, focus returns to the button that opened Voice Setup or latency calibration when it closes.
- Guided Setup's texts can be read through UI Automation. With the old dialog those reads timed out.
- If either dialog fails to load, you get a short "could not open" message and the details go to the log.
- The About window title carries the version, so UI Automation and screen readers can read it.

### Linux

- Realtime priority that RTKit grants after the 2 s wait now shows in diagnostics. Before, the thread could run at realtime while diagnostics said normal priority. An answer left over from an earlier start is ignored.
- After `xdg-desktop-portal --replace`, the global mute shortcut binds again. Before, it stayed dead until AudioForge restarted. The portal starting for the first time does not trigger a second bind.
- The D-Bus session address that AudioForge builds from `XDG_RUNTIME_DIR` is now percent-escaped, so a path containing `,`, `;` or `%` works.

### Settings and presets

- The config schema stays 2 and the preset format is unchanged; presets saved by 1.22.0 are stamped 1.22.0, so 1.21.0 and older refuse them as newer.

### Internal

- Unused code is gone: native methods the app never called, re-exports, unused parameters and duplicate helpers. Behaviour, output and saved formats are unchanged.
- Semgrep suppressions in Rust test code now sit on the lines they cover, and a Guided Setup scroll test waits for the layout to settle after a status change. No production code changed.
- `aur_package.py` writes the `PKGBUILD` and `.SRCINFO` of `audioforge-bin` with LF line endings on every platform; makepkg refuses CRLF.

## v1.21.0

### Output delay

- Output to VB-CABLE and other VB-Audio devices on Windows opens on a 128-frame audio engine period (about 2.7 ms at 48 kHz) when the device offers one and its mix is 32-bit float at the stream's rate and channel count. Every other output keeps the standard path. The period applies to every app using the device. If the shorter stream fails while running, that device uses the standard path until the app restarts. Setting `AUDIOFORGE_FIXED_OUTPUT_BUFFER_FRAMES` to anything, 0 included, keeps the standard path.
- Windows keeps less audio queued for output when no resampler runs: 15 ms on 10 ms callbacks and 8 ms on callbacks up to 6 ms, instead of 35 ms. Degraded scheduling keeps the older target.
- With a USB microphone and DeepFilterNet, the delay from the microphone to CABLE Output drops from about 198 ms to about 134 ms. VB-CABLE's own delay moves by about 10 ms between starts.
- A saved route latency reads high until you measure it again, by up to about 48 ms on VB-CABLE. This affects the displayed estimate only, never the audio.

### Starting

- A start plays silence until the output queue holds one callback's worth of audio plus 15 ms, which removes the dropouts most starts logged in their first half second. This applies on Windows and Linux.

### Diagnostics

- Exports gain `output_low_period_frames`, `output_low_period_failure_code`, `output_largest_callback_frames` and `output_sustained_callback_frames`.

### Settings and presets

- The config schema stays 2 and the preset format is unchanged; presets saved by 1.21.0 are stamped 1.21.0, so 1.20.0 and older refuse them as newer.

### Internal

- About 66 duplicate test functions and their repeated setup are gone, with no change to production code.

## v1.20.0

### Linux

- AudioForge runs natively on 64-bit Linux with PipeWire: Ubuntu 24.04 or later, Fedora 40 or later, Debian 13, Arch, and distributions based on them. It ships as an AppImage and as a tarball whose `install.sh` adds it to the application menu. Arch users can instead install the `audioforge-bin` AUR package once it is updated after the release, which unpacks the tarball under `/opt/audioforge`.
- While AudioForge runs it adds an **AudioForge Mic** microphone (mono, 48 kHz) that other apps record from, so Linux needs no virtual cable. Setup picks **AudioForge Mic Input** as the output. The microphone exists only while AudioForge runs and is built again if PipeWire restarts. AudioForge doesn't make it the system default, but with no other microphone connected the desktop may.
- AudioForge refuses to record its own microphone. While AudioForge Mic is the system default, Start with **Follow system default** as the input says no microphone is available, and a running session stops once. Press Start after connecting a microphone. Diagnostics export a count as `own_microphone_refusal_count`.
- The device lists show PipeWire's device names, offer "Follow system default", and leave out sink monitors and AudioForge's own microphone.
- `audioforge --toggle-mute` (`AudioForge.exe --toggle-mute` on Windows) mutes or unmutes the running copy and never starts a second one. The application menu entry has the same **Toggle Output Mute** action, and `gapplication action io.github.FueledByRedBull.AudioForge toggle-mute` reaches it too.
- The global mute shortcut asks the desktop for its key through the XDG GlobalShortcuts portal, which KDE Plasma, GNOME 48 and later, and Hyprland provide. With no portal, or if the desktop refuses the key, the status line says so and names the `--toggle-mute` command to bind in your keyboard settings.
- Login startup writes an XDG autostart entry, under the same rules as the Windows shortcut. In an AppImage the entry names the image file, not its mount.
- The processing thread asks RTKit for realtime priority, and so does PipeWire's callback thread. If RTKit is missing or refuses, the processing thread keeps running at normal priority and diagnostics say so.
- The tray icon needs a panel that shows StatusNotifierItem icons, and it appears when the panel starts after AudioForge, for example at login.
- Settings and presets live in `~/.config/AudioForge`, or in `$XDG_CONFIG_HOME/AudioForge` when that is set to an absolute path.
- Level advice names your sound settings instead of Windows.
- Source builds accept Python 3.14 as well as 3.13.

### Noise suppression

- A noise model chosen in the short window while Start was still building its first engine could show as selected while the previous model kept running. It now applies once the stream runs. This includes a change made by loading a preset, by undo or redo, or during an automatic restart.
- If the engine for that model fails to load, the previous model keeps running and the status line says to choose the model again and to check the model files or use Help > Export Diagnostics. The warning shows once per dropped selection. Diagnostics count them as `noise_selection_dropped_count`, shown as NSD in the Drops tooltip.

### Python

- The build and the packaged app move from Python 3.13.15 to 3.13.17. The corresponding-source manifest's OpenSSL pin follows CPython's build files, from 3.0.21 to 3.5.9; neither bundle ships OpenSSL.

### Settings and presets

- The config schema stays 2 and the preset format is unchanged; presets saved by 1.20.0 are stamped 1.20.0, so 1.19.0 and older refuse them as newer.

### Internal

- Windows stays on cpal 0.17.3 and its audio code is unchanged. Linux uses cpal 0.18.2 with its PipeWire host and RTKit support, and ONNX Runtime loads at run time there through `ORT_DYLIB_PATH`.
- Presets and the autostart entry are published without replacing a file that appeared in the meantime. Where the filesystem refuses hard links, publishing falls back to an exclusive create.
- `python/tools/build_deepfilter.py` builds `libdf.so` from the same pinned recipe as `build_deepfilter.ps1`, and `release-assets.json` records it with its attestation, beside the pinned Linux ONNX Runtime.
- `build_linux.sh` and `python/tools/linux_package.py` build, check and package the Linux bundle. The bundle leaves out the system's audio, D-Bus, Kerberos, graphics, font, glib and C++ runtime libraries, refuses FFmpeg and host libraries outside a licence allowlist, and is gated by `evaluation/release-bundle-path-baseline-linux.json`.
- `python/tools/aur_package.py` writes the `PKGBUILD` and `.SRCINFO` of `audioforge-bin` from a release's `SHA256SUMS.txt`.
- CI gains a `linux` gate that runs Clippy, the Rust tests and the pytest shards on Ubuntu 24.04. It isn't a required check yet.
- Release package builds the Linux tarball and AppImage with a pinned appimagetool and runtime. Each gets a manifest and a metadata sidecar, and promotion checks them against the candidate run, the tag commit and the `libdf.so` build record, then publishes seven release files instead of five.
- `release-hardware-qualify-linux.yml` qualifies the tarball on a self-hosted Ubuntu 24.04 runner under the same master-only and role rules as the Windows hardware workflow.
- `license_inventory.py --platform linux` collects the Linux dependency notices, and the source manifest covers the Linux build, including the AppImage runtime's static libraries.
- The Windows bundle filters QtDBus after analysis, since only the Linux tray watcher imports it.
- CI restores `df.dll` from the Actions cache, keyed on the recipe, `release-assets.json` and the toolchain pin, and verifies it after every restore. Package check and Release package still build it every time.
- `build_deepfilter.ps1` finds `dumpbin` with `vswhere`.
- Release package checks the corresponding source before it builds and compresses the source archive at `-mx=5`.
- The throwaway upgrade-baseline MSI is built uncompressed through `build_msi.ps1 -CompressionLevel`; the shipped MSI is built as before.
- Two slow test files move to lighter pytest shards.
- `weekly-checks.yml` re-downloads every pinned source archive, rebuilds the runtime assets and runs the Python and RustSec audits each Monday. `cache-cleanup.yml` deletes a pull request's Actions caches when it closes.
- `zizmor` runs over `.github/workflows` in CI, and Release package hands step outputs to its scripts as `AF_*` variables instead of writing them into run text.
- The dev lock moves msgpack from 1.2.1 to 1.2.4 for CVE-2026-114613. It comes in through cachecontrol, and nothing in the app uses it.
- CVE-2026-116684, CVE-2026-116685 and CVE-2026-116686, all in the `mcp` 1.29.0 that Semgrep pins exactly, join the dev-audit ignore table beside CVE-2026-59951, and Dependabot ignores `mcp`. `check_workflows.py` fails once the lock stops pinning 1.29.0.

## v1.19.0

### Noise suppression and recovery

- DeepFilterNet and DeepFilterNet LL stay available (RNNoise remains the default model) and now run their inference on a worker thread of their own, so a slow frame no longer stalls the audio path. RNNoise is unchanged.
- If the DeepFilterNet worker returns a bad frame, panics, exits or stops answering, audio passes through unsuppressed and the reason shows in diagnostics.
- A corrupt DeepFilterNet model or a failing frame no longer ends the app: the bundled `df.dll` is rebuilt with panic unwinding and its exports return an error instead of aborting.
- Each DeepFilterNet model is checked against its pinned size and SHA-256 before it loads, and non-finite input is zeroed.
- DeepFilterNet latency now includes the worker's hand-off time: the labels read about 15 ms for DeepFilterNet LL and about 35 ms for DeepFilterNet, up from 10 and 30.
- A noise model chosen while the stream is starting now reaches the running engine.
- The suppressor's starvation clock restarts when suppression is re-enabled or the processing path changes, so the first small block after a pause no longer raises a false backend failure.
- The audio engine is now the only stall detector and restarter; the separate Python stall check and restart path are gone.
- Restart waits grow with each attempt (0, 2, 5, 10, 20, then 30 s at most) and reset only after both streams have delivered for 10 s. A device that opens but stays silent is no longer restarted every 6 s, and suppressor rebuilds are at least 10 s apart.
- A silent output restarts the engine when it holds exact digital zeros for 1.5 s while the input is above -35 dB. It no longer reads a level, so loud steady noise and quiet speech are left alone.
- A stall restart now reads "Audio restarted automatically after: audio stalled; you may have heard a short gap".
- Recovery pauses while the latency, Auto-EQ and Voice Setup dialogs are open, and a restart that comes due waits until they close.
- Start, Stop, device listing and recovery run on a worker thread, so the window stays responsive and the engine controls lock until the call finishes.
- A Start click during a recovery poll waits for it, and a Stop that wins the race cancels a pending recovery instead of reopening the devices.
- The loudness meter resets in place when the processing path changes, so nothing is allocated on the audio thread.

### Voice Setup

- A questionable room-noise recording (unsteady, partly matching the voice, or with speech in it) no longer refuses the whole setup. The gate and noise suppressor keep your current settings, Auto-EQ, the de-esser and the compressor are judged as for a usable recording, and automatic loudness stays off.
- With no current gate, the factory gate stands instead of one tuned on a questionable recording.
- The review says why: "Noise suppression and the gate were not tuned because the room-noise recording was not steady. Your current settings are kept."
- An invalid recording, a weak voice-to-noise ratio, a low capture score, the final headroom check, and a silent recording with no pauses to measure the room from still refuse.
- Noise-suppression and compression candidates are analysed on a worker pool and share renders, so Auto Voice Setup finishes sooner with the same decisions.
- The dialog shows "Analysis in progress" instead of "Complete!" while it analyses.

### Window and interface

- A Muted pill sits in the top bar, and the tray icon shows a muted variant while audio is muted.
- **Ctrl+M** mutes inside the window and does not auto-repeat; **Ctrl+Alt+M** stays the global shortcut.
- The mode picker takes an alert look in Bypass and Raw, and keeps a visible cue under Windows contrast themes.
- Stop stays available while a stream restart is pending.
- A Windows sign-out or shutdown never waits on the unsaved-changes question or a failed save, and Voice Setup, Auto-EQ, latency calibration and the listening comparison close without asking. A cancelled sign-out leaves closing as it was.
- Quitting from the hidden tray state runs the same shutdown as closing the window: window geometry and settings are saved and audio stops.
- Changing one device picker saves only that picker, so the other picker's temporary fallback no longer overwrites the device the app said it would wait for.
- Device labels put the `[#n]` marker (shown only when devices share a name) and `(Default)` before the name, as in `[#2] (Default) Name`, so identical devices stay apart when a picker cuts off the end. Saved device keys are unchanged.
- A failed save, a missing or broken startup preset and an unplugged saved device stay in the warning banner until resolved, instead of flashing in the status line.
- Undo and redo of a preset load restore that preset's name, file and saved state along with its settings.
- After a failed configuration the engine stops on the engine worker, not the window thread; if that stop fails, the status bar says so until something replaces it.
- Open Presets Folder warns when the folder is missing.
- The startup-failure dialog shows the log file in use, and the renderer failure screen says whether audio is still running and how to stop it.
- Every control's hint also opens on keyboard focus, and every control exposes its tooltip as its accessible description.
- The recovery chip reads "paused during setup" while a setup dialog is open.
- Control edges and switch and slider tracks keep at least 3.35:1 contrast against their surfaces.
- One focus ring marks every focusable control and the rail, and a focused rail button no longer looks hovered.
- Stage cards follow signal order for Tab and screen readers in every layout, and dialog buttons follow their visual order.
- Preset names, device names and status text show as plain text and are never parsed as markup.
- Dialog labels that change text no longer carry fixed accessible names, several buttons take their accessible names from their visible text, and Guided Setup shows errors and successes in the right colours.
- A slider value set through an accessibility tool now commits; a drag still commits once.
- The device pickers give up width before the Muted pill pushes Stop out of the top bar.

### Settings and presets

- A leftover migration marker no longer blocks saves on every launch. An unrecognised marker, a missing legacy folder, a failed "staged" write and a marker that cannot be deleted each finish, retry or clear it. No user files are deleted, and a config folder stranded as a partial copy is moved back first.
- Logging resolves the config folder before it creates `logs`, so it can no longer make a pending migration look finished. While a migration is pending the log goes to `%TEMP%\AudioForge\logs`, its first line gives the reason, and `crash.log` is not opened.
- The migration warning names the reason a migration failed, and also shows when the settings file exists but the migration is still pending.
- The config schema stays 2 and the preset format is unchanged; presets saved by 1.19.0 are stamped 1.19.0, so 1.18.2 and older refuse them as newer.

### Internal

- Promote and both hardware workflows fail unless they were started from `master` by someone with the admin or maintain role.
- Promote runs as two jobs. `verify-candidate` has a read-only token, no persisted credentials and runs everything that executes candidate code; `publish-release` alone can write, sits behind the `release` environment and re-hashes the staged files before publishing.
- CI and Release package build `df.dll`, fetch the models and run the Rust tests with DeepFilter enabled; a skip line fails the job.
- `package-check.yml` builds the bundle and MSI on pushes to master and on pull requests that touch packaging paths, then runs the package smoke checks. It publishes nothing.
- Release packaging runs are grouped by release tag, or by commit when no tag is given, so runs for different tags no longer cancel each other.
- `check_workflows.py` parses the workflows and checks that each gate exists, is unconditional, sits in the right job and runs in order.
- Semgrep runs the Trail of Bits, elttam and Apiiro rule sets from clones at pinned commits.
- The dev lock moves certifi, filelock and setuptools past their advisories, and `github/codeql-action/upload-sarif` moves to 4.39.0.
- CVE-2026-114603, a ReDoS in the `opentelemetry-api` ~=1.37.0 pin that Semgrep imposes, is added to the pip-audit ignore table beside the `mcp` entry, and Dependabot ignores `opentelemetry-api`.
- The Rust audio processor is split into ordinary modules instead of one file stitched together with `include!`.
- The realtime source scan lives in `rt_scan.rs`, flags more blocking and allocating calls, ignores comments and strings, and checks every non-test function in the DSP sources against a reasoned allowlist.
- The verified VAD model cache is keyed by path, size and modification time, so a model replaced at the same path is checked again.
- Objects the QML scene reads keep their class's metaobject and the QML types are registered once per process. This fixes an intermittent access violation when one process builds many windows.
- New evaluation reports carry a common `decision` block, and `check_evaluation_hygiene.py` rejects a malformed one.
- Bench tools share their helpers, build info records HEAD and a `git_dirty` flag, and reports are written with two-space JSON.
- `evaluate_deesser_corpus.py` fits the clip stage on the out-of-fold frame scores it is thresholded and reported on; the shipped coefficients are unchanged.
- `analyze_voice_setup` checks every raw capture it is given for clipping, not only when both captures are passed.
- Duplicate tests and unused Python code are removed, and Pyright resolves sibling imports in `python/tests`.

## v1.18.2

### Window and interface

- Closing the window, **Ctrl+Q** or **Quit AudioForge** in the tray while audio runs and close-to-tray is off asks "Stop Audio and Quit?": Quit, Keep Running in Tray (only while the tray icon shows) or Cancel.
- Keep Running in Tray hides the window for that close only and leaves the close-to-tray setting alone.
- Don't ask again counts only once a Quit goes ahead, and **Settings > Tray and background > Ask before quitting while audio is running** turns the question back on.
- A Windows sign-out or shutdown never asks.
- Stop no longer sits beside Mute: the top bar reads Mute, the mode picker, Start/Stop.
- Windows contrast themes are followed: while one is on, the window takes the system colours; otherwise the dark look is unchanged.
- Changing the contrast theme while AudioForge runs puts a restart note in the status line.
- Under a contrast theme the peak-hold line takes the window text colour, and the EQ band numbers and the clip label keep dark text on their colours.
- A switch flipped with the Windows UI Automation toggle command (used by some screen readers and voice control) now changes the setting, not only the screen; this fixes the known issue in the 1.18.1 notes.
- A switch acts only while it is enabled and returns to the setting's state if the change is refused.
- Text in the main window's controls follows the app font, and none is under 12 px.
- The route row stacks below 1200 px, and the band editor keeps two columns only from 1400 px so the gain fader keeps its width.
- Switched-off stages show an Off badge instead of dimming.
- Each view has one primary button, and text stands in when the icon font is missing.
- Banners and status messages are announced, and banners sit under the top bar.
- The rail and meters have label-first accessible names with roles; nothing was checked with a real screen reader or voice control.
- Tooltips appear sooner; the help (?) tips open from the keyboard and close on Esc or when focus leaves.
- The page scrolls to keep the focused control in view, picker popups stay inside the window, and open Advanced sections survive a layout change.
- Reduced motion no longer slows the meters or stops the level trace.
- Meter accessibility text changes only when its words do, and the level trace stops while the window is hidden.
- Locked device pickers and Refresh say why they are locked.
- A failed device listing shows a warning instead of an "Error:" entry in the list.
- The gate's voice-detection rows read Voice threshold and Voice pre-gain.
- Start, Stop and Export diagnostics name their shortcuts in their tooltips.
- Health advice names where each setting lives.
- The tray tooltip fits Windows' 127 characters.
- Pressing Start with no output selected says to choose one in the Output list.
- The Auto-EQ chip is shorter, with its numbers in the tooltip.
- The band editor hides Q and slope when the filter does not use them.
- Settings rows for the startup preset and device presets show the current choice.
- The listening comparison keeps **Keep Proposed** and **Reject Proposed** in view and says the live output is muted.
- The live-output-muted notice in Auto-EQ and Voice Setup shows only while a recording mutes the output.
- The latency dialog shows Total latency and Confidence, with the other readings behind Show details.
- Peak hold and the clip strip run on elapsed time.

### Settings and presets

- The config schema is now 2, for the new `confirm_quit_when_live` key; version 1 files migrate on load and presets are unchanged.
- 1.12.0 through 1.18.1 find the newer format, run on their defaults, keep a recovery copy, show "AudioForge found a newer config format. It was preserved; settings changes cannot be saved until this build is upgraded." and will not save over a settings file this version has written.
- The preset format is unchanged; presets saved by 1.18.2 are stamped 1.18.2, so 1.18.1 and older refuse them as newer.

### Internal

- `build_msi.ps1` accepts the WiX Toolset 7 OSMF EULA only with `-AcceptWixEula` (the release workflow passes it) and checks the switch before downloading anything.
- numpy is bounded to `>=2.5,<3`, and both manifests declare MIT.
- The project source archive is compared member by member (name, type, mode, link and content hash) against a fresh `git archive`, so a different git version or compression no longer fails it.
- Source and asset downloads stream with a byte cap and delete a partial file.
- Promote and hardware runs check out `refs/tags/<tag>` and fail unless HEAD is the tag commit.
- `check_workflows.py` rejects risky triggers, input-derived expressions in run text, unpinned `python-version`, pip-audit ignores in any flag order and a missing DeepFilter `cargo audit`.
- `check_versions.py` requires a changelog heading for the release.
- Release provenance binds the Silero model and both ONNX Runtime DLLs.
- The semgrep scan lists registry packs only: it loaded no rules from the three GitHub repository URLs and reported no error, so those collections never ran.
- The DeepFilter build recipe extracts once and records the `dumpbin` version, so an existing local `df.dll` attestation is stale; rebuild it with `build_deepfilter.ps1`.
- Evaluator and tool edge cases are fixed: hardware matrix, de-esser and resampler evaluators, `health_check.py --allow-recovery`, `self_test.py` retries, the hygiene check and the screenshot tool.
- The README gains steps to verify an unsigned download, and its screenshots are regenerated.

## v1.18.1

### Audio engine and Health

- The de-esser no longer clicks when switched on or off, an EQ or de-esser filter retargeted mid-fade no longer steps, and a hum notch retuned by less than half its bandwidth keeps its filter state and leaves less residual hum.
- Audio after an output dropout fades in over 64 frames, and mute, unmute and the end of a recording or probe fade the same way instead of stepping.
- One non-finite sample after the downstream chain is zeroed and counted (`downstream_non_finite_count`), and it no longer leaves the compressor not compressing for the rest of the session.
- A panic on the audio thread is recorded and restarts the engine; restarts after a panic, stall, stream error or resampler failure name their cause instead of passing as a suppressor rebuild.
- 24-bit integer input devices (I24 and U24) work; the input buffer is sized from the device's rate, and a device that reports zero channels or a zero rate fails at start.
- If Windows refuses the multimedia scheduling request, the engine runs at normal priority instead of failing to start (`dsp_scheduling_degraded`).
- The gate, de-esser and compressor apply their settings in one step, and the engine ignores NaN and infinite values.
- The Silero model must match its pinned SHA-256, a `VAD_MODEL_PATH` that does not exist is an error, and `df.dll` loads without the current directory or `PATH` in its search.
- Health no longer shows "ALREADY COMPRESSED (0.0 dB)" on plain room noise; the crest factor is measured over the meter window, not one audio block.
- The limiter's duplicate oversampler is gone: about 27% less true-peak CPU, same output.

### Window and interface

- The recording check in Voice Setup and the calibration dialogs runs off the GUI thread, shows "Checking the recording...", and drops its result if the dialog was closed.
- Quit from the tray rolls back every open dialog before the save prompt.
- A minimized window no longer trips the renderer watchdog.
- A preset that fails to read because of a locked file keeps its place as the last preset.

### Settings and presets

- An invalid or newer-schema `config.json` keeps one recovery copy instead of a new one on every launch.
- Saves retry a brief sharing violation and give up at once on a read-only file, so the window no longer stalls.
- A preset name that sanitizes to the same file name as another preset gets its own file, so the overwrite prompt names the right preset; Windows device names and very long names are handled.
- A deeply nested route key or an oversized saved window geometry no longer discards the whole `config.json`.

### Diagnostics

- The export gains `downstream_non_finite_count`, `output_resampler_error_count`, `rejected_control_value_count`, `dsp_scheduling_degraded`, `auto_makeup_error_present` and `vad_worker_error_present`; it stays at schema version 3, and `rt_error_name` now reports the engine's real error names instead of `other`.
- Qt and QML warnings and errors reach `app.log`, repeated exceptions and Qt messages are counted and logged sparsely with a total at exit, and a second launch never opens the log.
- A Rust panic in the native core reaches the app as an ordinary error, and the portable app adds only its bundle folder to the DLL search path.
- The single-instance lock and activation pipe are named per Windows account SID, so 1.18.1 and a running 1.18.0 or earlier do not see each other; close the old version first.

### Internal

- Held-out cohort evaluation is replaced by a public bench set with golden and invariant tests, the five 1.18.0 study switches and their evaluators are removed, and the audible-change rules now separate transition fixes from tuning.
- Shared helpers replace repeated engine code, unused benchmarks and setters are removed, and CI checks the build without default features and the formatting of the included processor files.
- Tests no longer touch the real profile and fail on unpatched modal dialogs.

## v1.18.0

### Voice Setup and Auto-EQ

- No Voice Setup or Auto-EQ decision changes. Three changes built behind off-by-default switches (keeping your EQ when only the tone change is refused, a by-band tonal check, an RNNoise default strength of 0.7) failed their gates on held-out recordings, and two later ones (keeping your compressor when only the compressor fails, a lower level-check limit) were never evaluated. All five switches stayed off and were removed in 1.18.1; `evaluation/README.md` covers the three that were evaluated.
- Apply Suggestions after Auto-EQ abstained no longer replaces your correction EQ with a flat one or switches a disabled EQ on.
- The level check's too-quiet advice says a higher level would push the loudest moments past the limit, not that they would clip.
- The line "Everything else below still applies." is gone from the tone line after an Auto-EQ error.
- Weak captures now carry stable cause codes in the diagnostics export (`snr_under_6_db`, `snr_under_8_db`, `speech_under_2_s`, `spectrum_fallback`, `noise_reference_not_usable`, `capture_quality_low`, `weak_capture`); free-text messages still never leave the app.
- Test my sound, Auto-EQ and Auto Voice Setup mute the live output while recording, as before, and now say so.

### Window and interface

- If the renderer never starts and the software-rendering restart cannot start, AudioForge stays open on an error screen that says the restart failed, instead of quitting.
- Closing Guided Setup during its level check stops audio processing if the check started it.

### Settings and presets

- A preset with an integer too large for a float no longer stops the main window opening, and in `config.json` only that value falls back to its default instead of every setting resetting.

### Diagnostics

- The export stays at schema version 3; `main_control_tab_index` is no longer exported, and settings files that still have it or `main_splitter_sizes` load as before.
- Uncaught exceptions go to `app.log` and hard crashes to `crash.log`; in the packaged app a main window that fails to open shows a dialog pointing to the log.
- Health and Guided Setup's route check no longer report a fault when output drift retiming trims a few samples; the export still carries `jitter_dropped_samples`.

### Internal

- Retired finished evaluator tools and unused code, plus CI and audit housekeeping.

## v1.17.0

### Window and interface

- The classic widget view and the `AUDIOFORGE_QML` setting are removed; `AUDIOFORGE_QML=0`, the 1.15.x workaround, no longer has any effect.
- If the Qt Quick view cannot start, the main window shows a plain error screen with Qt's reason, Export diagnostics and Quit, instead of the classic view.
- If Direct3D 11 cannot start and the window stays blank, AudioForge restarts itself with `QT_QUICK_BACKEND=software` and saves no rendering choice; it does not restart while audio is running.
- The status bar's Health indicator names the most serious problem and fits at the minimum window size, advice clears when processing stops, and the status dot shows muted.
- While the output is muted, the Output row says so and stops counting toward the verdict, and the OUT meter reads MUTE.
- Keyboard and screen reader support improved: Return and Enter activate controls as Space does, Up and Down step a fader, the EQ gain fader reads in decibels, and toggles, tabs and pickers announce their state. Nothing was checked with a real screen reader or voice control.
- Undo no longer starts with a phantom "Manual processing edit" after a device or input-mode change, and Ctrl+Z and Ctrl+Shift+Z in a value box with no text edit to undo go to the app's undo and redo.
- A click on a read-only value box no longer shows the editable border, the Drops tooltip no longer says "Right-click to reset", and the EQ help says "Delete resets the selected band" again.
- Guided Setup reopened from Settings after it was finished is no longer offered at every launch after a close, pause, quit or crash. 1.15.3 has the same bug.

### Audio engine and Health

- Start no longer counts three or four output dropouts that lost no samples; start-up underruns are counted separately as `output_priming_underrun_total`. A packaged development build from before this release's last three fixes ran an hour on a real USB microphone, output muted, without dropouts; the release build was not run on audio hardware.
- Changes to the limiter ceiling, release or careful-output mode now apply in Bypass and Raw monitor too, not only Normal. The bug predates 1.16.0.
- The OUT meter's CLIP tag stays dark whenever the limiter is on, in every mode, and lights when it is off.
- Reported latency in Bypass and Raw monitor no longer includes the lookahead limiter and no longer stays at an old value.
- The Drops row shows gate chatter as the gate chattering instead of an engine fault.

### Diagnostics and packaging

- The export stays at schema version 3 with no renamed fields: `view` is `quick` or `error`, `classic_reason` is `none`, `bridge_failed`, `qml_not_ready`, `scene_graph_error` or `no_renderer`, `graphics_api` can be `software_after_failure`, and the runtime diagnostics gain `output_priming_underrun_total`. Qt's message text is never exported.
- Development: classic view code removed, tests moved to the Qt Quick view, and CI and release checks tightened.

## v1.16.0

### Voice Setup and Auto-EQ

- Both dialogs start with a three-second input level check that says whether the microphone is too hot, too quiet or silent and what change to make; a hot or quiet level can be continued anyway, silence cannot.
- One stray full-scale sample no longer rejects a take: clipping needs a flat top of about 125 microseconds or more, or over 20 separate hits, and in testing every take clipped by 1 dB or more was still refused (`evaluation/README.md`, "Voice Setup capture clip rule").
- Setup results are in plain words, each capture veto says what was withheld and what to do, and the confidence percentage moved from the headline to a tooltip as a capture-quality score.
- The Review page draws the proposed EQ over the current one, stays filled after verification, says when Apply will switch the EQ on, and shows makeup gain for manual-makeup compressors.
- Both dialogs report how a run ended to the main window; a later Cancel or refused retake no longer overwrites a refused or advisory result.
- Fixed: the final check and compressor calibration never ran inside the app, so every release from v1.13.0 showed "Advisory recommendations only".
- Bypass is handled like Raw monitor: analysis and verification run the normal chain, where verification used to "accept" a render of nothing.
- "Compare Recording" before Apply uses the EQ that Apply writes, including the tone layer.
- Controls come back after a failed or rejected capture, Retake and Compare after a failed or rolled-back verification take, and the stale-context and declined-switch messages say what happened.
- Consonant-dulling advice is computed only when the suppressor is on and suggests DeepFilterNet LL only to RNNoise users.
- When no correction meets the headroom rule and the current EQ is itself over it, Auto-EQ offers the largest scale no worse than the current EQ (or nothing), and the refusal says by about how much the level is too high.
- Auto-EQ refuses clipped, silent and non-finite takes at capture and checks the normal processing path even in Bypass or Raw monitor.
- The tone modes are named "Subtle" and "Full strength" with stored values unchanged, and the help text no longer says the EQ is calibrated to your voice and microphone.
- Spectrum analysis is several times faster with identical results.
- The Auto-EQ fit no longer needs SciPy; in a few cases it can propose different settings than 1.15.3, by about as much as SciPy differs from itself (`evaluation/auto-eq-solver-port-2026-10-report.json`).
- After the second recording passes, the main button opens the final comparison, and "Apply & Verify Again" shows its ampersand.

### Meters, Health and clipping

- Meters now see samples at exactly full scale, which the old input clip counter ignored; they read sample peaks, not true peaks.
- The IN and OUT peak lines catch transients between updates (OUT before the limiter), and a CLIP tag shows once full scale is reached six times within three seconds; a single touch is a "peaks too high" warning. The tag counts reaches of full scale, so it can light on takes the clip rule accepts.
- The OUT CLIP tag stays dark while the limiter runs and lights when it is off or does not run (Bypass, Raw monitor).
- Health says what to do: input peaks near the top of the range advise lowering the microphone level, and output at full scale with the limiter off shows red and says how much to lower makeup gain.
- The device activity, dropout, buffer, backend and recovery lines are reworded with their numbers, and Drops no longer says "needs attention" when nothing dropped.
- In the classic view the Health chips word-wrap at 1280 px.

### EQ graph

- Each enabled band draws its own curve (correction layer dashed, fixed input filter dotted) under a thick total curve of what the signal really gets; hover reads out frequency and gain. Adaptive cleanup's high-pass and notches are not drawn.
- Double-click a handle, or press Delete or Backspace on the selected band, to reset it as one undo step.
- Bypass and Raw monitor show "EQ not running": Bypass draws the fixed input filter, Raw monitor a flat curve.

### Main window

- At the smallest window size the Mic page no longer runs under the level meters, long preset names shorten with a tooltip, and the status line shortens its texts.

### Diagnostics and packaging

- The export is now schema version 3, adding `setup_result` (kind, outcome, reason codes, bounded numbers; never message text) and `interface` (Qt Quick or classic view, why classic, graphics backend).
- SciPy is no longer a runtime dependency and moves to the `dev` extra (1.18.0, the only version tested); the portable bundle is about 55 MiB smaller.
- The product resampler re-check passes all 11 predefined checks (`evaluation/resampler-quality-2026-10-report.json`).
- Development: closed-decision tools and unused code removed, a new WAV reader for the development tools, and CI jobs run in parallel.

## v1.15.3

### Window and interface

- The window reopens where and how it was closed, including maximized. The saved position was restored as a different rectangle from the one that was saved; it now uses the same one and keeps the title bar on screen. The saved position also records whether the window was maximized, and settings from earlier versions load as before. Restoring AudioForge from the tray, or starting it a second time, no longer shrinks a maximized window.
- The Stop button could stay disabled while audio was running. Start and Stop now follow the same processing state.
- The IN and OUT level meters in the main (Qt Quick) view stopped repainting after their first frame in 1.15.2. They repaint on every reading again.
- In the main view, a refused noise-suppression backend switch shows the "Model Switch Failed" box and a successful switch confirms in the status line, as the classic view does.
- In the main view, dragging an EQ band handle no longer turns into scrolling the page after a short distance. Pages no longer scroll under a mouse drag (the wheel, the scroll bar, keyboard focus and touch still scroll them), so a click that moves a little on a button or switch is no longer lost. A drag whose pointer is taken away is finished where the band stands instead of being left open.
- In the main view, clicking a control that is partly scrolled out of view no longer moves the page under the pointer; on the EQ graph that jump also moved the band.
- Clicking an EQ band handle selects it without changing the band, and a drag moves the handle by the pointer's travel instead of first jumping to the pointer. A drag cancelled with Escape puts back the whole band, including an octave bandwidth. This applies to both views.
- In the main view, Escape cancels an edit in a value box instead of leaving the typed text to be applied later, and the read-only gain readout no longer blocks the mouse wheel after it has been clicked.
- With the Qt Quick view active, the classic widget view is no longer built unless it is needed: with `AUDIOFORGE_QML=0`, or when the Qt Quick view cannot load or stops rendering. This is an internal change; controls and layout are unchanged.

### Voice Setup

- Setup no longer stops at the room-noise step on a microphone or headset that delivers digital silence when nobody speaks (GitHub issue 82). It continues with a note, takes the noise estimate from the pauses in the voice recording, and gives a silent voice recording a clear message to check that the microphone is not muted and the right input is selected.
- A room-noise recording that is unsteady, for example from a gate that opens now and then, continues with a note that setup will be more cautious, instead of asking for a retake that cannot help. A recording that is too short, clipped or unreadable is still retaken.
- Clipped or unreadable recordings are refused as soon as they finish, with a plain instruction to record again, instead of failing after the voice step.
- When peaks at the requested loudness leave less headroom than the final check requires, Voice Setup lowers the loudness target by whole decibels until the check passes, and the review says so. If no allowed loudness passes, the proposal is left as requested.
- Where the limiter is on, makeup is automatic and the voice is not too hot for makeup, the final check and verification let the limiter take up to 3 dB off the loudest peaks. Anywhere else the earlier rule holds, and the final true-peak stage keeps its limit. Evidence: `evaluation/voice-setup-loudness-fit-2026-10-report.json` and `evaluation/voice-setup-limiter-allowance-narrow-2026-10-report.json`, summarized in `evaluation/README.md`.
- For a microphone that is too hot for any makeup, the review now advises lowering the input gain and says by about how much is still missing at the lowest loudness. Earlier versions said only that final full-chain headroom validation did not pass.
- Verification's tonal check no longer counts what the noise suppressor removes as a tonal error. It had rejected setups whose EQ was as intended, most often with RNNoise at full strength and with DeepFilterNet. When noise suppression is on, the check now reads the same recordings rendered through the same chain with only the suppressor switched off, at the cost of two more renders per verification (about 2 s); every other verification finding is unchanged, and a wrong EQ is still caught. Its first design, measuring against the suppressor's own output, was rejected on held-out simulated users; this second design passed on new speakers. Evidence: `evaluation/voice-setup-verification-tonal-check-2026-10-report.json`.
- Verification now says when noise suppression is dulling consonants, by about how much, and suggests lowering its strength or, unless it is already in use, using DeepFilterNet LL. It is advice shown with the result and does not change the verification decision. It was checked on held-out simulated users; a lower default RNNoise strength was tested on the same users and not adopted. Evidence: summarized in `evaluation/README.md`.
- Capture reliability is decided by explicit conditions (noise-referenced SNR, active speech duration, spectrum fallback, noise-reference status) rather than by caps applied to the capture-quality score. This change alone does not alter which proposals are recommended or when automatic makeup is offered; the loudness fit and the limiter allowance above do. The capture quality shown for a weak capture is no longer capped, and the review now separates "too few voiced frames for a stable spectrum" from "overall capture quality is low".

### Diagnostics and packaging

- The diagnostics export includes the input RMS and peak levels, so a microphone that is silent at rest shows up in a support report.
- The portable bundle no longer ships the unused `scipy.integrate`, `scipy.interpolate`, `scipy.ndimage` and `scipy.stats` subpackages (the app calls only `scipy.optimize`) or unused Qt plugins: the Direct2D platform plugin, seven image-format plugins (ICO stays), the TLS backends, the touch plugin and the network-information plugin. Package smoke fails if any return, and its source check rejects imports of those SciPy modules, or of `scipy.signal`, from `python/mic_eq`.
- The packaged startup smoke test now runs a real Auto-EQ fit, so both SciPy solvers must load and converge.

## v1.15.2

- Open new windows at 1440 x 960 where the screen allows it; preserve saved window sizes.
- Attach health labels and menu controls before showing them, preventing tiny standalone windows from flashing during startup.
- Keep the classic interface's preset and setup actions inside compact windows by arranging them in two rows.
- Include the Windows timezone helper required to inspect login shortcuts in the packaged app. Startup smoke tests now exercise a real temporary shortcut without changing login registration.
- Exclude unused Pythonwin/MFC UI bindings from the portable bundle.

## v1.15.1

- Route choices, transport actions, settings and health/status presentation now notify both views directly, without polling hidden widgets. The Quick EQ graph uses the shared graph model and painter directly.
- Consolidate processing control metadata and document desired versus DSP-applied values.

- Share processing settings and commands between the Qt Quick and classic views. The Quick view no longer constructs hidden EQ, gate, de-esser, compressor, limiter or noise-suppression controls. The existing graph, meters, dialogs and rendering-failure fallback remain.
- Preserve exact preset values, coalesced edits, undo and rejected-write readback across both views. Failed native recovery keeps processing blocked until a complete configuration is successfully reapplied; queued EQ graph edits cannot overwrite newer numeric edits.
- Flush queued changes before saving a preset, and cancel superseded edits before taking a rollback snapshot. A failed replacement restores the last accepted sound, and a rejected slider value is never saved.

## v1.15.0

### Sound and dynamics

- Turning the limiter off or on no longer jumps the audio timeline: both limiter stages stay in the signal path at unity gain, so engine latency is the same either way. Turning it back on, or lowering the ceiling, while audio is above the ceiling applies the new ceiling to already-queued audio at once as a gain step, without true-peak overs.
- Turning the compressor off or on ramps its gain over 10 ms instead of stepping, and re-enabling starts from fresh detector state. Offline previews and verification renders now fade the same way when the compressor is toggled mid-render, and a stream starts with the compressor and EQ already in their configured state.
- Re-enabling the EQ no longer replays filter ringing frozen when it was bypassed.
- The fade-in after an output dropout now lands at the dropout instead of about 7 ms later.
- Limiter lookahead scoring no longer shifts already-aligned audio; the corrected qualification still selects 0.5 ms.
- Auto Voice Setup's and the offline previews' simulations gate each 10 ms block with the newest speech-detection result finished before it, as the live engine does; they previously used a result that finished inside the block, which made VAD gate modes look slightly better than they are live.
- Auto Voice Setup evaluates gate and noise-suppression candidates with compression bypassed, then calibrates compression and validates the full chain. It checks noise following speech without resetting the gate or suppressor, and rejects candidates that make settled post-speech noise at least 1 dB louder than the current settings.
- Remove three Voice Setup score penalties already enforced by its safety gates. Scores and ordering of eligible candidates are unchanged; failed candidates' diagnostic scores can differ. The existing qualified selection policy remains in use.
- Recovery after a capture gap discards partial input frames and stale suppressor overlap. The recovery fade starts when valid delayed audio arrives, rather than being spent on the suppressor's empty output prefix.
- Share threshold-only compressor calibration between setup and evaluation, and separate the existing slow automatic makeup controller from compressor detection and gain smoothing. Render/state parity is preserved; the rejected multidimensional search remains in the offline evaluator.
- Align wet-output gate compensation with RNNoise and DeepFilter LL delay, preserving the gated input sent to each neural model and the existing dry mix. The supported routes improve phrase onsets while retaining the qualified quiet-pause behavior; Standard DeepFilter receives no compensation.
- Auto de-essing now uses notch-complement power concentration and a shared spectral-background reference to respond to persistent harsh resonances. Voice Setup adds a signed spectral-curvature model for persistent evidence. Manual, disabled and zero-cap behavior remains unchanged, and the recorded preservation gates for ordinary and bright speech pass.
- Register the Windows audio worker with MMCSS Pro Audio after initialization and before streams start. Registration failure aborts startup through the existing cleanup path; shutdown checks same-thread reversion, with best-effort cleanup on unwind.

### Interface

- The main window is rebuilt around cards. A rail on the left switches between Mic, Health and Settings. The top bar holds the input and output pickers, the processing mode, Mute, and one Start or Stop button. The menu bar is gone: preset actions are on the Presets button, the old Options and Help menus are cards on the Settings page, and every keyboard shortcut works as before.
- Each processing stage (noise suppression, noise gate, de-esser, compressor, limiter) is a card with a switch in its header. The controls used most are visible; the rest are under Advanced. The limiter has its own card. No parameter, range or default changed.
- The equalizer shows a larger graph with named frequency regions and one color per band. Click or drag a handle to select a band, then edit it in the single row under the graph, which replaces the grid of ten slider columns. Tone presets and the reset actions moved into the card's menus.
- Auto Voice Setup shows one step at a time (Target, Room noise, Voice, Review) with its buttons fixed at the bottom. The Review step describes the recommendation in plain language and shows what each setting was before; hover a line for the measurements behind it.
- Auto-EQ Voice Tone follows the same steps (Set up, Record, Review) and explains its result in plain language, with the measurements in tooltips.
- Guided Setup and the route latency window use the same cards, switches and button placement as the rest of the app.
- The Health page gives one sentence of advice for the most serious warning, then lists the Signal and Stream checks one per line, each marked OK, Needs attention or Problem. Open Technical details to see the raw counters and to export diagnostics or reset the drop counter.
- Test my sound, on the Mic page, records five seconds and plays back the raw recording and the result of the current settings. Output is muted while you listen.
- The noise suppression card shows the last six seconds of input and output level while processing runs, and a warning on the card if the selected backend is unavailable.
- Input mode and input cleanup moved from the device row to Settings > Audio input.
- Number fields no longer show step arrows. Type a value, use the arrow keys, or scroll.
- Undo and Redo are buttons beside Presets.
- The main window is drawn with Qt Quick, so the portable bundle now includes the Qt QML and Qt Quick libraries. Set `AUDIOFORGE_QML=0` to use the widget view. AudioForge also switches to the widget view, with a notice in the status bar, if the Qt Quick view cannot start.

### Desktop and setup

- Add a default-off login shortcut for packaged copies under Settings > Tray and background. A login launch stays in the tray, waits up to 60 seconds for the exact saved devices, and preserves output mute. Missing devices never select replacements automatically; Windows can disable a configured shortcut. Installer and Windows-shell lifecycle checks remain outstanding as documented in [RELEASING.md](RELEASING.md#login-startup-lifecycle).

### Auto-EQ

- Target curves are described as tone presets, and the Auto-EQ window is titled Auto-EQ Voice Tone. Speech alone cannot measure a microphone's response (a new study confirms it), and the Adaptive layer's voice-balance inputs saturate for nearly every real voice, so Adaptive is effectively a gentler fixed version of each preset.

### Dependencies and CI

- Update Semgrep to 1.179.0, PyJWT to 2.15.1 and urllib3 to 2.8.0 in the development lock, clearing the PyJWT and urllib3 advisories that failed the dependency audit; the development audit no longer needs an ignore.
- Update github/codeql-action/upload-sarif to 4.38.2.
- Migrate the interface and package to pinned PySide6 Essentials/Addons and shiboken6 6.11.1, with component notices, a corresponding-source manifest and Qt library replacement instructions. Previously published PyQt6 packages retain their GPLv3 terms.
- Reuse the native 48 kHz K-weighting filter for setup loudness analysis, and use NumPy for latency correlation, analysis/playback resampling, Welch spectra and spectral peaks. Numerical checks preserve the existing behavior. Load SciPy only when fitting Auto-EQ; its qualified solver remains a runtime dependency.
- Fix release Rust tests to find the pinned Python packages, pin Qt/PySide corresponding-source downloads to an approved mirror without changing their hashes, and refresh the package allowlist for the PySide/QML migration.
- Keep packaged startup smoke tests from writing persistent QML or graphics caches into the per-user MSI installation path.
- Validate candidate workflow and run-attempt identity in the shared provenance verifier for both portable and MSI promotion, replacing duplicate workflow checks while retaining exact-artifact and corresponding-source verification.
- Add per-component bundle-size reporting and retain both DeepFilterNet models. The measured portable tree is larger; startup and idle-memory comparisons remain unqualified.
- Omit QML editor type descriptions from the portable payload, retaining all runtime QML modules, controls and plugins.
- Add `dev.ps1` bootstrap, run, test and offline doctor commands using the existing pinned tools and hash-locked requirements. Bootstrap preserves incomplete environments; system prerequisites are installed separately.

### Evaluation and repository

- The earlier fullband EARS/DEMAND study kept the gate before noise suppression and rejected a speech-presence replacement under causal VAD timing. Those results remain unchanged; the separate wet-output compensation follow-up above retains the existing gate rules and neural input.
- Removed nine superseded evaluation reports, the evaluators of closed decisions, and the published v1.12.0-v1.13.0 release notes (they remain on GitHub Releases and in tagged source).
- Evaluation hygiene checks a released report at the first release that shipped it unchanged, so later code changes no longer force edits to released evidence.
- The original October studies on simulated users (VoiceBank speech, DEMAND noise, synthetic rooms) kept the then-current behavior where a predefined rule did not support a change: a simpler fixed-grid Auto-EQ fitter, microphone correction from speech, fixed Adaptive-layer offsets, turning the gate off or to VAD Assisted under a neural suppressor (it costs 4-7 dB at phrase onsets but keeps long pauses 6-10 dB quieter), and refitting the de-esser's setup model (its realtime auto mode barely acts on a persistently harsh voice).
- Before the check-ordering repair above, Auto Voice Setup's gate and noise-suppression tuner never changed settings for simulated users although a tested candidate was clearly better for about half of them: its absolute checks graded the frontend through an uncalibrated compressor. The relative checks and fitted selector tested in that study failed their predefined rule and remain rejected; the historical report is unchanged.
- Adopt the audio follow-up under an explicit user-approved timing exception: one mandatory component-event p99 was 1.2151 ms against a 0.5 ms limit. All 294,000 complete kernels in that study were below 10 ms (candidate maximum 5.8616 ms). The component failure, earlier timing failures and unresolved total added-route cost remain recorded in [the follow-up report](evaluation/audio-followups-2026-10-report.json); this is not a passing component-budget result or a live-hardware/package qualification.

## v1.14.0

### Sound and dynamics

- Measure compressor presence from a real 2 kHz presence band instead of low-frequency energy, capture single-sample peaks at 48-192 kHz, and apply the attack and release settings in one gain smoother instead of two.
- Make Adaptive Release's Base Release change the applied release, keep adaptive state when unrelated compressor controls change, and smooth manual makeup-gain edits instead of stepping them.
- Ramp limiter gain across its 0.5 ms lookahead instead of applying an instant step; output true-peak overshoot remains zero.
- Base the de-esser's voice reference on a separate 250-2000 Hz body band instead of subtracting overlapping band levels, and remove two abrupt detection steps.
- Clear stereo alignment history across input gaps so stale audio cannot leak into mono output.
- Calibrate compression by threshold only and keep the current settings when no candidate qualifies; a missed loudness target now blocks Apply. The expanded compressor search failed held-out qualification and stays disabled.

### Calibration and EQ

- Auto Voice Setup now changes gate and noise-suppression settings less often (4 of 66 evaluation cases instead of 19), because candidates are scored through the updated compressor; every safety and speech-preservation gate still passes.
- Audition and apply one immutable merged EQ candidate; changing current settings invalidates it. Apply stays disabled when native headroom validation is unavailable.
- Show EQ interaction warnings from each band's actual filter type, enabled state, and slope, and count enabled pass and notch filters as active.
- Share one typed EQ parser across live and offline native paths, and return contiguous float32 arrays from native renders.

### Devices, settings, and health

- Recover only the selected input and output devices instead of falling back to defaults, surface resampler failures for safe recovery, and keep resampler buffers intact on reset.
- Apply configuration while muted with synchronous rollback, and cancel captures without blocking the window.
- Match VAD threshold controls to the engine's 0.30-0.70 range.
- Validate current-schema presets strictly, keep exact values behind rounded controls, migrate a legacy startup preset name only when it is unique, and record every logical edit, including processing mode, in undo history.
- Separate current health from cumulative history, show unavailable meters instead of stale values when stopped or failed, and skip redundant UI refreshes.
- Include bounded correction and tone EQ data in diagnostics exports.

### Packaging and CI

- Verify downloaded runtime assets and attestations before replacing installed copies.
- Upload Semgrep results to GitHub Code Scanning from trusted pushes with valid Windows file URIs.
- Ignore only the dev-only PyJWT JWK Set advisory (CVE-2026-102274) in the development dependency audit until Semgrep permits the fixed PyJWT; the runtime audit has no exceptions.

## v1.13.0

### Calibration and comparison

- Preserve the recorded voice's spectral shape with bounded tonal targets. Add Warm / Full Voice with restrained upper presence in Adaptive and Static modes; keep Natural / No Added Tone neutral.
- Keep calibrated Auto-EQ and editable tone in separate stages, including custom filter types and slopes; tone edits preserve matching microphone calibration.
- Validate recording quality before optional fitting smoothing, retain invalid-capture checks, and score final EQ with the optimizer's normalized data and weights after headroom reduction.
- Fit EQ before compression on the selected input processing. Score compressor candidates with the requested auto makeup and causal speech/noise and loudness-control evidence, reusing the rendered input.
- Evaluate bounded gate/suppression choices across available models alongside proposed dynamics. Retain current settings when held-out evidence is inconclusive, and use runtime only as a feasibility limit so CPU timing does not change sound rankings.
- Use causal, detector-matched VAD decisions and an explicit candidate set; distinguish later-segment evidence from independent whole-pipeline validation.
- Validate candidates and adjusted verification settings through the combined cleanup, gate, suppression, typed EQ, and dynamics chain using the original capture and applied settings. Keep unsafe headroom advisory; lower target loudness and rerun.
- Reuse a valid verification take for bounded, stage-specific adjustments, explain failed checks, tolerate minor peak limiting, and restore the previous sound if verification cannot converge. Require approval of the final verified candidate.
- Save all seven verified stages, show whether calibration still matches the route/settings, and preserve capture validity when applying from Raw switches to Normal.
- Compare one passage through current and proposed full processing, with accurate scope labels, aligned switching, Stop, playback-device refresh, and a separate saved preview destination.
- Reuse aligned suppression renders across mix strengths, keep native initialization off the Python interpreter lock, run compressor candidates in bounded parallel batches, and show analysis stage and candidate progress.

### DSP and speech detection

- Correct short-burst true-peak limiting with longer peak detection and smoothed lookahead gain. Final peak protection adds 6.25 ms at 48 kHz compared with the previous implementation.
- Match Raw and limiter-disabled preview safety to live processing, honor global EQ bypass and gate/suppressor settings, retain level matching through shared peak protection, measure raw true peak correctly, and measure headroom before either limiter acts.
- Keep de-esser subbands inside narrow cutoff intervals and remove the zero-gain dead zone from EQ fitting.
- Use the supplied sample rate throughout offline EQ fitting and quality checks, matching native responses at 44.1, 48, and 96 kHz. Include input resampling delay in reported engine latency outside 48 kHz.
- Keep sample-based automatic makeup metering active, correct its loudness feedback, and include speech/noise evidence and limiter feedback in full-chain previews and verification.
- Reject unsupported typed Python preview approximations and report failed correction snapshots without clearing the correction layer.
- Reject VAD results across stream discontinuities. On queue overflow, drop the whole analysis block, mark the gap, drain stale samples, and reset recurrent context; also reset worker history across Normal/Bypass/Raw input interruptions.
- Recover VAD after sustained near-full-scale audio and quieter clipped passages by clearing recurrent history at a level drop or sustained low-confidence speech ending, preserving buffered audio and source timing.
- Reset VAD gate history with the stream, exclude unavailable probabilities from noise learning, and adapt the floor by elapsed audio instead of callback count.
- Apply VAD pre-gain changes during processing, use automatic thresholds consistently in VAD Assisted detection/attenuation, and retain the manual threshold when VAD is unavailable.
- Match the confidence marker to the selected VAD threshold and distinguish VAD Only noise-floor tracking from its speech-confidence opening threshold.

### Daily use and packaging

- Add opt-in close-to-tray, tray mute, and a Windows global mute shortcut; show background status in the tray and activate the existing window on a second launch.
- Unify Normal, Bypass, and Raw in one processing-mode selector and keep technical health counters behind Details.
- Separate Save from Save As, offer Save/Discard/Cancel before replacing unsaved settings or quitting, and restore the previous sound if configuration fails.
- Handle refused or failed startup/device writes without false success or blocking the main window. Require explicit replacement of a missing saved output rather than silently selecting default speakers.
- Discard overdue parameter updates when newer controls apply, preventing delayed timers from restoring old values after a UI stall.
- Upgrade ringbuf to 0.5.2 to address the previous queue dependency's RustSec advisory.
- Validate finite evaluation metrics and declared implementation-source hashes.
- Include Qt Multimedia corresponding source and remove unused FFmpeg media components from the portable package.

## v1.12.1

- Show saved/modified preset identity and distinguish complete sound presets from EQ templates.
- Recover from invalid Last Used presets with defaults and a visible explanation.
- Keep user mute independent of calibration/recovery, with explicit save-failure feedback.
- Remember microphone-specific preferences and keep device selectors aligned with running streams.
- Guide first-run routing, speech/clipping checks, and voice calibration; keep latency optional.
- Preserve calibration capture identity, rollback and Undo; reject stale or incomplete results.
- Handle failed route, latency, onboarding and window-state writes without claiming settings were saved.
- Reset compact health indicators correctly after processing stops.
- Deduplicate corresponding-source inputs, reuse existing validation helpers, and consolidate public downloads into five files.
- Improve README downloads, routing instructions, screenshots, badges and help navigation.

## v1.12.0

- Discard stale Auto-EQ results after retakes, keep analysis targets fixed, and
  enable applied EQ with Undo support. Retry incomplete Voice Setup results and
  clear outdated calibration diagnostics after processing edits.
- Remember newly saved presets for Last Used startup, refresh preset menus on
  opening, and distinguish a saved preset from a failure to remember it.
- Match Voice Setup analysis and verification to the applied limiter settings,
  run second-passage verification off the UI thread, and restore temporary
  calibration evidence on rollback and Undo within the same capture context.
- Allow route selection inside first-run setup, disable compression in Minimal
  Processing, and clarify preset scope, bypass, and latency-reporting labels.
- Keep analysis workers alive until completion, cancel obsolete work cooperatively,
  and release the Python GIL during offline native processing.
- Preserve damaged configuration and incomplete migrations, prevent accidental
  preset replacement, and handle malformed presets at their shared load boundary.
- Validate offline DSP inputs, isolate real-time allocation test accounting, and
  apply click-safe EQ bypass transitions through the production processing path.
- Prevent noise-model discovery from crashing on a closed inherited stderr pipe.
- Prevent DeepFilter failure during sustained digital silence; qualify actual
  input stream rates, detect backend failures during the hardware soak, and
  attribute results to the verified archive's source revision.
- Restore full Windows device names, including microphone model names.
- Reduce VAD CPU use and avoid output underruns caused by stale queue-length checks.
- Preserve quiet detected speech in VAD Only mode without applying the disabled
  level threshold; retain level fallback when VAD is unavailable.
- Add per-user Windows MSI packaging alongside the portable distribution, explicit
  Windows runtime dependencies, and bundled dependency license inventories.
- Strengthen release failure propagation, provenance verification, hardware
  coverage checks, and retry-safe draft publication of the tested artifacts.
- Pin supported build tools and prepare release documentation before publication,
  using generated sidecars for artifact measurements.
- Move the build runtime to CPython 3.13.15, replace the unused DirectML payload
  with CPU-only ONNX Runtime, and build DeepFilter from pinned source.

## v1.11.4 - 2026-09-01

- Aligned RNNoise wet/dry frames at partial strength and added bounded recovery
  for stale VAD, failed suppressors, and active-input/silent-output stalls.
- Corrected multichannel phase-safe routing, DC-invariant phase correlation,
  de-esser reduction limits, compressor block-peak metering, and setup peak
  warnings.
- Corrected spectrum smoothing, partial-SNR confidence, headroom-derived
  metadata, sparse loudness labeling, and fallback SNR scaling.
- Flushed and aligned offline DSP simulations, corrected processing-order and
  sample-rate timing evidence, and refreshed every affected evaluation report.

## v1.11.3 - 2026-08-28

- Reduced limiter lookahead from 2 ms to 0.5 ms after a corrected paired,
  delay-flushed evaluation passed every predefined safety and quality gate.
- Made multichannel input phase-safe by default for new and invalid settings
  while preserving saved explicit channel choices.
- Replaced block-reset output drift interpolation with a stateful retimer that
  preserves fractional phase and sample history across callbacks.
- Corrected filter reset state, adaptive-cleanup timing and reset behavior,
  RNNoise initial strength, final true-peak limiter release propagation, and
  VAD backlog, freshness, ownership, and hold timing.
- Strengthened exact-artifact health qualification to select Standard
  DeepFilter and require its expected latency, successful inference, and
  finite non-silent output.
- Made PyInstaller failures terminate the build, added a native
  production-output regression harness, and refreshed all source-bound
  evaluation evidence. The corrected limiter evaluation now selects 0.5 ms;
  other retained/rejected decisions are unchanged.
- Removed unused Rust and Python APIs, obsolete package-root evaluation
  exports, and the retired local TODO-index generator.

## v1.11.2 - 2026-08-03

- Restored the one-row device, action, and health layouts at the default window
  width. The default 1280x850 window no longer needs an outer scrollbar.
- Kept the ten EQ bands in a responsive 5x2 layout at ordinary widths, with no
  horizontal scrolling or clipped controls.
- Separated level-meter ticks from their labels so the top mark reads `0`
  instead of looking like `-0`.
- Made the visible runtime-counter chip concise while retaining every detailed
  counter in its tooltip and accessibility description.
- Added regression coverage for the default viewport, minimum-size scrolling,
  meter geometry, and runtime-diagnostic presentation.

## v1.11.1 - 2026-08-03

- Clamped restored and default window geometry to one available display.
- Added responsive device, processing, status, splitter, EQ-band, and preset
  layouts. The UI no longer requires an ultra-wide or multi-monitor window.
- Removed hidden horizontal clipping from the Cleanup, Dynamics, Auto-EQ,
  Auto Voice Setup, latency, and first-run workflows.
- Sized numeric controls for their legal values and let long labels, diagnostics,
  and combo-box options wrap or elide safely.
- Applied one explicit dark application palette with automated contrast checks.
- Added layout regression coverage from 900 to 1920 pixels wide and refreshed
  the deterministic screenshot path to use the production palette.

## v1.11.0 - 2026-08-02

- Added versioned manual bell, notch, shelf, high-pass, and low-pass EQ bands.
  Added selectable 12-48 dB/octave pass slopes and exact native curve rendering.
- Added constrained mouse and keyboard graph editing with click-safe runtime
  updates and preset migration.
- Added route-bound presets using stable Windows endpoint identity,
  duplicate-name ordinals, reconnect-safe resolution, and migration provenance.
- Added a resumable first-run shell over route setup, latency calibration, and
  Auto Voice Setup.
- Added full-processing undo/redo, explainable Auto-EQ abstention, privacy-safe
  diagnostics export, accessibility contracts, and sanitized screenshots.
- Reworked release qualification around one hash-bound build, exact-artifact
  validation, hardware qualification, and promotion without rebuilding.
- Added system-UCRT enforcement, bundle manifests, archive provenance,
  44.1/48 kHz resampler gates, and native 48 kHz DeepFilter evidence.
- Revalidated processing order with reproducible objective benchmarks. Neither
  candidate passed its predefined gate, so the incumbent order remains.
- Revalidated limiter lookahead. Shorter settings did not provide the required
  material latency reduction, so the 2 ms limiter remains.
- Rejected cross-take confidence injection, sparse type-selecting Auto-EQ, and
  separate correction/tone stages after their held-out gates failed.
- Hardened evidence freshness, malformed-input handling, preset endpoint and
  backend resolution, monotonic latency timing, and setup cancellation.
- Increased output-queue reserve by 10 ms. The exact package then passed the
  strict 30-minute route test without post-warmup loss or recovery events.
- Re-ran source-bound Auto-EQ, DeepFilter, diagnostics, filter-type, and UI
  evidence. Rejected candidates stayed rejected, and DeepFilter retained its
  30 dB attenuation and zero-beta production setting.

## v1.10.1 - 2026-07-29

- Fixed DeepFilter partial-strength wet/dry comb filtering by delaying the dry path to the measured model latency (480 samples for Low Latency and 1440 for Standard), with allocation-free reset, switch, and 0/50/100% mix-contract tests. Disabled or unavailable Standard now reports only its actual one-frame passthrough latency instead of two nonexistent model-lookahead frames.
- Replaced the implicit 80 dB DeepFilter attenuation limit with an explicit internal 30 dB operating point and zero post-filter beta, selected on a 12-language paired clean/noisy corpus. Evaluation reports now record exact model/runtime configuration, assets, latency, P99 timing, clean preservation, and listening status.
- Routed latency-calibration probes through AudioForge's selected CPAL output, kept capture and output sample rates distinct, separated route/engine/total latency, refreshed profiles when engine configuration changes, and added optional fixed-buffer negotiation with safe driver-default fallback.
- Removed the duplicate Python RBJ EQ implementation; graph rendering now calls the exact native Rust filter topology, with parity coverage across bands, frequency, gain, Q, and sample rate.
- Added preset value provenance, portable corpus manifests, evaluation-contract validation, release trend records, full-chain golden regression, dynamics-aliasing diagnostics, real-speech auto-makeup evidence, and held-out Auto-EQ confidence-threshold calibration.
- Experimentally rejected suppressor-before-gate, EQ-before-de-esser, shorter limiter lookahead, and current upstream Xiph RNNoise as defaults under predefined quality, clean-preservation, runtime, and size gates. Existing processing order, 2 ms limiter lookahead, and `nnnoiseless` remain unchanged.
- Made release-asset hydration use one manifest-owned fallback tag, added CI drift detection, upgraded/pinned GitHub Actions to Node 24 revisions, and added sustained hardware, package, and executable validation gates.

## v1.10.0 - 2026-07-29

- Upgraded Silero VAD from v5.1.2 to v6.2.1 and corrected the ONNX adapter contract: each 512-sample frame is now preceded by the documented 64-sample rolling context, and the recurrent `stateN` output is required rather than optionally looked up under a wrong name. Shipped 1.9.0 builds had silently run the model with truncated input and a frozen recurrent state; the repair and the model upgrade were evaluated as independent decisions on a speaker-disjoint labeled corpus, and both passed their retention gates (held-out speech-event recall improved from roughly 62% to 96% with fewer noise-only false openings).
- Added startup model-contract validation so an incompatible VAD model fails loudly instead of silently degrading, plus Platt-scaled probability calibration fitted on the calibration split and verified on held-out captures.
- Recalibrated downstream VAD consumers against corrected inference and migrated an exact legacy gate VAD threshold from 0.4 to 0.48. Other saved thresholds are preserved; because the old format did not record value provenance, it cannot distinguish the old default from a deliberately re-entered exact 0.4.
- Replaced the compressor's RMS-only auto-makeup activity decision with a continuous fusion of the calibrated VAD posterior, VAD availability/freshness reliability, noise-floor-relative level, and noise-reference reliability, with a deterministic level-based fallback when evidence is stale or absent. Fixed a block-rate coefficient bug found during measurement: per-sample smoothing coefficients are now raised to the elapsed sample count when control updates once per block. Measured on controlled fixtures, false makeup activation on noise-only material dropped from 8.4 dB to 0 dB with unchanged speech convergence.
- Expanded Auto Voice Setup's closed-loop compressor search from threshold-only to threshold, ratio, attack, and release under a deterministic 68-simulation budget, scored by a normalized multi-objective covering loudness error, median/P95 gain reduction, peak headroom, 2-8 Hz pumping, and silence gain. Held-out median objective improved 10.44% with 83.33% of captures improving and no hard-safety regressions.
- Redesigned Auto-EQ confidence: measurement uncertainty is now estimated separately from ordinary phonetic variation, phonetic coverage is a distinct gate, confidence binds once inside solver bounds instead of through duplicated post-solve scaling and caps, constrained refinement uses symmetric bounds, and low-support bands abstain locally with a constraint-preserving re-solve instead of zeroing the whole recommendation. Post-solver gain projection now solves the nearest feasible constrained point rather than clipping.
- Evaluated DPDFNet-2 48 kHz high-resolution against both bundled DeepFilterNet3 backends on held-out noisy speech. It won every noisy-speech component gate and met CPU realtime targets but failed clean-speech preservation (dropout and spectral-distance gates), so the candidate was rejected and all production integration, bundled assets, and dependencies were removed. Evidence is retained in `evaluation/`.
- Added reproducible evaluation infrastructure: corpus builders with hashed manifests and speaker-disjoint splits, VAD/compressor/EQ/suppressor evaluation tools with machine-readable reports, a multi-speaker child-voice validation corpus, and a blind listening protocol. Corrected the DeepFilterNet standard-model latency description from ~40 ms to ~30 ms.

## v1.9.0 - 2026-07-28

- Added explicit room-noise-reference integrity analysis covering duration, finite/digital-silence/clipping failures, stationarity, RMS and octave stability, transients, speech contamination, capture age/identity, and consistency with credible non-speech voice frames.
- Propagated conservative frequency-dependent noise estimates, confidence reduction, boost restrictions, recapture guidance, and abstention through SNR, Auto-EQ, gate, de-esser, compressor, and overall setup decisions.
- Replaced brittle valid-evidence de-esser conjunctions with a versioned nonnegative logistic soft fusion trained and evaluated with clip-grouped folds on a reproducible CC0 generated fixture corpus. Reports include frame/clip precision, recall, false activation, PR-AUC, Brier score, and calibration error; generated fixtures are explicitly not perceptual validation.
- Added Gentle, Balanced, Dense, and Custom dynamics intensity independently from target loudness. Compressor calibration now fits active-frame median/p95 gain reduction in the native Rust chain and enforces an absolute peak-reduction cap.
- Added guided second-passage verification with exact deterministic native rendering, spectral target error, frequency-dependent SNR, loudness variation, compressor/de-esser reduction statistics, true peak, limiter activity, clipping, and noise-floor change. Candidates resolve to accept, reduce, retry, or rollback.
- Added capture metadata and immediate room-tone guidance, config migration/round-trip coverage, native rendering diagnostics, focused algorithm/corpus/UI-path tests, and updated release documentation.

## v1.8.9 - 2026-07-27

- Reworked Auto-EQ measurement reliability around matched room-noise spectra, frequency-dependent SNR, explicit unavailable-reference diagnostics, and safe abstention instead of spectral-percentile pseudo-SNR.
- Preserved broad microphone/voice tilt by default, kept detrending as an explicit experiment, and made gain curvature plus adjacency constraints aware of actual log-frequency spacing.
- Removed per-frame DC before spectral analysis and added regressions for DC invariance, noise-reference behavior, tilt policy, confidence abstention, and constrained optimization.
- Replaced aggregate-spectrum de-esser setup with time-local, noise-supported unvoiced/sibilant evidence aligned to the live Rust de-esser, preventing steady microphone brightness from being misclassified.
- Added exact Rust-chain compressor threshold calibration and verified recommended de-essing/compression against measured native gain reduction.
- Corrected loudness math and terminology with 400 ms momentary plus 3 second short-term K-weighted measurements, and relabelled house EQ curves without false BS.1770 or IEC conformance claims.
- Made the standalone Auto-EQ dialog refuse abstained corrections and offer a new recording instead.

## v1.8.8 - 2026-07-27

- Fixed the portable Windows bundle's SciPy runtime collection. `scipy.signal` transitively imports `scipy.integrate`, `scipy.interpolate`, and `scipy.stats`; none of these modules are excluded from the executable now.
- Added a packaging regression guard so `package_smoke.py` fails if a required SciPy runtime module is excluded again.

## v1.8.7 - 2026-07-27

- Added continuous VAD-posterior gain shaping with sample-rate-aware smoothing, preserving the existing low-latency VAD state machine while avoiding binary gate jumps around uncertain speech.
- Added phase-continuity-assisted fractional tracking for drifting 49-61 Hz hum, with log-power interpolation and bounded alias selection before notch retuning.
- Improved Auto-EQ measurement quality with Silero-posterior-aware voiced-window selection, robust RMS shape-outlier rejection, and coverage/backend diagnostics.
- Applied the same Silero posteriors to Auto Voice Setup's speech metrics and exposed an explicit energy-analysis fallback when native inference is unavailable.
- Made latency calibration route-aware: output-to-input measurements are compensated at their measured route delay, without inferring a symmetric one-way value by dividing by two.
- Added targeted DSP, measurement, migration, and latency regression tests and bumped the synchronized project version to `1.8.7`.
- Reduced the portable bundle by 12,997,224 bytes (4.30%, 302,232,972 to 289,235,748 bytes in the Windows build) by stripping native release symbols, excluding unused SciPy namespaces, and pruning unused Qt SVG payloads without removing required models, render fallback, or DSP dependencies.
- Refreshed the hash-locked development tools; the only remaining audit exception is the three upstream MCP advisories pulled by Semgrep's unused optional MCP server, documented in the release gates.

## v1.8.6 - 2026-07-10

- Replaced interpolated peak estimation with a band-limited 4x true-peak detector validated against an independent reference oversampler, while keeping the limiter path allocation-free.
- Upgraded phase-safe mono to stateful fractional-delay alignment and adaptive input cleanup to track drifting 49-61 Hz hum plus harmonics with smoothly retuned, single-topology filtering.
- Made biquad automation duration sample-rate independent and benchmarked rapid parameter morphing in release mode.
- Added SciPy golden vectors for VAD resampling at 48 kHz and 44.1 kHz, including adversarial high-frequency noise.
- Made Python-only Auto-EQ headroom simulation explicitly advisory; authoritative safety decisions now require the native Rust chain simulator.
- Upgraded Auto Voice Setup with VAD-masked BS.1770 short-term loudness, loudness range, robust speech-band features, labelled fixtures, offline chain validation, and uncertainty-aware apply behavior.
- Evaluated a DPSS multi-taper, multi-resolution spectrum estimator across speakers and microphone positions; retained Welch/Hamming because the fixture improvement did not meet the 0.75 dB materiality threshold.
- Added seeded concurrent control/DSP stress tests for atomic snapshots, dirty-flag rearming, suppressor model switching, resets, and finite bounded output in debug and release modes.
- Separated hardware-only CPAL/WASAPI enumeration smoke tests from headless CI after hosted Windows runners exposed a native output-enumeration access violation without an audio endpoint.
- Completed the PyO3 Python typing surface and resolved all Pyright errors.
- Hardened DeepFilter loading so only bootstrap-registered canonical assets are trusted by default; external DLL/model paths require `AUDIOFORGE_ALLOW_EXTERNAL_DF=1` and then take explicit precedence.
- Hardened CI and release workflows with SHA-pinned actions, least-privilege permissions, hash-locked Python dependencies, Dependabot updates, pip-audit, Semgrep SARIF, and RustSec auditing.
- Upgraded PyO3/numpy bindings to 0.29, removed unused dependency features, and cleared the local Python and Rust vulnerability audits.
- Bumped project metadata, documentation, release notes, presets, and packaging to `1.8.6`.

## v1.8.5 - 2026-07-07

- Added input-channel intelligence with selectable left/right/average/max-RMS/phase-safe mono mixdown modes and negative-correlation warnings for phase-cancellation-prone stereo inputs.
- Added safer output protection with careful limiter headroom, output clip diagnostics, and true-peak-style warning telemetry surfaced in the health UI.
- Improved gate/VAD behavior with smoother gate decisions, chatter detection, and compact health-panel warnings for rapid open/close transitions.
- Added a compact diagnostics health panel for input level, output clipping/true peak, gate chatter, suppressor backend state, callback age, and underruns.
- Improved voice dynamics with compressor sidechain high-pass detection, de-esser detector confidence, and RNNoise model-input soft clipping for hot input.
- Made Auto-EQ more controllable with explicit adaptive/static target modes, smoothing strength controls, and regularized narrow-residual correction diagnostics.
- Bumped the project metadata, docs, release notes, and packaging version to `1.8.5`.

## v1.8.4 - 2026-06-29

- Hardened config and startup recovery against valid-but-wrong persisted JSON, malformed `last_preset` values, and stale recovery cooldown timers.
- Fixed DSP and analysis correctness issues: compressor auto makeup now meters post-compression output, EQ quality boost/cut diagnostics use signed excursions correctly, and spectral-tilt fitting handles nonzero-intercept responses.
- Replaced dominant-channel multichannel input selection with deterministic mixdown to avoid channel switching on stereo and multi-input interfaces.
- Extracted output queue writing into an explicit output writer with tests for drift retiming, discontinuity fades, limiter clamping, no-op writes, and queue-full short writes.
- Added drift-retime spectral regression coverage and idle-DSP wakeup diagnostics with bounded idle backoff.
- Split more processor helpers into focused routing, resampling, diagnostics, and output-writer modules while keeping public APIs stable.
- Preserved documented MicEq compatibility boundaries while removing stale direct-test config import fallback code and obsolete source comments.
- Refined runtime diagnostics so historical output underrun/recovery totals stay visible without making the Drops chip warn forever; active/new underruns and real output short-write loss remain warning signals.
- Reduced the packaged `dist/AudioForge` footprint by pruning the duplicate top-level `mic_eq_core` native extension and making package smoke reject that duplicate.

## v1.8.3 - 2026-06-29

- Finished the public AudioForge identity cleanup by removing the superseded root build helper, renaming the icon asset, and updating stale MicEq-facing package strings.
- Made Windows-only support and DeepFilterNet activation clearer in the README, including the launcher role and release/build workflow split.
- Added desktop rotating-file logging under the AudioForge app data directory and replaced UI runtime `print()` calls with named loggers.
- Split stream recovery and device-selection handling out of the main window, and separated fast meter polling from slower diagnostics/recovery polling.

## v1.8.1 - 2026-06-08

- Completed the strict realtime migration hardening pass with bounded atomic control snapshots, dirty-flag re-arming for unstable snapshots, and regression coverage for the RT update path.
- Removed DeepFilter runtime error string allocation from the realtime failure path while preserving backend failure diagnostics.
- Surfaced fixed RT buffer overflows, callback errors, and active RT error names in the UI health strip.
- Added the Windows release packaging workflow that builds the portable archive, publishes the `.7z` and checksum, and can reuse verified runtime assets from an existing release archive.

## v1.8.0 - 2026-05-12

- Completed the EQ quality pass with confidence-weighted Auto-EQ solving, post-solve validation, target-error metrics, and visible calibration diagnostics.
- Added live EQ interaction quality checks for overlapping bands, shelf/peak stacking, narrow boosts, combined boost, and response ripple.
- Tuned dynamics behavior for a fuller EQ chain with speech-aware auto makeup, smoother adaptive compressor release, additional gate diagnostics, and DSP regression coverage.
- Hardened DeepFilter bootstrap so automatic runtime discovery only trusts application-owned paths and no longer accepts `df.dll` from the process current working directory.
- Tightened portable bundle smoke checks to require exact PyInstaller `_internal` runtime asset locations and reject misplaced decoy DLL/model/native-extension files.
- Rebuilt and republished the Windows portable bundle as `v1.8.0`.

## v1.7.18 - 2026-05-06

- Replaced fixed-grid Auto EQ placement with dynamic spectrum-driven center frequencies while preserving the existing 10-band preset/DSP shape.
- Added editable per-band EQ frequency controls and graph markers so manually tuned and Auto EQ-computed band positions are visible and adjustable in the UI.
- Split Auto EQ, config catalogs, app startup helpers, and large Rust processor/VAD/DeepFilter test/API sections into focused modules while preserving public imports and runtime behavior.
- Fixed packaged startup for split config catalog modules under PyInstaller, rebuilt the portable archive, and published the `v1.7.18` release asset.

## v1.7.17 - 2026-04-30

- Moved DeepFilter backend construction and VAD inference out of realtime processing paths; VAD modes now consume cached worker probabilities and degrade deterministically when unavailable.
- Fixed muted/recording output draining, raw-recording duration validation, startup preset restore IDs, full compressor preset loading, calibration-owned processor cleanup, and corrupt config boolean/geometry handling.
- Added release asset hash verification, exact bundle smoke checks, dependency metadata retention, native-extension staleness checks, and tighter version/package test coverage.

## v1.7.16 - 2026-04-27

- Reworked the DSP safety path with transparent limiter clamping and non-overshooting linear drift retiming.
- Replaced raw EQ coefficient interpolation with dual-filter output crossfades so live EQ changes avoid unstable intermediate IIR states.
- Updated dynamics behavior with RMS gate detection plus hold/hysteresis, linear-domain compressor peak/RMS detection, depth-aware adaptive compressor release, and dynamic-EQ de-essing that avoids phase-shifted sidechain subtraction.

## v1.7.15 - 2026-04-27

- Hardened realtime audio against suppressor lock contention, dirty-control update loss, non-finite DSP parameters, post-retime limiter overshoot, and input callback allocations.
- Tightened preset/config validation for non-finite numbers, strict booleans, atomic writes, external preset imports, Auto-EQ center-frequency persistence, and calibration-owned processor cleanup.
- Strengthened release quality gates with DirectML packaging, full-feature asset checks, package smoke tests, version checks, Pyright/Ruff/Clippy/pytest CI, and a valid optimized Windows icon.

## v1.7.14 - 2026-03-27

- Fixed the VAD startup path to report a neutral probability before the first inference window instead of forcing an initial false negative, and made compressor loudness reset fail coherently instead of silently leaving stale meter history behind.
- Switched the VAD gate experience to noise-floor-driven auto threshold by default, aligned the Rust/Python defaults, and surfaced the live noise floor plus effective threshold directly in the gate UI.
- Kept the VAD probability threshold control active in VAD modes while auto thresholding is on, so speech sensitivity and level thresholding are no longer conflated.

## v1.7.13 - 2026-03-27

- Split the latest work into a release-corrected build: Auto-EQ now applies spectral tilt removal, voiced-frame spectrum selection, SNR-aware boost caps, adjacent-band coupling limits, and bounded center-frequency nudging.
- Hardened the real-time transport path with safer resampler buffering, output recovery accounting, EQ parameter validation, raw-monitor handling, limiter state resets, and corrected RNNoise frame smoothing.
- Kept the RT path non-blocking on control-lock contention, switched limiter lookahead peak tracking to an amortized O(1) window max, and corrected compressor release-meter rounding/storage.
- Stabilized persisted device identities and latency-profile migration, refreshed the README/release flow, and repackaged the Windows archive under the new release version.

## v1.7.12 - 2026-03-20

- Completed DSP redesign updates with canonical compressor knee/detector semantics, sample-rate-aware limiter lookahead latency reporting, split-band de-esser recombination, and percentile-based VAD floor tracking.
- Fixed limiter lookahead peak planning to include the active output decision window and preserved gate gain smoothing during VAD force-close transitions.
- Upgraded Auto-EQ to a two-stage dense-grid optimizer (gain-only then gain+Q) with bounded Q regularization and gain-ripple penalties, and made Auto-EQ calibration follow the user-selected UI input/output devices.
- Added/updated regression coverage across gate/compressor/limiter/VAD/EQ/resampler paths and refreshed release packaging hooks for SciPy hidden-import handling.

## v1.7.11 - 2026-03-19

- Preferred native `48 kHz` input configs when available and made required input/output resampler setup fail fast at startup instead of falling through to wrong-rate processing.
- Reworked the real-time reliability path with proactive input backlog shedding, gentler output catch-up, shorter underrun tails, and deferred gate/suppressor control updates so hot audio blocks stop depending on `try_lock()` fallbacks.
- Standardized calibration and analysis sample-rate handling around the runtime processor rate and surfaced new backlog, clip, and resampler diagnostics in the main window.

## v1.7.10 - 2026-03-15

- Fixed the packaged Windows build startup failure caused by excluding and pruning SciPy's `_highspy` runtime payload.
- Restored the required SciPy optimize module in `AudioForge.spec` and stopped the bundle-pruning step from deleting it.
- Rebuilt the portable EXE and verified that `AudioForge.exe` starts normally from `dist/AudioForge`.

## v1.7.9 - 2026-03-13

- Fixed the main-window dark-theme regression by removing the broad forced-light styling and limiting custom styling to explicit action buttons and health chips.
- Rebalanced the splitter layout for the tabbed control column and EQ pane, with clamped persisted sizes and wider pane floors so labels and EQ controls stop clipping on 1366-wide displays.
- Polished action-row spacing and tab-page margins to make the reworked `Cleanup` and `Dynamics` views read cleanly without changing DSP behavior.

## v1.7.8 - 2026-03-13

- Removed steady-state VAD buffer draining and per-window scratch allocation by switching Silero VAD to reusable cursor-based buffers.
- Hard-gated audio-adjacent debug logging in the VAD, gate, and processor paths so release builds stop printing from those hot sections.
- Pruned the unused bundled `scipy.optimize._highspy` payload to trim the Windows package further without dropping features.

## v1.7.7 - 2026-03-09

- Hardened the headless self-test by using expected playback windows, a normalized correlation score, and a wider retry delay ladder while keeping the `0.25` confidence threshold unchanged.
- Removed steady-state `try_lock()` use from the downstream DSP chain and raw-recording tap, and mirrored suppressor latency into atomics for lock-free reporting.
- Deleted the unused legacy `RecordingWorker` path and tightened the packaged build flow around the checked-in spec and bundle-pruning helper.

## v1.7.6 - 2026-03-09

- Trimmed the packaged Windows app further by dropping the duplicated runtime icon payload and pruning unused Qt translations/PDF binaries after build.
- Prefer bundled `_internal/models` and `_internal/df.dll` more aggressively in the frozen launcher/runtime path to keep packaged asset lookup canonical.
- Kept the full-feature release payload intact: RNNoise, VAD, DeepFilter LL, and DeepFilter Standard remain bundled.

## v1.7.5 - 2026-03-09

- Hardened DeepFilter runtime loading and surfaced backend availability/error state in the UI.
- Added runtime diagnostics for suppressor non-finite resets, stream recovery, underruns, and dropped samples.
- Moved calibration and latency-calibration processor access back to the main Qt thread to avoid `unsendable` PyO3 cross-thread calls.
- Tuned watchdog recovery suppression for recording/calibration workflows.
- Switched the Windows package build to the checked-in `AudioForge.spec` and removed the redundant packaged `python/mic_eq` source tree.

## v1.7.4 - 2026-03-09

- Fixed CPAL stream setup for `f32`, `i16`, and `u16` devices so startup no longer depends on float-native hardware.
- Added output-side resampling so non-48 kHz playback devices receive correctly timed audio.
- Removed steady-state per-frame DeepFilterNet allocations from the realtime processing path.
- Trimmed packaged release size by relying on bundled internal DeepFilter assets instead of duplicating them next to the executable.

## v1.7.3 - 2026-02-28

- Fixed suppressor non-finite output poisoning the DSP/output pipeline after extended silence.
- Added runtime suppressor output sanitization and automatic suppressor reinitialization on detection.
- Reworked stop/start suppressor reset path to rebuild suppressor state for reliable in-app recovery.

## v1.7.2 - 2026-02-25

- Guarded biquad Q from zero to prevent NaNs.

## v1.7.1 - 2026-02-25

Note: releases were behind master; this rollup includes changes since v1.5.3.

- Added callback-based stream supervisor with auto-recovery and backoff.
- Added headless health check and self-test tools.
- Improved DeepFilterNet auto-enable when assets are present.
- Refactored downstream DSP chain to remove duplicated logic.
- Split output mute flag from recording state.
- Switched recording level meter to a sliding RMS window.
- Added/updated tests for preset VAD persistence.
- Misc: health check warmup handling, clearer docs, packaging notes.

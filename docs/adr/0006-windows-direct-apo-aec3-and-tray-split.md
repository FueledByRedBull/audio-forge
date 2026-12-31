# Windows Direct APO, WebRTC AEC3, and 2-Process Tray Split

Date: 2026-12-30
Status: Accepted (implemented in v1.30.0)

**Decision:** Evolve AudioForge from a single-process VB-CABLE app into a dual-transport Windows microphone processor while preserving the existing Virtual Cable path and PyO3 API without breaking changes:

1. **Cargo workspace split:** Extract pure-Rust DSP into a Python-free `crates/audioforge-dsp` `rlib` crate (zero `pyo3`, zero `python313.dll`) shared by `rust-core` (`mic_eq_core`) and a new `crates/audioforge-apo` `cdylib` (`audioforge_apo.dll`).
2. **Aggregatable Windows capture APO:** Ship an optional, user-installed capture APO supporting COM aggregation, Win11 `IApoAcousticEchoCancellation` + `IApoAuxiliaryInputRT` on the MFX slot, a file-backed `%ProgramData%\AudioForge\state.bin` mmap ABI, background-threaded ONNX Runtime loading, and a transactional registry controller (`crates/audioforge-apo-ctl`) with rollback journal and self-healing tasks. Virtual Cable (`VB-CABLE`) remains fully supported as the zero-UAC fallback.
3. **WebRTC AEC3 in both modes:** Add pure-Rust WebRTC AEC3 (`sonora-aec3`, BSD-3-Clause, subject to RT zero-alloc and `cargo audit` verification) running at 48 kHz / 480-sample (10 ms) frames, fed by a WASAPI loopback thread in Virtual Cable mode and by `IApoAuxiliaryInputRT` in Direct APO mode.
4. **2-process tray / window RAM split:** Exit the PySide6/QML/D3D window process completely when closed to tray, leaving a lightweight resident host holding the tray icon and active transport (`state.bin` monitor in Direct APO mode; headless audio engine in Virtual Cable mode).

This ADR supersedes the single-process tray hosting assumption in [ADR 0004](0004-qml-only-ui-with-two-widget-exceptions.md) for Windows close-to-tray sessions while keeping QML as the sole toolkit for application windows and dialogs.

---

## 1. Cargo Workspace Split (`crates/audioforge-dsp` + `crates/audioforge-apo` + `rust-core`)

### Workspace layout

Expand root `Cargo.toml` `members`:

```toml
[workspace]
members = [
    "rust-core",
    "crates/audioforge-dsp",
    "crates/audioforge-apo-ipc",
    "crates/audioforge-apo-ctl",
    "crates/audioforge-apo",
    "crates/audioforge-tray",
]
resolver = "2"

[profile.release]
lto = true
codegen-units = 1
opt-level = 3
strip = "symbols"
panic = "unwind"
```

**Cargo profile rule (`panic = "unwind"`):** Cargo forbids setting `panic` inside per-package overrides (`[profile.release.package.<name>]`); `panic` is strictly a profile-wide setting. Root `Cargo.toml` currently inherits Rust's default `panic = "unwind"`, which `rust-core/src/lib.rs` already requires for `catch_panic` (`std::panic::catch_unwind`). Keeping `panic = "unwind"` explicit in `[profile.release]` guarantees `audioforge_apo.dll` and `mic_eq_core` share one dependency graph without lang-item collisions. If a future workspace crate ever adopts `panic = "abort"`, `audioforge-apo` must move to a named profile (`[profile.release-apo]` with `inherits = "release"` and `panic = "unwind"`, built via `cargo build --profile release-apo -p audioforge-apo`).

### Module extraction and decoupling

Every file listed below moves from `rust-core/src/dsp/` into `crates/audioforge-dsp/src/` (keeping module names intact), and `rust-core/src/dsp/mod.rs` becomes a thin re-export layer so `mic_eq_core` keeps every existing public path and PyO3 signature unchanged.

| Module | Origin | Decoupling required for Python-free `audioforge-dsp` |
|---|---|---|
| `biquad`, `svf`, `loudness`, `util`, `sha256` | `rust-core/src/dsp/*.rs` | None; pure Rust (`realfft`, `ebur128`, `std`). |
| `eq`, `gate`, `compressor` (+ `compressor/makeup.rs`), `deesser`, `warmth`, `limiter`, `true_peak`, `vad` (+ `vad/tests.rs`) | `rust-core/src/dsp/*.rs` | Replace `crate::config_ranges::*` imports (currently in `eq.rs` (22 refs), `deesser.rs` (36), `compressor/makeup.rs` (9), `compressor.rs` (5), `gate.rs` (5), `limiter.rs` (2), `true_peak.rs` (1), `vad.rs` (1), `warmth.rs` (1), `noise_suppressor.rs` (2), `deepfilter_ffi.rs` (2)) by moving the pure-Rust constants into `crates/audioforge-dsp/src/ranges.rs` and having `rust-core/src/config_ranges.rs` re-export them for PyO3. |
| `rnnoise` | `rust-core/src/dsp/rnnoise.rs` | Currently imports `crate::audio::input::TARGET_SAMPLE_RATE` and `crate::audio::rt::FixedAudioRing`. Move `TARGET_SAMPLE_RATE` (48_000) and `FixedAudioRing` / `FixedAudioBuffer` (pure `ringbuf` helpers without CPAL/PyO3) into `crates/audioforge-dsp/src/rt.rs`; re-export from `rust-core/src/audio/rt.rs`. |
| `noise_suppressor` | `rust-core/src/dsp/noise_suppressor.rs` | Currently imports `crate::audio::wake_signal::WakeSignal` (`set_done_wake`). Move `WakeSignal` (pure `kernel32` event on Windows, futex/condvar on Linux; zero CPAL/PyO3) into `crates/audioforge-dsp/src/wake_signal.rs`; re-export from `rust-core/src/audio/wake_signal.rs`. |
| `deepfilter_ort` (+ `stft.rs`), `deepfilter_ffi` (+ `fake.rs`, `identity.rs`, `worker.rs`) | `rust-core/src/dsp/deepfilter_*` | `worker.rs` currently imports `AudioRingBuffer`/`AudioProducer`/`AudioConsumer` (`rust-core/src/audio/buffer.rs`), `ProAudioThread` (`rust-core/src/audio/scheduling.rs`), and `promote_current_thread`/`realtime_busy_limit` (`rust-core/src/audio/realtime.rs`). Move `AudioRingBuffer` to `crates/audioforge-dsp/src/ring.rs`, and inject an optional `WorkerThreadHooks` trait (thread promotion + busy-limit callback) instead of importing `crate::audio::scheduling` or `crate::audio::realtime`. Keep `deepfilter_ffi::configure_app_owned_paths` so `rust-core` can keep its PyO3 function verbatim. |
| `ort_init` | `rust-core/src/dsp/ort_init.rs` | Add an optional `init_from_dir(path: &Path)` entry point so `audioforge-apo` can load `onnxruntime.dll` dynamically from its own DLL directory on Windows (see Section 2), while `rust-core` keeps `ort::init()` with its existing `build.rs` link contract (`target/onnxruntime-cpu/lib/onnxruntime.lib`). |
| `voice_guard` `[NEW]`, `aec3` `[NEW]` | New in Wave 2/3 | Pure-Rust modules added directly inside `crates/audioforge-dsp/src/`; feature-gated (`aec3`) where appropriate. |
| `migrated_dsp_tests.rs`, `migrated_eq_tests.rs` | `rust-core/src/dsp/*.rs` | Stay in `rust-core` as integration tests because they exercise `crate::audio::processor::python_api::run_simulate_auto_eq_chain` and `AudioProcessor`. |

`crates/audioforge-dsp` exposes feature flags matching `rust-core/Cargo.toml`:
- `vad = ["dep:ndarray", "dep:ort"]`
- `deepfilter = ["dep:ndarray", "dep:ort"]`
- `ort-load-dynamic = ["ort?/load-dynamic"]` (enabled by `audioforge-apo` on Windows so `audiodg.exe` never fails DLL load when `onnxruntime.dll` is absent or damaged; left off in `rust-core` on Windows so existing link behavior is unchanged)
- `aec3 = ["dep:sonora"]`

**No `python313.dll` invariant:** CI checks that `crates/audioforge-dsp` and `crates/audioforge-apo` compile cleanly with no `pyo3` in `cargo tree -p audioforge-dsp` / `cargo tree -p audioforge-apo`.

### `crates/audioforge-apo` fault isolation and FP hygiene

`audioforge-apo` compiles as `cdylib` (`audioforge_apo.dll`) with zero dependency on `pyo3`, `cpal`, or `python313.dll`.

- **Panic barrier:** Every exported function (`DllGetClassObject`, `DllCanUnloadNow`, `DllRegisterServer`, `DllUnregisterServer`) and every COM vtable method (including `APOProcess`, `LockForProcess`, `UnlockForProcess`, `Initialize`, `IsInputFormatSupported`, `IsOutputFormatSupported`, `GetLatency`, `Reset`, and `IApoAuxiliaryInputRT::AcceptInput`) runs inside `std::panic::catch_unwind(AssertUnwindSafe(...))`. Uncaught Rust panics never cross the COM/C ABI into `audiodg.exe`.
- **Preallocated `input_backup` + passthrough latch:** During `LockForProcess`, `audioforge-apo` preallocates `input_backup: Vec<f32>` sized to `max_frames * channels` (never resized in `APOProcess`). On entry to `APOProcess`, valid input frames are copied to `input_backup`. If `catch_unwind` trips, DSP produces non-finite output that fails sanitization, or a fatal internal invariant breaks:
  1. `input_backup` is copied straight to the output buffer (unmodified passthrough with `BUFFER_VALID`).
  2. An `AtomicBool` `fault_latched` flag is set and published into `state.bin` telemetry (`apo_status = FAULT_PASSTHROUGH`, `fault_count += 1`).
  3. Subsequent `APOProcess` calls bypass DSP until the user/UI sends a reset or `LockForProcess` re-initializes the graph cleanly.
- **`MXCSR` FTZ/DAZ guard:** Every `APOProcess` and `AcceptInput` invocation creates an RAII guard using `core::arch::x86_64::_mm_getcsr` / `_mm_setcsr` that enables FTZ (`1 << 15`) and DAZ (`1 << 6`) for the duration of DSP processing and **restores the prior `MXCSR`** on drop (including during unwinding). Restoring matters because `audiodg.exe` owns the worker thread and may run vendor APOs after AudioForge.
- **Canonical DSP reuse:** The APO's inner chain reuses `audioforge-dsp` stages in the same order as `rust-core/src/audio/processor/downstream_stages.rs` and `block_processor.rs`: input DC block/cleanup -> AEC3 (when MFX aux ref active) -> gate -> suppressor -> de-esser -> correction EQ -> tone EQ -> compressor -> warmth -> lookahead limiter -> 8x true-peak limiter -> output sanitize/clamp.
- **RT rules:** `APOProcess` and `AcceptInput` follow the same RT constraints scanned by `rust-core/src/rt_scan.rs`: no heap allocation, no vector growth, no blocking locks/`try_lock`, no `.unpark(`, no file/registry/network I/O, no formatting or logging, no model/DLL loading.

---

## 2. Aggregatable Windows Capture APO + Win11 AEC3 MFX Architecture

### Mandatory COM aggregation

Windows' audio engine instantiates APOs via `CoCreateInstance(..., punkOuter, ...)` and aggregates them. `crates/audioforge-apo` implements full COM aggregation:

- `IClassFactory::CreateInstance(punkOuter, riid, ppv)`:
  - If `punkOuter != null`: require `riid == IID_IUnknown` (else return `CLASS_E_NOAGGREGATION` when a non-`IUnknown` IID is requested with an outer unknown — standard COM aggregation contract). Return a pointer to the **non-delegating inner `IUnknown`** (`InnerUnknown`), storing `punkOuter` as an un-AddRef'd weak pointer to avoid reference cycles.
  - If `punkOuter == null`: set `punkOuter` to the object's own non-delegating `IUnknown` and `QueryInterface` directly for `riid`.
- **Delegating interfaces:** `QueryInterface`, `AddRef`, and `Release` on every exposed interface delegate to `punkOuter`:
  - `IAudioProcessingObject` (`Initialize`, `Reset`, `GetLatency`, `GetRegistrationProperties`, `CalculateInputFrames`, `CalculateOutputFrames`, `GetInputChannelCount`)
  - `IAudioProcessingObjectRT` (`APOProcess`, `CalcInputFrames`, `CalcOutputFrames`)
  - `IAudioProcessingObjectConfiguration` (`LockForProcess`, `UnlockForProcess`)
  - `IAudioSystemEffects` / `IAudioSystemEffects2` / `IAudioSystemEffects3`
  - Optional Win11 MFX AEC3 interfaces (exposed **only** when registered in the MFX slot and closest to hardware, per Microsoft's capture-graph restriction):
    - `IApoAcousticEchoCancellation` (marker interface signaling Windows to supply timestamped loopback reference buffers)
    - `IApoAuxiliaryInputConfiguration` (`AddAuxiliaryInput`, `RemoveAuxiliaryInput`, `IsInputFormatSupported`)
    - `IApoAuxiliaryInputRT` (`AcceptInput` reading `APO_CONNECTION_PROPERTY_V2` / `APO_CONNECTION_PROPERTY_V2_SIGNATURE` QPC timestamps)
- If chained with a vendor APO that already implements `IApoAcousticEchoCancellation` closer to hardware, `audioforge-apo` must NOT advertise `IApoAcousticEchoCancellation`; it operates as a standard capture effect (or runs on EFX/SFX) so `audiodg.exe` does not reject the graph.

### Shared-memory IPC ABI (`%ProgramData%\AudioForge\state.bin`)

Rather than a named `Global\` section (which requires `SeCreateGlobalPrivilege` on Win11 24H2 and breaks unprivileged UI/service interaction), control parameters and live telemetry live in a fixed-size, file-backed memory map at `%ProgramData%\AudioForge\state.bin`.

**Security descriptor (SDDL):** Applied on creation of `%ProgramData%\AudioForge\` and `state.bin` via `ConvertStringSecurityDescriptorToSecurityDescriptorW`:

```
D:(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;LS)(A;;GRGW;;;IU)
```

- `SY` (SYSTEM): Generic All
- `BA` (Built-in Administrators): Generic All
- `LS` (LOCAL SERVICE — `audiodg.exe` runs under `NT AUTHORITY\LOCAL SERVICE`): Generic Read/Write
- `IU` (Interactive Users — AudioForge UI / tray host): Generic Read/Write

This allows `audiodg.exe` to map and update telemetry without `SeCreateGlobalPrivilege` while blocking anonymous/remote/guest access.

**Exact `#[repr(C)]` layout (ABI v1):**

Writers use a seqlock mirroring `rust-core/src/audio/processor/control.rs` (`seq` incremented to odd before writes, `Release` fence, payload writes, `Release` fence, `seq` incremented to even). Readers (`APOProcess`, UI, tray) spin-free retry up to 4 times on `APOProcess` (falling back to cached local snapshot if torn — zero blocking, zero wait).

```rust
pub const STATE_MAGIC: [u8; 4] = *b"AFAP";
pub const STATE_ABI_VERSION: u32 = 1;
pub const EQ_BANDS: usize = 10;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApoEqBand {
    pub frequency_hz: f64,
    pub gain_db: f64,
    pub q: f64,
    pub dynamic_threshold_db: f64,
    pub dynamic_range_db: f64,
    pub dynamic_attack_ms: f64,
    pub dynamic_release_ms: f64,
    pub filter_type: u8,         // EqFilterType (0..=5)
    pub slope_db_per_octave: u8, // 12, 24, 36, 48
    pub enabled: u8,             // 0/1
    pub dynamic_enabled: u8,     // 0/1
    pub _pad: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApoParams {
    // Global modes (matches ModeShared / InputShared / OutputShared)
    pub bypass: u8,              // 0/1
    pub raw_monitor: u8,         // 0/1
    pub output_muted: u8,        // 0/1
    pub input_channel_mode: u8,  // InputChannelMode
    pub input_cleanup_mode: u8,  // 0 Off, 1 Gentle, 2 Strong
    pub _pad0: [u8; 3],

    // AEC3 (new in v1.30)
    pub aec_enabled: u8,         // 0/1
    pub aec_suppression_mode: u8,// 0 conservative, 1 moderate, 2 aggressive
    pub _pad_aec: [u8; 6],
    pub aec_fixed_delay_ms: f32, // 0 = auto delay estimator
    pub _pad_aec2: u32,

    // Gate (matches GateControlState)
    pub gate_enabled: u8,
    pub gate_mode: u8,           // 0 ThresholdOnly, 1 VadAssisted, 2 VadOnly
    pub gate_auto_threshold: u8,
    pub _pad1: [u8; 5],
    pub gate_threshold_db: f64,
    pub gate_range_db: f64,
    pub gate_attack_ms: f64,
    pub gate_release_ms: f64,
    pub gate_vad_threshold: f32,
    pub gate_vad_hold_ms: f32,
    pub gate_vad_pre_gain: f32,
    pub gate_margin_db: f32,

    // Noise suppressor (matches SuppressorControlState + SuppressorShared::strength)
    pub suppressor_enabled: u8,
    pub suppressor_model: u8,    // NoiseModel (0 RNNoise, 1 DF-LL, 2 DF)
    pub _pad2: [u8; 2],
    pub suppressor_strength: f32,
    pub suppressor_attenuation_limit_db: f32,
    pub _pad3: u32,

    // De-esser (matches DeesserControlState)
    pub deesser_enabled: u8,
    pub deesser_auto_enabled: u8,
    pub _pad4: [u8; 6],
    pub deesser_auto_amount: f64,
    pub deesser_low_cut_hz: f64,
    pub deesser_high_cut_hz: f64,
    pub deesser_threshold_db: f64,
    pub deesser_ratio: f64,
    pub deesser_attack_ms: f64,
    pub deesser_release_ms: f64,
    pub deesser_max_reduction_db: f64,

    // 10-band EQ (matches EqControlState: correction + tone layers)
    pub eq_enabled: u8,
    pub _pad5: [u8; 7],
    pub eq_correction: [ApoEqBand; EQ_BANDS],
    pub eq_tone: [ApoEqBand; EQ_BANDS],

    // Compressor (matches CompressorControlState)
    pub comp_enabled: u8,
    pub comp_adaptive_release: u8,
    pub comp_auto_makeup_enabled: u8,
    pub comp_sidechain_highpass_enabled: u8,
    pub _pad6: [u8; 4],
    pub comp_threshold_db: f64,
    pub comp_ratio: f64,
    pub comp_attack_ms: f64,
    pub comp_base_release_ms: f64,
    pub comp_makeup_gain_db: f64,
    pub comp_target_lufs: f64,
    pub comp_noise_reference_reliability: f64,

    // Warmth (matches WarmthControlState)
    pub warmth_enabled: u8,
    pub _pad7: [u8; 7],
    pub warmth_drive_db: f64,
    pub warmth_character: f64,
    pub warmth_mix: f64,

    // Limiter (matches LimiterControlState)
    pub limiter_enabled: u8,
    pub limiter_careful_output_enabled: u8,
    pub _pad8: [u8; 6],
    pub limiter_ceiling_db: f64,
    pub limiter_release_ms: f64,

    // Control reset latch (incremented by UI to clear fault_latched)
    pub reset_epoch: u64,
}

#[repr(C)]
pub struct ApoTelemetry {
    // Updated by APO via AtomicU64/AtomicU32 stores inside `state.bin` (no lock)
    pub seq: u64,                  // telemetry seqlock
    pub apo_heartbeat_ms: u64,     // GetTickCount64() from audiodg.exe
    pub boot_id_hash: u64,         // detects reboot across stale heartbeats
    pub active_slot: u32,          // 0=none, 1=EFX, 2=SFX, 3=MFX
    pub apo_status: u32,           // 0=unloaded, 1=active, 2=bypass, 3=fault_passthrough
    pub sample_rate: u32,
    pub channels: u32,
    pub fault_count: u64,
    pub non_finite_count: u64,
    pub processed_blocks: u64,
    pub dsp_time_us: u64,

    // Levels & gain reduction (f32 bits)
    pub input_peak: f32,
    pub input_rms: f32,
    pub output_peak: f32,
    pub output_rms: f32,
    pub output_true_peak_db: f32,
    pub gate_gain: f32,
    pub comp_gr_db: f32,
    pub deesser_gr_db: f32,
    pub limiter_gr_db: f32,
    pub true_peak_gr_db: f32,
    pub eq_dynamic_gains_db: [f32; EQ_BANDS],

    // Neural / VAD / AEC diagnostics
    pub vad_probability: f32,
    pub vad_available: u8,
    pub suppressor_model_active: u8,
    pub suppressor_backend_available: u8,
    pub aec_active: u8,
    pub aec_erle_db: f32,
    pub aec_delay_ms: f32,
    pub aec_aux_underruns: u64,
}

#[repr(C)]
pub struct SharedApoState {
    pub magic: [u8; 4],            // b"AFAP"
    pub abi_version: u32,          // STATE_ABI_VERSION (1)
    pub struct_size: u32,          // size_of::<SharedApoState>() as u32
    pub _pad_hdr: u32,
    pub params_seq: u64,           // AtomicU64 seqlock (written by UI/engine)
    pub params: ApoParams,
    pub telemetry: ApoTelemetry,   // written by audiodg.exe APO
    pub _reserved: [u8; 512],      // forward-compatible space within v1 page
}
```

**Stale-heartbeat post-reboot detection:** `GetTickCount64()` resets to `0` on OS reboot. Comparing `now_tick < telemetry.apo_heartbeat_ms` OR a mismatch against `boot_id_hash` (seeded from `GetTickCount64()` vs wall-clock Unix boot time bucket) prevents treating a pre-reboot timestamp as alive after a fast reboot. UI treats the APO as inactive if `apo_heartbeat_ms == 0`, `boot_id_hash` changed, or `now_tick.saturating_sub(apo_heartbeat_ms) > 2_000`.

### ONNX Runtime loading inside `audiodg.exe`

- `audioforge-apo` enables `audioforge-dsp`'s `ort-load-dynamic` feature on Windows and does **not** statically link `onnxruntime.lib`.
- At `Initialize` (never inside `APOProcess`), it resolves its own DLL directory via `GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS)` + `GetModuleFileNameW` on a static symbol inside `audioforge_apo.dll`.
- Expected layout beside `audioforge_apo.dll` (staged into a trusted, admin-owned directory such as `%ProgramFiles%\AudioForge\apo\` when APO mode is installed, because `audiodg.exe` must never load DLLs or models from user-writable `%LOCALAPPDATA%`!):
  - `audioforge_apo.dll`
  - `onnxruntime.dll` and `onnxruntime_providers_shared.dll` (CPU-only pinned 1.23.2 from `release-assets.json`)
  - `models/DeepFilterNet3_ll_ort.afdf`
  - `models/DeepFilterNet3_ort.afdf`
  - `models/silero_vad.onnx`
- A dedicated **background worker thread** loads `onnxruntime.dll` via `ort::init_from`, disables telemetry (`with_telemetry(false)` via `ort_init.rs`), verifies pinned SHA-256 digests, and constructs the DeepFilterNet3 (`AFDF` v1, preserving the 7-bit `reduce_range` `[-63, 63]` QInt8 contract) and Silero VAD v6.3 (576-sample input, `stateN` output) sessions.
- If `onnxruntime.dll` or any model is missing, corrupt, or fails to load, the APO stays live with instant passthrough fallback for the neural stage (`suppressor_backend_available = 0`, `vad_available = 0`) and continues running RNNoise / EQ / gate / dynamics / limiter.

### Installer, registration, and self-healing (`crates/audioforge-apo-ctl`)

A small standalone CLI binary (`audioforge-apo-ctl.exe`, pure Rust, Win32 APIs following `rust-core/src/platform/win32.rs` RAII conventions) handles all privileged registry and endpoint operations:

1. **Auto-probe slot selection (`EFX -> SFX / MFX`):** Probes the target capture endpoint's `FxProperties` key (`HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture\{id}\FxProperties`). Default target is `MFX` when AEC3 (`IApoAcousticEchoCancellation`) is requested and no vendor AEC sits closer to hardware; otherwise probes `EFX` first and automatically falls back to `SFX` or `MFX` on Win11 24H2 endpoints/drivers that ignore `EFX`.
2. **Composite vendor-APO list preservation:** Never overwrites a vendor `REG_SZ` CLSID (`PKEY_FX_ModeEffectClsid`, `PKEY_FX_EndpointEffectClsid`, `PKEY_FX_StreamEffectClsid`). If a single-string `REG_SZ` exists, `audioforge-apo-ctl` promotes it to the corresponding composite `REG_MULTI_SZ` property (`PKEY_CompositeFX_*`) containing `[vendor_clsid, audioforge_clsid]` (or `[audioforge_clsid, vendor_clsid]` per slot policy, keeping any hardware-adjacent vendor AEC closest to hardware).
3. **Write-ahead rollback journal + clean-room Reconcile:** Before mutating any registry key or value, `audioforge-apo-ctl` writes a JSON journal entry to `%ProgramData%\AudioForge\admin\apo-rollback.json` (inside a SYSTEM/Administrators-only protected ACL directory) recording the exact key path, value name, prior existence, prior registry type, and raw bytes (base64). On `uninstall` or `reconcile`, it validates every entry against a strict HKLM allowlist, removes only AudioForge's CLSID entries from composite lists (demoting back to `REG_SZ` only if the original was `REG_SZ` and only the original CLSID remains), and restores original values **without wiping unrelated third-party APO edits** made after install.
4. **`AUDCLNT_STREAMOPTIONS_RAW` bypass fix + registry watcher:** Some apps open capture streams with `AUDCLNT_STREAMOPTIONS_RAW`, bypassing non-RAW APOs. When the user opts in, `audioforge-apo-ctl` updates `PKEY_Devices_AudioDevice_RawProcessingSupported` (`{8943b373-388c-4395-b557-bc6dbaffafdb},2`, 12-byte `REG_BINARY` serialized `PROPVARIANT`, clearing the `VARIANT_BOOL` at bytes `8..9` to `0x00, 0x00`) and journals the original 12 bytes in `apo-rollback.json`. A lightweight watcher thread using `RegNotifyChangeKeyValue` detects driver/Windows-update resets and triggers repair.
5. **Two fixed-command SYSTEM scheduled tasks:**
   - `AudioForgeApoRepair`: runs `audioforge-apo-ctl.exe repair` (no user-supplied arguments, fixed binary path under `%ProgramFiles%\AudioForge\apo\`) — handles UAC-free USB mic replug and driver updates that wipe `FxProperties`.
   - `AudioForgeApoReconcile`: runs `audioforge-apo-ctl.exe reconcile` — verifies journal integrity and re-applies/cleans stale entries after Windows feature updates.
   - Neither task accepts arbitrary CLI arguments or reads scripts from user-writable folders.
6. **Dual-mode transport contract:** AudioForge persists `processing_transport: "virtual_cable" | "direct_apo"` (default `"virtual_cable"`).
   - **Virtual Cable mode:** Zero-UAC, zero registry edits, uses the existing CPAL / `IAudioClient3` (`wasapi_capture.rs`, `wasapi_render.rs`) pipeline into VB-CABLE.
   - **Direct APO mode:** Explicit opt-in with one-time UAC elevation invoking `audioforge-apo-ctl.exe install` (never silently elevated from the default per-user `installer/AudioForge.wxs` `/qn` install). Uninstall prompts/invokes `audioforge-apo-ctl.exe uninstall` if APO registration is present.

---

## 3. Speaker Echo Cancellation (WebRTC AEC3) in Both Modes

### Crate evaluation

| Candidate | Language / License | Pros | Cons / Decision |
|---|---|---|---|
| **`sonora-aec3`** (`sonora` workspace) | Pure Rust / **BSD-3-Clause** | Native WebRTC Echo Canceller 3: adaptive filter, automatic delay estimation, render analysis, partitioned-block FDAF. Omits upstream TFLite neural residual estimator (no extra ML runtime). Zero C/C++ build toolchain. Compatible with MIT. | **Selected** (gated behind verification). Wave 2 must verify: (a) pinned version passes `cargo audit --deny warnings`; (b) zero heap allocation in `analyze_render` / `process_capture` via `test_alloc::assert_no_allocations` after startup init; (c) BSD-3-Clause notice added to `licenses/` and `license_inventory.py`. |
| `webrtc-audio-processing` (C++ wrapper) | C++ / BSD-3-Clause | Reference upstream WebRTC implementation. | **Rejected:** Requires C++ toolchain / Meson / Abseil in CI and cross-compilation, complicates `audioforge_apo.dll` CRT/panic boundaries, larger attack surface inside `audiodg.exe`. |
| `speexdsp` | C / BSD-3-Clause | Mature, small, low CPU. | **Rejected:** Older MDF NLMS algorithm; noticeably weaker nonlinear echo suppression and double-talk handling than AEC3. |

### Frame contract and placement

- **Sample rate & framing:** 48 kHz mono, 480-sample (10 ms) blocks — identical to `RNNOISE_FRAME_SIZE` and `DEEPFILTER_FRAME_SIZE` in `crates/audioforge-dsp`.
- **Chain placement:** Immediately after input DC blocker / high-pass cleanup and **before** the noise gate and noise suppressor (echo must be cancelled before the gate makes speech/silence decisions or neural suppressors distort nonlinear speaker bleed).
- **RT & fault behavior:** Preallocate render/capture scratch frames at init. If no valid render reference arrives (loopback inactive, speaker muted, or aux input not connected), feed zero-energy silence or bypass AEC3 cleanly with `aec_active = 0` — never stall capture.

### Dual-mode plumbing

1. **Virtual Cable (VB-CABLE) mode:**
   - A dedicated WASAPI loopback thread in `rust-core/src/audio/wasapi_loopback.rs` (`[NEW]`, reusing `Apartment`, `Event`, `Com`, `AudioClient3Vtbl`, `RenderClient`, and `CaptureClientVtbl` primitives from `wasapi_render.rs` and `wasapi_capture.rs`) opens the selected speaker/output device with `AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK`.
   - Mixes render channels down to mono 48 kHz (resampling via `rubato` if the render mix rate differs from 48 kHz) and pushes into a lock-free bounded `AudioRingBuffer` (`ringbuf`).
   - The DSP loop drains render frames into `aec3.analyze_render(&render_480)` and processes capture through `aec3.process_capture(&mut capture_480, false)`.
   - Clock drift between distinct render and capture hardware clocks is tracked via the ring buffer's smoothed fill level (gentle sample-drop / zero-pad catchup with hysteresis, mirroring `DriftRetimer`), and `aec_aux_underruns` / `aec_delay_ms` / `aec_erle_db` are published to telemetry.
2. **Direct APO mode (Win11):**
   - When `audioforge_apo.dll` runs on the MFX slot with `IApoAcousticEchoCancellation`, Windows feeds the OS-aligned loopback render reference directly into `IApoAuxiliaryInputRT::AcceptInput` with `APO_CONNECTION_PROPERTY_V2` QPC timestamps.
   - `AcceptInput` writes resampled/downmixed mono 48 kHz render samples into a preallocated lock-free SPSC ring owned by the APO instance (zero allocation, zero locking), and `APOProcess` drains them into `aec3.analyze_render` / `process_capture` using QPC delta to keep delay estimation locked.

---

## 4. 2-Process Tray / Window RAM Split

### Problem

Today (`launcher.py` -> `python/mic_eq/ui/app_bootstrap.py` -> `MainWindow`), closing to tray calls `self._hide_to_tray()`, leaving the entire PySide6/QtQuick/D3D11/QML engine resident (~80–120+ MB GPU + QML RAM) even when the user only wants background mic processing and a tray icon.

### Process split architecture

| Mode | Resident tray process | On-demand window process | Memory when closed to tray |
|---|---|---|---|
| **Direct APO mode** | `audioforge-tray.exe` `[NEW]` (tiny native Rust Win32 `Shell_NotifyIconW` + `state.bin` mmap monitor, zero Python/Qt/audio threads) | `AudioForge.exe --ui-window` (PySide6/QML/D3D window process; reads/writes `state.bin`, exits completely on close-to-tray) | **~3–5 MB** (audio runs inside `audiodg.exe`) |
| **Virtual Cable mode** | `AudioForge.exe --tray-host` (minimal headless host holding the Rust `AudioProcessor` engine + tray icon, **without** initializing `QQmlEngine`, `QQuickView`, or D3D11) | `AudioForge.exe --ui-window` (spawns on launch / tray click, attaches to host via IPC to push config updates and receive meters, exits completely on close-to-tray) | Engine + minimal Python/tray runtime (drops **~80–120+ MB** of QML/QtQuick/D3D GPU commit) |

*(Optional future step: once `audioforge-dsp` + Virtual Cable audio loop live outside Python, `--tray-host` can itself become native Rust inside `audioforge-tray.exe`.)*

### Single-instance IPC protocol

Preserve the existing per-user scoping from `python/mic_eq/ui/desktop_integration.py` (`SingleInstanceCoordinator`, `SINGLE_INSTANCE_SERVER = f"AudioForge.SingleInstance.v1.{_USER_SCOPE}"`, `TOGGLE_MUTE_COMMAND = "toggle-mute"`).

- **Transport:** Windows named pipe `\\.\pipe\AudioForge.SingleInstance.v1.<SID>` (created by the resident tray host with DACL restricted to the current user SID + SYSTEM; interoperable with Qt's `QLocalServer` / `QLocalSocket` on Windows since `QLocalServer` uses `\\.\pipe\<name>`).
- **Commands (newline-delimited UTF-8 JSON or plain tokens):**
  - `activate` (tray double-click or second launch of `AudioForge.exe`): if UI window PID is alive, bring it to foreground; otherwise spawn `AudioForge.exe --ui-window`.
  - `toggle-mute` (`--toggle-mute` CLI): flip `output_muted` directly in `state.bin` (Direct APO) or in-process `AudioProcessor` (Virtual Cable) — never spawns the QML window.
  - `quit` (Tray -> Quit): tell UI window (if running) to save settings and exit cleanly, wait up to `ENGINE_CALL_WAIT_MS`, stop audio engine (Virtual Cable), and exit host.
  - `window-closing` (UI close-to-tray): UI confirms config saved, drops IPC, and exits `0`; host keeps tray icon alive.
  - `set-param` / `get-telemetry` (Virtual Cable mode only): lightweight parameter/meter bridge while the QML window is open; stops streaming immediately when window exits.
- **Session end / sign-out:** Handle `WM_QUERYENDSESSION` / `WM_ENDSESSION` in the native tray host and existing `commitDataRequest` / `SESSION_ENDING_PROPERTY` in `python/mic_eq/ui/main_window_parts/desktop.py` and `shutdown.py` so sign-out never blocks or prompts.

### Build, packaging, and smoke-test impact

- **`AudioForge.spec`:** Add `binaries` entries for `audioforge_apo.dll`, `audioforge-apo-ctl.exe`, and `audioforge-tray.exe` (when built on Windows; keep them outside `_internal/` or in a dedicated `apo/` subdirectory matching `audioforge-apo-ctl`'s admin-owned copy target). Do **not** alter existing `PySide6.QtOpenGL`, `qschannelbackend.dll`, `onnxruntime.dll`, or `models/` allowlist entries.
- **`build_exe.ps1`:** After `maturin develop --release --locked`, invoke `cargo build --release --locked -p audioforge-apo -p audioforge-apo-ctl -p audioforge-tray` (or gated by `-IncludeApo` during early bring-up before Wave 5 makes it default). Keep `ORT_LIB_LOCATION` and `verify_release_assets.py` checks intact.
- **`build_msi.ps1` & `installer/AudioForge.wxs`:** Per-user install scope (`Scope="perUser"`, zero UAC) remains the default for `AudioForge.exe`, `audioforge-tray.exe`, and VB-CABLE mode. Direct APO installation stages `apo/` into `%ProgramFiles%\AudioForge\apo\` only via an explicit user-triggered elevated `audioforge-apo-ctl.exe install` (never inside default silent `/qn` per-user MSI). Uninstall keeps a best-effort cleanup check notifying/running `audioforge-apo-ctl.exe reconcile` if `%ProgramData%\AudioForge\admin\apo-rollback.json` exists.
- **`python/tools/package_smoke.py`:** Add expected bundle files for `audioforge-tray.exe`, `audioforge-apo-ctl.exe`, and `apo/audioforge_apo.dll` (once Wave 5 lands), and keep `verify_release_assets.py` validating CPU-only ORT + model SHA-256s.
- **`--smoke-test` (`launcher.py` + `app_bootstrap.py`):** Must continue launching cleanly in a single isolated temp `APPDATA` within 60 s and exiting `0` without spawning an orphaned resident tray host or touching `%ProgramData%` / registry. Add a dedicated `--smoke-test` flag on `audioforge-apo-ctl.exe` (`status --dry-run`) and `audioforge-tray.exe` (`--smoke-test` exits immediately after verifying pipe + icon init).

---

## 5. Execution Plan for Waves 2, 3, 4, and 5

Each wave assigns disjoint file ownership so parallel workers avoid merge conflicts.

| Wave | Worker / Track | Owned Files / Directories | Key Deliverable | Verification |
|---|---|---|---|---|
| **Wave 2** | **W2-1** Workspace & DSP Split | `Cargo.toml`, `rust-core/Cargo.toml`, `rust-core/src/config_ranges.rs`, `rust-core/src/lib.rs`, `rust-core/src/dsp/mod.rs`, `rust-core/src/audio/rt.rs`, `rust-core/src/audio/buffer.rs`, `rust-core/src/audio/wake_signal.rs`, `crates/audioforge-dsp/**` | Pure-Rust `audioforge-dsp` `rlib` with zero `pyo3`/`python313.dll`, `ort-load-dynamic` feature, `ranges.rs`, `rt.rs`, `ring.rs`, `wake_signal.rs`, and `rust-core` re-exports intact. | `cargo tree -p audioforge-dsp` (no `pyo3`); `cargo test --locked -p audioforge-dsp`; `cargo test --locked -p mic_eq_core`; `pytest python/tests -q`. |
| **Wave 2** | **W2-2** AEC3 Integration & Loopback | `crates/audioforge-dsp/src/aec3.rs` `[NEW]`, `rust-core/src/audio/wasapi_loopback.rs` `[NEW]`, `rust-core/src/audio/processor/{shared,control,dsp_loop}.rs` | `sonora-aec3` wrapper (48 kHz / 480-sample), BSD-3 license notice, WASAPI loopback capture thread + drift-tracked ring feeding `aec3` before gate/suppressor. | `cargo audit --deny warnings`; zero-alloc test on `aec3` hot path; deterministic echo-reduction unit test; `cargo test --locked -p mic_eq_core`. |
| **Wave 3** | **W3-1** Capture APO DLL | `crates/audioforge-apo/**` `[NEW]` | Aggregatable COM APO (`audioforge_apo.dll`), `state.bin` `#[repr(C)]` ABI + SDDL + stale-heartbeat check, `catch_unwind` + `input_backup` latch, `MXCSR` FTZ/DAZ guard, background ORT loader, `IApoAcousticEchoCancellation` + `IApoAuxiliaryInputRT` MFX path. | `cargo build --release --locked -p audioforge-apo`; COM aggregation + `APOProcess` fault/NaN passthrough tests; RT zero-alloc test; no `python313.dll` import check. |
| **Wave 3** | **W3-2** APO Installer / Recovery CLI | `crates/audioforge-apo-ctl/**` `[NEW]` | `audioforge-apo-ctl.exe`: `EFX -> SFX/MFX` slot probe, composite vendor-APO `REG_MULTI_SZ` preservation, `%ProgramData%\AudioForge\admin\apo-rollback.json` write-ahead journal + clean-room Reconcile, `PKEY_Devices_AudioDevice_RawProcessingSupported` 12-byte fix + `RegNotifyChangeKeyValue` watcher, `AudioForgeApoRepair`/`AudioForgeApoReconcile` SYSTEM task templates. | Unit tests on mock registry / journal rollback & third-party edit preservation; `cargo clippy --locked -p audioforge-apo-ctl --all-targets -- -D warnings`. |
| **Wave 4** | **W4-1** Native Tray Host & IPC Split | `crates/audioforge-tray/**` `[NEW]`, `python/mic_eq/ui/desktop_integration.py` | Native Win32 `Shell_NotifyIconW` tray host + `\\.\pipe\AudioForge.SingleInstance.v1.<SID>` IPC server + `state.bin` watcher + clean `WM_ENDSESSION` handling. | `cargo test --locked -p audioforge-tray`; `audioforge-tray.exe --smoke-test`; IPC round-trip tests (`activate`, `toggle-mute`, `quit`, `window-closing`). |
| **Wave 4** | **W4-2** Python UI Split & Dual-Mode Config | `launcher.py`, `python/mic_eq/config.py`, `python/mic_eq/ui/app_bootstrap.py`, `python/mic_eq/ui/main_window.py`, `python/mic_eq/ui/main_window_parts/{desktop,shutdown}.py`, `python/mic_eq/ui/tray.py` | `--tray-host` / `--ui-window` launch modes, `processing_transport` (`virtual_cable` \| `direct_apo`) + AEC3 controls/telemetry, QML process exits completely on close-to-tray. | `ruff check`, `pyright`, targeted UI/config pytest suite, then full `pytest python/tests -q`. |
| **Wave 5** | **W5-1** Packaging, Smoke & Docs | `AudioForge.spec`, `build_exe.ps1`, `build_msi.ps1`, `installer/AudioForge.wxs`, `python/tools/package_smoke.py`, `python/tools/license_inventory.py`, `licenses/**` | Bundle `audioforge-tray.exe`, `audioforge-apo-ctl.exe`, `apo/audioforge_apo.dll`; add BSD-3 notice for `sonora-aec3`; enforce zero-UAC per-user MSI default; update smoke checks. | `package_smoke.py --source-only`; `pytest python/tests/test_workflow_contracts.py`; full `build_exe.ps1`; `package_smoke.py`; hidden `dist\AudioForge\AudioForge.exe --smoke-test` (exit 0). |

## Alternatives Considered

- **Keep `audioforge-dsp` inside `rust-core` with `#[cfg(feature = "no-python")]`:** Rejected. `pyo3` build scripts and `python313.dll` linker flags remain hardwired in `rust-core/build.rs` and `Cargo.toml`, making accidental leakage into `audioforge_apo.dll` too easy.
- **Named `Global\` file mapping instead of `%ProgramData%\AudioForge\state.bin`:** Rejected. Creating objects in `Global\` requires `SeCreateGlobalPrivilege`, which fails for standard interactive users on Win11 24H2.
- **Load `onnxruntime.dll` and models from `%LOCALAPPDATA%\AudioForge` inside `audiodg.exe`:** Rejected. `audiodg.exe` runs as `NT AUTHORITY\LOCAL SERVICE` in a protected host; loading executable code from user-writable folders is an elevation-of-privilege vector.
- **Static-link `onnxruntime.lib` into `audioforge_apo.dll`:** Rejected. Forces `audiodg.exe` to fail loading the entire APO (breaking capture) if `onnxruntime.dll` is missing or damaged, instead of degrading gracefully to passthrough.
- **Remove VB-CABLE support after adding Direct APO:** Rejected. VB-CABLE requires zero UAC elevation, zero HKLM mutations, and serves as the fallback on locked-down machines or hostile driver stacks.
- **Keep QtWidgets/QML resident in tray and call `trim()` / `WorkingSet` tricks:** Rejected. Does not release GPU/D3D11 surfaces or QML object trees reliably; exiting the window process reclaims memory deterministically.

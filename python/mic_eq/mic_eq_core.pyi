"""Typing surface for the PyO3 extension implemented in ``rust-core``."""

from array import array
from collections.abc import Buffer, Callable, Iterable, Mapping, Sequence
from typing import Any

FloatBuffer = array[float]
IntBuffer = array[int]
FloatMatrix = list[array[float]]
ArrayInput = Buffer | Sequence[float] | Sequence[int] | Sequence[bool] | Sequence[Sequence[float]] | Any


class DeviceInfo:
    name: str
    is_default: bool
    endpoint_id: str | None
    host_api: str
    direction: str
    sample_rate: int | None
    channels: int | None
    name_ordinal: int

    def __repr__(self) -> str: ...


class CancelToken:
    """Lock-free cancellation flag polled by detached Rust analysis workers."""

    def __init__(self) -> None: ...
    def cancel(self) -> None: ...
    def reset(self) -> None: ...
    def is_cancelled(self) -> bool: ...


class LiveTelemetrySnapshot:
    """Single lock-free snapshot of all live 60 Hz UI telemetry values."""

    running: bool
    bypass: bool
    raw_monitor: bool
    input_rms_db: float
    input_peak_db: float
    output_rms_db: float
    output_peak_db: float
    input_peak_since_read: float | None
    output_pre_limiter_peak_since_read: float | None
    output_peak_since_read: float | None
    input_full_scale_count: int
    output_full_scale_count: int
    compressor_enabled: bool
    compressor_gain_reduction_db: float
    compressor_current_release_ms: float
    compressor_auto_makeup_enabled: bool
    compressor_current_lufs: float
    compressor_current_makeup_gain: float
    deesser_gain_reduction_db: float
    limiter_gain_reduction_db: float
    vad_probability: float
    vad_backend_available: bool
    vad_result_fresh: bool
    noise_floor_db: float
    gate_gain_db: float
    gate_detector_db: float
    gate_effective_threshold_db: float | None
    eq_dynamic_gains_db: list[float]
    aec_active: bool
    aec_erle_db: float
    aec_delay_ms: float
    aec_aux_underruns: int
    df_voice_hold_restores: int
    df_adaptive_tier: int
    df_adaptive_stepdowns: int
    vg_click_reduction_db: float
    vg_pop_hpf_hz: float
    vg_speech_blend_ratio: float


class LevelMeterTracker:
    """Native peak-hold, recent-peak, clip-marker, and dB geometry state for ``LevelMeter``."""

    db_min: float
    db_max: float
    peak_hold_dwell_s: float
    peak_decay_rate: float
    clip_hold_seconds: float
    clip_strip_seconds: float
    clip_flat_top_samples: int
    recent_peak_seconds: float
    measurement_available: bool
    peak_available: bool
    rms_db: float
    peak_db: float
    peak_hold_db: float
    is_clipping: bool
    clip_marker: bool
    clip_peak_db: float
    clip_samples: int
    last_full_scale_count: int | None

    def __init__(
        self,
        db_min: float = -60.0,
        db_max: float = 0.0,
        peak_hold_dwell_s: float = 0.4,
        peak_decay_rate: float = 20.0,
        clip_hold_seconds: float = 3.0,
        clip_strip_seconds: float = 0.5,
        clip_flat_top_samples: int = 6,
        recent_peak_seconds: float = 10.0,
    ) -> None: ...
    def set_levels(
        self, rms_db: float | None, peak_db: float | None, now: float
    ) -> bool: ...
    def set_rms_level(self, rms_db: float) -> bool: ...
    def set_unavailable(self) -> bool: ...
    def note_peak(
        self,
        peak: float | None,
        clip_peak: float | None,
        full_scale_count: int | None = None,
        now: float = 0.0,
    ) -> bool: ...
    def recent_peak_db(self, seconds: float, now: float) -> float | None: ...
    def clipped_within(self, seconds: float, now: float) -> bool: ...
    def full_scale_samples_within(self, seconds: float, now: float) -> int: ...
    def forget_full_scale_count(self) -> None: ...
    def clear_clip_marker(self) -> bool: ...
    def should_decay(self) -> bool: ...
    def mark_decay_started(self, now: float) -> None: ...
    def decay(self, now: float, decay_rate: float | None = None) -> bool: ...
    def normalized_db(self, db: float) -> float: ...
    def db_to_y(self, db: float, height: float) -> float: ...
    def bar_positions(self, height: float) -> tuple[float, float, float, float]: ...


class EqGraphCurves:
    """All EQ graph curves computed in one native call."""

    freq_points: list[float]
    static_tone_response_db: list[float]
    correction_response_db: list[float]
    static_band_curves_db: list[list[float]]
    band_curves_db: list[list[float]]
    tone_response_db: list[float]
    response_db: list[float]
    input_filter_db: list[float]
    static_total_response_db: list[float]
    total_response_db: list[float]
    handle_db: list[float]


class AudioProcessor:
    """Native audio engine.

    Safe to call from any thread: getters and setters never block on a start,
    stop or recovery in progress, and start, stop and service_recovery release
    the GIL while they run.
    """

    def __init__(self) -> None: ...
    def start(
        self,
        input_device: str | None = None,
        output_device: str | None = None,
        input_device_name_ordinal: int = 0,
        output_device_name_ordinal: int = 0,
        input_device_endpoint_id: str | None = None,
        output_device_endpoint_id: str | None = None,
    ) -> str: ...
    def stop(self) -> None: ...
    def is_running(self) -> bool: ...
    def get_active_input_device(self) -> str | None: ...
    def get_active_input_device_endpoint_id(self) -> str | None: ...
    def get_active_input_device_name_ordinal(self) -> int | None: ...
    def get_active_output_device(self) -> str | None: ...
    def get_active_output_device_endpoint_id(self) -> str | None: ...
    def get_active_output_device_name_ordinal(self) -> int | None: ...
    def sample_rate(self) -> int: ...
    def set_bypass(self, bypass: bool) -> None: ...
    def is_bypass(self) -> bool: ...
    def set_raw_monitor_enabled(self, enabled: bool) -> None: ...
    def is_raw_monitor_enabled(self) -> bool: ...
    def set_input_channel_mode(self, mode: str) -> None: ...
    def get_input_channel_mode(self) -> str: ...
    def set_input_cleanup_mode(self, mode: str) -> None: ...
    def get_input_cleanup_mode(self) -> str: ...
    def set_input_exclusive_mode(self, enabled: bool) -> None: ...
    def is_input_exclusive_mode(self) -> bool: ...
    def get_vad_probability(self) -> float: ...
    def is_vad_available(self) -> bool: ...
    def is_vad_backend_available(self) -> bool: ...
    def set_auto_threshold(self, enabled: bool) -> None: ...
    def get_noise_floor(self) -> float: ...
    def auto_threshold_enabled(self) -> bool: ...
    def vad_pre_gain(self) -> float: ...
    def set_rnnoise_enabled(self, enabled: bool) -> None: ...
    def is_rnnoise_enabled(self) -> bool: ...
    def set_rnnoise_strength(self, strength: float) -> None: ...
    def get_rnnoise_strength(self) -> float: ...
    def set_noise_suppression_attenuation_limit_db(self, limit_db: float) -> None: ...
    def get_noise_suppression_attenuation_limit_db(self) -> float: ...
    def set_noise_model(self, model: str) -> bool: ...
    def get_noise_model(self) -> str: ...
    def list_noise_models(self) -> list[tuple[str, str]]: ...
    def set_aec_settings(
        self,
        enabled: bool,
        suppression_mode: int = 1,
        fixed_delay_ms: float = 0.0,
        reference_device_name: str | None = None,
    ) -> None: ...
    def set_deepfilter_voice_hold_enabled(self, enabled: bool) -> None: ...
    def set_deepfilter_adaptive_ladder_enabled(self, enabled: bool) -> None: ...
    def set_voice_guard_settings(
        self,
        click_ducking_enabled: bool = False,
        pop_guard_enabled: bool = False,
        speech_protection_enabled: bool = False,
        click_max_attenuation_db: float = 12.0,
        pop_max_hpf_hz: float = 150.0,
        max_speech_attenuation_db: float = 15.0,
    ) -> None: ...
    def set_eq_enabled(self, enabled: bool) -> None: ...
    def is_eq_enabled(self) -> bool: ...
    def get_eq_band_config(
        self, band: int
    ) -> tuple[str, float, float, float, int, bool] | None: ...
    def get_eq_band_configs(self) -> list[dict[str, Any]]:
        """Return all 10 tone EQ band configs as dicts including dynamic EQ fields."""
        ...
    def set_eq_band_dynamic(
        self,
        band: int,
        enabled: bool,
        threshold_db: float,
        range_db: float,
        attack_ms: float,
        release_ms: float,
    ) -> None:
        """Configure dynamic EQ parameters for a single tone EQ band."""
        ...
    def get_eq_band_dynamic(
        self, band: int
    ) -> tuple[bool, float, float, float, float] | None: ...
    def get_eq_dynamic_gains_db(self) -> list[float]:
        """Get live per-band dynamic EQ gain offsets in dB."""
        ...
    def apply_eq_settings_v2(
        self,
        bands: Sequence[tuple[str, float, float, float, int, bool]],
    ) -> None: ...
    def apply_eq_layers(
        self,
        correction_bands: Sequence[tuple[str, float, float, float, int, bool]],
        tone_bands: Sequence[tuple[str, float, float, float, int, bool]],
    ) -> None: ...
    def apply_deesser_settings(self, settings: dict[str, Any]) -> None: ...
    def apply_compressor_settings(self, settings: dict[str, Any]) -> None: ...
    def apply_gate_settings(self, settings: dict[str, Any]) -> None: ...
    def get_deesser_low_cut_hz(self) -> float: ...
    def get_deesser_high_cut_hz(self) -> float: ...
    def get_deesser_auto_amount(self) -> float: ...
    def get_deesser_gain_reduction_db(self) -> float: ...
    def is_compressor_enabled(self) -> bool: ...
    def get_compressor_release(self) -> float: ...
    def get_compressor_current_release(self) -> float: ...
    def get_compressor_auto_makeup_enabled(self) -> bool: ...
    def get_compressor_current_lufs(self) -> float: ...
    def get_compressor_current_makeup_gain(self) -> float: ...
    def set_warmth_enabled(self, enabled: bool) -> None: ...
    def is_warmth_enabled(self) -> bool: ...
    def set_warmth_drive_db(self, drive_db: float) -> None: ...
    def get_warmth_drive_db(self) -> float: ...
    def set_warmth_character(self, character: float) -> None: ...
    def get_warmth_character(self) -> float: ...
    def set_warmth_mix(self, mix: float) -> None: ...
    def get_warmth_mix(self) -> float: ...
    def apply_warmth_settings(self, settings: dict[str, Any]) -> None: ...
    def set_limiter_enabled(self, enabled: bool) -> None: ...
    def is_limiter_enabled(self) -> bool: ...
    def set_limiter_ceiling(self, ceiling_db: float) -> None: ...
    def set_limiter_release(self, release_ms: float) -> None: ...
    def set_limiter_careful_output_enabled(self, enabled: bool) -> None: ...
    def get_limiter_effective_ceiling_db(self) -> float: ...
    def get_input_peak_db(self) -> float: ...
    def get_input_rms_db(self) -> float: ...
    def get_output_peak_db(self) -> float: ...
    def get_output_rms_db(self) -> float: ...
    @staticmethod
    def input_spectrum_bin_count() -> int:
        """Bands of the input analyser's spectrum (96)."""
        ...

    @staticmethod
    def input_spectrum_bin_frequencies(out: Buffer) -> None:
        """Fill ``out`` with each band's centre frequency in Hz, rising from about 20 to about 20000.

        The bands are log-spaced between 20 Hz and 20 kHz. ``out`` must be a
        writable, contiguous 1-D float32 buffer of ``input_spectrum_bin_count()``
        values: another type, dtype or dimension count raises ``TypeError``,
        another length, a strided or a read-only array ``ValueError``.
        """
        ...

    def read_input_spectrum(self, out: Buffer) -> int:
        """Copy the latest spectrum of the microphone input into ``out``; return its frame number.

        One value per band in dBFS, clamped to [-120, 0]; a full-scale sine
        reads about 0 dB in its band whatever the band's width. Measured on the
        mono signal that enters the DSP loop, before any processing, in every
        processing path: a 2048-point Hann FFT every 1024 samples, rising at
        once and falling 20 dB per 300 ms. Display only.

        The frame number rises with every frame, also across restarts. It is 0
        (and every band reads -120) before the first frame of a run and while
        the stream is stopped. Bands of one call may come from two adjacent
        frames. ``out`` follows the rules of ``input_spectrum_bin_frequencies``.
        Allocates nothing; call it at the display's frame rate.
        """
        ...
    def take_input_peak_since_read(self) -> float:
        """Largest absolute input sample since the previous call, then reset it.

        Linear amplitude, not dB: 0.0 means silence (or nothing since the last
        call), 1.0 is full scale, and a float device can deliver more than 1.0
        (reported unclamped). Convert and clamp in Python. Non-finite samples
        are ignored. The value is held by the realtime thread between calls, so
        a transient between two polls is never missed; the first call after
        ``start`` covers the time since ``start``.

        This is a destructive read (an atomic swap to zero): a second caller,
        such as a setup dialog polling beside the main window, would take the
        peak away from the first. Exactly one object in the Python process may
        call this; it must keep the running maximum and share it with anyone
        else who needs it. A peak published between the read and the reset is
        not lost; it appears in the next call.

        Measured on the mono signal that enters the DSP loop: after channel
        mix-down and any input resampling, before sanitizing, the 80 Hz
        pre-filter and cleanup, in every processing path (including raw
        monitor and bypass). It is therefore not the value ``get_input_peak_db``
        shows, which is taken after the pre-filter and cleanup.
        """
        ...

    def take_output_peak_since_read(self) -> float:
        """Largest absolute sample queued for the output device since the previous call.

        Same semantics as ``take_input_peak_since_read`` (linear amplitude,
        destructive read, single caller). Measured after the final true-peak
        limiter, the output clamp, the non-finite sanitizer and the start-up
        fade, at the output device's sample rate, on samples that were actually
        written to the output queue (samples dropped by a short write are not
        included). With the limiter off the clamp is at 1.0, so this is at most
        1.0. It is taken before the device callback, so it keeps reporting while
        the output is muted or the device is stalled.
        """
        ...

    def take_output_pre_limiter_peak_since_read(self) -> float:
        """Largest absolute sample of the OUT meter tap since the previous call.

        Same semantics as ``take_input_peak_since_read``. Measured where
        ``get_output_peak_db`` is measured: after the compressor, the main
        limiter and makeup, before the final true-peak limiter and clamp, so it
        can exceed 1.0 and is the held counterpart of the OUT meter bar. Use
        ``take_output_peak_since_read`` for what the output actually carries.
        Must be called by the same single reader as the other ``take_*`` methods.
        """
        ...

    def get_input_full_scale_count(self) -> int:
        """Input samples with absolute value >= 0.999 (-0.009 dBFS), cumulative since start.

        Non-destructive and monotonic:
        it restarts at zero on ``start``, any number of readers may call it, and
        each reader takes its own difference between two calls. 0.999 is the
        level ``raw_capture_is_clipped`` uses, and it counts a saturated
        converter's exact +/-1.0 (and 32767/32768) that the older
        ``clip_event_count`` (strictly above 1.0) does not. It rises by one per
        sample, so it cannot tell a single touch of full scale from a flat top;
        ``raw_capture_is_clipped`` needs a run of samples for that. Same
        measurement point as ``take_input_peak_since_read``.
        """
        ...

    def get_output_full_scale_count(self) -> int:
        """Queued output samples with absolute value >= 0.999, cumulative since start.

        Non-destructive and monotonic, same threshold as
        ``get_input_full_scale_count``, same measurement point as
        ``take_output_peak_since_read``. With the limiter on and its ceiling at
        or above 0.999 a hard-limited signal counts too, so judge "full scale
        with the limiter off" together with the limiter setting.
        """
        ...

    def get_live_telemetry(self, consume_peaks: bool = False) -> LiveTelemetrySnapshot:
        """Capture all live 60 Hz telemetry values using only lock-free atomic reads.

        When ``consume_peaks`` is ``True``, atomically swaps and clears the three
        peak-since-read holds; only the single authorized meter tick should pass ``True``.
        """
        ...

    def get_compressor_gain_reduction_db(self) -> float: ...
    def get_gate_gain_db(self) -> float:
        """Gain the noise gate applies in dB: 0 when open or off, down to -120."""
        ...

    def get_gate_detector_db(self) -> float:
        """Level the noise gate's detector measures in dBFS; -120 while the gate is off or stopped."""
        ...

    def get_gate_effective_threshold_db(self) -> float | None:
        """Effective noise gate threshold in dBFS, or None when unavailable."""
        ...

    def get_latency_ms(self) -> float: ...
    def get_engine_latency_ms(self) -> float: ...
    def get_input_device_latency_ms(self) -> float: ...
    def set_latency_compensation_ms(self, compensation_ms: float) -> None: ...
    def get_input_buffer_smoothed_samples(self) -> int: ...
    def get_output_buffer_samples(self) -> int: ...
    def output_sample_rate(self) -> int: ...
    def output_fixed_buffer_frames(self) -> int: ...
    def input_fixed_buffer_frames(self) -> int: ...
    def get_dsp_time_smoothed_ms(self) -> float: ...
    def get_buffer_smoothed_samples(self) -> int: ...
    def reset_dropped_samples(self) -> None: ...
    def get_input_callback_age_ms(self) -> int:
        """Milliseconds since the input callback last ran; ``2**64 - 1`` before its first call."""
        ...

    def get_output_callback_age_ms(self) -> int:
        """Milliseconds since the output callback last ran; ``2**64 - 1`` before its first call."""
        ...

    def noise_backend_failed(self) -> bool: ...
    def noise_backend_error(self) -> str | None: ...
    def set_recovery_suppressed(self, suppressed: bool) -> None: ...
    def is_recovery_suppressed(self) -> bool: ...
    def get_runtime_diagnostics(self) -> dict[str, Any]: ...
    def service_recovery(self) -> bool | None: ...
    def is_recovery_requested(self) -> bool: ...
    def is_recovering(self) -> bool: ...
    def get_stream_restart_count(self) -> int: ...
    def get_last_stream_error(self) -> str | None: ...
    def get_last_restart_reason(self) -> str | None: ...
    def start_raw_recording(
        self, duration_secs: float, before_cleanup: bool = False
    ) -> None: ...
    def stop_raw_recording(self) -> FloatBuffer: ...
    def is_recording_complete(self) -> bool: ...
    def recording_progress(self) -> float: ...
    def recording_level_db(self) -> float: ...
    def set_output_mute(self, muted: bool) -> None: ...
    def queue_output_probe(self, samples: ArrayInput) -> None: ...
    def is_output_probe_complete(self) -> bool: ...
    def cancel_output_probe(self) -> None: ...
    def start_monitoring(
        self,
        device_name: str | None = None,
        device_name_ordinal: int = 0,
        device_endpoint_id: str | None = None,
    ) -> str: ...
    def stop_monitoring(self) -> None: ...
    def is_monitoring(self) -> bool: ...
    def set_monitor_gain(self, gain: float) -> None: ...
    def get_monitor_gain(self) -> float: ...
    def monitor_error(self) -> str | None: ...
    def get_monitor_callback_error_count(self) -> int: ...
    def get_monitor_dropped_samples(self) -> int: ...


def list_input_devices() -> list[DeviceInfo]: ...
def list_output_devices() -> list[DeviceInfo]: ...
class ApoStateBridge:
    """Lock-free bridge to the APO shared-memory state mapping."""

    def __init__(
        self,
        state_path: str | None = None,
        create_if_missing: bool = True,
    ) -> None: ...
    @classmethod
    def new_in_memory(cls) -> "ApoStateBridge": ...
    def is_alive(self) -> bool: ...
    def read_telemetry(self) -> dict[str, Any]: ...
    def read_params(self) -> dict[str, Any]: ...
    def write_params(self, params_dict: dict[str, Any]) -> None: ...
    def toggle_output_muted(self) -> bool: ...
    def set_output_muted(self, muted: bool) -> None: ...
    def set_bypass(self, bypass: bool) -> None: ...
    def reset_fault_latch(self) -> int: ...
    def state_path(self) -> str | None: ...


class PreviewPlayer:
    """Dedicated CPAL playback engine for listening comparison clips."""

    def __init__(self) -> None: ...
    def load_clips(
        self,
        clips: Mapping[str, ArrayInput],
        sample_rate: int,
        *,
        level_match_gains_db: Mapping[str, float] | None = None,
        level_match_safety_gain_db: float = 0.0,
        raw_safety_gain_db: float = 0.0,
    ) -> None: ...
    def set_level_match_gains(
        self,
        gains_db: Mapping[str, float],
        *,
        level_match_safety_gain_db: float = 0.0,
        raw_safety_gain_db: float = 0.0,
    ) -> None: ...
    def set_level_match(self, enabled: bool) -> None: ...
    def level_match(self) -> bool: ...
    def set_volume(self, volume: float) -> None: ...
    def volume(self) -> float: ...
    def set_looping(self, looping: bool) -> None: ...
    def looping(self) -> bool: ...
    def open_device(
        self,
        endpoint_id: str | None = None,
        device_name: str | None = None,
        name_ordinal: int = 0,
        *,
        fallback_to_default: bool = False,
    ) -> str: ...
    def play(
        self,
        clip_name: str | None = None,
        start_seconds: float | None = None,
    ) -> None: ...
    def switch_clip(self, clip_name: str) -> None: ...
    def pause(self) -> None: ...
    def stop(self) -> None: ...
    def seek(self, seconds: float) -> None: ...
    def position_seconds(self) -> float: ...
    def duration_seconds(self) -> float: ...
    def state(self) -> str: ...
    def is_playing(self) -> bool: ...
    def active_clip(self) -> str | None: ...
    def clip_names(self) -> list[str]: ...
    def device_name(self) -> str | None: ...
    def device_endpoint_id(self) -> str | None: ...
    def device_sample_rate(self) -> int | None: ...
    def last_error(self) -> str | None: ...
    def close(self) -> None: ...
# Linux only: AudioForge's PipeWire virtual microphone.
def create_virtual_microphone() -> None: ...
def virtual_microphone_running() -> bool: ...
def default_source_is_virtual_microphone() -> bool: ...
def default_source_watch_failed() -> bool: ...
def eq_magnitude_response_v2(
    frequencies_hz: Sequence[float],
    bands: Sequence[tuple[str, float, float, float, int, bool]],
    sample_rate: float,
) -> list[float]: ...
def compute_eq_graph_curves(
    base_frequencies_hz: Sequence[float],
    bands: Sequence[tuple[str, float, float, float, int, bool]],
    sample_rate: float,
    correction_bands: Sequence[tuple[str, float, float, float, int, bool]] | None = None,
    cleanup_mode: str = "off",
    engine_mode: str = "normal",
    eq_enabled: bool = True,
    dynamic_gains_db: Sequence[float] | None = None,
    handle_min_db: float = -12.0,
    handle_max_db: float = 12.0,
) -> EqGraphCurves:
    """Compute all EQ graph curves in one native call."""
    ...
def predict_eq_response_native(
    freqs: ArrayInput,
    gains: ArrayInput,
    qs: ArrayInput,
    center_freqs: ArrayInput,
    filter_types: Sequence[str] | None = None,
    *,
    slopes_db_per_octave: Sequence[int] | None = None,
    enabled: Sequence[bool] | None = None,
    sample_rate: float | None = None,
) -> FloatBuffer:
    """Predict cascaded EQ magnitude response (dB) for arbitrary band counts using live SVF math."""
    ...
def vicanek_biquad_coefficients(
    gain_db: float,
    q: float,
    fc: float,
    filter_type: str,
    sample_rate: float = 48_000.0,
) -> tuple[float, float, float, float, float, float]:
    """Return Vicanek (2016) Nyquist-matched biquad coefficients (b0, b1, b2, a0, a1, a2)."""
    ...
def rbj_biquad_coefficients(
    gain_db: float,
    q: float,
    fc: float,
    filter_type: str,
    sample_rate: float = 48_000.0,
) -> tuple[float, float, float, float, float, float]:
    """Return unnormalized RBJ bilinear biquad coefficients (b0, b1, b2, a0, a1, a2)."""
    ...
def rbj_bandpass_coeffs(
    frequency_hz: float,
    q: float,
    sample_rate: float,
) -> tuple[FloatBuffer, FloatBuffer]:
    """Return constant-0-dB-peak RBJ BandPass coefficients (b, a) matching eq.rs/biquad.rs."""
    ...
def filter_biquad(
    audio: ArrayInput,
    b: ArrayInput,
    a: ArrayInput,
) -> FloatBuffer:
    """Filter 1-D audio with a time-domain second-order DF2T IIR section in float64."""
    ...
def detector_envelope_db(
    audio: ArrayInput,
    sample_rate: float,
    frequency_hz: float,
    q: float,
    attack_ms: float,
    release_ms: float,
    frame_ends: ArrayInput,
    frame_size: int | None = None,
) -> FloatBuffer:
    """Estimate the eq.rs dynamic sidechain envelope level (dBFS) per frame."""
    ...
def estimate_voiced_f0_hz(
    active_frames: ArrayInput,
    sample_rate: float,
) -> float | None:
    """Estimate median voiced fundamental frequency (Hz) via realfft autocorrelation."""
    ...
def propose_dynamic_mud_band(
    audio_data: ArrayInput,
    sample_rate: float,
    freqs: ArrayInput,
    measured_db: ArrayInput,
    target_db: ArrayInput,
    eq_settings: Mapping[str, Any],
    vad_probabilities: ArrayInput | None = None,
) -> dict[str, Any] | None:
    """Propose a conservative dynamic cut targeting tone band 1, or None."""
    ...
def input_prefilter_response_db(
    frequencies_hz: Sequence[float],
    cleanup_mode: str,
    sample_rate: float,
) -> list[float]:
    """Static part of the fixed input conditioning, in dB, built from the DSP's own filters.

    Every cleanup mode gives the DC blocker and an 80 Hz high-pass: "off" uses
    the fixed one, "gentle" and "strong" the cleanup's own, which starts at
    80 Hz. While rumble is detected cleanup raises it to 100 Hz (gentle) or
    120 Hz (strong), and while hum is detected it adds notches; both follow the
    signal and are not included. Raw monitor skips the conditioning altogether.
    """
    ...
def simulate_eq_v2(
    audio: ArrayInput,
    sample_rate: float,
    bands: Sequence[tuple[str, float, float, float, int, bool]],
    return_output_audio: bool = False,
    dynamic_bands: Sequence[tuple[bool, float, float, float, float]] | None = None,
) -> dict[str, Any]:
    """When requested, output_audio is an owned contiguous array.array('f')."""
    ...
def _k_weighted_48k(audio: ArrayInput) -> FloatBuffer: ...
def processing_ranges() -> dict[str, dict[str, tuple[float, float]]]:
    """Minimum and maximum of every numeric setting, by section and preset key.

    The live setters clamp to these values, and presets are validated against
    them. Sections: gate, rnnoise, deesser, compressor and limiter.
    """
    ...
def processing_defaults() -> dict[str, dict[str, bool | int | float | str]]:
    """The native default of every persisted stage setting, by section and preset key.

    The live controls and the offline parsers start from these values.
    Sections: gate, eq (``enabled`` only; the bands carry their own
    defaults), rnnoise, deesser, compressor and limiter.
    """
    ...
def processing_constants() -> dict[str, Any]:
    """Canonical DSP constants outside the persisted preset range/default tables."""
    ...
def noise_model_ids() -> list[str]:
    """The noise model ids a saved preset may name, in listing order."""
    ...

def analyze_vad_probabilities(
    audio: ArrayInput, sample_rate: int, threshold: float = 0.48
) -> list[float]:
    """Require 8–192 kHz with integral 32 ms windows; use analyze_offline_vad for 44.1 kHz."""
    ...
def analyze_offline_vad(
    audio: ArrayInput,
    sample_rate: int,
    *,
    threshold: float = 0.48,
    pre_gain: float = 1.0,
) -> tuple[FloatBuffer | None, str]:
    """Silero posteriors and "silero", or (None, "energy_fallback").

    Rates without whole 32 ms windows are resampled to 48 kHz; pre_gain (at
    least 0.1) is applied before inference. A gain or threshold that float()
    rejects, a non-positive or non-finite gain, an empty capture, a
    non-positive rate, an invalid threshold, non-finite samples or a model
    failure falls back.
    """
    ...
def map_causal_vad_probabilities(
    probabilities: ArrayInput | None,
    positions: ArrayInput,
    sample_rate: int,
) -> FloatBuffer | None:
    """Per position, the newest posterior whose window ended by it, clipped to [0, 1].

    None for missing, empty or non-finite posteriors, no positions, or a
    non-positive rate. A fractional rate is truncated with int().
    """
    ...
def clamp(value: float, low: float, high: float) -> float:
    """Python's max(low, min(high, value)): a NaN value yields high."""
    ...
def band_mean(
    freqs: ArrayInput, values: ArrayInput, low: float, high: float
) -> float:
    """float64 mean of values over low..high Hz, or of all values when no bin falls in it.

    freqs and values must have the same shape (IndexError otherwise).
    """
    ...
def resample_poly(samples: ArrayInput, up: int, down: int) -> FloatBuffer:
    """Pure-Rust Kaiser-windowed polyphase resampling of 1-D real audio.

    ``array('f')`` / native float32 buffers return ``array('f')``; ``array('d')``,
    integer buffers, and Python numeric sequences return ``array('d')``. Strings,
    bytes, objects, complex, and non-native dtypes raise ``TypeError``. An
    identity ratio returns a fresh copy, and empty audio returns an empty array
    preserving float32 vs float64.
    """
    ...
def generate_probe_signal(
    sample_rate: int = 48_000, duration_ms: float = 80.0, amplitude: float = 0.8
) -> FloatBuffer:
    """A deterministic repeated Barker-coded probe, peak-normalized to amplitude."""
    ...
def analyze_latency(
    reference_probe: ArrayInput | None,
    recorded_signal: ArrayInput | None,
    sample_rate: int = 48_000,
    min_search_ms: float = 5.0,
    max_search_ms: float = 500.0,
    expected_playback_start_ms: float | None = None,
    expected_playback_jitter_ms: float | None = None,
    expected_latency_min_ms: float | None = None,
    expected_latency_max_ms: float | None = None,
    route_kind: str | None = None,
) -> dict[str, Any]:
    """The fields of analysis.latency_calibration.LatencyCalibrationResult."""
    ...
def find_peaks_distance_prominence(
    samples: ArrayInput, *, distance: int, prominence: float
) -> IntBuffer:
    """1-D local maxima with SciPy find_peaks' distance and prominence semantics."""
    ...
def log_freq_quadrature_weights(freqs: ArrayInput) -> FloatBuffer: ...
def weighted_quantile(
    values: ArrayInput, weights: ArrayInput, quantile: float
) -> float: ...
def snr_reliability_weight(
    snr_db: float | ArrayInput,
) -> float | FloatBuffer: ...
def welch_hamming_density(
    samples: ArrayInput, sample_rate: float, nperseg: int, noverlap: int
) -> tuple[FloatBuffer, FloatBuffer]: ...
def default_nperseg(sample_rate: float) -> int: ...
def select_voiced_samples(
    audio: ArrayInput, frame_size: int, hop_size: int
) -> FloatBuffer: ...
def compute_voice_spectrum(
    audio: ArrayInput, fs: float = 48000.0, nperseg: int | None = None
) -> tuple[FloatBuffer, FloatBuffer]: ...
def frame_rms_db(frames: ArrayInput) -> FloatBuffer: ...
def interpolate_vad_probabilities(
    vad_probabilities: ArrayInput | None,
    frame_starts: ArrayInput,
    frame_size: int,
    sample_rate: int,
) -> FloatBuffer | None: ...
def voiced_frame_mask(
    frame_rms_db: ArrayInput,
    *,
    vad_probabilities: ArrayInput | None = None,
    frame_starts: ArrayInput | None = None,
    frame_size: int | None = None,
    sample_rate: int = 48000,
) -> list[bool]: ...
def robust_median_spectrum(
    freqs: ArrayInput, spectra_db: ArrayInput
) -> tuple[FloatBuffer, float]: ...
def window_spectrum_db(
    frame: ArrayInput, fs: float
) -> tuple[FloatBuffer, FloatBuffer]: ...
def frame_spectra_db(
    frames: ArrayInput, fs: float
) -> tuple[FloatBuffer, FloatMatrix] | None: ...
def measurement_reliability(
    freqs: ArrayInput,
    spectra_db: ArrayInput,
    frame_starts: ArrayInput,
    frame_size: int,
) -> tuple[
    Any,  # Runtime: FloatMatrix (list[array('d')]); kept Any until spectrum.py widens its annotation.
    FloatBuffer,
    FloatBuffer,
    float,
    float,
]: ...
def analyze_voice_spectrum(
    audio: ArrayInput,
    fs: float = 48000.0,
    nperseg: int | None = None,
    *,
    vad_probabilities: ArrayInput | None = None,
    noise_audio: ArrayInput | None = None,
    noise_spectrum_override: tuple[ArrayInput, ArrayInput] | None = None,
    noise_reference_source_override: str | None = None,
) -> dict[str, Any]: ...
def get_octave_frequencies(
    fraction: int = 6,
    limits: tuple[float, float] = (20.0, 20000.0),
    ref_freq: float = 1000.0,
) -> tuple[FloatBuffer, FloatBuffer, FloatBuffer]: ...
def smooth_spectrum_octave(
    freqs: ArrayInput, spectrum_db: ArrayInput, fraction: int = 6
) -> FloatBuffer: ...
def raised_cosine_blend(
    freqs: ArrayInput, center_hz: float, half_width_oct: float = 0.25
) -> FloatBuffer: ...
def smooth_perceptual_rows(
    freqs: ArrayInput,
    spectra_db: ArrayInput,
    strength: str = "balanced",
    octave_bands: tuple[
        tuple[ArrayInput, ArrayInput, ArrayInput],
        tuple[ArrayInput, ArrayInput, ArrayInput],
        tuple[ArrayInput, ArrayInput, ArrayInput],
        tuple[ArrayInput, ArrayInput, ArrayInput],
    ]
    | None = None,
) -> FloatMatrix: ...
def smooth_spectrum_perceptual(
    freqs: ArrayInput,
    spectrum_db: ArrayInput,
    strength: str | None = "balanced",
    octave_bands: tuple[
        tuple[ArrayInput, ArrayInput, ArrayInput],
        tuple[ArrayInput, ArrayInput, ArrayInput],
        tuple[ArrayInput, ArrayInput, ArrayInput],
        tuple[ArrayInput, ArrayInput, ArrayInput],
    ]
    | None = None,
) -> FloatBuffer: ...
def find_octave_spaced_peaks(
    spectrum_db: ArrayInput, freqs: ArrayInput, octave_fraction: float = 3.0
) -> tuple[FloatBuffer, FloatBuffer]: ...
def capture_is_silent(audio: ArrayInput) -> bool: ...
def noise_frame_analysis(
    audio: ArrayInput,
    sample_rate: int,
    *,
    frame_size: int | None = None,
    hamming_window: bool = False,
) -> dict[str, Any] | None: ...
def noise_interpolate_vad(
    probabilities: ArrayInput | None,
    frame_starts: ArrayInput,
    frame_size: int,
    sample_rate: int,
) -> FloatBuffer | None: ...
def noise_quality_mean(components: Sequence[tuple[float, float]]) -> float: ...
def noise_metadata_mismatches(
    noise: Any, speech: Any, sample_rate: int
) -> tuple[list[str], float | None]: ...
def noise_db_rms(audio: ArrayInput) -> float: ...
def noise_db_peak(audio: ArrayInput) -> float: ...
def analyze_noise_reference(
    noise_audio: ArrayInput,
    speech_audio: ArrayInput | None,
    sample_rate: int,
    *,
    noise_metadata: Any = None,
    speech_metadata: Any = None,
    noise_vad_probabilities: ArrayInput | None = None,
    speech_vad_probabilities: ArrayInput | None = None,
) -> dict[str, Any]: ...
HEADROOM_TARGET_DB: float
LIMITER_GAIN_REDUCTION_WARN_DB: float
TRUE_PEAK_GAIN_REDUCTION_WARN_DB: float
NATIVE_SAFETY_METRICS: tuple[str, str, str]
def flatten_chain_settings(chain_settings: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The flat settings simulate_auto_eq_chain takes, from nested stage settings.

    Absent settings take their defaults; one that is no finite number, boolean or
    integer raises ValueError. Flat native-boundary settings override the nested ones.
    """
    ...
def band_array_eq_inputs(
    eq_settings: Mapping[str, Any],
) -> tuple[list[tuple[float, float, float]], bool]:
    """(bands, enabled) from band_freqs, band_gains and band_qs; ValueError unless 10 finite each."""
    ...
def headroom_excess_db(simulation: Mapping[str, Any]) -> float:
    """How far a simulation passes the headroom rule; it fits at <= 0.

    Infinite when a safety metric is missing or not a finite number.
    """
    ...
def is_headroom_safe(simulation: Mapping[str, Any]) -> bool:
    """headroom_excess_db(simulation) <= 0."""
    ...
def safety_metric_problems(simulation: Mapping[str, Any]) -> list[str]:
    """One message per safety metric that is missing, non-numeric or not finite."""
    ...
def validate_comparison_capture(
    audio_data: ArrayInput,
    sample_rate: int,
    max_seconds: float = 60.0,
) -> FloatBuffer: ...
def comparison_db_from_rms(samples: ArrayInput) -> float: ...
def comparison_db_from_peak(samples: ArrayInput) -> float: ...
def comparison_linear_from_db(value_db: float) -> float: ...
def comparison_common_safety_gain_db(
    clips: Sequence[ArrayInput] | Any,
    playback_peak_db: float = -1.0,
) -> float: ...
def comparison_level_match_gain_db(
    delta_db: float,
    max_level_match_db: float = 12.0,
) -> float: ...
def comparison_fallback_speech_mask(audio: ArrayInput) -> list[bool]: ...
def comparison_vad_speech_mask(
    probabilities: ArrayInput,
    sample_rate: int,
    sample_count: int,
    threshold: float = 0.48,
) -> list[bool] | None: ...
def comparison_speech_level_db(
    samples: ArrayInput,
    mask: ArrayInput,
) -> float: ...
def comparison_playback_safe(
    samples: ArrayInput,
    level_match_gain_db: float = 0.0,
    safety_gain_db: float | None = None,
    playback_peak_db: float = -1.0,
) -> tuple[FloatBuffer, float]: ...
def comparison_prepare_clips(
    original: ArrayInput,
    current: ArrayInput,
    proposed: ArrayInput,
    speech_mask: ArrayInput,
    *,
    level_match: bool = False,
    max_level_match_db: float = 12.0,
    playback_peak_db: float = -1.0,
) -> dict[str, Any]: ...
def simulate_auto_eq_chain(
    audio: ArrayInput,
    sample_rate: float,
    bands: Sequence[tuple[float, float, float]],
    settings: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """output_audio is an owned contiguous array.array('f') when requested.

    silence_level_delta_db is float | None: aligned output minus input RMS
    on measurable quiet blocks, or None when no such evidence exists.
    silence_analysis_block_count reports the number of measured quiet blocks.
    """
    ...
def simulate_auto_makeup_control(
    audio: ArrayInput,
    sample_rate: float,
    vad_probabilities: Sequence[float],
    noise_floor_db: float,
    noise_reliability: float,
    settings: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """When requested, output_audio is an owned contiguous array.array('f')."""
    ...
def simulate_product_resampler(
    samples: Sequence[float],
    input_rate: int,
    output_rate: int,
    chunk_size: int = 256,
    sinc_len: int | None = None,
    window: str | None = None,
) -> tuple[list[float], int, int, list[int]]: ...
def product_resampler_configuration() -> tuple[int, str, str, int, int]: ...
def simulate_gate_suppressor_order(
    audio: ArrayInput,
    vad_probabilities: Sequence[float],
    suppressor_before_gate: bool,
    suppressor_strength: float = 1.0,
    settings: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """output_audio and optional dry_audio are owned contiguous array.array('f')."""
    ...
def configure_deepfilter_runtime_paths(
    library_path: str | None = None, model_path: str | None = None
) -> None: ...


# Windows WASAPI QPC latency meter (rust-core/src/analysis/qpc_latency.rs)
QPC_DEFAULT_DURATION_S: float
QPC_DEFAULT_MIN_DELAY_MS: float
QPC_DEFAULT_MAX_DELAY_MS: float
QPC_DEFAULT_WINDOW_MS: float
QPC_DEFAULT_THRESHOLD_DB: float
QPC_DEFAULT_MIN_LEVEL_DBFS: float
QPC_DEFAULT_MIN_GAP_MS: float
QPC_DEFAULT_MIN_NCC: float
QPC_MIN_ACCEPTED_EVENTS: int
QPC_INSUFFICIENT_EVENTS_MESSAGE: str
QPC_DEVICE_IN_USE_MESSAGE: str
QPC_RAW_MODE_ACCEPTED: str
QPC_RAW_MODE_REJECTED_FALLBACK: str
QPC_RAW_MODE_INTERFACE_UNAVAILABLE: str
QPC_RAW_MODE_NOT_REQUESTED: str
QPC_RAW_MODE_FAILED: str

def qpc_format_com_error(what: str, hr: int) -> str: ...
def qpc_find_paired_virtual_cable_capture_endpoint(
    output_name: str,
    capture_endpoints: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None: ...
def qpc_stream_time_at(
    rate: int,
    pkt_index: ArrayInput,
    pkt_time: ArrayInput,
    index: int,
) -> float: ...
def qpc_stream_index_at(
    rate: int,
    pkt_index: ArrayInput,
    pkt_time: ArrayInput,
    t_sec: float,
) -> int: ...
def qpc_detect_onset_events(
    samples: ArrayInput,
    rate: int,
    threshold_db: float = 15.0,
    min_level_dbfs: float = -50.0,
    min_gap_ms: float = 300.0,
) -> list[int]: ...
def qpc_envelope(
    samples: ArrayInput,
    rate: int,
) -> FloatBuffer: ...
def qpc_normalized_xcorr(
    template: ArrayInput,
    region: ArrayInput,
) -> FloatBuffer: ...
def qpc_analyze_streams(
    stream_a_label: str,
    stream_a_rate: int,
    stream_a_samples: ArrayInput,
    stream_a_pkt_index: ArrayInput,
    stream_a_pkt_time: ArrayInput,
    stream_b_label: str,
    stream_b_rate: int,
    stream_b_samples: ArrayInput,
    stream_b_pkt_index: ArrayInput,
    stream_b_pkt_time: ArrayInput,
    *,
    min_delay_ms: float = 5.0,
    max_delay_ms: float = 500.0,
    window_ms: float = 40.0,
    threshold_db: float = 15.0,
    min_level_dbfs: float = -50.0,
    min_gap_ms: float = 300.0,
    min_ncc: float = 0.5,
    min_events: int = 2,
    route_kind: str = "live_qpc_loopback",
) -> dict[str, Any]: ...
def qpc_analysis_to_result_dict(
    analysis: Mapping[str, Any],
    engine_latency_ms: float = 0.0,
    *,
    route_kind: str | None = None,
) -> dict[str, Any]: ...
def qpc_measure_live_route(
    *,
    input_endpoint_id: str | None = None,
    input_name: str | None = None,
    output_endpoint_id: str | None = None,
    output_name: str | None = None,
    duration_s: float = 7.0,
    min_delay_ms: float = 5.0,
    max_delay_ms: float = 500.0,
    engine_latency_ms: float = 0.0,
    sample_engine_latency: Any = None,
    cancel_event: Any = None,
    on_progress: Any = None,
    on_level_db: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]: ...


# OS / desktop platform glue (rust-core/src/platform/)
def parse_global_hotkey(shortcut: str) -> tuple[int, int]: ...
def portal_trigger(shortcut: str) -> str: ...
def dbus_object_path(app_id: str) -> str: ...
def escape_dbus_address_value(value: str) -> str: ...
def resolve_dbus_session_bus_address() -> str | None: ...
def autostart_dir() -> str: ...
def desktop_exec_argument(value: str) -> str: ...
def parse_desktop_entry_keys(text: str) -> dict[str, str]: ...
def parse_gtk_animations_ini(text: str) -> bool | None: ...
def gtk_animations_enabled() -> bool | None: ...
def windows_user_sid() -> str: ...
def read_win32_msg(ptr: int) -> tuple[int, int, int]: ...
def register_win32_hotkey(hotkey_id: int, modifiers: int, virtual_key: int) -> None: ...
def unregister_win32_hotkey(hotkey_id: int) -> bool: ...
def win32_key_down(virtual_key: int) -> bool: ...
def windows_startup_dir() -> str: ...
def read_windows_shortcut(path: str) -> tuple[str, str, str]: ...
def write_windows_shortcut(
    path: str,
    target: str,
    arguments: str,
    description: str,
    working_directory: str,
) -> None: ...
def set_windows_app_user_model_id(app_id: str) -> None: ...
def extract_win32_icons(path: str, index: int) -> tuple[int, int] | None: ...
def destroy_win32_icon(hicon: int) -> bool: ...
def set_win32_window_icon(hwnd: int, icon_type: int, hicon: int) -> int: ...
def set_windows_taskbar_properties(
    hwnd: int,
    app_id: str,
    relaunch_command: str,
    display_name: str,
    icon_resource: str,
) -> None: ...
def windows_reduced_motion() -> bool | None: ...
def windows_transparency_enabled() -> bool | None: ...
def windows_contrast_colors() -> dict[str, str] | None: ...


# Config, presets, calibration & diagnostics export (rust-core/src/config/)
PRESET_FORMAT_VERSION: str
OLDEST_OPENED_VERSION: str
LAST_CONVERTING_VERSION: str
MAX_PRESET_FILE_BYTES: int
CONFIG_SCHEMA_VERSION: int
MIN_CONFIG_SCHEMA_VERSION: int
CALIBRATION_SCHEMA_VERSION: int
CALIBRATION_COMPATIBILITY: str
DIAGNOSTICS_SCHEMA_NAME: str
DIAGNOSTICS_SCHEMA_VERSION: int
DIAGNOSTICS_MAX_SERIALIZED_BYTES: int
DIAGNOSTICS_MIN_PSEUDONYM_KEY_BYTES: int

def config_json_loads(text: str) -> Any: ...
def config_json_dumps(
    value: Any,
    indent: int | None = None,
    sort_keys: bool = False,
    ensure_ascii: bool = True,
) -> str: ...
def config_version_tuple(version: str) -> tuple[int, int, int]: ...
def config_replace_file(source: str, destination: str) -> None: ...
def config_publish_exclusive(temporary_path: str, destination: str) -> None: ...
def config_write_atomic(
    destination: str, payload: bytes, overwrite: bool = True
) -> None: ...
def config_preserve_invalid_config(filepath: str) -> bool: ...
def config_normalize_device_identity(data: Any) -> dict[str, Any] | None: ...
def config_device_identity_stable_dict(data: Any) -> dict[str, Any]: ...
def config_build_device_route_key(input_device: Any, output_device: Any) -> str: ...
def config_build_input_preference_key(identity: Any) -> str: ...
def config_parse_latency_profile_key(
    key: str,
) -> tuple[dict[str, Any], dict[str, Any]] | None: ...
def config_canonical_input_preference_key(key: str) -> str | None: ...
def config_q_from_bandwidth_octaves(
    frequency_hz: float, bandwidth_octaves: float, sample_rate: float
) -> float: ...
def config_validate_bool(value: Any, param_name: str, section: str) -> bool: ...
def config_validate_range(
    value: Any,
    min_val: float,
    max_val: float,
    param_name: str,
    section: str,
    strict: bool = False,
) -> float: ...
def config_coerce_window_geometry(value: Any) -> dict[str, int] | None: ...
def config_validate_eq_band(data: Any, index: int) -> dict[str, Any]: ...
def config_validate_eq_settings(data: Any) -> dict[str, Any]: ...
def config_validate_latency_profile(data: Any) -> dict[str, Any]: ...
def config_validate_preset_file_size(filepath: str) -> None: ...
def config_sanitize_preset_stem(name: str) -> str: ...
def config_validate_preset(data: Any) -> dict[str, Any]: ...
def config_parse_preset_json(text: str) -> dict[str, Any]: ...
def config_serialize_preset_json(data: Any) -> str: ...
def config_resolve_preset_path(
    requested_path: str, allowed_roots: Sequence[str] | None
) -> str: ...
def config_normalize_app_config(data: Any) -> dict[str, Any]: ...
def config_check_version(data: Any) -> int: ...
def calibration_fingerprint(value: Any) -> str: ...
def calibration_validate_result(value: Any) -> dict[str, Any] | None: ...
def calibration_parse_results(value: Any) -> list[dict[str, Any]]: ...
def calibration_settings_parts(
    settings: Any,
) -> tuple[dict[str, Any], dict[str, Any]]: ...
def parse_runtime_snapshot(
    diagnostics: Mapping[str, Any],
) -> tuple[dict[str, Any], frozenset[str], frozenset[str]]: ...
def hmac_sha256_hex(key: bytes, message: bytes) -> str: ...
def diagnostics_sanitize_setup_result(result: Any) -> dict[str, Any] | None: ...
def diagnostics_filename(app_version: str, stamp_yyyymmdd_hhmmss: str) -> str: ...
def diagnostics_build_snapshot(
    app_version: str,
    runtime_values: Mapping[str, Any],
    runtime_present: Sequence[str],
    runtime_valid: Sequence[str],
    config: Mapping[str, Any],
    processing_settings: Mapping[str, Any],
    input_device: Any,
    output_device: Any,
    processing_sample_rate_hz: Any,
    output_sample_rate_hz: Any,
    running: bool,
    setup_result: Any,
    interface: Any,
    generated_at_utc: str,
    pseudonym_key: bytes,
    system_info: Mapping[str, str],
) -> dict[str, Any]: ...
def diagnostics_serialize_snapshot(snapshot: Mapping[str, Any]) -> bytes: ...
def diagnostics_write_snapshot(path: str, snapshot: Mapping[str, Any]) -> None: ...
def diagnostics_allowlists() -> dict[str, Any]: ...


# App logic & Qt-free UI state machines (rust-core/src/app_logic/)
HEALTH_PEAK_WINDOW_SECONDS: float
DEVICE_ACTIVITY_WARN_MS: int
DEVICE_ACTIVITY_BAD_MS: int
NO_CALLBACK_YET: int
DEVICE_STARTUP_GRACE_SECONDS: float
INPUT_PHASE_WARNING_CORRELATION: float
NOISE_SELECTION_DROPPED_WARNING: str
INPUT_PEAK_WARN_DB: float
INPUT_PEAK_TARGET_DB: float
OUTPUT_PEAK_TARGET_DB: float
DEFAULT_GATE_RANGE_DB: float
DEFAULT_SAMPLE_RATE: int
GATE_HOLD_LOUD_DB: float
GATE_HOLD_SECONDS: float
GATE_HOLD_GRACE_SECONDS: float


class RecentStreamHealth:
    def __init__(self) -> None: ...
    @property
    def recent_events(self) -> frozenset[str]: ...
    @property
    def _counts(self) -> dict[str, int]: ...
    @property
    def _last_events(self) -> dict[str, float]: ...
    def observe_snapshot(self, snapshot: Any, now: float) -> frozenset[str]: ...


def gate_hold_attenuation_db(gate_range_db: float = ...) -> float: ...
def health_buffer_chip(
    pipeline_buf: int, sample_rate: int = ...
) -> tuple[str, str]: ...
def health_plural(
    count: float, singular: str, plural_form: str | None = None
) -> str: ...
def input_health_state(
    rms_db: Any = None,
    peak_db: Any = None,
    full_scale_samples: int = 0,
    phase_rescue_active: bool = False,
    cleanup_rumble_detected: bool = False,
    cleanup_hum_detected: bool = False,
    cleanup_mode: str = "off",
    crest_factor_db: Any = None,
) -> tuple[str, str]: ...
def output_health_state(
    rms_db: Any = None,
    at_full_scale: bool = False,
    limiter_enabled: bool = True,
    peak_db: Any = None,
    true_peak_delta: bool = False,
    true_peak_db: Any = None,
    true_peak_headroom_db: Any = None,
    short_term_lufs: Any = None,
    limiter_history_db: Any = None,
    true_peak_limiter_history_db: Any = None,
    muted: bool = False,
) -> tuple[str, str]: ...
def advice_for(chip_text: str, sound_settings: str | None = None) -> str: ...
def diagnostic_tokens(
    snapshot: Any, keys: Sequence[tuple[str, str]]
) -> list[str]: ...
def runtime_health(
    snapshot: Any,
    readings: Any,
    recent_events: Any,
    memory: Any,
    now: float,
    gate_range_db: float | None = None,
    sample_rate: int | None = None,
    latency_tip_base: str = "",
    latency_lower_bound_note: str = "",
    latency_lower_bound_note_no_buffer: str = "",
    dropped_tooltip_base: str = "",
) -> dict[str, Any]: ...
def health_summary(
    rows: Sequence[tuple[str, str]],
    mute_error: bool = False,
    idle_advice: str = ...,
    sound_settings: str | None = None,
) -> tuple[str, str, str]: ...


DEFAULT_HISTORY_LIMIT: int


class ConfigurationHistoryCore:
    def __init__(self, limit: Any = None) -> None: ...
    @property
    def limit(self) -> int: ...
    @property
    def size(self) -> int: ...
    @property
    def cursor(self) -> int: ...
    @property
    def revision(self) -> int: ...
    @property
    def can_undo(self) -> bool: ...
    @property
    def can_redo(self) -> bool: ...
    @property
    def current(self) -> Any: ...
    @property
    def previous(self) -> Any: ...
    @property
    def undo_label(self) -> str | None: ...
    @property
    def redo_label(self) -> str | None: ...
    def steps_to(self, matches: Any) -> int | None: ...
    def initialize(
        self,
        snapshot: Any,
        payload_json: str,
        label: str,
        processing_mode: str | None = None,
        calibration_context_key: str | None = None,
        noise_reference_reliability: float = 0.0,
        preset_record: Any = None,
    ) -> None: ...
    def record(
        self,
        snapshot: Any,
        payload_json: str,
        label: str,
        processing_mode: str | None = None,
        calibration_context_key: str | None = None,
        noise_reference_reliability: float = 0.0,
        preset_record: Any = None,
    ) -> bool: ...
    def undo(self, restore: Any) -> Any: ...
    def redo(self, restore: Any) -> Any: ...


def canonical_sound_json(payload: dict[str, Any]) -> str: ...
def changed_configuration_paths(previous: Any, current: Any) -> set[str]: ...
def explicit_provenance_after_edit(
    previous_payload: dict[str, Any],
    current_payload: dict[str, Any],
    valid_paths: Any,
) -> dict[str, str]: ...
def validate_snapshot_processing_mode(
    processing_mode: str | None = None,
) -> None: ...


LEVEL_CHECK_SECONDS: float
LEVEL_HOLD_SECONDS: float
TARGET_PEAK_DB: float
TARGET_SPEECH_DB: float
ROOM_LOUD_DB: float


class TimedLevelWindow:
    hold_seconds: float
    def __init__(self, hold_seconds: float = ...) -> None: ...
    def append(self, value: float, now: float) -> None: ...
    def extend(self, values: Sequence[float], now: float) -> None: ...
    def prune(self, now: float) -> None: ...
    def clear(self) -> None: ...
    def is_full(self, now: float) -> bool: ...
    def values(self, now: float | None = None) -> list[float]: ...
    def __len__(self) -> int: ...
    def __bool__(self) -> bool: ...


def level_verdict_from_levels(
    peak_db: float,
    speech_db: float,
    too_quiet_db: float = ...,
    too_loud_db: float = ...,
    again: str = ...,
    clipped: bool = False,
    sound_settings: str | None = None,
) -> tuple[str, str, str, float | None, float | None, int]: ...
def level_verdict_from_samples(
    samples: ArrayInput,
    sample_rate: int = 48_000,
    clip_level: float = 0.999,
    silent: bool = False,
    clipped: bool = False,
    too_quiet_db: float = ...,
    too_loud_db: float = ...,
    again: str = ...,
    sound_settings: str | None = None,
) -> tuple[str, str, str, float | None, float | None, int]: ...
def live_level_verdict(
    rms_values: Sequence[float],
    peak_values: Sequence[float],
    window_full: bool = False,
    too_quiet_db: float = ...,
    too_loud_db: float = ...,
    again: str = ...,
    sound_settings: str | None = None,
) -> tuple[str, str, str, float | None, float | None, int] | None: ...
def classify_take_rules(
    rms_values: Sequence[float],
    peak_values: Sequence[float],
    recorded_s: float,
    window_full: bool = False,
    full_scale_db: float = ...,
    speech_min_duration_s: float = 3.0,
    too_quiet_db: float = ...,
    too_loud_db: float = ...,
    sound_settings: str | None = None,
) -> list[tuple[str, str, str, str]]: ...
def level_check_text(rms_db: float, peak_db: float, dot: str = ...) -> str: ...
def level_room_noise_message(rms_values: Sequence[float]) -> tuple[str, str]: ...
def level_clipped_message(
    change_db: int, sound_settings: str | None = None
) -> str: ...
def level_choices(code: str, proceed: str) -> tuple[str, str | None, str]: ...


VIRTUAL_OUTPUT_MARKERS: tuple[str, ...]
AUDIOFORGE_MIC_ENDPOINT: str
FOLLOW_DEFAULT_INPUT_ENDPOINT: str
OWN_MICROPHONE_MESSAGE: str
STARTUP_BUILTIN_PREFIX: str
STARTUP_CUSTOM_PREFIX: str
STARTUP_CUSTOM_FILE_PREFIX: str


def find_identity_index(
    identities: Sequence[Any], identity: Any, allow_name_fallback: bool = False
) -> int: ...
def identity_is_persistable(
    identities: Sequence[Any], identity: Any
) -> bool: ...
def device_name_ordinal(identity: Any) -> int: ...
def default_device_index(identities: Sequence[Any]) -> int: ...
def is_virtual_cable_name(name: str) -> bool: ...
def preferred_output_index(identities: Sequence[Any]) -> int: ...
def should_check_own_microphone(
    is_linux: bool, endpoint_id: str | None = None
) -> bool: ...
def note_own_microphone_refusal() -> int: ...
def own_microphone_refusal_count() -> int: ...
def set_own_microphone_refusal_count(count: int) -> None: ...
def startup_builtin_id(preset_key: str) -> str: ...
def startup_custom_id(preset_name: str) -> str: ...
def startup_custom_file_id(filename: str) -> str: ...
def normalize_startup_preset_id(
    value: str,
    builtins: Sequence[tuple[str, str]],
    custom_names: Sequence[str] = ...,
) -> str: ...
def startup_preset_display_name(
    preset_id: str, builtins: Sequence[tuple[str, str]]
) -> str: ...
def startup_preset_selection_index(
    preset_id: str,
    builtins: Sequence[tuple[str, str]],
    custom_entries: Sequence[tuple[str, str]],
) -> tuple[str, int | None]: ...
def route_preset_selection_index(
    preset_id: str, custom_entries: Sequence[tuple[str, str]]
) -> tuple[str, int] | None: ...
def refusal_reason_for_preset_id(
    preset_id: str, refused: Sequence[tuple[str, str, str, bool]]
) -> str | None: ...


def setup_reason_rule_patterns() -> list[str]: ...
def setup_reason_match_index(
    reason: str, sound_settings: str | None = None
) -> int | None: ...
def setup_is_mapped(
    reason: str, sound_settings: str | None = None
) -> bool: ...
def setup_plain_reason(
    reason: str, sound_settings: str | None = None
) -> str: ...
def setup_plain_reasons(
    reasons: Sequence[str], sound_settings: str | None = None
) -> list[str]: ...
def setup_plain_error(
    text: str, sound_settings: str | None = None
) -> str: ...
def setup_plain_stale(error: str) -> str: ...
def setup_quality_word(score: float, weak: bool = False) -> tuple[str, str]: ...
def setup_quality_tooltip(score: float, detail: str = "") -> str: ...
def setup_capture_issues(
    diagnostics: Any,
    compressor: Any = None,
    silent_reference_reason: str = ...,
    sound_settings: str | None = None,
) -> list[tuple[str, str]]: ...
def setup_other_reasons(
    uncertainty_reasons: Sequence[str],
    quality_status: str | None = None,
    first_quality_reason: str | None = None,
) -> list[str]: ...
def setup_verification_summary(
    before_db: float,
    after_db: float,
    compressor_p95_db: float,
    true_peak_db: float,
    snr_change_db: float,
) -> str: ...
def setup_plain_advice(advice: str) -> str: ...
def setup_plain_incomplete(
    error: str, sound_settings: str | None = None
) -> str: ...
def setup_reason_code(
    reason: str, sound_settings: str | None = None
) -> str: ...


def auto_eq_reason_message(reason: str) -> tuple[str, str] | None: ...
def auto_eq_target_profile_text(profile: Any = None) -> str: ...
def auto_eq_explain(
    diagnostics: Any = None,
) -> tuple[str, str, list[str], str]: ...
def auto_eq_headroom_advice(
    headroom: Any,
    chain: Any,
    proposed: bool,
    shortfall_db: int | None = None,
    excess_split_db: tuple[float, float] | None = None,
    sound_settings: str | None = None,
) -> str: ...


class RateLimiter:
    interval_ms: float
    last_call_ms: float
    @property
    def has_pending(self) -> bool: ...
    def __init__(self, interval_ms: float = 33.0) -> None: ...
    def call_decision(self, now_ms: float) -> tuple[bool, int | None]: ...
    def allow(self, now_ms: float) -> bool: ...
    def execute_pending(self, now_ms: float) -> bool: ...
    def flush(self, now_ms: float) -> bool: ...
    def cancel(self) -> None: ...
    def call_now(self, now_ms: float) -> None: ...


def is_valid_input_channel_mode(mode: Any) -> bool: ...
def is_valid_input_cleanup_mode(mode: Any) -> bool: ...
def resolve_input_preference_source(
    route_key: str | None,
    device_key: str | None,
    route_keys: Sequence[str],
    device_keys: Sequence[str],
) -> tuple[str, str] | None: ...
def store_input_preference_target(
    route_key: str | None,
    device_key: str | None,
    route_keys: Sequence[str],
) -> tuple[str, str] | None: ...
def can_set_route_input_preference(
    route_key: str | None, channel_mode: Any, cleanup_mode: Any
) -> bool: ...
def processing_mode_status_text(mode: str) -> str: ...
def normalize_processing_mode(mode: Any, fallback: str) -> str: ...
def processing_mode_transition(
    mode: str,
) -> tuple[str, bool, bool, str]: ...
def processing_mode_error_message(
    error: str, outcome: str
) -> tuple[str, int]: ...
def validate_processing_apply_args(
    processing_mode: str | None = None,
    metadata_keys: Sequence[str] | None = None,
) -> None: ...
def preset_origin_builtin_id(key: str | None = None) -> str | None: ...
def classify_preset_load_error(
    is_os_error: bool,
    is_too_old: bool,
    has_os_cause: bool,
    is_malformed: bool,
) -> str: ...
def changes_since_saved_count(
    steps: int | None, cursor: int
) -> int: ...
def is_configuration_modified(
    current_payload: str,
    saved_payload: str | None,
    current_mode: str,
    saved_mode: str,
) -> bool: ...
def restore_last_preset_action(status: str) -> tuple[bool, bool]: ...


# Auto-EQ solvers, target curve, dynamic band layout & EQ quality (Wave 2A)
def eq_fit_bounded_least_squares(
    fun: Callable[[FloatBuffer], Any],
    x0: ArrayInput,
    bounds: tuple[ArrayInput, ArrayInput],
    *,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    gtol: float = 1e-8,
    max_nfev: int | None = None,
    x_scale: ArrayInput | None = None,
) -> dict[str, Any]: ...
def eq_fit_project_gains(
    target: ArrayInput,
    lower: ArrayInput,
    upper: ArrayInput,
    max_diff: ArrayInput,
    *,
    tol: float = 1e-9,
) -> tuple[FloatBuffer, bool]: ...
def eq_fit_project_onto_polytope(
    a: ArrayInput,
    normals: ArrayInput,
    bounds: ArrayInput,
    *,
    tol: float = 1e-12,
) -> FloatBuffer | None: ...
def eq_fit_refine_gains(
    residuals: Callable[[FloatBuffer], Any],
    x0: ArrayInput,
    lower: ArrayInput,
    upper: ArrayInput,
    max_diff: ArrayInput,
    *,
    ftol: float = 1e-7,
    max_iter: int = 100,
) -> tuple[FloatBuffer, bool]: ...
def eq_fit_refine_gains_detailed(
    residuals: Callable[[FloatBuffer], Any],
    x0: ArrayInput,
    lower: ArrayInput,
    upper: ArrayInput,
    max_diff: ArrayInput,
    *,
    x_tol: float = 1e-8,
    max_iter: int = 120,
    fd_step: float = 1e-5,
    callback: Callable[[FloatBuffer], Any] | None = None,
) -> dict[str, Any]: ...

def auto_eq_weighted_band_mean(
    freqs: ArrayInput,
    values: ArrayInput,
    low_hz: float,
    high_hz: float,
) -> float: ...
def auto_eq_adaptive_voice_offsets(
    freqs: ArrayInput,
    measured_db: ArrayInput,
) -> FloatBuffer: ...
def auto_eq_get_target_curve(
    freqs: ArrayInput,
    target_preset: str = "broadcast",
    measured_db: ArrayInput | None = None,
    target_mode: str | None = "adaptive",
    band_targets: ArrayInput | None = None,
) -> FloatBuffer: ...

def auto_eq_build_dense_log_grid(freqs: ArrayInput) -> FloatBuffer: ...
def auto_eq_voice_weights(freqs: ArrayInput) -> FloatBuffer: ...
def auto_eq_q_bounds(
    center_freqs: ArrayInput,
) -> tuple[FloatBuffer, FloatBuffer]: ...
def auto_eq_high_shelf_range_hz(sample_rate: float = 48_000.0) -> tuple[float, float]: ...
def auto_eq_role_center_limits(
    sample_rate: float = 48_000.0,
) -> tuple[FloatBuffer, FloatBuffer]: ...
def auto_eq_center_bounds(
    base_centers_hz: ArrayInput,
    sample_rate: float = 48_000.0,
) -> tuple[FloatBuffer, FloatBuffer]: ...
def auto_eq_estimate_q_from_residual(
    dense_freqs: ArrayInput,
    residual_db: ArrayInput,
    center_hz: float,
    q_min: float,
    q_max: float,
    fallback_q: float,
    sample_rate: float = 48_000.0,
) -> float: ...
def auto_eq_select_dynamic_band_layout(
    dense_freqs: ArrayInput,
    residual_db: ArrayInput,
    weights: ArrayInput,
    sample_rate: float = 48_000.0,
) -> tuple[FloatBuffer, FloatBuffer]: ...
def auto_eq_spectral_tilt_fit(
    freqs: ArrayInput,
    measured_db: ArrayInput,
) -> tuple[FloatBuffer, float, float]: ...
def auto_eq_snr_reliability(snr_db: ArrayInput) -> FloatBuffer: ...
def auto_eq_snr_aware_gain_upper_bounds(
    snr_db: ArrayInput,
) -> FloatBuffer: ...
def auto_eq_snr_weight_scale_dense(
    dense_freqs: ArrayInput,
    band_centers_hz: ArrayInput,
    band_snr_db: ArrayInput,
) -> FloatBuffer: ...
def auto_eq_estimate_band_snr_db(
    dense_freqs: ArrayInput,
    spectral_snr_dense_db: ArrayInput | None,
    band_centers_hz: ArrayInput,
) -> FloatBuffer: ...

def max_boost_warning_severity(max_boost_db: float) -> float: ...
def evaluate_eq_quality_native(
    freqs: ArrayInput,
    gains: ArrayInput,
    qs: ArrayInput,
    sample_rate: float = 48_000.0,
    *,
    filter_types: Sequence[str] | None = None,
    enabled: Sequence[bool] | None = None,
    slopes_db_per_octave: Sequence[int] | None = None,
) -> dict[str, Any]: ...
def weighted_target_error_native(
    freqs: ArrayInput,
    measured_db: ArrayInput,
    target_db: ArrayInput,
    gains: ArrayInput,
    qs: ArrayInput,
    center_freqs: ArrayInput,
    weights: ArrayInput | None = None,
    *,
    sample_rate: float = 48_000.0,
) -> float: ...


# Failure detection & de-esser fusion (Wave 2B)
ANALYSIS_MIN_PEAK_COUNT: int
ANALYSIS_MIN_DYNAMIC_RANGE: float
ANALYSIS_MIN_SNR: float
ANALYSIS_MAX_SPECTRAL_FLATNESS: float

def calculate_spectral_flatness(
    spectrum_db: ArrayInput,
    freqs: ArrayInput | None = None,
) -> float: ...
def calculate_spectral_contrast(
    freqs: ArrayInput,
    spectrum_db: ArrayInput,
) -> float: ...
def calculate_dynamic_range(
    spectrum_db: ArrayInput,
    freqs: ArrayInput | None = None,
) -> float: ...
def validate_auto_eq_analysis(
    eq_settings: Mapping[str, Any],
    spectrum_db: ArrayInput,
    freqs: ArrayInput,
) -> dict[str, Any]: ...

DEESSER_MODEL_VERSION: str
DEESSER_PERSISTENT_SHAPE_VERSION: str
DEESSER_PERSISTENT_SHAPE_INTERCEPT: float
DEESSER_PERSISTENT_SHAPE_COEFFICIENTS: tuple[float, ...]
DEESSER_FRAME_FEATURE_NAMES: tuple[str, ...]
DEESSER_CLIP_FEATURE_NAMES: tuple[str, ...]
DEESSER_FRAME_INTERCEPT: float
DEESSER_FRAME_COEFFICIENTS: tuple[float, ...]
DEESSER_CLIP_INTERCEPT: float
DEESSER_CLIP_COEFFICIENTS: tuple[float, ...]
DEESSER_ENABLE_PROBABILITY_THRESHOLD: float

def deesser_predict_frame_probabilities(
    feature_rows: ArrayInput,
) -> FloatBuffer: ...
def deesser_predict_clip_probability(
    features: ArrayInput,
) -> float: ...
def deesser_persistent_shape_features(
    audio: ArrayInput,
) -> FloatBuffer | None: ...
def deesser_persistent_shape_evidence(
    audio: ArrayInput,
    sample_rate: int,
) -> dict[str, float | bool | str | None]: ...


# Compressor calibration & joint tuning (Wave 2C)
COMPRESSOR_SEARCH_BUDGET: int
COMPRESSOR_REFINED_EVAL_BUDGET: int
COMPRESSOR_P95_TARGET_TOLERANCE_DB: float
JOINT_DEFAULT_MAX_SUPPRESSOR_LATENCY_MS: float

def active_l95_db(speech_audio: ArrayInput, sample_rate: int) -> float: ...
def analytical_threshold_seed_db(
    l95_db: float,
    target_p95_db: float,
    ratio: float,
    fallback_db: float,
) -> float: ...
def compressor_threshold_bounds() -> tuple[float, float]: ...
def compressor_p95_target_status(
    calibration: Mapping[str, Any],
    target_p95_db: float,
) -> tuple[bool, str | None]: ...
def calibrate_compressor_threshold(
    speech_audio: ArrayInput,
    sample_rate: int,
    eq_settings: Mapping[str, Any],
    deesser_settings: Mapping[str, Any],
    compressor_settings: Mapping[str, Any],
    target_p95_db: float,
    target_median_db: float,
    peak_cap_db: float,
    *,
    limiter_settings: Mapping[str, Any] | None = None,
    warmth_settings: Mapping[str, Any] | None = None,
    auto_makeup_activity: list[tuple[float, float, float, float]] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    candidate_evaluator: Callable[[float, float, float, float, bool], Mapping[str, Any]] | None = None,
    workers: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]: ...

def joint_candidate_settings(
    gate_settings: Mapping[str, Any],
    noise_floor_db: float,
    threshold_delta_db: float,
    release_delta_ms: float,
) -> tuple[dict[str, Any], dict[str, Any]]: ...
def joint_gates(
    metrics: Mapping[str, float],
    incumbent_metrics: Mapping[str, float] | None = None,
) -> dict[str, bool]: ...
def tune_gate_suppression_dynamics(
    noise_audio: ArrayInput,
    speech_audio: ArrayInput,
    sample_rate: int,
    gate_settings: Mapping[str, Any],
    compressor_settings: Mapping[str, Any],
    eq_settings: Mapping[str, Any],
    deesser_settings: Mapping[str, Any],
    limiter_settings: Mapping[str, Any],
    *,
    vad_probabilities: ArrayInput | None = None,
    noise_vad_probabilities: ArrayInput | None = None,
    noise_model: str = "rnnoise",
    suppressor_strength: float = 1.0,
    suppressor_enabled: bool = True,
    incumbent_settings: Mapping[str, Any] | None = None,
    noise_floor_db: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
    max_suppressor_latency_ms: float = 35.0,
    progress_callback: Callable[[str, int], None] | None = None,
    withheld_for: str | None = None,
    simulation_noise_48k: ArrayInput | None = None,
    simulation_speech_48k: ArrayInput | None = None,
    model_order_override: list[str] | None = None,
    suppressor_latencies_ms: Mapping[str, float] | None = None,
    simulator_available: bool = True,
    suppressor_override: Callable[..., Mapping[str, Any]] | None = None,
    downstream_override: Callable[..., Mapping[str, Any]] | None = None,
    vad_override: Callable[..., tuple[Any, str]] | None = None,
    disable_render_cache: bool = False,
    workers: int | None = None,
) -> dict[str, Any]: ...


# Headroom validation, Auto-EQ optimizer & pipeline (Wave 2D)
LOCAL_ABSTENTION_CONFIDENCE_THRESHOLD: float
GLOBAL_CAPTURE_CONFIDENCE_THRESHOLD: float
REDUCED_RECOMMENDATION_CONFIDENCE_THRESHOLD: float

def auto_eq_headroom_shortfall_db(validation: Mapping[str, Any]) -> int | None: ...
def auto_eq_headroom_excess_split_db(
    validation: Mapping[str, Any],
) -> tuple[float, float] | None: ...
def auto_eq_refresh_scaled_eq_metadata(
    result: dict[str, Any],
    analysis_freqs: Any | None = None,
    measured_db: Any | None = None,
    target_db: Any | None = None,
    fit_context: Mapping[str, Any] | None = None,
    *,
    sample_rate: float = 48_000.0,
) -> None: ...
def auto_eq_apply_headroom_validation(
    audio_data: Any,
    sample_rate: float,
    eq_settings: dict[str, Any],
    chain_settings: Mapping[str, Any] | None = None,
    *,
    analysis_freqs: Any | None = None,
    measured_db: Any | None = None,
    target_db: Any | None = None,
    fit_context: Mapping[str, Any] | None = None,
    candidate_base_eq_settings: Mapping[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: CancelToken | None = None,
    simulate_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]: ...

def auto_eq_validated_unit_interval(value: Any, label: str) -> float: ...
def auto_eq_gain_only_residuals(
    gains: Any,
    dense_freqs: Any,
    measured_dense_db: Any,
    target_dense_db: Any,
    center_freqs: Any,
    fixed_qs: Any,
    weights: Any,
    sample_rate: float = 48_000.0,
) -> FloatBuffer: ...
def auto_eq_log_frequency_gain_curvature(
    gains: Any,
    centers_hz: Any,
) -> FloatBuffer: ...
def auto_eq_adjacent_gain_limits(centers_hz: Any) -> FloatBuffer: ...
def auto_eq_joint_gain_q_residuals(
    params: Any,
    dense_freqs: Any,
    measured_dense_db: Any,
    target_dense_db: Any,
    base_centers_hz: Any,
    weights: Any,
    q_prior: Any,
    sample_rate: float = 48_000.0,
) -> FloatBuffer: ...
def auto_eq_band_confidence(
    dense_freqs: Any,
    centers_hz: Any,
    residual_db: Any,
    band_snr_db: Any,
    voiced_window_ratio: float,
    repeatability_dense: Any = None,
    active_gains: Any = None,
    *,
    snr_available: bool = True,
    phonetic_coverage: float | None = None,
) -> FloatBuffer: ...
def auto_eq_constrained_gain_refinement(
    gains: Any,
    dense_freqs: Any,
    measured_dense_db: Any,
    target_dense_db: Any,
    qs: Any,
    centers_hz: Any,
    weights: Any,
    gain_lower: Any = None,
    gain_upper: Any = None,
    cancel_check: Callable[[], bool] | None = None,
    sample_rate: float = 48_000.0,
) -> tuple[FloatBuffer, bool]: ...
def auto_eq_confidence_q_upper_bounds(
    q_upper: Any,
    gains: Any,
    centers_hz: Any,
    confidence: Any = None,
) -> FloatBuffer: ...
def auto_eq_validation_confidence(
    before_error: float,
    after_error: float,
    validation_gain_scale: float,
) -> float: ...
def auto_eq_smooth_log_frequency_values(
    freqs: Any,
    values: Any,
    width_octaves: float,
) -> FloatBuffer: ...
def auto_eq_regularize_correction_residual(
    dense_freqs: Any,
    residual_db: Any,
    smoothing_strength: str | None = None,
) -> tuple[FloatBuffer, dict[str, float | str]]: ...
def auto_eq_log_frequency_mean(
    freqs: Any,
    values: Any,
    low_hz: float = 100.0,
    high_hz: float = 8000.0,
) -> float: ...
def auto_eq_build_fit_context(
    freqs: Any,
    measured_db: Any,
    target_db: Any,
    *,
    tilt_policy: str | None = "voice_safe",
    smoothing_strength: str | None = "conservative",
    weights: Any = None,
    fit_context: dict[str, object] | None = None,
) -> dict[str, object]: ...
def auto_eq_overall_confidence(
    band_confidences: Any,
    gains: Any,
    capture_confidence: float | None,
    validation_confidence: float,
) -> tuple[float, float, float]: ...
def auto_eq_validate_and_attenuate_solution(
    dense_freqs: Any,
    measured_dense_db: Any,
    target_dense_db: Any,
    gains: Any,
    qs: Any,
    centers_hz: Any,
    weights: Any,
    cancel_check: Callable[[], bool] | None = None,
    sample_rate: float = 48_000.0,
) -> tuple[FloatBuffer, float, float, float, dict[str, object]]: ...
def auto_eq_calculate_eq_bands(
    freqs: Any,
    measured_db: Any,
    target_db: Any,
    *,
    spectral_repeatability: Any = None,
    spectral_uncertainty_db: Any = None,
    phonetic_coverage: Any = None,
    voiced_window_ratio: float | None = None,
    analysis_confidence: Any = None,
    global_snr_db: Any = None,
    spectral_snr_db: Any = None,
    noise_reference_source: str | None = "unavailable",
    noise_reference_quality: float | None = None,
    noise_reference_status: str | None = "usable",
    noise_reference_reasons: Any = None,
    target_profile: str = "static",
    used_spectrum_fallback: bool = False,
    smoothing_strength: str | None = "conservative",
    tilt_policy: str | None = "preserve",
    fit_context: dict[str, object] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: CancelToken | None = None,
    sample_rate: float | None = None,
    hooks: dict[str, Any] | None = None,
    headroom_callback: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]: ...
def auto_eq_analyze(
    audio_data: Any,
    sample_rate: Any,
    target_preset: str = "broadcast",
    *,
    target_mode: str = "adaptive",
    smoothing_strength: str = "conservative",
    band_targets: Any = None,
    chain_settings: Any = None,
    headroom_candidate_base_eq_settings: Any = None,
    headroom_audio_data: Any = None,
    headroom_chain_settings: Any = None,
    vad_probabilities: Any = None,
    noise_audio: Any = None,
    noise_spectrum_override: Any = None,
    noise_reference_quality: float = 1.0,
    noise_reference_status: str = "usable",
    noise_reference_reasons: Any = None,
    tilt_policy: str = "voice_safe",
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: CancelToken | None = None,
    headroom_callback: Callable[..., dict[str, Any]] | None = None,
    calculate_eq_bands_hook: Callable[..., dict[str, Any]] | None = None,
    analyze_voice_spectrum_hook: Callable[..., Any] | None = None,
    get_target_curve_hook: Callable[..., Any] | None = None,
    validate_analysis_hook: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]: ...


# Voice Setup feature/recommendation & verification/reduction helpers (Wave 2E)
VOICE_SETUP_NOISE_MIN_DURATION_S: float
VOICE_SETUP_SPEECH_MIN_DURATION_S: float
VOICE_SETUP_FRAME_MS: float
VOICE_SETUP_HOP_MS: float
VOICE_SETUP_SUPPRESSOR_DULLING_THRESHOLD_DB: float
VOICE_SETUP_SUPPRESSOR_DULLING_MIN_FRAMES: int
VOICE_SETUP_TONAL_CHECK_BYPASSES_SUPPRESSOR: bool
VOICE_SETUP_CLIP_LEVEL: float
VOICE_SETUP_CLIP_FLAT_TOP_S: float
VOICE_SETUP_CLIP_MAX_EVENTS: int
VOICE_SETUP_LIMITER_ALLOWANCE_DB: float

def raw_capture_is_clipped(audio: Any, sample_rate: int = 48_000) -> bool: ...
def voice_setup_bounded_quality_score(components: list[tuple[float, float]]) -> float: ...
def voice_setup_rms_db(audio: Any) -> float: ...
def voice_setup_peak_db(audio: Any) -> float: ...
def voice_setup_frame_rms_db(audio: Any, sample_rate: int) -> FloatBuffer: ...
def voice_setup_active_speech_gain_db(
    frame_db: Any, active_frame_mask: Any, output_db: Any
) -> float: ...
def voice_setup_vad_masked_speech_features(
    speech: Any,
    sample_rate: int,
    noise_rms_db: float,
    vad_probabilities: Any | None = None,
    noise_audio: Any | None = None,
) -> dict[str, Any]: ...
def voice_setup_gate_range_db_bounds() -> tuple[float, float]: ...
def voice_setup_recommend_gate(
    vad_available: bool,
    noise_rms_db: float,
    speech_floor_db: float,
    speech_body_db: float,
    speech_snr_db: float,
    speech_dynamic_range_db: float,
    range_db: float = 36.0,
    noise_p95_db: float | None = None,
    noise_rms_spread_db: float | None = None,
    intra_phrase_gaps_ms: list[float] | None = None,
) -> dict[str, Any]: ...
def voice_setup_measure_sibilance_band(
    freqs: Any, spectrum_db: Any, peak_hz: float
) -> tuple[float, float]: ...
def voice_setup_recommend_deesser(
    freqs: Any,
    spectrum_db: Any,
    capture_confidence: float,
    noise_reference_quality: float = 1.0,
    noise_reference_status: str = "usable",
    robust_sibilance_excess_db: float | None = None,
    frame_evidence: Mapping[str, Any] | None = None,
    factory_defaults: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]: ...
def voice_setup_recommend_compressor(
    speech_body_db: float,
    speech_loudness_lufs: float,
    loudness_range_db: float,
    speech_snr_db: float,
    capture_confidence: float,
    dynamics_intensity: str,
    custom_target_p95_db: float,
    custom_peak_cap_db: float,
    target_lufs: float | None = None,
    capture_reliable: bool = True,
    speech_peak_db: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]: ...
def voice_setup_loudness_floor(compressor: Mapping[str, Any]) -> tuple[str, float]: ...
def voice_setup_limiter_excess_db(simulation: Mapping[str, Any], allowance_db: float) -> float: ...
def voice_setup_released_excess_db(simulation: Mapping[str, Any]) -> float: ...
def voice_setup_headroom_safe(simulation: Mapping[str, Any], allowance_db: float) -> bool: ...
def voice_setup_input_too_hot(short_term_lufs: float, compressor: Mapping[str, Any]) -> bool: ...
def voice_setup_limiter_allowance_db(
    limiter: Mapping[str, Any], compressor: Mapping[str, Any], input_too_hot: bool
) -> float: ...
def voice_setup_fit_loudness_to_headroom(
    compressor: Mapping[str, Any],
    simulation: Any,
    render: Callable[[dict[str, Any]], Any],
    allowance_db: float = 0.0,
) -> tuple[dict[str, Any], Any]: ...

SPEECH_MIN_DURATION_S: float
SUPPRESSOR_DULLING_THRESHOLD_DB: float
SUPPRESSOR_DULLING_MIN_FRAMES: int
TONAL_CHECK_BYPASSES_SUPPRESSOR: bool
MAX_VERIFICATION_ADJUSTMENTS: int
MAX_VERIFICATION_BAD_CAPTURES: int
LIMITER_PRESSURE_STEP_DB: float
TARGET_LUFS_MIN: float
TARGET_LUFS_MAX: float
REDUCIBLE_TARGETS: tuple[str, str, str]

def voice_setup_shape_error_db(
    measured_freqs: ArrayInput,
    measured_db: ArrayInput,
    target_preset: str,
    *,
    reference_db: ArrayInput | None = None,
) -> float: ...
def voice_setup_band_levels_db(
    audio: ArrayInput,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
) -> FloatBuffer: ...
def voice_setup_sibilant_change_db(
    voice_in: ArrayInput,
    voice_out: ArrayInput,
    noise_in: ArrayInput,
    sample_rate: int,
) -> tuple[float | None, int]: ...
def voice_setup_validate_verification(
    noise_audio: ArrayInput,
    original_speech_audio: ArrayInput,
    verification_speech_audio: ArrayInput,
    sample_rate: int,
    setup_result: Mapping[str, Any],
    target_preset: str,
    *,
    raw_noise_audio: ArrayInput | None = None,
    raw_verification_speech_audio: ArrayInput | None = None,
    verification_chain_settings: Mapping[str, Any] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    simulate_fn: Callable[[FloatBuffer, int, dict[str, Any], dict[str, Any]], Mapping[str, Any]] | None = None,
    analyze_spectrum_fn: Callable[..., Any] | None = None,
    shape_error_fn: Callable[..., float] | None = None,
    speech_features_fn: Callable[..., Mapping[str, Any]] | None = None,
    tonal_check_bypasses_suppressor: bool | None = None,
) -> dict[str, Any]: ...
def voice_setup_reducible_targets(targets: Iterable[Any] | None = None) -> list[str]: ...
def voice_setup_reduction_metrics(outcome: Mapping[str, Any]) -> dict[str, float]: ...
def voice_setup_verification_stop(
    adjustments: int,
    targets: list[str],
    previous_metrics: Mapping[str, float] | None,
    metrics: Mapping[str, float],
) -> str | None: ...
def voice_setup_reduce_for_verification(
    compressor: Mapping[str, Any],
    deesser: Mapping[str, Any],
    targets: Iterable[str],
    *,
    verification_metrics: Mapping[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str], float | None]: ...

def voice_setup_analyze(
    noise_audio: Any,
    speech_audio: Any,
    sample_rate: int,
    target_preset: str = "broadcast",
    *,
    vad_available: bool = True,
    dynamics_intensity: str = "balanced",
    custom_target_p95_db: float = 3.5,
    custom_peak_cap_db: float = 8.0,
    target_lufs: float | None = None,
    limiter_settings: Mapping[str, Any] | None = None,
    warmth_settings: Mapping[str, Any] | None = None,
    noise_model: str | None = None,
    suppressor_strength: float | None = None,
    suppressor_enabled: bool | None = None,
    incumbent_settings: Mapping[str, Any] | None = None,
    raw_noise_audio: Any | None = None,
    raw_speech_audio: Any | None = None,
    input_cleanup_mode: str = "off",
    processing_mode: str = "normal",
    noise_metadata: Any | None = None,
    speech_metadata: Any | None = None,
    cancel_check: Callable[[], bool] | None = None,
    cancel_token: CancelToken | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
    hooks: dict[str, Any] | None = None,
    joint_workers: int | None = None,
    compressor_workers: int | None = None,
) -> dict[str, Any]: ...


# Wave 1 diagnostics, resilience, and Win32 platform helpers
class EventDeltaTrace:
    def __init__(self, capacity: int = 300) -> None: ...
    def record(
        self,
        uptime_ms: int,
        input_peak_db: float = -120.0,
        output_peak_db: float = -120.0,
        clock_drift_ppm: float = 0.0,
        input_queue_ms: float = 0.0,
        output_queue_ms: float = 0.0,
        delay_resets: int = 0,
        discontinuities: int = 0,
        device_restarts: int = 0,
        queue_overflows: int = 0,
        xruns: int = 0,
    ) -> None: ...
    def reset(self) -> None: ...
    def len(self) -> int: ...
    def __len__(self) -> int: ...
    def is_empty(self) -> bool: ...
    def recent_events_count(self, window_secs: int) -> int: ...
    def to_json(self) -> str: ...
    def format_summary(self) -> str: ...

class RestartCircuitBreaker:
    def __init__(
        self,
        max_faults: int = 3,
        window_secs: float = 60.0,
        cooldown_secs: float = 30.0,
    ) -> None: ...
    def record_fault(self, now_secs: float, reason: str) -> bool: ...
    def can_attempt_restart(self, now_secs: float) -> bool: ...
    def is_open(self, now_secs: float) -> bool: ...
    def faults_in_window(self, now_secs: float) -> int: ...
    def cooldown_remaining_secs(self, now_secs: float) -> float: ...
    def last_reason(self) -> str | None: ...
    def status_message(self, now_secs: float) -> str | None: ...
    def reset(self) -> None: ...

def list_capture_endpoint_consumers(
    endpoint_name_substring: str | None = None,
) -> list[tuple[int, str, str]]: ...

def detect_foreground_game(
    extra_exes: list[str] | None = None,
    ignore_exes: list[str] | None = None,
) -> tuple[int, str, str, bool] | None: ...

class NativeStatusPill:
    def __init__(self) -> None: ...
    def update(
        self,
        visible: bool,
        corner: str,
        tone: str,
        label: str,
        consumer_app: str | None = None,
    ) -> None: ...
    def hide(self) -> None: ...
    def close(self) -> None: ...

def read_mic_volume_percent(
    device_name_hint: str | None = None,
) -> float | None: ...

class MicVolumeLock:
    def __init__(self) -> None: ...
    def start(
        self,
        device_name_hint: str | None = None,
        target_percent: float = 100.0,
    ) -> bool: ...
    def set_target_percent(self, target_percent: float) -> None: ...
    def stop(self) -> None: ...
    def is_active(self) -> bool: ...
    def snapshot(self) -> dict[str, Any]: ...
    def reset_counters(self) -> None: ...

class AppPresetMatcher:
    def __init__(
        self,
        debounce_secs: float = 2.0,
        restore_on_exit: bool = True,
    ) -> None: ...
    def set_rules(
        self,
        rules: list[tuple[str, str, bool, int, bool]],
    ) -> None: ...
    def set_debounce_secs(self, debounce_secs: float) -> None: ...
    def set_restore_on_exit(self, restore_on_exit: bool) -> None: ...
    def notify_manual_preset_change(self, preset_name: str) -> None: ...
    def reset(self) -> None: ...
    def evaluate(
        self,
        now_secs: float,
        current_preset: str,
        active_consumers: list[tuple[str, str]],
        fullscreen_game_active: bool,
        fullscreen_game_exe: str | None = None,
    ) -> dict[str, Any]: ...

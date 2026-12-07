"""Typing surface for the PyO3 extension implemented in ``rust-core``."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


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
    def set_noise_model(self, model: str) -> bool: ...
    def get_noise_model(self) -> str: ...
    def list_noise_models(self) -> list[tuple[str, str]]: ...
    def set_eq_enabled(self, enabled: bool) -> None: ...
    def is_eq_enabled(self) -> bool: ...
    def get_eq_band_config(
        self, band: int
    ) -> tuple[str, float, float, float, int, bool] | None: ...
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
    def input_spectrum_bin_frequencies(out: npt.NDArray[np.float32]) -> None:
        """Fill ``out`` with each band's centre frequency in Hz, rising from about 20 to about 20000.

        The bands are log-spaced between 20 Hz and 20 kHz. ``out`` must be a
        writable, contiguous 1-D float32 array of ``input_spectrum_bin_count()``
        values: another type, dtype or dimension count raises ``TypeError``,
        another length, a strided or a read-only array ``ValueError``.
        """
        ...

    def read_input_spectrum(self, out: npt.NDArray[np.float32]) -> int:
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

    def get_compressor_gain_reduction_db(self) -> float: ...
    def get_gate_gain_db(self) -> float:
        """Gain the noise gate applies in dB: 0 when open or off, down to -120."""
        ...

    def get_gate_detector_db(self) -> float:
        """Level the noise gate's detector measures in dBFS; -120 while the gate is off or stopped."""
        ...

    def get_latency_ms(self) -> float: ...
    def get_engine_latency_ms(self) -> float: ...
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
    def stop_raw_recording(self) -> npt.NDArray[np.float32]: ...
    def is_recording_complete(self) -> bool: ...
    def recording_progress(self) -> float: ...
    def recording_level_db(self) -> float: ...
    def set_output_mute(self, muted: bool) -> None: ...
    def queue_output_probe(self, samples: npt.NDArray[np.float32]) -> None: ...
    def is_output_probe_complete(self) -> bool: ...
    def cancel_output_probe(self) -> None: ...


def list_input_devices() -> list[DeviceInfo]: ...
def list_output_devices() -> list[DeviceInfo]: ...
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
    audio: npt.NDArray[np.float32],
    sample_rate: float,
    bands: Sequence[tuple[str, float, float, float, int, bool]],
    return_output_audio: bool = False,
) -> dict[str, Any]:
    """When requested, output_audio is an owned contiguous NDArray[float32]."""
    ...
def _k_weighted_48k(audio: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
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
def noise_model_ids() -> list[str]:
    """The noise model ids a saved preset may name, in listing order."""
    ...

def analyze_vad_probabilities(
    audio: npt.NDArray[np.float32], sample_rate: int, threshold: float = 0.48
) -> list[float]:
    """Require 8–192 kHz with integral 32 ms windows; use analyze_offline_vad for 44.1 kHz."""
    ...
def analyze_offline_vad(
    audio: npt.ArrayLike,
    sample_rate: int,
    *,
    threshold: float = 0.48,
    pre_gain: float = 1.0,
) -> tuple[npt.NDArray[np.float64] | None, str]:
    """Silero posteriors and "silero", or (None, "energy_fallback").

    Rates without whole 32 ms windows are resampled to 48 kHz; pre_gain (at
    least 0.1) is applied before inference. A gain or threshold that float()
    rejects, a non-positive or non-finite gain, an empty capture, a
    non-positive rate, an invalid threshold, non-finite samples or a model
    failure falls back.
    """
    ...
def map_causal_vad_probabilities(
    probabilities: npt.ArrayLike | None,
    positions: npt.ArrayLike,
    sample_rate: int,
) -> npt.NDArray[np.float32] | None:
    """Per position, the newest posterior whose window ended by it, clipped to [0, 1].

    None for missing, empty or non-finite posteriors, no positions, or a
    non-positive rate. A fractional rate is truncated with int().
    """
    ...
def clamp(value: float, low: float, high: float) -> float:
    """Python's max(low, min(high, value)): a NaN value yields high."""
    ...
def band_mean(
    freqs: npt.ArrayLike, values: npt.ArrayLike, low: float, high: float
) -> float:
    """float64 mean of values over low..high Hz, or of all values when no bin falls in it.

    freqs and values must have the same shape (IndexError otherwise).
    """
    ...
def resample_poly(samples: npt.ArrayLike, up: int, down: int) -> npt.NDArray[Any]:
    """SciPy-default Kaiser polyphase resampling of 1-D audio.

    float32, float64, complex64 and complex128 keep their dtype; other real
    audio (booleans, integers, float16, byte-swapped floats) returns float64;
    extended precision, objects and byte-swapped complex raise TypeError. An
    identity ratio returns a copy, and empty audio keeps a float or complex
    dtype (float64 otherwise).
    """
    ...
def generate_probe_signal(
    sample_rate: int = 48_000, duration_ms: float = 80.0, amplitude: float = 0.8
) -> npt.NDArray[np.float32]:
    """A deterministic repeated Barker-coded probe, peak-normalized to amplitude."""
    ...
def analyze_latency(
    reference_probe: npt.ArrayLike | None,
    recorded_signal: npt.ArrayLike | None,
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
    samples: npt.ArrayLike, *, distance: int, prominence: float
) -> npt.NDArray[np.intp]:
    """1-D local maxima with SciPy find_peaks' distance and prominence semantics."""
    ...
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
def simulate_auto_eq_chain(
    audio: npt.NDArray[np.float32],
    sample_rate: float,
    bands: Sequence[tuple[float, float, float]],
    settings: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """output_audio is an owned contiguous NDArray[float32] when requested.

    silence_level_delta_db is float | None: aligned output minus input RMS
    on measurable quiet blocks, or None when no such evidence exists.
    silence_analysis_block_count reports the number of measured quiet blocks.
    """
    ...
def simulate_auto_makeup_control(
    audio: npt.NDArray[np.float32],
    sample_rate: float,
    vad_probabilities: Sequence[float],
    noise_floor_db: float,
    noise_reliability: float,
    settings: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """When requested, output_audio is an owned contiguous NDArray[float32]."""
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
    audio: npt.NDArray[np.float32],
    vad_probabilities: Sequence[float],
    suppressor_before_gate: bool,
    suppressor_strength: float = 1.0,
    settings: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """output_audio and optional dry_audio are owned contiguous NDArray[float32]."""
    ...
def configure_deepfilter_runtime_paths(
    library_path: str | None = None, model_path: str | None = None
) -> None: ...

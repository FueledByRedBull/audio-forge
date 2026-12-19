"""High-level Auto-EQ analysis pipeline."""

from collections.abc import Callable

from ..cancellation import check_analysis_cancelled
from .constants import SAMPLE_RATE
from .dynamic_mud import propose_dynamic_mud_band
from .optimizer import calculate_eq_bands
from .target import get_target_curve
from .headroom import apply_headroom_validation

def analyze_auto_eq(
    audio_data,
    sample_rate,
    target_preset='broadcast',
    *,
    target_mode="adaptive",
    smoothing_strength="conservative",
    chain_settings=None,
    headroom_candidate_base_eq_settings=None,
    headroom_audio_data=None,
    headroom_chain_settings=None,
    vad_probabilities=None,
    noise_audio=None,
    noise_spectrum_override=None,
    noise_reference_quality=1.0,
    noise_reference_status="usable",
    noise_reference_reasons=None,
    tilt_policy="voice_safe",
    cancel_check: Callable[[], bool] | None = None,
):
    """
    Complete auto-EQ analysis pipeline.

    High-level function that runs the full analysis pipeline:
    1. Compute spectrum with Hamming window
    2. Apply 1/6 octave smoothing
    3. Get target curve
    4. Calculate optimal EQ bands using least-squares
    5. Validate results

    Args:
        audio_data: Recorded audio samples (float32 NumPy array)
        sample_rate: Sample rate in Hz (should be 48000)
        target_preset: Target key from the built-in curve catalog
        target_mode: 'adaptive' for bounded voice-aware targets, 'static' for catalog targets
        smoothing_strength: 'conservative', 'balanced', 'broad', or 'off'
        chain_settings: Current deterministic downstream DSP settings for headroom simulation
        noise_audio: Optional room-noise capture for frequency-dependent SNR
        tilt_policy: 'voice_safe' by default; 'preserve' is an explicit
            microphone-shape correction mode

    Returns:
        result: Tuple of (eq_settings, validation_result)
            - eq_settings: Dict with 'band_gains' and 'band_qs' (10-element lists)
            - validation_result: ValidationResult with passed flag

    Raises:
        ValueError: If validation fails (with generic user message)
    """
    from ..spectrum import analyze_voice_spectrum, smooth_spectrum_perceptual
    from ..failure_detection import AnalysisValidationError, validate_analysis
    from ..vad import analyze_offline_vad

    check_analysis_cancelled(cancel_check)
    try:
        requested_rate = float(sample_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Auto-EQ analysis requires a {int(SAMPLE_RATE)} Hz sample rate"
        ) from exc
    if requested_rate != SAMPLE_RATE:
        raise ValueError(
            f"Auto-EQ analysis requires a {int(SAMPLE_RATE)} Hz sample rate"
        )
    vad_backend = "provided"
    if vad_probabilities is None:
        vad_probabilities, vad_backend = analyze_offline_vad(
            audio_data,
            int(sample_rate),
        )
    check_analysis_cancelled(cancel_check)

    # Step 1: Compute repeatability-aware voiced spectrum.
    spectrum_result = analyze_voice_spectrum(
        audio_data,
        sample_rate,
        vad_probabilities=vad_probabilities,
        noise_audio=noise_audio,
        noise_spectrum_override=noise_spectrum_override,
        noise_reference_source_override=(
            "validated_conservative"
            if noise_spectrum_override is not None
            else None
        ),
    )
    check_analysis_cancelled(cancel_check)
    freqs = spectrum_result.freqs
    spectrum_db = spectrum_result.median_spectrum_db

    # Step 2: Apply perceptual smoothing.
    spectrum_smoothed = smooth_spectrum_perceptual(
        freqs,
        spectrum_db,
        strength=smoothing_strength,
    )
    check_analysis_cancelled(cancel_check)

    # Step 3: Get voice-aware bounded target curve.
    target_profile = (
        f"{target_preset}:{target_mode}"
        if not spectrum_result.used_single_spectrum_fallback
        else f"{target_preset}:{target_mode}:fallback"
    )
    target_db = get_target_curve(
        freqs,
        target_preset,
        measured_db=spectrum_smoothed,
        target_mode=target_mode,
    )
    check_analysis_cancelled(cancel_check)

    # Step 4: Calculate optimal EQ bands using least-squares
    fit_context: dict[str, object] = {}
    eq_settings = calculate_eq_bands(
        freqs,
        spectrum_smoothed,
        target_db,
        spectral_repeatability=spectrum_result.spectral_repeatability,
        spectral_uncertainty_db=spectrum_result.measurement_uncertainty_db,
        phonetic_coverage=spectrum_result.phonetic_coverage,
        voiced_window_ratio=spectrum_result.voiced_window_ratio,
        analysis_confidence=spectrum_result.residual_confidence,
        global_snr_db=spectrum_result.snr_db,
        spectral_snr_db=spectrum_result.spectral_snr_db,
        noise_reference_source=spectrum_result.noise_reference_source,
        noise_reference_quality=noise_reference_quality,
        noise_reference_status=noise_reference_status,
        noise_reference_reasons=noise_reference_reasons,
        target_profile=target_profile,
        used_spectrum_fallback=spectrum_result.used_single_spectrum_fallback,
        smoothing_strength=smoothing_strength,
        tilt_policy=tilt_policy,
        fit_context=fit_context,
        cancel_check=cancel_check,
        sample_rate=requested_rate,
    )
    check_analysis_cancelled(cancel_check)
    eq_settings["target_mode"] = target_mode
    eq_settings["measurement_coverage"] = spectrum_result.measurement_coverage
    eq_settings["measurement_outlier_rejection_ratio"] = (
        spectrum_result.outlier_rejection_ratio
    )
    eq_settings["measurement_phonetic_coverage"] = (
        spectrum_result.phonetic_coverage
    )
    eq_settings["measurement_effective_blocks"] = (
        spectrum_result.effective_measurement_blocks
    )
    eq_settings["measurement_vad_backend"] = (
        "silero" if spectrum_result.vad_probability_used else vad_backend
    )
    eq_settings["measurement_vad_active_window_ratio"] = (
        spectrum_result.vad_active_window_ratio
    )
    eq_settings["measurement_noise_reference_source"] = (
        spectrum_result.noise_reference_source
    )
    eq_settings["measurement_noise_reference_quality"] = float(
        noise_reference_quality
    )
    eq_settings["measurement_noise_reference_status"] = str(
        noise_reference_status
    )
    dynamic_mud_proposal = propose_dynamic_mud_band(
        audio_data,
        requested_rate,
        freqs,
        spectrum_smoothed,
        target_db,
        eq_settings,
        vad_probabilities=vad_probabilities,
    )
    if dynamic_mud_proposal is not None:
        eq_settings["dynamic_mud_proposal"] = dynamic_mud_proposal
    eq_settings = apply_headroom_validation(
        audio_data if headroom_audio_data is None else headroom_audio_data,
        sample_rate,
        eq_settings,
        chain_settings=(
            chain_settings
            if headroom_candidate_base_eq_settings is None
            else headroom_chain_settings
        ),
        analysis_freqs=freqs,
        measured_db=spectrum_smoothed,
        target_db=target_db,
        fit_context=fit_context,
        candidate_base_eq_settings=headroom_candidate_base_eq_settings,
        cancel_check=cancel_check,
    )
    if not bool(eq_settings.get("apply_recommended", False)):
        eq_settings.pop("dynamic_mud_proposal", None)
    check_analysis_cancelled(cancel_check)

    # Step 5: Validate results
    # Capture quality must not depend on the user's fitting-smoothing choice:
    # smoothing deliberately removes peaks that the voice-presence check needs.
    validation = validate_analysis(eq_settings, spectrum_db, freqs)
    validation.details.update(
        {
            "voiced_window_ratio": spectrum_result.voiced_window_ratio,
            "spectrum_snr_db": spectrum_result.snr_db,
            "noise_reference_source": spectrum_result.noise_reference_source,
            "noise_reference_quality": eq_settings.get(
                "noise_reference_quality"
            ),
            "noise_reference_status": eq_settings.get(
                "noise_reference_status"
            ),
            "noise_reference_reasons": eq_settings.get(
                "noise_reference_reasons"
            ),
            "snr_reference_available": spectrum_result.spectral_snr_db is not None,
            "spectral_tilt_db_per_octave": spectrum_result.spectral_tilt_db_per_octave,
            "used_single_spectrum_fallback": spectrum_result.used_single_spectrum_fallback,
            "analysis_confidence": spectrum_result.residual_confidence,
            "measurement_coverage": spectrum_result.measurement_coverage,
            "measurement_outlier_rejection_ratio": spectrum_result.outlier_rejection_ratio,
            "measurement_phonetic_coverage": spectrum_result.phonetic_coverage,
            "measurement_effective_blocks": spectrum_result.effective_measurement_blocks,
            "measurement_vad_backend": eq_settings.get("measurement_vad_backend"),
            "measurement_vad_active_window_ratio": spectrum_result.vad_active_window_ratio,
            "capture_confidence": eq_settings.get("capture_confidence"),
            "eq_confidence": eq_settings.get("eq_confidence"),
            "validation_confidence": eq_settings.get("validation_confidence"),
            "validation_before_error_db": eq_settings.get("validation_before_error_db"),
            "validation_after_error_db": eq_settings.get("validation_after_error_db"),
            "validation_gain_scale": eq_settings.get("validation_gain_scale"),
            "target_mode": eq_settings.get("target_mode"),
            "smoothing_strength": eq_settings.get("smoothing_strength"),
            "residual_regularization": eq_settings.get("residual_regularization"),
            "headroom_validation": eq_settings.get("headroom_validation"),
            "headroom_safe": eq_settings.get("headroom_safe"),
            "headroom_gain_scale": eq_settings.get("headroom_gain_scale"),
            "recommendation_status": eq_settings.get("recommendation_status"),
            "apply_recommended": eq_settings.get("apply_recommended"),
            "abstention_reasons": eq_settings.get("abstention_reasons"),
            "spectral_tilt_policy": eq_settings.get("spectral_tilt_policy"),
            "spectral_tilt_slope_db_per_decade": eq_settings.get(
                "spectral_tilt_slope_db_per_decade"
            ),
            "constraint_solver_success": eq_settings.get(
                "constraint_solver_success"
            ),
        }
    )

    if not validation.passed:
        # Raise with generic user message (not technical details)
        raise AnalysisValidationError(validation.reason, validation.details["failures"])

    return eq_settings, validation

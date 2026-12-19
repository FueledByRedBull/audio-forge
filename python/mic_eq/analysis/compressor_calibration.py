"""Shared candidate evaluation and threshold-only compressor calibration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import math
import time
from typing import Any

import numpy as np

from .auto_eq import simulate_candidate_chain
from .cancellation import check_analysis_cancelled
from .parallel import ANALYSIS_WORKERS
from .signal_processing import clamp as _clamp
from ..config import LimiterSettings, WarmthSettings
from ..mic_eq_core import is_headroom_safe

_DEFAULT_LIMITER_SETTINGS: dict[str, Any] = asdict(LimiterSettings())
_LIMITER_SETTING_KEYS = frozenset(_DEFAULT_LIMITER_SETTINGS)
_DEFAULT_WARMTH_SETTINGS: dict[str, Any] = asdict(WarmthSettings())
_WARMTH_SETTING_KEYS = frozenset(_DEFAULT_WARMTH_SETTINGS)


def normalise_limiter_settings(
    settings: Mapping[str, Any] | None = None,
    *,
    require_complete: bool = False,
) -> dict[str, Any] | None:
    if settings is None:
        return None if require_complete else dict(_DEFAULT_LIMITER_SETTINGS)
    if not isinstance(settings, Mapping):
        raise ValueError("limiter settings must be a mapping")
    missing = _LIMITER_SETTING_KEYS.difference(settings)
    if missing:
        if require_complete:
            return None
        raise ValueError(
            "limiter settings are missing: " + ", ".join(sorted(missing))
        )
    return dict(settings)


def normalise_warmth_settings(
    settings: Mapping[str, Any] | None = None,
    *,
    require_complete: bool = False,
) -> dict[str, Any] | None:
    if settings is None:
        return None if require_complete else dict(_DEFAULT_WARMTH_SETTINGS)
    if not isinstance(settings, Mapping):
        raise ValueError("warmth settings must be a mapping")
    missing = _WARMTH_SETTING_KEYS.difference(settings)
    if missing:
        if require_complete:
            return None
        raise ValueError(
            "warmth settings are missing: " + ", ".join(sorted(missing))
        )
    return dict(settings)


_COMPRESSOR_SEARCH_BUDGET = 68
_COMPRESSOR_REFINED_EVAL_BUDGET = 20
_COMPRESSOR_P95_TARGET_TOLERANCE_DB = 0.75
_COMPRESSOR_SEARCH_BOUNDS = {
    "threshold_db": (-55.0, -6.0),
    "ratio": (1.5, 6.0),
    "attack_ms": (3.0, 25.0),
    "release_ms": (60.0, 320.0),
}


def _compressor_threshold_bounds() -> tuple[float, float]:
    """Return compressor search threshold bounds clamped inside Rust config ranges."""
    lo, hi = _COMPRESSOR_SEARCH_BOUNDS["threshold_db"]
    try:
        from ..config_parts.validation import validation_ranges

        r_lo, r_hi = validation_ranges()["compressor"]["threshold_db"]
        return max(lo, float(r_lo)), min(hi, float(r_hi))
    except (ImportError, OSError, KeyError, TypeError, ValueError):
        return lo, hi


def _active_l95_db(speech_audio: np.ndarray, sample_rate: int) -> float:
    """Estimate the 95th-percentile active frame RMS level (dBFS) for threshold seeding."""
    signal = np.asarray(speech_audio, dtype=np.float64).reshape(-1)
    if signal.size == 0:
        return -20.0
    frame_size = max(256, int(sample_rate * 0.040))
    hop_size = max(128, int(sample_rate * 0.020))
    if signal.size < frame_size:
        return float(10.0 * np.log10(float(np.mean(signal * signal)) + 1e-12))
    frames = np.lib.stride_tricks.sliding_window_view(signal, frame_size)[::hop_size]
    frame_db = 10.0 * np.log10(np.mean(frames * frames, axis=1) + 1e-12)
    floor = float(np.percentile(frame_db, 30.0)) + 2.0
    active = frame_db[frame_db >= floor]
    if active.size < 4:
        active = frame_db
    return float(np.percentile(active, 95.0))


def analytical_threshold_seed_db(
    *,
    l95_db: float,
    target_p95_db: float,
    ratio: float,
    fallback_db: float,
) -> float:
    """Analytical static-curve threshold seed: ``T0 = L95 - target_gr / (1 - 1/ratio)``."""
    lo, hi = _compressor_threshold_bounds()
    if not (math.isfinite(l95_db) and math.isfinite(target_p95_db) and math.isfinite(ratio)):
        return _clamp(float(fallback_db), lo, hi)
    if ratio <= 1.01:
        return _clamp(float(fallback_db), lo, hi)
    slope = 1.0 - 1.0 / float(ratio)
    seed = float(l95_db) - float(target_p95_db) / slope
    return _clamp(seed, lo, hi)
_COMPRESSOR_OBJECTIVE_NORMALIZERS = {
    "loudness_error_db": 2.0,
    "median_gr_error_db": 1.0,
    "p95_gr_error_db": 1.0,
    "headroom_shortfall_db": 1.0,
    "pumping_score_db": 1.0,
    "silence_gain_excess_db": 1.0,
    "activity_ratio_deficit": 0.20,
}
_COMPRESSOR_OBJECTIVE_WEIGHTS = {
    "loudness": 1.00,
    "median_gr": 0.35,
    "p95_gr": 0.90,
    "headroom": 0.45,
    "pumping": 0.30,
    "silence_gain": 1.50,
    "activity": 0.25,
    "prior": 0.08,
}


def _compressor_p95_target_status(
    calibration: Mapping[str, Any],
    target_p95_db: float,
) -> tuple[bool, str | None]:
    measured = calibration.get("measured_p95_gain_reduction_db")
    if (
        calibration.get("backend") != "rust"
        or not isinstance(measured, (int, float))
        or isinstance(measured, bool)
        or not np.isfinite(float(measured))
        or not np.isfinite(float(target_p95_db))
    ):
        return False, "compressor p95 gain reduction target is unavailable"

    measured_db = float(measured)
    if abs(measured_db - float(target_p95_db)) <= _COMPRESSOR_P95_TARGET_TOLERANCE_DB:
        return True, None
    return (
        False,
        "compressor p95 gain reduction target missed: "
        f"measured {measured_db:.2f} dB, target {target_p95_db:.2f} dB "
        f"(±{_COMPRESSOR_P95_TARGET_TOLERANCE_DB:.2f} dB)",
    )


def _huber(value: float) -> float:
    magnitude = abs(float(value))
    return 0.5 * magnitude * magnitude if magnitude <= 1.0 else magnitude - 0.5


class _CompressorCalibration:
    """One capture's bounded candidate cache and native winner verification."""

    def __init__(
        self,
        *,
        speech_audio: np.ndarray,
        sample_rate: int,
        eq_settings: dict[str, Any],
        deesser_settings: dict[str, Any],
        compressor_settings: dict[str, Any],
        target_p95_db: float,
        target_median_db: float,
        peak_cap_db: float,
        limiter_settings: Mapping[str, Any] | None = None,
        warmth_settings: Mapping[str, Any] | None = None,
        auto_makeup_activity: list[tuple[float, float, float, float]] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        progress_callback: Callable[[str, int], None] | None = None,
    ) -> None:
        self.speech_audio = speech_audio
        self.sample_rate = sample_rate
        self.eq_settings = eq_settings
        self.deesser_settings = deesser_settings
        self.target_p95_db = target_p95_db
        self.target_median_db = target_median_db
        self.peak_cap_db = peak_cap_db
        self.auto_makeup_activity = auto_makeup_activity
        self.cancel_check = cancel_check
        self.progress_callback = progress_callback
        self.calibrated = dict(compressor_settings)
        effective_limiter_settings = normalise_limiter_settings(limiter_settings)
        if effective_limiter_settings is None:
            raise ValueError("limiter settings are incomplete")
        self.effective_limiter_settings = effective_limiter_settings
        effective_warmth_settings = normalise_warmth_settings(warmth_settings)
        if effective_warmth_settings is None:
            raise ValueError("warmth settings are incomplete")
        self.effective_warmth_settings = effective_warmth_settings
        self.diagnostics: dict[str, Any] = {
            "backend": "unavailable",
            "objective": "bounded_multi_objective_compressor_search_v2",
            "target_p95_gain_reduction_db": target_p95_db,
            "target_median_gain_reduction_db": target_median_db,
            "target_p95_tolerance_db": _COMPRESSOR_P95_TARGET_TOLERANCE_DB,
            "target_p95_met": False,
            "peak_gain_reduction_cap_db": peak_cap_db,
            "measured_p95_gain_reduction_db": None,
            "measured_median_gain_reduction_db": None,
            "measured_peak_gain_reduction_db": None,
            "silence_level_delta_db": None,
            "silence_analysis_block_count": 0,
            "iterations": 0,
            "candidate_budget": _COMPRESSOR_SEARCH_BUDGET,
            "objective_normalizers": dict(_COMPRESSOR_OBJECTIVE_NORMALIZERS),
            "objective_weights": dict(_COMPRESSOR_OBJECTIVE_WEIGHTS),
        }
        self.started = time.perf_counter()
        self.incumbent = {
            key: _clamp(float(self.calibrated[key]), *bounds)
            for key, bounds in _COMPRESSOR_SEARCH_BOUNDS.items()
        }
        self.evaluated: dict[
            float, tuple[float, dict[str, Any], dict[str, float]]
        ] = {}

    def evaluate(
        self,
        threshold_db: float,
    ) -> tuple[float, dict[str, Any], dict[str, float]]:
        check_analysis_cancelled(self.cancel_check)
        # Only the threshold moves; the other controls stay at the incumbent,
        # limited to the supported range.
        candidate = {
            **self.calibrated,
            **self.incumbent,
            "threshold_db": _clamp(
                float(threshold_db), *_COMPRESSOR_SEARCH_BOUNDS["threshold_db"]
            ),
        }
        values = {key: float(candidate[key]) for key in _COMPRESSOR_SEARCH_BOUNDS}
        # Evaluate the same compressor controls that will be applied.  In
        # particular, auto makeup changes both loudness and downstream
        # headroom, so disabling it here would calibrate a different chain.
        simulation_compressor = dict(candidate)
        simulation_chain: dict[str, Any] = {
            "deesser": self.deesser_settings,
            "compressor": simulation_compressor,
            "warmth": dict(self.effective_warmth_settings),
            "limiter": dict(self.effective_limiter_settings),
        }
        if self.auto_makeup_activity is not None:
            simulation_chain["auto_makeup_activity"] = self.auto_makeup_activity
        simulation = simulate_candidate_chain(
            self.speech_audio.astype(np.float32, copy=False),
            self.sample_rate,
            self.eq_settings,
            simulation_chain,
        )
        if simulation.get("simulation_backend") != "rust":
            return float("inf"), simulation, values
        peak = float(simulation.get("compressor_gain_reduction_db", 0.0))
        median = float(
            simulation.get("compressor_gain_reduction_median_db", peak)
        )
        p95 = float(simulation.get("compressor_gain_reduction_p95_db", peak))
        active_ratio = float(
            simulation.get("compressor_gain_reduction_active_ratio", 0.0)
        )
        active_gain = float(simulation.get("active_output_gain_db", 0.0))
        target_lufs = float(self.calibrated.get("target_lufs", -18.0))
        measured_lufs = float(self.calibrated.get("measured_short_term_lufs", -18.0))
        input_rms_db = float(simulation.get("input_rms_db", np.nan))
        output_rms_db = float(simulation.get("output_rms_db", np.nan))
        if np.isfinite(input_rms_db) and np.isfinite(output_rms_db):
            # The native simulator reports RMS rather than LUFS.  Preserve the
            # measured capture's LUFS/RMS offset while scoring the actual
            # downstream gain delivered by this candidate.
            output_lufs = measured_lufs + output_rms_db - input_rms_db
        else:
            output_lufs = measured_lufs + active_gain
        output_true_peak = float(simulation.get("output_true_peak_db", 120.0))
        ceiling = float(
            simulation.get(
                "limiter_effective_ceiling_db",
                self.effective_limiter_settings["ceiling_db"],
            )
        )
        pre_limiter_headroom = float(
            simulation.get("pre_limiter_true_peak_headroom_db", -120.0)
        )
        pumping = float(simulation.get("compressor_pumping_score_db", 120.0))
        silence_delta = simulation.get("silence_level_delta_db", float("inf"))
        silence_gain = float("inf") if silence_delta is None else float(silence_delta)
        non_finite = bool(simulation.get("non_finite_output", True))
        finite_values = np.asarray(
            [
                peak,
                median,
                p95,
                active_ratio,
                output_lufs,
                output_true_peak,
                pre_limiter_headroom,
                pumping,
                silence_gain,
            ],
            dtype=float,
        )
        hard_rejected = bool(
            non_finite
            or not np.isfinite(finite_values).all()
            or output_true_peak > ceiling + 0.10
            or peak > self.peak_cap_db + 1.0e-6
        )
        lower, upper = _COMPRESSOR_SEARCH_BOUNDS["threshold_db"]
        # The prior is the mean over all four controls; the three that stay
        # at the incumbent contribute zero.
        prior = (
            ((values["threshold_db"] - self.incumbent["threshold_db"]) / (upper - lower)) ** 2
            / len(_COMPRESSOR_SEARCH_BOUNDS)
        )
        terms = {
            "loudness": _huber(
                (output_lufs - target_lufs)
                / _COMPRESSOR_OBJECTIVE_NORMALIZERS["loudness_error_db"]
            ),
            "median_gr": _huber(
                (median - self.target_median_db)
                / _COMPRESSOR_OBJECTIVE_NORMALIZERS["median_gr_error_db"]
            ),
            "p95_gr": _huber(
                (p95 - self.target_p95_db)
                / _COMPRESSOR_OBJECTIVE_NORMALIZERS["p95_gr_error_db"]
            ),
            "headroom": _huber(
                max(0.0, 1.0 - pre_limiter_headroom)
                / _COMPRESSOR_OBJECTIVE_NORMALIZERS["headroom_shortfall_db"]
            ),
            "pumping": _huber(
                pumping / _COMPRESSOR_OBJECTIVE_NORMALIZERS["pumping_score_db"]
            ),
            "silence_gain": _huber(
                max(0.0, silence_gain - 0.25)
                / _COMPRESSOR_OBJECTIVE_NORMALIZERS["silence_gain_excess_db"]
            ),
            "activity": _huber(
                max(0.0, 0.20 - active_ratio)
                / _COMPRESSOR_OBJECTIVE_NORMALIZERS["activity_ratio_deficit"]
            ),
            "prior": prior,
        }
        score = sum(
            _COMPRESSOR_OBJECTIVE_WEIGHTS[name] * value
            for name, value in terms.items()
        )
        if hard_rejected:
            score = float("inf")
        return float(score), simulation, values

    def evaluate_batch(self, thresholds: list[float]) -> None:
        pending = {}
        for threshold in thresholds:
            key = round(threshold, 6)
            if key not in self.evaluated and key not in pending:
                pending[key] = threshold
        items = list(pending.items())[: _COMPRESSOR_SEARCH_BUDGET - 1 - len(self.evaluated)]
        # Native simulations release the GIL and own independent DSP state.
        # Small batches bound cancellation latency and concurrent CPU use.
        with ThreadPoolExecutor(max_workers=ANALYSIS_WORKERS) as pool:
            for start in range(0, len(items), ANALYSIS_WORKERS):
                check_analysis_cancelled(self.cancel_check)
                batch = items[start : start + ANALYSIS_WORKERS]
                for (key, _), result in zip(
                    batch, pool.map(self.evaluate, [v for _, v in batch])
                ):
                    self.evaluated[key] = result
                    if self.progress_callback is not None:
                        self.progress_callback(
                            f"Calibrating compression ({len(self.evaluated)} candidates checked)...",
                            60 + int(30 * len(self.evaluated) / _COMPRESSOR_SEARCH_BUDGET),
                        )

    def analytical_seed_threshold_db(self) -> float:
        l95_db = _active_l95_db(self.speech_audio, self.sample_rate)
        return analytical_threshold_seed_db(
            l95_db=l95_db,
            target_p95_db=self.target_p95_db,
            ratio=float(self.calibrated.get("ratio", 3.0)),
            fallback_db=float(self.incumbent["threshold_db"]),
        )

    def thresholds(self) -> list[float]:
        """Coarse feasible bracket seeded around the analytical threshold ``T0``."""
        lo, hi = _compressor_threshold_bounds()
        seed = self.analytical_seed_threshold_db()
        candidates = [
            float(self.incumbent["threshold_db"]),
            lo,
            hi,
            seed - 15.0,
            seed - 6.0,
            seed - 2.5,
            seed,
            seed + 2.5,
            seed + 6.0,
            seed + 15.0,
        ]
        result: list[float] = []
        seen: set[float] = set()
        for threshold in candidates:
            check_analysis_cancelled(self.cancel_check)
            clamped = float(_clamp(threshold, lo, hi))
            key = round(clamped, 6)
            if key not in seen:
                seen.add(key)
                result.append(clamped)
        return result

    def search(self) -> None:
        """Threshold-only analytical seed + coarse bracket + bracketed refinement."""
        lo, hi = _compressor_threshold_bounds()
        self.evaluate_batch(self.thresholds())

        # If the coarse bracket hit only hard-rejected points (e.g. extreme mic level),
        # sweep a fallback grid across the full range to locate a feasible region.
        if self.best_result() is None:
            fallback = [
                float(threshold)
                for threshold in np.linspace(lo, hi, 17)
            ]
            self.evaluate_batch(fallback)

        max_evals = max(_COMPRESSOR_REFINED_EVAL_BUDGET, len(self.evaluated))
        # Up to 6 bracketed bisection rounds (<= 2 points per round, capped at <= 20 total
        # when the coarse bracket found a feasible region) for < 0.1 dB precision.
        for _ in range(6):
            chosen = self.best_result()
            if chosen is None:
                break
            remaining = max_evals - len(self.evaluated)
            if remaining <= 0:
                break
            best_t = float(chosen[2]["threshold_db"])
            sorted_ts = sorted(float(entry[2]["threshold_db"]) for entry in self.evaluated.values())
            lower_neighbors = [t for t in sorted_ts if t < best_t - 1e-6]
            upper_neighbors = [t for t in sorted_ts if t > best_t + 1e-6]
            left = lower_neighbors[-1] if lower_neighbors else lo
            right = upper_neighbors[0] if upper_neighbors else hi
            span = right - left
            if span < 0.1:
                break
            probes: list[float] = []
            left_gap = best_t - left
            right_gap = right - best_t
            if remaining >= 2 and left_gap > 0.05 and right_gap > 0.05:
                probes.append(0.5 * (left + best_t))
                probes.append(0.5 * (best_t + right))
            elif left_gap >= right_gap and left_gap > 0.05:
                probes.append(0.5 * (left + best_t))
            elif right_gap > 0.05:
                probes.append(0.5 * (best_t + right))
            if not probes:
                break
            before = len(self.evaluated)
            self.evaluate_batch(probes)
            if len(self.evaluated) == before:
                break

    def best_result(self) -> tuple[float, dict[str, Any], dict[str, float]] | None:
        return min(
            (item for item in self.evaluated.values() if np.isfinite(item[0])),
            key=lambda item: (item[0], round(item[2]["threshold_db"], 6)),
            default=None,
        )

    def finish(
        self,
        chosen: tuple[float, dict[str, Any], dict[str, float]] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if chosen is None:
            self.diagnostics["iterations"] = len(self.evaluated)
            self.diagnostics["search_runtime_ms"] = (
                time.perf_counter() - self.started
            ) * 1000.0
            return self.calibrated, self.diagnostics

        best_score, best_simulation, best_values = chosen
        self.calibrated.update(best_values)
        check_analysis_cancelled(self.cancel_check)
        # Recheck the winner with the exact controls that will be applied.
        winner_chain: dict[str, Any] = {
            "deesser": self.deesser_settings,
            "compressor": dict(self.calibrated),
            "limiter": dict(self.effective_limiter_settings),
        }
        if self.auto_makeup_activity is not None:
            winner_chain["auto_makeup_activity"] = self.auto_makeup_activity
        winner_verification = simulate_candidate_chain(
            self.speech_audio.astype(np.float32, copy=False),
            self.sample_rate,
            self.eq_settings,
            winner_chain,
        )
        if winner_verification.get("simulation_backend") == "rust":
            best_simulation = winner_verification
        median = float(best_simulation["compressor_gain_reduction_median_db"])
        p95 = float(best_simulation["compressor_gain_reduction_p95_db"])
        peak = float(best_simulation["compressor_gain_reduction_db"])
        active_ratio = float(best_simulation["compressor_gain_reduction_active_ratio"])
        target_p95_met, _target_status_reason = _compressor_p95_target_status(
            {
                "backend": "rust",
                "measured_p95_gain_reduction_db": p95,
            },
            self.target_p95_db,
        )
        incumbent_entry = self.evaluated.get(round(self.incumbent["threshold_db"], 6))
        self.diagnostics.update(
            {
                "backend": "rust",
                "target_p95_met": target_p95_met,
                "target_p95_tolerance_db": _COMPRESSOR_P95_TARGET_TOLERANCE_DB,
                "measured_median_gain_reduction_db": median,
                "measured_p95_gain_reduction_db": p95,
                "measured_peak_gain_reduction_db": peak,
                "active_reduction_ratio": active_ratio,
                "peak_cap_passed": peak <= self.peak_cap_db + 1.0e-6,
                "total_objective": best_score,
                "incumbent_objective": (
                    incumbent_entry[0] if incumbent_entry is not None else float("inf")
                ),
                "threshold_only_objective": min(
                    (score for score, _, _ in self.evaluated.values()),
                    default=float("inf"),
                ),
                "active_output_gain_db": float(
                    best_simulation.get("active_output_gain_db", 0.0)
                ),
                "silence_level_delta_db": best_simulation.get("silence_level_delta_db"),
                "silence_analysis_block_count": int(
                    best_simulation.get("silence_analysis_block_count", 0)
                ),
                "compressor_pumping_score_db": float(
                    best_simulation.get("compressor_pumping_score_db", 0.0)
                ),
                "output_true_peak_db": float(
                    best_simulation.get("output_true_peak_db", -120.0)
                ),
                "headroom_safe": is_headroom_safe(best_simulation),
                "limiter_gain_reduction_db": float(
                    best_simulation.get("limiter_gain_reduction_db", 0.0)
                ),
                "true_peak_limiter_gain_reduction_db": float(
                    best_simulation.get("true_peak_limiter_gain_reduction_db", 0.0)
                ),
                "auto_makeup_simulated": bool(
                    self.calibrated.get("auto_makeup_enabled", False)
                ),
                "pre_limiter_true_peak_headroom_db": float(
                    best_simulation.get("pre_limiter_true_peak_headroom_db", 0.0)
                ),
                "search_runtime_ms": (time.perf_counter() - self.started) * 1000.0,
                "candidate_count": len(self.evaluated) + 1,
                "iterations": len(self.evaluated) + 1,
                # Read by the voice-setup dialog and the analysis tests.
                "target_gain_reduction_db": self.target_p95_db,
                "measured_gain_reduction_db": p95,
                "threshold_db": self.calibrated["threshold_db"],
                "ratio": self.calibrated["ratio"],
                "attack_ms": self.calibrated["attack_ms"],
                "release_ms": self.calibrated["release_ms"],
            }
        )
        return self.calibrated, self.diagnostics


def _calibrate_compressor_threshold(
    *,
    speech_audio: np.ndarray,
    sample_rate: int,
    eq_settings: dict[str, Any],
    deesser_settings: dict[str, Any],
    compressor_settings: dict[str, Any],
    target_p95_db: float,
    target_median_db: float,
    peak_cap_db: float,
    limiter_settings: Mapping[str, Any] | None = None,
    warmth_settings: Mapping[str, Any] | None = None,
    auto_makeup_activity: list[tuple[float, float, float, float]] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[str, int], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Calibrate only threshold while preserving the selected compressor controls."""
    run = _CompressorCalibration(
        speech_audio=speech_audio,
        sample_rate=sample_rate,
        eq_settings=eq_settings,
        deesser_settings=deesser_settings,
        compressor_settings=compressor_settings,
        target_p95_db=target_p95_db,
        target_median_db=target_median_db,
        peak_cap_db=peak_cap_db,
        limiter_settings=limiter_settings,
        warmth_settings=warmth_settings,
        auto_makeup_activity=auto_makeup_activity,
        cancel_check=cancel_check,
        progress_callback=progress_callback,
    )
    run.search()
    return run.finish(run.best_result())

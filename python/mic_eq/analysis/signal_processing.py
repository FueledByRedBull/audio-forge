"""Analysis signal operations backed by the native Rust core."""

from __future__ import annotations

from ..mic_eq_core import (
    band_mean,
    clamp,
    find_peaks_distance_prominence,
    log_freq_quadrature_weights,
    resample_poly,
    snr_reliability_weight,
    weighted_quantile,
    welch_hamming_density,
)

__all__ = [
    "band_mean",
    "clamp",
    "find_peaks_distance_prominence",
    "log_freq_quadrature_weights",
    "resample_poly",
    "snr_reliability_weight",
    "weighted_quantile",
    "welch_hamming_density",
]

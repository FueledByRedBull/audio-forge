"""Plain wording for what Voice Setup and Auto-EQ tell the user.

All rule tables, matching, and formatting live in ``mic_eq_core``; this module
provides thin adapters and exposes ``_COMPILED_REASONS`` generated directly from
the Rust rule table for reachability auditing.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from typing import Any

from .. import mic_eq_core
from ..analysis.noise_reference import SILENT_REFERENCE_REASON
from .platform_text import SOUND_SETTINGS

logger = logging.getLogger(__name__)

# Compiled directly from the canonical Rust rule table so reachability tests audit the real rules.
_COMPILED_REASONS = tuple(
    (re.compile(pattern, re.S), "") for pattern in mic_eq_core.setup_reason_rule_patterns()
)


def is_mapped(reason: str) -> bool:
    """Whether a reason from the analysis has a plain sentence."""
    return bool(mic_eq_core.setup_is_mapped(reason, SOUND_SETTINGS))


def plain_reason(reason: str) -> str:
    """The sentence for an analysis reason; the reason itself when it has none."""
    return str(mic_eq_core.setup_plain_reason(reason, SOUND_SETTINGS))


def plain_reasons(reasons: Iterable[object]) -> list[str]:
    """Plain sentences for a list of reasons, each said once, in order."""
    return list(mic_eq_core.setup_plain_reasons([str(reason) for reason in reasons], SOUND_SETTINGS))


def plain_error(text: str) -> str:
    """A sentence for an error raised or reported while recording or analysing."""
    return str(mic_eq_core.setup_plain_error(text, SOUND_SETTINGS))


def plain_stale(error: str) -> str:
    """One of two sentences for the many ways a finished result can stop matching its recordings."""
    return str(mic_eq_core.setup_plain_stale(error))


def quality_word(score: float, *, weak: bool = False) -> tuple[str, str]:
    """The words for a capture-quality score and the status colour that goes with them."""
    return mic_eq_core.setup_quality_word(float(score), weak=bool(weak))


def quality_tooltip(score: float, detail: str = "") -> str:
    """The number behind a quality word, and what it is not."""
    return str(mic_eq_core.setup_quality_tooltip(float(score), detail))


def _capture_issues(
    diagnostics: Mapping[str, Any], compressor: Mapping[str, Any] | None = None
) -> list[tuple[str, str]]:
    return list(
        mic_eq_core.setup_capture_issues(
            diagnostics,
            compressor,
            silent_reference_reason=SILENT_REFERENCE_REASON,
            sound_settings=SOUND_SETTINGS,
        )
    )


def capture_issue_lines(
    diagnostics: Mapping[str, Any], compressor: Mapping[str, Any] | None = None
) -> list[str]:
    """One plain line for each reason the capture was judged weak or unreliable."""
    return [line for _code, line in _capture_issues(diagnostics, compressor)]


def capture_issue_codes(diagnostics: Mapping[str, Any]) -> list[str]:
    """One stable code for each reason the capture was weak, for the diagnostics export."""
    return [code for code, _line in _capture_issues(diagnostics)]


def other_reasons(diagnostics: Mapping[str, Any]) -> list[str]:
    """The uncertainty reasons that capture_issue_lines does not already say."""
    quality = diagnostics.get("noise_reference_quality")
    q_status = str(quality.get("status", "usable")) if isinstance(quality, Mapping) else None
    first_reason = None
    if isinstance(quality, Mapping) and q_status != "usable":
        q_reasons = list(quality.get("reasons") or ())
        if q_reasons:
            first_reason = str(q_reasons[0])
    reasons = [str(reason) for reason in diagnostics.get("uncertainty_reasons") or ()]
    return list(mic_eq_core.setup_other_reasons(reasons, q_status, first_reason))


def _finite_number(value: object, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return float(value)


def verification_summary(result: Mapping[str, Any]) -> str:
    """The measured outcome of the second recording, in words."""
    return str(
        mic_eq_core.setup_verification_summary(
            _finite_number(result.get("spectral_target_error_before_db"), 0.0),
            _finite_number(result.get("spectral_target_error_after_db"), 0.0),
            _finite_number(result.get("compressor_gain_reduction_p95_db"), 0.0),
            _finite_number(result.get("output_true_peak_db"), -120.0),
            _finite_number(result.get("snr_change_db"), 0.0),
        )
    )


def plain_advice(advice: object) -> str:
    """The note about noise suppression dulling consonants, as a sentence."""
    return str(mic_eq_core.setup_plain_advice(str(advice)))


def plain_incomplete(error: str) -> str:
    """Why a result cannot be used, as one sentence; parts the person never sees are summed up."""
    return str(mic_eq_core.setup_plain_incomplete(error, SOUND_SETTINGS))


def reason_code(reason: str) -> str:
    """A short stable code for an analysis reason, for the diagnostics export."""
    return str(mic_eq_core.setup_reason_code(reason, SOUND_SETTINGS))


def numbers_from(source: Mapping[str, Any], keys: Iterable[str]) -> dict[str, float | bool]:
    """The finite numbers and flags among ``keys``, for the diagnostics export."""
    found: dict[str, float | bool] = {}
    for key in keys:
        value = source.get(key)
        if isinstance(value, bool):
            found[key] = value
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            found[key] = float(value)
    return found


def report_setup_result(
    owner: object,
    kind: str,
    outcome: str,
    *,
    reason_codes: Iterable[str] = (),
    messages: Iterable[str] = (),
    numbers: Mapping[str, Any] | None = None,
) -> None:
    """Tell the main window how a run ended, so the diagnostics export can say so."""
    record = getattr(owner, "record_setup_result", None)
    if not callable(record):
        return
    try:
        record(
            {
                "kind": kind,
                "outcome": outcome,
                "reason_codes": list(dict.fromkeys(reason_codes)),
                "messages": [str(message) for message in messages if message],
                "numbers": dict(numbers or {}),
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    except Exception:
        logger.warning("The main window could not record the setup result", exc_info=True)

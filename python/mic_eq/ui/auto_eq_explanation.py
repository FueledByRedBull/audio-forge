"""User-facing explanations for existing Auto-EQ diagnostic decisions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .. import mic_eq_core
from ..analysis.auto_eq_parts.headroom import headroom_excess_split_db, headroom_shortfall_db
from .platform_text import SOUND_SETTINGS


def reason_message(reason: str) -> tuple[str, str] | None:
    """The (outcome code, sentence) for an analysis reason, or None when it has none."""
    return mic_eq_core.auto_eq_reason_message(reason)


# What the user reads for each stored ``target_mode`` value; the stored values stay as they are.
TARGET_MODE_LABELS = {"adaptive": "Subtle", "static": "Full strength"}


def target_profile_text(profile: object) -> str:
    """Show a stored target profile such as ``broadcast:adaptive`` with the strength's plain name."""
    return str(mic_eq_core.auto_eq_target_profile_text(profile))


@dataclass(frozen=True, slots=True)
class AutoEqExplanation:
    outcome_code: str
    summary: str
    details: tuple[str, ...]
    state: str


def explain_auto_eq(diagnostics: dict[str, Any] | None) -> AutoEqExplanation:
    """Map diagnostics to text without recomputing or changing a DSP decision."""
    outcome_code, summary, details, state = mic_eq_core.auto_eq_explain(diagnostics)
    return AutoEqExplanation(
        outcome_code=outcome_code,
        summary=summary,
        details=tuple(details),
        state=state,
    )


def headroom_advice(
    headroom: Mapping[str, Any] | None, chain: Mapping[str, Any] | None, proposed: bool
) -> str:
    """Say what to change when headroom cut the result short; empty when it did not."""
    shortfall = None
    split = None
    if isinstance(headroom, Mapping):
        comp = (chain or {}).get("compressor") if isinstance(chain, Mapping) else None
        if isinstance(comp, Mapping) and comp.get("enabled") is False:
            shortfall = headroom_shortfall_db(headroom)
        incumbent = headroom.get("incumbent_excess_db")
        over_rule = (
            not isinstance(incumbent, bool)
            and isinstance(incumbent, (int, float))
            and float(incumbent) > 0.0
        )
        if not over_rule:
            split = headroom_excess_split_db(headroom)
    return str(
        mic_eq_core.auto_eq_headroom_advice(
            headroom,
            chain,
            bool(proposed),
            shortfall_db=shortfall,
            excess_split_db=split,
            sound_settings=SOUND_SETTINGS,
        )
    )


__all__ = [
    "reason_message",
    "TARGET_MODE_LABELS",
    "explain_auto_eq",
    "headroom_advice",
    "target_profile_text",
]

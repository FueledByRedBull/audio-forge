"""Microphone level verdicts shared by Voice Setup and Auto-EQ.

All classification, timed-window pruning, and verdict wording live in
``mic_eq_core``; this module keeps the typed dataclasses and thin adapters.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .. import mic_eq_core
from ..analysis.noise_reference import capture_is_silent
from ..analysis.voice_setup import CLIP_LEVEL, SPEECH_MIN_DURATION_S, raw_capture_is_clipped
from ..array_utils import FloatInput, all_finite, as_f32_array
from .calibration_support import TOO_LOUD_DB, TOO_QUIET_DB
from .overview_presentation import DOT
from .platform_text import SOUND_SETTINGS

LEVEL_CHECK_SECONDS = float(mic_eq_core.LEVEL_CHECK_SECONDS)
# A meter peak at the clip level, in dB.
FULL_SCALE_DB = 20.0 * math.log10(CLIP_LEVEL)
# A quiet verdict needs this many seconds without any block above the threshold,
# so the pauses between words do not trigger it.
LEVEL_HOLD_SECONDS = float(mic_eq_core.LEVEL_HOLD_SECONDS)
TARGET_PEAK_DB = float(mic_eq_core.TARGET_PEAK_DB)


class TimedLevelWindow:
    """Monotonic timestamped deque of level readings pruned to ``LEVEL_HOLD_SECONDS``."""

    def __init__(
        self,
        hold_seconds: float = LEVEL_HOLD_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.hold_seconds = float(hold_seconds)
        self._clock = clock
        self._core = mic_eq_core.TimedLevelWindow(self.hold_seconds)

    def append(self, value: float, now: float | None = None) -> None:
        timestamp = self._clock() if now is None else float(now)
        self._core.append(float(value), timestamp)

    def extend(self, values: Sequence[float], now: float | None = None) -> None:
        timestamp = self._clock() if now is None else float(now)
        self._core.extend([float(v) for v in values], timestamp)

    def prune(self, now: float | None = None) -> None:
        timestamp = self._clock() if now is None else float(now)
        self._core.prune(timestamp)

    def clear(self) -> None:
        self._core.clear()

    def is_full(self, now: float | None = None) -> bool:
        timestamp = self._clock() if now is None else float(now)
        return bool(self._core.is_full(timestamp))

    def values(self, now: float | None = None) -> tuple[float, ...]:
        timestamp = None if now is None else float(now)
        return tuple(self._core.values(timestamp))

    def __len__(self) -> int:
        return len(self._core)

    def __iter__(self):
        return iter(self.values())

    def __bool__(self) -> bool:
        return bool(self._core)


@dataclass(frozen=True)
class LevelVerdict:
    code: str  # good, too_hot, too_quiet, silent or unreadable
    message: str
    state: str  # the state of the message: ok, warn or bad
    peak_db: float | None = None
    speech_db: float | None = None
    # Positive: raise the microphone level by this much. Negative: lower it.
    change_db: int = 0

    @property
    def can_override(self) -> bool:
        """Whether the user may knowingly go on despite the verdict."""
        return self.code in ("too_hot", "too_quiet")


def _to_verdict(raw: tuple[str, str, str, float | None, float | None, int]) -> LevelVerdict:
    code, message, state, peak_db, speech_db, change_db = raw
    return LevelVerdict(code, message, state, peak_db, speech_db, change_db)


def verdict_from_levels(
    peak_db: float, speech_db: float, *, again: str = "check again", clipped: bool = False
) -> LevelVerdict:
    """Judge a peak and the level of the loud words, both in dB below full scale."""
    return _to_verdict(
        mic_eq_core.level_verdict_from_levels(
            float(peak_db),
            float(speech_db),
            too_quiet_db=TOO_QUIET_DB,
            too_loud_db=TOO_LOUD_DB,
            again=again,
            clipped=bool(clipped),
            sound_settings=SOUND_SETTINGS,
        )
    )


def verdict_from_audio(
    audio: FloatInput, sample_rate: int = 48_000, *, again: str = "check again"
) -> LevelVerdict:
    """Judge a finished take from its samples, not from a meter that can miss a peak."""
    samples = as_f32_array(audio)
    unreadable = len(samples) == 0 or not all_finite(samples)
    silent = False if unreadable else bool(capture_is_silent(samples))
    clipped = False if (unreadable or silent) else bool(raw_capture_is_clipped(samples, sample_rate))
    return _to_verdict(
        mic_eq_core.level_verdict_from_samples(
            samples,
            sample_rate=int(sample_rate),
            clip_level=CLIP_LEVEL,
            silent=silent,
            clipped=clipped,
            too_quiet_db=TOO_QUIET_DB,
            too_loud_db=TOO_LOUD_DB,
            again=again,
            sound_settings=SOUND_SETTINGS,
        )
    )


def live_verdict(
    recent_rms_db: Sequence[float] | TimedLevelWindow,
    recent_peak_db: Sequence[float] | TimedLevelWindow,
    *,
    again: str = "record again",
    window_full: bool | None = None,
    now: float | None = None,
) -> LevelVerdict | None:
    """The verdict for the meter during a take; None until there is something to say."""
    if isinstance(recent_rms_db, TimedLevelWindow):
        full = recent_rms_db.is_full(now) if window_full is None else window_full
        rms_values = list(recent_rms_db.values(now))
    else:
        full = window_full if window_full is not None else False
        rms_values = [float(v) for v in recent_rms_db]
    if isinstance(recent_peak_db, TimedLevelWindow):
        peak_values = list(recent_peak_db.values(now))
    else:
        peak_values = [float(v) for v in recent_peak_db]
    raw = mic_eq_core.live_level_verdict(
        rms_values,
        peak_values,
        window_full=bool(full),
        too_quiet_db=TOO_QUIET_DB,
        too_loud_db=TOO_LOUD_DB,
        again=again,
        sound_settings=SOUND_SETTINGS,
    )
    return None if raw is None else _to_verdict(raw)


@dataclass(frozen=True)
class TakeRule:
    """One check on a voice take, and how the take being recorded stands against it."""

    name: str
    status_word: str
    detail: str
    state: str  # fine, watch or warn


def take_rules(
    recent_rms_db: Sequence[float] | TimedLevelWindow,
    recent_peak_db: Sequence[float] | TimedLevelWindow,
    recorded_s: float,
    *,
    window_full: bool | None = None,
    now: float | None = None,
) -> tuple[TakeRule, ...]:
    """The rows beside a voice take: too quiet, clipped and too short."""
    if isinstance(recent_rms_db, TimedLevelWindow):
        full = recent_rms_db.is_full(now) if window_full is None else window_full
        rms_values = list(recent_rms_db.values(now))
    else:
        full = window_full if window_full is not None else False
        rms_values = [float(v) for v in recent_rms_db]
    if isinstance(recent_peak_db, TimedLevelWindow):
        peak_values = list(recent_peak_db.values(now))
    else:
        peak_values = [float(v) for v in recent_peak_db]
    rows = mic_eq_core.classify_take_rules(
        rms_values,
        peak_values,
        float(recorded_s),
        window_full=bool(full),
        full_scale_db=FULL_SCALE_DB,
        speech_min_duration_s=float(SPEECH_MIN_DURATION_S),
        too_quiet_db=TOO_QUIET_DB,
        too_loud_db=TOO_LOUD_DB,
        sound_settings=SOUND_SETTINGS,
    )
    return tuple(TakeRule(name, status_word, detail, state) for name, status_word, detail, state in rows)


def level_text(rms_db: float, peak_db: float) -> str:
    """The meter's reading in words, beside the bar."""
    return str(mic_eq_core.level_check_text(float(rms_db), float(peak_db), dot=DOT))


def room_noise_message(recent_rms_db: Sequence[float] | TimedLevelWindow) -> tuple[str, str]:
    """What the meter says about the room during the room-noise take, and its state."""
    values = recent_rms_db.values() if isinstance(recent_rms_db, TimedLevelWindow) else recent_rms_db
    return mic_eq_core.level_room_noise_message([float(v) for v in values])


def clipped_message(audio: FloatInput, sample_rate: int) -> str:
    """Refuse a finished take whose loud parts were held at full scale, with the fix in decibels."""
    change = verdict_from_audio(audio, sample_rate).change_db
    return str(mic_eq_core.level_clipped_message(int(change), sound_settings=SOUND_SETTINGS))


@dataclass(frozen=True)
class LevelChoices:
    primary: str  # the main button: go on when the level is good, otherwise check again
    override: str | None  # the clearly worded secondary action; None when going on is not allowed
    note: str  # what going on anyway would mean


def level_choices(verdict: LevelVerdict, proceed: str) -> LevelChoices:
    """The buttons and the warning that go with a verdict; ``proceed`` names the next take."""
    primary, override, note = mic_eq_core.level_choices(verdict.code, proceed)
    return LevelChoices(primary, override, note)

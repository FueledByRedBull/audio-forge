"""Health notices when the noise gate holds a loud microphone down.

The Health page reads the diagnostics every 250 ms, so these tests tick at that
rate. The case is the one Auto-EQ's Warm preset produced: a speech-only gate
(voice detection threshold 0.4) holding 1 kHz tone bursts at -7.5 dBFS peak
(-10.5 dBFS RMS on the gate's detector) down by its full 36 dB range, because
voice detection does not call a tone speech. The notice appears once loud input
has been held down for ``GATE_HOLD_SECONDS`` (3 s).
"""

from __future__ import annotations

from typing import Any

from mic_eq.runtime_snapshot import RuntimeSnapshot
from mic_eq.ui.health import (
    GATE_HOLD_GRACE_SECONDS,
    GATE_HOLD_SECONDS,
    Chip,
    HealthMemory,
    HealthMonitor,
    HealthReadings,
    advice_for,
    health_summary,
    runtime_health,
)

TICK_SECONDS = 0.25
TONE_DETECTOR_DB = -10.5
SPEECH_ONLY_HOLD_GAIN_DB = -36.0
_READINGS = HealthReadings(
    latency_ms=24.0, dsp_time_ms=0.5, input_buf=128, rnnoise_buf=0,
    input_rms_db=-18.0, output_rms_db=-18.0, input_callback_age_ms=10, output_callback_age_ms=12,
)


def _gate_chips(readings: list[dict[str, Any]], *, start: float = 100.0) -> list[Chip]:
    """The Gate chip of each tick, 250 ms apart, carrying the memory between them."""
    memory = HealthMemory()
    chips = []
    for index, diagnostics in enumerate(readings):
        report = runtime_health(
            RuntimeSnapshot.parse(diagnostics), _READINGS, recent_events=frozenset(),
            memory=memory, now=start + index * TICK_SECONDS,
        )
        memory = report.memory
        chips.append(report.chips["gate_health_label"])
    return chips


def _tone_bursts(seconds: float, gain_db: float = SPEECH_ONLY_HOLD_GAIN_DB) -> list[dict[str, Any]]:
    """Ticks over 500 ms bursts with 500 ms of silence between them."""
    ticks = round(seconds / TICK_SECONDS)
    return [
        {
            "gate_gain_db": gain_db,
            "gate_detector_db": TONE_DETECTOR_DB if (index // 2) % 2 == 0 else -120.0,
        }
        for index in range(ticks)
    ]


def _steady(seconds: float, *, gain_db: float, detector_db: float) -> list[dict[str, Any]]:
    return [{"gate_gain_db": gain_db, "gate_detector_db": detector_db}] * round(seconds / TICK_SECONDS)


def test_a_speech_only_gate_holding_tone_bursts_down_shows_the_notice_after_three_seconds():
    chips = _gate_chips(_tone_bursts(5.0))

    held_from = round(GATE_HOLD_SECONDS / TICK_SECONDS)
    assert all(chip == Chip("Gate: OK", "ok") for chip in chips[:held_from])
    # Information, not a warning: a fan, TV or music held down is the gate doing its job.
    assert chips[held_from] == Chip("Gate: NO SPEECH HEARD (36 dB down for 3 s)", "info")
    # The quiet half of each burst does not clear the notice.
    assert all(chip.text.startswith("Gate: NO SPEECH HEARD") for chip in chips[held_from:])
    assert chips[-1] == Chip("Gate: NO SPEECH HEARD (36 dB down for 5 s)", "info")


def test_the_notice_says_in_plain_words_what_happened_and_what_to_do():
    chip = _gate_chips(_tone_bursts(4.0))[-1]
    advice = advice_for(chip.text)

    assert advice.startswith("Voice detection hears no speech in the input")
    assert "held your microphone 36 dB down for 4 seconds" in advice
    assert "If you are talking" in advice
    assert "Threshold Only" in advice and "lower the Voice threshold" in advice


def test_the_notice_does_not_turn_health_into_a_warning():
    memory = HealthMemory()
    for index, diagnostics in enumerate(_tone_bursts(4.0)):
        report = runtime_health(
            RuntimeSnapshot.parse(diagnostics), _READINGS, recent_events=frozenset(),
            memory=memory, now=index * TICK_SECONDS,
        )
        memory = report.memory
    assert report.chips["gate_health_label"].state == "info"
    assert report.chips["dropped_label"].state == "ok"
    assert "gate" not in report.chips["dropped_label"].text
    summary = health_summary(list(report.chips.values()))
    assert summary.state != "warn" and "Gate" not in summary.text


def test_speech_the_gate_lets_through_shows_no_notice():
    # Voice detection hears speech: the gate is open while the detector reads it loud.
    assert set(_gate_chips(_steady(6.0, gain_db=0.0, detector_db=-20.0))) == {Chip("Gate: OK", "ok")}


def test_a_level_mode_gate_on_the_same_tone_shows_no_notice():
    # The tone is far above any level threshold, so a level-mode gate stays open.
    assert set(_gate_chips(_tone_bursts(6.0, gain_db=0.0))) == {Chip("Gate: OK", "ok")}


def test_a_gate_closed_on_quiet_input_shows_no_notice():
    # Room noise at -65 dBFS under a -40 dB threshold: closing is the gate's job.
    assert set(_gate_chips(_steady(6.0, gain_db=-36.0, detector_db=-65.0))) == {Chip("Gate: OK", "ok")}


def test_partial_attenuation_is_not_a_hold():
    # Voice detection's continuous attenuation in speech-only mode reaches about 16 dB.
    assert set(_gate_chips(_steady(6.0, gain_db=-16.0, detector_db=-20.0))) == {Chip("Gate: OK", "ok")}


def test_the_gate_opening_starts_the_count_again():
    held = _steady(2.5, gain_db=-36.0, detector_db=TONE_DETECTOR_DB)
    opened = _steady(0.25, gain_db=0.0, detector_db=TONE_DETECTOR_DB)
    chips = _gate_chips([*held, *opened, *held])
    assert set(chips) == {Chip("Gate: OK", "ok")}


def test_a_quiet_spell_longer_than_the_grace_starts_the_count_again():
    held = _steady(2.5, gain_db=-36.0, detector_db=TONE_DETECTOR_DB)
    quiet = _steady(GATE_HOLD_GRACE_SECONDS + 0.5, gain_db=-36.0, detector_db=-120.0)
    chips = _gate_chips([*held, *quiet, *held])
    assert set(chips) == {Chip("Gate: OK", "ok")}


def test_an_engine_without_the_gate_readings_shows_no_notice():
    assert set(_gate_chips([{}] * 24)) == {Chip("Gate: OK", "ok")}


def test_the_monitor_carries_the_hold_between_diagnostics_ticks():
    monitor = HealthMonitor()
    views = [
        monitor.judge(diagnostics, _READINGS, now=index * TICK_SECONDS)
        for index, diagnostics in enumerate(_tone_bursts(3.5))
    ]
    assert views[-1].chips["gate_health_label"].text.startswith("Gate: NO SPEECH HEARD (36 dB")
    assert monitor.memory.gate_hold_since == 0.0

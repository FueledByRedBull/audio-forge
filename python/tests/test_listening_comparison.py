"""Regression checks for same-capture listening comparison rendering."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mic_eq.analysis import listening_comparison as comparison
from mic_eq.ui import listening_comparison_dialog as dialog_module
from mic_eq.ui.listening_comparison_dialog import (
    _preview_samples,
    _preview_safety_gain,
)
from mic_eq.analysis.listening_comparison import RenderedComparisonClip


def _fake_output_device(
    name: str = "Test Speakers",
    endpoint_id: str | None = "test-endpoint-1",
    name_ordinal: int = 0,
) -> SimpleNamespace:
    return SimpleNamespace(
        name=name,
        endpoint_id=endpoint_id,
        name_ordinal=name_ordinal,
        is_default=True,
        host_api="WASAPI",
        direction="output",
        sample_rate=48_000,
        channels=2,
    )


def _settings(gain: float = 0.0) -> dict:
    return {
        "enabled": True,
        "band_freqs": [100.0, 200.0, 400.0, 800.0, 1200.0, 2400.0, 4800.0, 8000.0, 12000.0, 16000.0],
        "band_gains": [gain] * 10,
        "band_qs": [1.41] * 10,
    }


def test_native_comparison_renders_aligned_finite_audio():
    from mic_eq.config import Preset

    capture = (np.sin(np.arange(48000) * (2 * np.pi * 220 / 48000)) * 0.1).astype(np.float32)
    settings = Preset().eq.to_dict()
    result = comparison.render_comparison(capture, 48000, settings, settings)
    assert result.native_authoritative
    assert all(len(clip.samples) == len(capture) for clip in result.clips)
    np.testing.assert_array_equal(result.current.samples, result.proposed.samples)
    assert np.isfinite(result.current.samples).all()


@pytest.mark.parametrize("current_scope,proposed_scope", [
    ("downstream", "downstream"), ("normal", "normal"),
    ("downstream", "normal"), ("raw", "normal"), ("bypass", "normal"),
])
def test_comparison_describes_each_native_render_scope(current_scope, proposed_scope, qapp, monkeypatch):
    def chain(scope):
        return {
            "full_chain": scope != "downstream",
            "processing_mode": "normal" if scope == "downstream" else scope,
            "vad_available": False, "gate_enabled": False,
            "suppressor_enabled": False,
            "deesser_enabled": True,
        }

    capture = (0.01 * np.sin(np.arange(4800) * 2 * np.pi / 48)).astype(np.float32)
    result = comparison.render_comparison(
        capture, 48000, _settings(), _settings(),
        current_chain_settings=chain(current_scope),
        proposed_chain_settings=chain(proposed_scope),
    )
    assert result.original.rendered_stages == ()
    for clip, scope in [(result.current, current_scope), (result.proposed, proposed_scope)]:
        assert scope in clip.render_scope.lower()
        if scope == "raw":
            assert clip.rendered_stages == ("output safety",)
        elif scope == "bypass":
            assert clip.rendered_stages == ("input pre-filter", "output safety")
        else:
            assert clip.rendered_stages.index("deesser") < clip.rendered_stages.index("tone EQ")
            assert ("input cleanup" in clip.rendered_stages) is (scope == "normal")
            assert "noise suppression" not in clip.rendered_stages
    assert result.current.render_scope in result.scope_label
    assert result.proposed.render_scope in result.scope_label
    if current_scope != proposed_scope:
        assert "current" in result.scope_label and "proposed" in result.scope_label

    from mic_eq.ui.listening_comparison_dialog import ListeningComparisonDialog

    monkeypatch.setattr(ListeningComparisonDialog, "_start_render", lambda self: None)
    dialog = ListeningComparisonDialog(
        audio_data=capture, sample_rate=48000,
        current_settings=_settings(), proposed_settings=_settings(),
    )
    dialog._on_render_ready(result)
    assert result.scope_label in dialog.view_model.status_text
    for clip in (result.current, result.proposed):
        assert clip.render_scope in dialog.view_model.shown["scopeWarning"]
        assert ", ".join(clip.rendered_stages) in dialog.view_model.shown["scopeWarning"]
    dialog.close()


def test_rendered_proposal_can_be_kept_without_playback_device(qapp, monkeypatch):
    from mic_eq.ui.listening_comparison_dialog import ListeningComparisonDialog

    monkeypatch.setattr(dialog_module, "list_output_devices", lambda: [])
    monkeypatch.setattr(ListeningComparisonDialog, "_start_render", lambda self: None)
    capture = np.full(1024, 0.05, dtype=np.float32)
    dialog = ListeningComparisonDialog(
        audio_data=capture,
        sample_rate=48_000,
        current_settings=_settings(),
        proposed_settings=_settings(2.0),
    )
    try:
        result = comparison.render_comparison(
            capture, 48_000, _settings(), _settings(2.0)
        )
        dialog._on_render_ready(result)

        assert dialog._current_playback_device() is None
        assert dialog.view_model.shown["keepEnabled"]
        assert "optional" in dialog.view_model.shown["scope"].casefold()
    finally:
        dialog.close()


def test_native_stopped_audio_state_releases_preview_resources(qapp, monkeypatch):
    from mic_eq.ui.listening_comparison_dialog import ListeningComparisonDialog

    monkeypatch.setattr(ListeningComparisonDialog, "_start_render", lambda self: None)
    monkeypatch.setattr(dialog_module, "list_output_devices", lambda: [])
    dialog = ListeningComparisonDialog(
        audio_data=np.zeros(480, dtype=np.float32), sample_rate=48_000,
        current_settings=_settings(), proposed_settings=_settings(),
    )
    dialog._playing_clip_key = "original"
    dialog.view_model.set_page(stopEnabled=True)
    dialog._poll_timer.start()
    try:
        # Native PreviewPlayer reports finished/stopped via state polling.
        dialog._poll_playback_state()
        assert dialog._playing_clip_key is None
        assert not dialog.view_model.shown["stopEnabled"]
        assert not dialog._poll_timer.isActive()
    finally:
        dialog.close()


def test_preview_player_supports_crossfade_switch_and_level_match_without_rerendering():
    from mic_eq.mic_eq_core import PreviewPlayer

    player = PreviewPlayer()
    clip = np.full(4800, 0.25, dtype=np.float32)
    player.load_clips(
        {"original": clip, "current": clip * 0.5, "proposed": clip * 2.0},
        48_000,
        level_match_gains_db={"original": 0.0, "current": 6.0, "proposed": -6.0},
    )
    assert player.clip_names() == ["original", "current", "proposed"]
    assert player.duration_seconds() == pytest.approx(0.1)
    assert player.state() == "stopped"
    player.set_level_match(True)
    assert player.level_match() is True
    player.set_level_match(False)
    assert player.level_match() is False
    player.set_volume(0.5)
    assert player.volume() == pytest.approx(0.5)
    player.set_looping(True)
    assert player.looping() is True
    player.seek(0.05)
    assert player.position_seconds() == pytest.approx(0.05, abs=0.001)
    player.switch_clip("proposed")
    assert player.active_clip() == "proposed"
    player.close()


def test_render_comparison_keeps_one_capture_and_reports_native_delay(monkeypatch):
    def fake_simulation(audio, sample_rate, eq, chain):
        gain = float(eq["band_gains"][0])
        output = np.asarray(audio, dtype=np.float32) * (10.0 ** (gain / 20.0))
        return {
            "output_audio": output.tolist(),
            "simulation_backend": "rust",
            "chain_latency_samples": 240,
        }

    monkeypatch.setattr(comparison, "simulate_candidate_chain", fake_simulation)
    monkeypatch.setattr(
        comparison,
        "_speech_mask",
        lambda audio, sample_rate: (np.ones(len(audio), dtype=bool), "test"),
    )
    capture = np.sin(np.linspace(0.0, 50.0, 4096, dtype=np.float32)) * 0.1

    result = comparison.render_comparison(
        capture,
        48_000,
        _settings(),
        _settings(3.0),
    )

    assert [clip.label for clip in result.clips] == ["original", "current", "proposed"]
    assert all(len(clip.samples) == len(capture) for clip in result.clips)
    assert all(np.isfinite(clip.samples).all() for clip in result.clips)
    assert result.alignment_samples == 240
    assert result.alignment_ms == pytest.approx(5.0)
    assert result.native_authoritative is True
    assert result.excluded_stages == ("input cleanup", "gate/VAD", "noise suppression", "deesser", "warmth")


def test_level_match_preserves_actual_difference_and_matches_preview_level(monkeypatch):
    def fake_simulation(audio, sample_rate, eq, chain):
        gain = float(eq["band_gains"][0])
        output = np.asarray(audio, dtype=np.float32) * (10.0 ** (gain / 20.0))
        return {
            "output_audio": output.tolist(),
            "simulation_backend": "rust",
            "chain_latency_samples": 0,
        }

    monkeypatch.setattr(comparison, "simulate_candidate_chain", fake_simulation)
    monkeypatch.setattr(
        comparison,
        "_speech_mask",
        lambda audio, sample_rate: (np.ones(len(audio), dtype=bool), "test"),
    )
    capture = np.full(1024, 0.1, dtype=np.float32)

    result = comparison.render_comparison(
        capture,
        48_000,
        _settings(),
        _settings(6.0),
        level_match=True,
    )

    assert result.proposed.actual_level_delta_db == pytest.approx(6.0, abs=0.05)
    assert result.proposed.level_match_gain_db == pytest.approx(-6.0, abs=0.05)
    assert result.proposed.playback_level_db == pytest.approx(
        result.original.playback_level_db, abs=0.05
    )


def test_level_match_is_applied_at_playback_without_rerendering():
    clip = RenderedComparisonClip(
        label="proposed",
        samples=np.full(128, 0.1, dtype=np.float32),
        actual_level_db=-20.0,
        actual_level_delta_db=6.0,
        playback_level_db=-20.0,
        peak_db=-20.0,
        level_match_gain_db=0.0,
        safety_gain_db=0.0,
        simulation_backend="rust",
    )

    matched = _preview_samples(clip, level_match=True)
    np.testing.assert_allclose(matched, 0.0501187, rtol=1e-4)
    np.testing.assert_array_equal(
        _preview_samples(clip, level_match=False), clip.samples
    )


def test_dialog_uses_one_peak_safety_gain_for_level_matched_playback():
    def clip(label: str, value: float, delta: float) -> RenderedComparisonClip:
        return RenderedComparisonClip(
            label=label,
            samples=np.full(128, value, dtype=np.float32),
            actual_level_db=-20.0,
            actual_level_delta_db=delta,
            playback_level_db=-20.0,
            peak_db=-20.0,
            level_match_gain_db=0.0,
            safety_gain_db=0.0,
            simulation_backend="rust",
        )

    result = comparison.ComparisonRenderResult(
        sample_rate=48_000,
        original=clip("original", 0.2, 0.0),
        current=clip("current", 0.2, 0.0),
        proposed=clip("proposed", 0.9, -12.0),
        level_match=False,
        level_match_reference_db=-20.0,
        speech_detection="test",
        alignment_samples=0,
        alignment_ms=0.0,
    )
    safety_gain = _preview_safety_gain(result, level_match=True)
    previews = [
        _preview_samples(
            clip,
            level_match=True,
            common_safety_gain_db=safety_gain,
            rendered_level_matched=result.level_match,
        )
        for clip in result.clips
    ]

    assert safety_gain < 0.0
    assert max(float(np.max(np.abs(samples))) for samples in previews) <= (
        10.0 ** (comparison.PLAYBACK_PEAK_DB / 20.0) + 1.0e-6
    )
    assert np.max(np.abs(previews[0])) == pytest.approx(
        np.max(np.abs(previews[1]))
    )


def test_peak_safety_uses_one_attenuation_for_all_level_matched_clips(monkeypatch):
    def fake_simulation(audio, sample_rate, eq, chain):
        return {
            "output_audio": np.asarray(audio, dtype=np.float32).tolist(),
            "simulation_backend": "rust",
            "chain_latency_samples": 0,
        }

    monkeypatch.setattr(comparison, "simulate_candidate_chain", fake_simulation)
    monkeypatch.setattr(
        comparison,
        "_speech_mask",
        lambda audio, sample_rate: (np.ones(len(audio), dtype=bool), "test"),
    )
    capture = np.full(1024, 0.95, dtype=np.float32)

    result = comparison.render_comparison(
        capture,
        48_000,
        _settings(),
        _settings(),
        level_match=True,
    )

    gains = [clip.safety_gain_db for clip in result.clips]
    assert gains[0] < 0.0
    assert gains == pytest.approx([gains[0]] * 3)
    assert max(clip.peak_db for clip in result.clips) <= comparison.PLAYBACK_PEAK_DB


def test_typed_eq_keeps_custom_filter_and_slope_for_native_renderer(monkeypatch):
    from mic_eq.config import EQSettings

    typed = EQSettings().to_dict()
    typed["bands"][5]["filter_type"] = "notch"
    typed["bands"][5]["slope_db_per_octave"] = 24
    seen: dict[str, object] = {}

    def fake_simulation(audio, sample_rate, eq, chain):
        seen["eq"] = eq
        seen["chain"] = chain
        return {
            "output_audio": np.asarray(audio, dtype=np.float32).tolist(),
            "simulation_backend": "rust",
            "chain_latency_samples": 0,
        }

    monkeypatch.setattr(comparison, "simulate_candidate_chain", fake_simulation)
    capture = np.full(1024, 0.1, dtype=np.float32)
    comparison.render_comparison(capture, 48_000, typed, typed)

    rendered_eq = seen["eq"]
    assert isinstance(rendered_eq, dict)
    assert rendered_eq["bands"][5]["filter_type"] == "notch"
    assert rendered_eq["bands"][5]["slope_db_per_octave"] == 24


def test_full_chain_leaves_vad_to_native_renderer(monkeypatch):
    seen: list[dict[str, object]] = []

    def fake_simulation(audio, sample_rate, eq, chain):
        seen.append(dict(chain))
        return {
            "output_audio": np.asarray(audio, dtype=np.float32).tolist(),
            "simulation_backend": "rust",
            "chain_latency_samples": 480,
        }

    monkeypatch.setattr(comparison, "simulate_candidate_chain", fake_simulation)
    capture = np.full(1024, 0.1, dtype=np.float32)
    settings = _settings()
    chain = {
        "full_chain": True,
        "input_pre_filtered": True,
        "input_cleanup_mode": "gentle",
        "processing_mode": "normal",
        "gate": {
            "enabled": True,
            "gate_mode": 1,
            "vad_threshold": 0.48,
        },
        "rnnoise": {"enabled": True, "strength": 0.7, "model": "rnnoise"},
    }
    result = comparison.render_comparison(
        capture,
        48_000,
        settings,
        settings,
        current_chain_settings=chain,
        proposed_chain_settings=chain,
    )

    assert len(seen) == 2
    assert all(item["full_chain"] is True for item in seen)
    assert all(item["input_pre_filtered"] is True for item in seen)
    assert all(item["input_cleanup_mode"] == "gentle" for item in seen)
    assert all("vad_probabilities" not in item for item in seen)
    for item in seen:
        gate = item["gate"]
        suppressor = item["suppressor"]
        assert isinstance(gate, dict)
        assert isinstance(suppressor, dict)
        assert gate["gate_mode"] == 1
        assert gate["vad_threshold"] == 0.48
        assert suppressor["strength"] == 0.7
        assert suppressor["model"] == "rnnoise"
    assert result.excluded_stages == ("deesser", "warmth")


def test_full_chain_native_failure_is_visible(monkeypatch):
    monkeypatch.setattr(
        comparison,
        "simulate_candidate_chain",
        lambda audio, sample_rate, eq, chain: {
            "simulation_backend": "python",
            "native_simulation_failure": {
                "message": "deepfilter model is unavailable"
            },
            "output_audio": np.asarray(audio, dtype=np.float32).tolist(),
        },
    )
    with pytest.raises(RuntimeError, match="deepfilter model is unavailable"):
        comparison.render_comparison(
            np.ones(1024, dtype=np.float32) * 0.1,
            48_000,
            _settings(),
            _settings(),
            current_chain_settings={"full_chain": True},
            proposed_chain_settings={"full_chain": True},
        )


@pytest.mark.parametrize(
    "capture, sample_rate, message",
    [
        (np.ones((2, 4), dtype=np.float32), 48_000, "mono"),
        (np.array([0.0, np.nan], dtype=np.float32), 48_000, "non-finite"),
        (np.ones(9, dtype=np.float32), 8_000, "longer"),
    ],
)
def test_capture_validation_rejects_unsafe_or_unbounded_input(
    capture, sample_rate, message, monkeypatch
):
    monkeypatch.setattr(comparison, "MAX_COMPARISON_SECONDS", 0.001)
    with pytest.raises(ValueError, match=message):
        comparison.render_comparison(capture, sample_rate, _settings(), _settings())


def test_no_playback_device_notice_clears_when_a_device_appears(qapp, monkeypatch):
    from mic_eq.ui.listening_comparison_dialog import ListeningComparisonDialog

    monkeypatch.setattr(dialog_module, "list_output_devices", lambda: [])
    monkeypatch.setattr(ListeningComparisonDialog, "_start_render", lambda self: None)
    dialog = ListeningComparisonDialog(
        audio_data=np.zeros(480, dtype=np.float32), sample_rate=48_000,
        current_settings=_settings(), proposed_settings=_settings(),
    )
    try:
        assert "No playback device is available" in dialog.view_model.status_text
        assert not dialog.view_model.shown["outputEnabled"]

        monkeypatch.setattr(
            dialog_module, "list_output_devices", lambda: [_fake_output_device()]
        )
        dialog._on_audio_outputs_changed()

        assert dialog.view_model.status_text == ""
        assert dialog.view_model.shown["outputEnabled"]
    finally:
        dialog.close()

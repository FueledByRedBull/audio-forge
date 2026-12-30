"""Unit tests for Direct APO transport controller and 2-second self-test backend."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from mic_eq import mic_eq_core
from mic_eq.ui.apo_transport import (
    APO_SLOT_NAMES,
    APO_STATUS_NAMES,
    ApoStatusSnapshot,
    ApoTransportController,
    build_apo_params_from_state,
    build_install_args,
    find_apo_binary,
)
from mic_eq.ui.verify_self_test import (
    DEFAULT_DURATION_SECONDS,
    PROBE_SAMPLE_RATE,
    VerifySelfTestService,
    compute_level_stats_db,
    evaluate_aec_probe_result,
    evaluate_apo_verify_result,
    generate_aec_probe_burst,
)


def _sine_wave(
    amplitude: float,
    *,
    freq_hz: float = 440.0,
    duration_s: float = 0.25,
    sample_rate: int = PROBE_SAMPLE_RATE,
) -> list[float]:
    count = int(round(duration_s * sample_rate))
    return [
        amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate)
        for i in range(count)
    ]


class _StubPlayer:
    def __init__(self) -> None:
        self.loaded: dict[str, list[float]] = {}
        self.sample_rate: int = 0
        self.opened_endpoint: str | None = None
        self.fallback_to_default: bool = False
        self.played_clip: str | None = None
        self.stopped = False
        self.closed = False

    def load_clips(self, clips: dict[str, list[float]], sample_rate: int) -> None:
        self.loaded = {k: list(v) for k, v in clips.items()}
        self.sample_rate = sample_rate

    def open_device(
        self,
        endpoint_id: str | None = None,
        *,
        fallback_to_default: bool = False,
    ) -> str:
        self.opened_endpoint = endpoint_id
        self.fallback_to_default = fallback_to_default
        return endpoint_id or "default"

    def play(self, clip_name: str | None = None, start_seconds: float | None = None) -> None:
        _ = start_seconds
        self.played_clip = clip_name

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _StubTransport:
    def __init__(self, statuses: list[ApoStatusSnapshot]) -> None:
        self._statuses = list(statuses)
        self._idx = 0

    def read_status(self) -> ApoStatusSnapshot:
        if not self._statuses:
            raise RuntimeError("no status")
        snap = self._statuses[min(self._idx, len(self._statuses) - 1)]
        self._idx += 1
        return snap


def _make_status(
    *,
    alive: bool = True,
    status_code: int = 1,
    processed_blocks: int = 10,
    fault_count: int = 0,
    aec_active: bool = True,
    aec_erle_db: float = 12.0,
    aec_delay_ms: float = 48.0,
) -> ApoStatusSnapshot:
    return ApoStatusSnapshot(
        available_on_platform=True,
        ctl_found=True,
        dll_found=True,
        tray_found=True,
        installed=True,
        alive=alive,
        status_code=status_code,
        status_label=APO_STATUS_NAMES.get(status_code, "Unknown"),
        active_slot_code=3 if aec_active else 1,
        active_slot_label=APO_SLOT_NAMES[3 if aec_active else 1],
        heartbeat_age_ms=10 if alive else 5000,
        processed_blocks=processed_blocks,
        fault_count=fault_count,
        non_finite_count=0,
        aec_active=aec_active,
        aec_erle_db=aec_erle_db,
        aec_delay_ms=aec_delay_ms,
        aec_aux_underruns=0,
        df_voice_hold_restores=0,
        df_adaptive_tier=0,
        df_adaptive_stepdowns=0,
        vg_click_reduction_db=0.0,
        vg_pop_hpf_hz=0.0,
        vg_speech_blend_ratio=0.0,
        input_peak_db=-12.0,
        input_rms_db=-20.0,
        output_peak_db=-10.0,
        output_rms_db=-18.0,
    )


def test_build_apo_params_from_state_defaults_and_clamping() -> None:
    empty_params = build_apo_params_from_state(object(), None)
    assert empty_params["bypass"] is False
    assert empty_params["raw_monitor"] is False
    assert empty_params["output_muted"] is False
    assert empty_params["aec_enabled"] is False
    assert empty_params["aec_suppression_mode"] == 1
    assert empty_params["aec_fixed_delay_ms"] == 0.0
    assert empty_params["df_voice_hold_enabled"] is False
    assert empty_params["df_adaptive_ladder_enabled"] is False
    assert empty_params["vg_click_ducking_enabled"] is False
    assert len(empty_params["eq_correction"]) == 10
    assert len(empty_params["eq_tone"]) == 10
    assert empty_params["eq_correction"][0]["filter_type"] == 0
    assert empty_params["eq_tone"][-1]["filter_type"] == 2

    cfg = SimpleNamespace(
        input_channel_mode="phase_safe_mono",
        input_cleanup_mode="strong",
        aec_enabled=True,
        aec_suppression_mode="aggressive",
        aec_fixed_delay_ms=9999.0,  # clamped to 500.0
        df_voice_hold_enabled=True,
        df_adaptive_ladder_enabled=True,
        vg_click_ducking_enabled=True,
        vg_pop_guard_enabled=True,
        vg_speech_protection_enabled=True,
        vg_click_max_attenuation_db=50.0,  # clamped to 18.0
        vg_pop_max_hpf_hz=10.0,  # clamped to 80.0
        vg_max_speech_attenuation_db=99.0,  # clamped to 30.0
    )
    settings: dict[str, Any] = {
        "gate": {
            "enabled": False,
            "threshold_db": -999.0,  # clamped to -80.0
            "auto_threshold_enabled": False,
            "vad_hold_time_ms": 350.0,
        },
        "rnnoise": {
            "enabled": True,
            "model": "deepfilter-ll",
            "strength": 1.8,  # clamped to 1.0
            "attenuation_limit_db": 24.0,
        },
        "deesser": {"enabled": True, "threshold_db": -22.0, "max_reduction_db": 8.0},
        "eq": {
            "enabled": True,
            "layers": {
                "correction": [
                    {
                        "filter_type": "high_pass",
                        "frequency_hz": 90.0,
                        "gain_db": 0.0,
                        "q": 0.707,
                        "slope_db_per_octave": 23,  # snaps to 24
                        "enabled": True,
                    }
                ],
                "tone": [
                    ("bell", 250.0, -3.5, 2.0, 12, True),
                    ("high_shelf", 12000.0, 2.0, 0.7, 12, True),
                ],
            },
        },
        "compressor": {"enabled": True, "ratio": 50.0, "release_ms": 180.0},
        "warmth": {"enabled": True, "drive_db": 9.0, "character": 0.5, "mix": 0.4},
        "limiter": {"enabled": True, "ceiling_db": -1.0, "careful_output_enabled": False},
    }

    params = build_apo_params_from_state(
        cfg,
        settings,
        bypass=True,
        raw_monitor=False,
        output_muted=True,
    )
    assert params["bypass"] is True
    assert params["output_muted"] is True
    assert params["input_channel_mode"] == 4
    assert params["input_cleanup_mode"] == 2
    assert params["aec_enabled"] is True
    assert params["aec_suppression_mode"] == 2
    assert params["aec_fixed_delay_ms"] == 500.0
    assert params["df_voice_hold_enabled"] is True
    assert params["df_adaptive_ladder_enabled"] is True
    assert params["vg_click_ducking_enabled"] is True
    assert params["vg_click_max_attenuation_db"] == 18.0
    assert params["vg_pop_max_hpf_hz"] == 80.0
    assert params["vg_max_speech_attenuation_db"] == 30.0
    assert params["gate_enabled"] is False
    assert params["gate_threshold_db"] == -80.0
    assert params["gate_auto_threshold"] is False
    assert params["gate_vad_hold_ms"] == 350.0
    assert params["suppressor_model"] == 1
    assert params["suppressor_strength"] == 1.0
    assert params["comp_ratio"] == 20.0
    assert params["comp_base_release_ms"] == 180.0
    assert params["eq_correction"][0]["filter_type"] == 4
    assert params["eq_correction"][0]["slope_db_per_octave"] == 24
    assert params["eq_tone"][0]["frequency_hz"] == 250.0
    assert params["eq_tone"][0]["gain_db"] == -3.5
    assert params["eq_tone"][1]["filter_type"] == 2
    assert len(params["eq_correction"]) == 10
    assert len(params["eq_tone"]) == 10


def test_apo_transport_controller_with_in_memory_bridge() -> None:
    bridge = mic_eq_core.ApoStateBridge.new_in_memory()
    controller = ApoTransportController(bridge=bridge)

    assert controller.is_alive() is False

    status = controller.read_status()
    assert status.alive is False
    assert status.heartbeat_age_ms == -1
    assert status.status_code == 0
    assert status.status_label == "Unloaded"
    assert status.input_peak_db == -120.0
    assert status.output_rms_db == -120.0
    assert status.last_error == ""

    cfg = SimpleNamespace(
        aec_enabled=True,
        aec_suppression_mode=2,
        aec_fixed_delay_ms=42.0,
        df_voice_hold_enabled=True,
        df_adaptive_ladder_enabled=True,
        vg_click_ducking_enabled=True,
    )
    assert controller.sync_params(cfg, {"warmth": {"enabled": True, "drive_db": 8.0}}) is True
    written = bridge.read_params()
    assert written["aec_enabled"] is True
    assert written["aec_suppression_mode"] == 2
    assert written["aec_fixed_delay_ms"] == pytest.approx(42.0)
    assert written["df_voice_hold_enabled"] is True
    assert written["df_adaptive_ladder_enabled"] is True
    assert written["vg_click_ducking_enabled"] is True
    assert written["warmth_enabled"] is True
    assert written["warmth_drive_db"] == pytest.approx(8.0)

    assert controller.set_output_muted(True) is True
    assert bridge.read_params()["output_muted"] is True
    assert controller.toggle_output_muted() is False
    assert bridge.read_params()["output_muted"] is False

    assert controller.set_bypass(True) is True
    assert bridge.read_params()["bypass"] is True
    assert controller.set_bypass(False) is True
    assert bridge.read_params()["bypass"] is False

    epoch_before = bridge.read_params()["reset_epoch"]
    assert controller.reset_fault_latch() is True
    assert bridge.read_params()["reset_epoch"] == epoch_before + 1

    controller.close()


def test_build_install_args_and_binary_search(tmp_path: Any) -> None:
    endpoint = "{11111111-2222-3333-4444-555555555555}"

    auto_args = build_install_args(endpoint, slot="auto", aec=True, disable_raw=True, verify=True, canary_timeout_ms=3000)
    assert auto_args == [
        "install",
        "--endpoint",
        endpoint,
        "--slot",
        "auto",
        "--aec",
        "--disable-raw",
        "--verify",
        "--canary-timeout-ms",
        "3000",
    ]

    efx_args = build_install_args(endpoint, slot="EFX", aec=False, disable_raw=False, verify=False)
    assert efx_args == ["install", "--endpoint", endpoint, "--slot", "efx"]

    mfx_args = build_install_args(endpoint, slot="mfx", aec=True, verify=True)
    assert mfx_args[:6] == ["install", "--endpoint", endpoint, "--slot", "mfx", "--aec"]
    assert "--verify" in mfx_args

    with pytest.raises(ValueError):
        build_install_args("", slot="auto")
    with pytest.raises(ValueError):
        build_install_args(endpoint, slot="invalid")

    apo_dir = tmp_path / "apo"
    apo_dir.mkdir()
    ctl_file = apo_dir / "audioforge-apo-ctl.exe"
    ctl_file.write_bytes(b"stub")
    assert find_apo_binary("audioforge-apo-ctl.exe", [tmp_path]) == ctl_file
    assert find_apo_binary("missing.exe", [tmp_path]) is None


def test_generate_aec_probe_burst_properties() -> None:
    burst_a = generate_aec_probe_burst(DEFAULT_DURATION_SECONDS, PROBE_SAMPLE_RATE, -16.0)
    burst_b = generate_aec_probe_burst(DEFAULT_DURATION_SECONDS, PROBE_SAMPLE_RATE, -16.0)
    assert burst_a == burst_b
    assert len(burst_a) == int(DEFAULT_DURATION_SECONDS * PROBE_SAMPLE_RATE)
    assert burst_a[0] == 0.0
    assert burst_a[-1] == 0.0
    assert all(math.isfinite(s) and abs(s) <= 0.85 for s in burst_a)

    peak_db, rms_db, clipped = compute_level_stats_db(burst_a)
    assert not clipped
    assert -20.0 <= rms_db <= -12.0
    assert peak_db <= 20.0 * math.log10(0.85) + 1e-6


def test_evaluate_apo_verify_result_cases() -> None:
    voice = _sine_wave(0.2)

    passed = evaluate_apo_verify_result(
        before_blocks=10,
        after_blocks=50,
        before_faults=0,
        after_faults=0,
        alive_after=True,
        status_code=1,
        samples=voice,
    )
    assert passed.passed is True
    assert passed.apo_verified is True
    assert passed.apo_blocks_delta == 40
    assert "verified" in passed.summary.lower()

    fault = evaluate_apo_verify_result(
        before_blocks=10,
        after_blocks=20,
        before_faults=0,
        after_faults=1,
        alive_after=True,
        status_code=1,
        samples=voice,
    )
    assert fault.passed is False
    assert fault.apo_verified is False
    assert fault.apo_faults_delta == 1

    stale = evaluate_apo_verify_result(
        before_blocks=10,
        after_blocks=20,
        before_faults=0,
        after_faults=0,
        alive_after=False,
        status_code=1,
        samples=voice,
    )
    assert stale.passed is False
    assert "stale" in stale.summary.lower() or "missing" in stale.summary.lower()

    zero_blocks = evaluate_apo_verify_result(
        before_blocks=10,
        after_blocks=10,
        before_faults=0,
        after_faults=0,
        alive_after=True,
        status_code=1,
        samples=voice,
    )
    assert zero_blocks.passed is False
    assert zero_blocks.apo_blocks_delta == 0

    silent = evaluate_apo_verify_result(
        before_blocks=10,
        after_blocks=40,
        before_faults=0,
        after_faults=0,
        alive_after=True,
        status_code=1,
        samples=[0.0] * 1000,
    )
    assert silent.passed is True
    assert silent.apo_verified is True
    assert "quiet" in silent.summary.lower()


def test_evaluate_aec_probe_result_cases() -> None:
    samples = _sine_wave(0.15)

    healthy = evaluate_aec_probe_result(
        erle_samples_db=[2.0, 4.0, 9.0, 12.0, 14.0, 16.0, 18.0, 20.0],
        delay_samples_ms=[0.0, 40.0, 45.0, 50.0],
        aec_active_flags=[True] * 8,
        samples=samples,
    )
    assert healthy.passed is True
    assert healthy.aec_active_samples == 8
    assert healthy.measured_erle_db >= 14.0
    assert healthy.measured_delay_ms == pytest.approx(45.0)

    no_ref = evaluate_aec_probe_result(
        erle_samples_db=[15.0, 15.0, 15.0],
        delay_samples_ms=[40.0, 40.0, 40.0],
        aec_active_flags=[True, False, False],
        samples=samples,
    )
    assert no_ref.passed is False
    assert no_ref.aec_active_samples == 1
    assert "reference" in no_ref.summary.lower()

    weak = evaluate_aec_probe_result(
        erle_samples_db=[1.0, 2.0, 3.0, 3.5, 4.0, 4.2],
        delay_samples_ms=[32.0, 32.0, 32.0],
        aec_active_flags=[True] * 6,
        samples=samples,
    )
    assert weak.passed is False
    assert weak.measured_erle_db < 6.0
    assert "weak" in weak.summary.lower()


def test_verify_self_test_service_end_to_end() -> None:
    voice = _sine_wave(0.2, duration_s=0.1)
    transport = _StubTransport(
        [
            _make_status(processed_blocks=10, fault_count=0),
            _make_status(processed_blocks=60, fault_count=0),
            _make_status(processed_blocks=60, fault_count=0),
            _make_status(processed_blocks=120, fault_count=0),
        ]
    )
    created_players: list[_StubPlayer] = []

    def _make_player() -> _StubPlayer:
        player = _StubPlayer()
        created_players.append(player)
        return player

    service = VerifySelfTestService(
        apo_transport=transport,  # type: ignore[arg-type]
        preview_player_factory=_make_player,
    )

    progress_events: list[tuple[float, str]] = []
    voice_report = service.run_apo_voice_check(
        duration_s=0.1,
        capture_fn=lambda _dur: voice,
        progress_cb=lambda frac, label: progress_events.append((frac, label)),
    )
    assert voice_report.passed is True
    assert voice_report.apo_blocks_delta == 50
    assert progress_events[0][0] == 0.0
    assert progress_events[-1][0] == 1.0

    telemetry_seq = iter(
        [
            {"aec_active": True, "aec_erle_db": 4.0, "aec_delay_ms": 40.0},
            {"aec_active": True, "aec_erle_db": 10.0, "aec_delay_ms": 44.0},
            {"aec_active": True, "aec_erle_db": 14.0, "aec_delay_ms": 46.0},
            {"aec_active": True, "aec_erle_db": 18.0, "aec_delay_ms": 48.0},
            {"aec_active": True, "aec_erle_db": 20.0, "aec_delay_ms": 48.0},
        ]
    )
    aec_report = service.run_aec_echo_probe(
        duration_s=0.1,
        capture_fn=lambda _dur: voice,
        telemetry_fn=lambda: next(telemetry_seq),
    )
    assert aec_report.passed is True
    assert aec_report.aec_active_samples == 5
    assert aec_report.measured_erle_db >= 14.0
    assert aec_report.measured_delay_ms == pytest.approx(46.0)

    assert service.play_last_recording(playback_device_id="speaker-id") is True
    assert len(created_players) == 1
    assert created_players[0].opened_endpoint == "speaker-id"
    assert created_players[0].played_clip == "verify"
    service.stop_playback()
    assert created_players[0].stopped is True
    assert created_players[0].closed is True

"""Regression tests for v1.30 Direct APO staging, elevation, GUID normalization, and self-test capture."""

from __future__ import annotations

import ctypes
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mic_eq.ui import apo_transport
from mic_eq.ui.apo_transport import (
    APO_SLOT_NAMES,
    APO_STATUS_NAMES,
    ERROR_CANCELLED,
    SEE_MASK_NOASYNC,
    SEE_MASK_NOCLOSEPROCESS,
    SW_HIDE,
    WAIT_OBJECT_0,
    WAIT_TIMEOUT,
    ApoStatusSnapshot,
    ApoTransportController,
    build_install_args,
    normalize_endpoint_guid,
)
from mic_eq.ui.verify_self_test import PROBE_SAMPLE_RATE, VerifySelfTestService


def _make_status(*, processed_blocks: int = 10, fault_count: int = 0) -> ApoStatusSnapshot:
    return ApoStatusSnapshot(
        available_on_platform=True,
        ctl_found=True,
        dll_found=True,
        tray_found=True,
        installed=True,
        alive=True,
        status_code=1,
        status_label=APO_STATUS_NAMES[1],
        active_slot_code=1,
        active_slot_label=APO_SLOT_NAMES[1],
        heartbeat_age_ms=10,
        processed_blocks=processed_blocks,
        fault_count=fault_count,
        non_finite_count=0,
        aec_active=False,
        aec_erle_db=0.0,
        aec_delay_ms=0.0,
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


def test_normalize_endpoint_guid_cases() -> None:
    lower_guid = "{12345678-abcd-ef01-2345-6789abcdef01}"
    upper_guid = lower_guid.upper()

    assert normalize_endpoint_guid(f"{{0.0.1.00000000}}.{lower_guid}") == upper_guid
    assert normalize_endpoint_guid(f"  {{0.0.0.00000000}}.{lower_guid}  ") == upper_guid
    assert normalize_endpoint_guid(lower_guid) == upper_guid
    assert normalize_endpoint_guid(upper_guid) == upper_guid
    assert normalize_endpoint_guid("  custom-device-id  ") == "custom-device-id"
    assert normalize_endpoint_guid("   ") == ""


def test_build_install_args_normalizes_guid_and_supports_source_dir() -> None:
    mm_id = "{0.0.1.00000000}.{12345678-abcd-ef01-2345-6789abcdef01}"
    expected_guid = "{12345678-ABCD-EF01-2345-6789ABCDEF01}"
    source_dir = Path(r"C:\Program Files\Audio Forge Test\apo")

    args = build_install_args(
        mm_id,
        slot="auto",
        aec=True,
        disable_raw=True,
        verify=True,
        canary_timeout_ms=3000,
        source_dir=source_dir,
    )
    assert args == [
        "install",
        "--endpoint",
        expected_guid,
        "--slot",
        "auto",
        "--aec",
        "--disable-raw",
        "--verify",
        "--canary-timeout-ms",
        "3000",
        "--source-dir",
        str(source_dir),
    ]
    assert "--dll" not in args


def test_install_apo_elevated_passes_source_dir_without_dll(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    apo_dir = tmp_path / "app with spaces" / "apo"
    apo_dir.mkdir(parents=True)
    ctl_path = apo_dir / "audioforge-apo-ctl.exe"
    dll_path = apo_dir / "audioforge_apo.dll"
    ctl_path.write_bytes(b"ctl")
    dll_path.write_bytes(b"dll")

    captured: dict[str, Any] = {}

    def fake_run(exe: Path, args: list[str]) -> apo_transport.ApoActionResult:
        captured["exe"] = exe
        captured["args"] = list(args)
        return apo_transport.ApoActionResult(ok=True, message="ok", exit_code=0)

    monkeypatch.setattr(apo_transport.sys, "platform", "win32")
    monkeypatch.setattr(apo_transport, "_run_elevated_windows", fake_run)

    controller = ApoTransportController(search_roots=[tmp_path / "app with spaces"])
    result = controller.install_apo_elevated(
        "{0.0.1.00000000}.{11111111-2222-3333-4444-555555555555}",
        slot="auto",
        aec=True,
        verify=True,
    )

    assert result.ok is True
    assert captured["exe"] == ctl_path
    assert "--dll" not in captured["args"]
    assert "--source-dir" in captured["args"]
    src_idx = captured["args"].index("--source-dir")
    assert captured["args"][src_idx + 1] == str(apo_dir)
    ep_idx = captured["args"].index("--endpoint")
    assert captured["args"][ep_idx + 1] == "{11111111-2222-3333-4444-555555555555}"


def _install_fake_win32_elevation(
    monkeypatch: pytest.MonkeyPatch,
    *,
    exec_ok: bool = True,
    last_error: int = 0,
    handle: int = 0x1234,
    wait_rc: int = WAIT_OBJECT_0,
    exit_code: int = 0,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "closed_handles": [],
        "wait_calls": [],
        "sei": None,
        "last_error": last_error,
    }

    def fake_shell_exec(sei_ptr: Any) -> bool:
        sei = sei_ptr._obj
        state["sei"] = {
            "cbSize": int(sei.cbSize),
            "fMask": int(sei.fMask),
            "lpVerb": sei.lpVerb,
            "lpFile": sei.lpFile,
            "lpParameters": sei.lpParameters,
            "lpDirectory": sei.lpDirectory,
            "nShow": int(sei.nShow),
        }
        if not exec_ok:
            return False
        sei.hProcess = handle
        return True

    def fake_wait(h_proc: Any, timeout_ms: int) -> int:
        state["wait_calls"].append((h_proc, int(timeout_ms)))
        return wait_rc

    def fake_get_exit(h_proc: Any, code_ptr: Any) -> bool:
        _ = h_proc
        code_ptr._obj.value = exit_code
        return True

    def fake_close(h_proc: Any) -> bool:
        state["closed_handles"].append(h_proc)
        return True

    shell32 = SimpleNamespace(ShellExecuteExW=fake_shell_exec)
    kernel32 = SimpleNamespace(
        WaitForSingleObject=fake_wait,
        GetExitCodeProcess=fake_get_exit,
        CloseHandle=fake_close,
    )

    def fake_windll(name: str, use_last_error: bool = False) -> Any:
        assert use_last_error is True
        if name == "shell32":
            return shell32
        if name == "kernel32":
            return kernel32
        raise OSError(f"unexpected DLL {name}")

    monkeypatch.setattr(apo_transport.sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", fake_windll, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: state["last_error"], raising=False)
    monkeypatch.setattr(
        ctypes,
        "set_last_error",
        lambda code: state.__setitem__("last_error", int(code)),
        raising=False,
    )
    return state


def test_run_elevated_windows_shell_execute_ex_with_spaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = Path(r"C:\Program Files\Audio Forge\apo\audioforge-apo-ctl.exe")
    src = r"C:\Users\Some User\AppData\Local\Audio Forge\_internal\apo"
    args = ["install", "--endpoint", "{11111111-2222-3333-4444-555555555555}", "--source-dir", src]

    state = _install_fake_win32_elevation(monkeypatch, exec_ok=True, handle=0x5678, exit_code=0)
    result = apo_transport._run_elevated_windows(exe, args, timeout_s=30.0)

    assert result.ok is True
    assert result.exit_code == 0
    sei = state["sei"]
    assert sei["cbSize"] == ctypes.sizeof(apo_transport.SHELLEXECUTEINFOW)
    assert sei["fMask"] == (SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC)
    assert sei["lpVerb"] == "runas"
    assert sei["lpFile"] == str(exe)
    assert sei["lpDirectory"] == str(exe.parent)
    assert sei["nShow"] == SW_HIDE
    assert f'"{src}"' in sei["lpParameters"]
    assert state["wait_calls"] == [(0x5678, 30000)]
    assert state["closed_handles"] == [0x5678]


def test_run_elevated_windows_error_cancelled_and_handle_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = Path(r"C:\Audio Forge\audioforge-apo-ctl.exe")

    cancel_state = _install_fake_win32_elevation(
        monkeypatch, exec_ok=False, last_error=ERROR_CANCELLED
    )
    # Prevent set_last_error(0) from clearing the simulated Win32 failure code.
    monkeypatch.setattr(ctypes, "set_last_error", lambda _code: None, raising=False)
    cancel_result = apo_transport._run_elevated_windows(exe, ["uninstall"])
    assert cancel_result.ok is False
    assert cancel_result.exit_code == ERROR_CANCELLED
    assert "cancelled" in cancel_result.message.lower()
    assert cancel_state["closed_handles"] == []

    timeout_state = _install_fake_win32_elevation(
        monkeypatch, exec_ok=True, handle=0x9999, wait_rc=WAIT_TIMEOUT
    )
    timeout_result = apo_transport._run_elevated_windows(exe, ["reconcile"], timeout_s=5.0)
    assert timeout_result.ok is False
    assert "timed out" in timeout_result.message.lower()
    assert timeout_state["closed_handles"] == [0x9999]

    fail_state = _install_fake_win32_elevation(
        monkeypatch, exec_ok=True, handle=0xAAAA, wait_rc=WAIT_OBJECT_0, exit_code=42
    )
    fail_result = apo_transport._run_elevated_windows(exe, ["reconcile"])
    assert fail_result.ok is False
    assert fail_result.exit_code == 42
    assert fail_state["closed_handles"] == [0xAAAA]


def test_verify_self_test_falls_back_to_direct_capture_when_stopped() -> None:
    calls: list[tuple[str | None, float]] = []
    progress: list[tuple[float, str]] = []
    statuses = iter([_make_status(processed_blocks=5), _make_status(processed_blocks=40)])

    stopped_proc = SimpleNamespace(
        is_running=lambda: False,
        start_raw_recording=lambda *_a, **_kw: pytest.fail("should not use stopped processor"),
    )

    def fake_direct_capture(device_name: str | None, duration_s: float) -> tuple[list[float], int]:
        calls.append((device_name, duration_s))
        return ([0.1, -0.1, 0.2, -0.2], PROBE_SAMPLE_RATE)

    service = VerifySelfTestService(
        processor=stopped_proc,
        apo_transport=SimpleNamespace(read_status=lambda: next(statuses)),  # type: ignore[arg-type]
        input_device_getter=lambda: "USB Mic",
        direct_capture_fn=fake_direct_capture,
    )

    report = service.run_apo_voice_check(
        duration_s=0.1,
        progress_cb=lambda frac, label: progress.append((frac, label)),
    )
    assert report.passed is True
    assert report.apo_blocks_delta == 35
    assert calls == [("USB Mic", 0.1)]
    assert progress[0][0] == 0.0
    assert progress[-1][0] == 1.0


def test_verify_self_test_direct_capture_when_processor_is_none() -> None:
    calls: list[tuple[str | None, float]] = []
    telemetry_polls = 0
    statuses = iter([_make_status(processed_blocks=1), _make_status(processed_blocks=15)])

    def fake_direct_capture(device_name: str | None, duration_s: float) -> tuple[list[float], int]:
        import time

        calls.append((device_name, duration_s))
        time.sleep(0.06)
        return ([0.05, -0.05, 0.1], 48_000)

    def count_telemetry() -> None:
        nonlocal telemetry_polls
        telemetry_polls += 1

    service = VerifySelfTestService(
        processor=None,
        apo_transport=SimpleNamespace(read_status=lambda: next(statuses)),  # type: ignore[arg-type]
        input_device_getter=lambda: None,
        direct_capture_fn=fake_direct_capture,
    )
    samples, rate = service._capture_via_processor(
        0.1,
        telemetry_cb=count_telemetry,
        label="Checking...",
    )
    assert samples == [0.05, -0.05, 0.1]
    assert rate == 48_000
    assert calls == [(None, 0.1)]
    assert telemetry_polls >= 1


def test_verify_self_test_uses_processor_when_running_or_missing_is_running() -> None:
    for proc in (
        SimpleNamespace(
            is_running=lambda: True,
            start_raw_recording=lambda *_a, **_kw: None,
            is_recording_complete=lambda: True,
            recording_progress=lambda: 1.0,
            stop_raw_recording=lambda: [0.25, -0.25],
            sample_rate=lambda: 48_000,
        ),
        SimpleNamespace(
            start_raw_recording=lambda *_a, **_kw: None,
            is_recording_complete=lambda: True,
            recording_progress=lambda: 1.0,
            stop_raw_recording=lambda: [0.25, -0.25],
            sample_rate=lambda: 48_000,
        ),
    ):
        service = VerifySelfTestService(
            processor=proc,
            direct_capture_fn=lambda *_a: pytest.fail("must not fall back when running"),
        )
        samples, rate = service._capture_via_processor(0.1)
        assert samples == [0.25, -0.25]
        assert rate == 48_000


def _make_aec_status(
    *,
    alive: bool = True,
    processed_blocks: int = 10,
    fault_count: int = 0,
    aec_active: bool = True,
    aec_erle_db: float = 12.0,
    aec_delay_ms: float = 35.0,
) -> ApoStatusSnapshot:
    return ApoStatusSnapshot(
        available_on_platform=True,
        ctl_found=True,
        dll_found=True,
        tray_found=True,
        installed=True,
        alive=alive,
        status_code=1 if alive else 0,
        status_label=APO_STATUS_NAMES[1 if alive else 0],
        active_slot_code=3,
        active_slot_label=APO_SLOT_NAMES[3],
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


def test_aec_echo_probe_rejects_stale_blocks_inactive_apo_and_silent_capture() -> None:
    # 1. Stale ERLE = 12.0 dB with blocks_delta == 0 must FAIL.
    stale_statuses = iter([
        _make_aec_status(alive=True, processed_blocks=100, aec_erle_db=12.0),
        *[_make_aec_status(alive=True, processed_blocks=100, aec_erle_db=12.0) for _ in range(15)],
    ])
    service_stale = VerifySelfTestService(
        apo_transport=SimpleNamespace(read_status=lambda: next(stale_statuses)),  # type: ignore[arg-type]
    )
    stale_report = service_stale.run_aec_echo_probe(
        duration_s=0.1,
        capture_fn=lambda _d: [0.2, -0.2, 0.15, -0.15],
    )
    assert stale_report.passed is False
    assert stale_report.apo_verified is False
    assert stale_report.apo_blocks_delta == 0
    assert "stale" in stale_report.summary.lower() or "zero new" in stale_report.summary.lower()

    # 2. APO inactive (alive=False) with cached ERLE = 12.0 dB must FAIL.
    dead_statuses = iter([
        _make_aec_status(alive=False, processed_blocks=100, aec_erle_db=12.0),
        *[_make_aec_status(alive=False, processed_blocks=120, aec_erle_db=12.0) for _ in range(15)],
    ])
    service_dead = VerifySelfTestService(
        apo_transport=SimpleNamespace(read_status=lambda: next(dead_statuses)),  # type: ignore[arg-type]
    )
    dead_report = service_dead.run_aec_echo_probe(
        duration_s=0.1,
        capture_fn=lambda _d: [0.2, -0.2, 0.15, -0.15],
    )
    assert dead_report.passed is False
    assert dead_report.apo_verified is False
    assert "inactive" in dead_report.summary.lower() or "heartbeat" in dead_report.summary.lower()

    # 3. Silent capture energy must FAIL even with live APO and ERLE = 12.0 dB.
    silent_statuses = iter([
        _make_aec_status(alive=True, processed_blocks=10, aec_erle_db=12.0),
        *[_make_aec_status(alive=True, processed_blocks=25, aec_erle_db=12.0) for _ in range(15)],
    ])
    service_silent = VerifySelfTestService(
        apo_transport=SimpleNamespace(read_status=lambda: next(silent_statuses)),  # type: ignore[arg-type]
    )
    silent_report = service_silent.run_aec_echo_probe(
        duration_s=0.1,
        capture_fn=lambda _d: [0.0, 0.0, 0.0, 0.0],
    )
    assert silent_report.passed is False
    assert "silent" in silent_report.summary.lower()

    # 4. Live APO + advancing blocks + non-silent capture + healthy ERLE passes.
    healthy_statuses = iter([
        _make_aec_status(alive=True, processed_blocks=10, aec_erle_db=12.0),
        *[_make_aec_status(alive=True, processed_blocks=40, aec_erle_db=12.0) for _ in range(15)],
    ])
    service_ok = VerifySelfTestService(
        apo_transport=SimpleNamespace(read_status=lambda: next(healthy_statuses)),  # type: ignore[arg-type]
    )
    ok_report = service_ok.run_aec_echo_probe(
        duration_s=0.1,
        capture_fn=lambda _d: [0.2, -0.2, 0.15, -0.15],
    )
    assert ok_report.passed is True
    assert ok_report.apo_verified is True
    assert ok_report.apo_blocks_delta == 30


def test_launch_native_tray_lock_mutes_and_readiness_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tray_path = tmp_path / "audioforge-tray.exe"
    tray_path.write_bytes(b"tray")

    spawned_cmds: list[list[str]] = []
    terminated: list[bool] = []

    class _FakeProc:
        def __init__(self, pid: int = 4321) -> None:
            self.pid = pid

        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            terminated.append(True)

    monkeypatch.setattr(apo_transport.sys, "platform", "win32")
    monkeypatch.setattr(
        apo_transport.subprocess,
        "Popen",
        lambda cmd, **_kw: spawned_cmds.append(list(cmd)) or _FakeProc(),
    )

    controller = ApoTransportController(search_roots=[tmp_path])
    monkeypatch.setattr(controller, "_probe_tray_ready", lambda *, timeout_ms=250: True)

    res = controller.launch_native_tray(
        hotkey="Ctrl+Alt+M",
        hotkey_mode="toggle",
        lock_mutes=True,
        wait_ready_timeout_s=0.5,
    )
    assert res.ok is True
    assert res.payload["ready"] is True
    assert "--lock-mutes" in spawned_cmds[0]

    # Readiness failure terminates the unready process and reports ok=False.
    monkeypatch.setattr(controller, "_probe_tray_ready", lambda *, timeout_ms=250: False)
    fail_res = controller.launch_native_tray(
        hotkey="Ctrl+Alt+M",
        lock_mutes=False,
        wait_ready_timeout_s=0.05,
    )
    assert fail_res.ok is False
    assert fail_res.payload["ready"] is False
    assert "--lock-mutes" not in spawned_cmds[1]
    assert terminated == [True]

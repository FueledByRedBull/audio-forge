"""Before/after listening comparison for one captured voice passage."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import math
import threading
from typing import Any

from PySide6.QtCore import QCoreApplication, QThread, QTimer, Signal

from ..analysis.cancellation import AnalysisCancelled
from ..analysis.listening_comparison import (
    MAX_LEVEL_MATCH_DB,
    ComparisonRenderResult,
    RenderedComparisonClip,
    _common_safety_gain_db,
    _playback_safe,
    render_comparison,
)
from ..array_utils import FloatBuffer, FloatInput, as_f32_array, clip_scalar, empty_f32
from ..config import save_config
from ..mic_eq_core import DeviceInfo, PreviewPlayer, list_output_devices
from . import dialogs
from .calibration_support import chain_settings
from .capture_session import (
    CaptureSession,
    processor_sample_rate,
    selected_device_identities,
)
from .components import session_is_ending
from .engine_session import AudioLease, AudioUnavailable, RouteMismatch, unavailable_text
from .listening_comparison_view import ListeningComparisonView, RecordingProgressView
from .quick_scene import QML_DIR, DialogCode, SceneDialog, load_scene, quick_theme

logger = logging.getLogger(__name__)

_NO_PLAYBACK_DEVICE_TEXT = (
    "No playback device is available. Connect speakers or headphones, "
    "then reopen this comparison."
)


def _device_key(device: DeviceInfo | Any | None) -> str | None:
    if device is None:
        return None
    endpoint_id = getattr(device, "endpoint_id", None)
    if isinstance(endpoint_id, str) and endpoint_id.strip():
        return endpoint_id.strip()
    name = getattr(device, "name", None)
    if isinstance(name, str) and name.strip():
        ordinal = int(getattr(device, "name_ordinal", 0) or 0)
        return f"name:{name.strip()}#{ordinal}"
    return None


def _parent_config(widget: Any) -> Any:
    """Find an owning config without coupling the dialog to MainWindow."""
    current = widget
    while current is not None:
        config = getattr(current, "config", None)
        if config is not None:
            return config
        if hasattr(current, "owner"):
            # A setup dialog: what it opened over.
            current = getattr(current, "owner")
            continue
        parent = getattr(current, "parent", None)
        current = parent() if callable(parent) else None
    return None


def _stored_preview_device_key(widget: Any) -> str | None:
    config = _parent_config(widget)
    value = getattr(config, "preview_playback_device_id", None)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _persist_preview_device(widget: Any, device: DeviceInfo | Any | None) -> bool | None:
    """Persist the preview route without changing the live output route."""
    config = _parent_config(widget)
    if config is None or not hasattr(config, "preview_playback_device_id"):
        return None
    key = _device_key(device)
    setattr(config, "preview_playback_device_id", key or "")
    try:
        return bool(save_config(config))
    except (OSError, TypeError, ValueError):
        return False


def _preview_level_match_gain(
    clip: RenderedComparisonClip,
    *,
    level_match: bool,
    rendered_level_matched: bool,
) -> float:
    if not level_match or rendered_level_matched or clip.label == "original":
        return 0.0
    gain = clip.level_match_gain_db
    if not gain and math.isfinite(clip.actual_level_delta_db):
        gain = -float(clip.actual_level_delta_db)
    return clip_scalar(gain, -MAX_LEVEL_MATCH_DB, MAX_LEVEL_MATCH_DB)


def _preview_samples(
    clip: RenderedComparisonClip,
    *,
    level_match: bool,
    common_safety_gain_db: float | None = None,
    rendered_level_matched: bool = False,
) -> FloatBuffer:
    """Prepare one already-rendered clip for playback without rerendering."""
    if not level_match and common_safety_gain_db is None:
        return as_f32_array(clip.samples)
    match_gain = _preview_level_match_gain(
        clip,
        level_match=level_match,
        rendered_level_matched=rendered_level_matched,
    )
    matched, _ = _playback_safe(
        clip.samples,
        level_match_gain_db=match_gain,
        safety_gain_db=common_safety_gain_db,
    )
    return matched


def _preview_safety_gain(
    result: ComparisonRenderResult,
    *,
    level_match: bool,
) -> float:
    """Find one peak-safe gain for all clips in the current playback mode."""
    rendered_level_matched = bool(result.level_match)
    prepared = (
        _preview_samples(
            clip,
            level_match=level_match,
            common_safety_gain_db=0.0,
            rendered_level_matched=rendered_level_matched,
        )
        for clip in result.clips
    )
    return _common_safety_gain_db(prepared)


class ListeningComparisonWorker(QThread):
    """Render the three clips away from the Qt event loop."""

    progress = Signal(str, int)
    result_ready = Signal(object)
    failed = Signal(str)
    canceled = Signal()

    def __init__(
        self,
        audio_data: FloatInput,
        sample_rate: int,
        current_settings: Mapping[str, Any],
        proposed_settings: Mapping[str, Any],
        *,
        current_chain_settings: Mapping[str, Any] | None = None,
        proposed_chain_settings: Mapping[str, Any] | None = None,
        level_match: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.audio_data = as_f32_array(audio_data, copy=True)
        self.sample_rate = int(sample_rate)
        self.current_settings = dict(current_settings)
        self.proposed_settings = dict(proposed_settings)
        self.current_chain_settings = (
            dict(current_chain_settings) if current_chain_settings is not None else None
        )
        self.proposed_chain_settings = (
            dict(proposed_chain_settings)
            if proposed_chain_settings is not None
            else None
        )
        self.level_match = bool(level_match)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def _should_stop(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        try:
            self.progress.emit("Rendering current and proposed settings...", 15)
            result = render_comparison(
                self.audio_data,
                self.sample_rate,
                self.current_settings,
                self.proposed_settings,
                current_chain_settings=self.current_chain_settings,
                proposed_chain_settings=self.proposed_chain_settings,
                level_match=self.level_match,
                cancel_check=self._should_stop,
            )
            if self._should_stop():
                self.canceled.emit()
                return
            self.progress.emit("Comparison ready", 100)
            self.result_ready.emit(result)
        except AnalysisCancelled:
            self.canceled.emit()
        except Exception as error:
            logger.exception("Listening comparison failed")
            self.failed.emit(f"{type(error).__name__}: {error}")


class ListeningComparisonDialog(SceneDialog):
    """Play one capture as original, current, or proposed processing."""

    _CLIPS: tuple[tuple[str, str], ...] = (
        ("original", "Original recording"),
        ("current", "Current settings"),
        ("proposed", "Proposed settings"),
    )
    _TITLE = "Before/After Listening Comparison"
    _CONTENT_NAME = "Listening comparison content"

    def __init__(
        self,
        parent=None,
        *,
        audio_data: FloatInput,
        sample_rate: int,
        current_settings: Mapping[str, Any],
        proposed_settings: Mapping[str, Any],
        current_chain_settings: Mapping[str, Any] | None = None,
        proposed_chain_settings: Mapping[str, Any] | None = None,
        playback_device: DeviceInfo | Any | None = None,
        playback_device_key: str | None = None,
    ) -> None:
        super().__init__(parent, self._TITLE)
        self._audio_data = as_f32_array(audio_data, copy=True)
        self._sample_rate = int(sample_rate)
        self._current_settings = dict(current_settings)
        self._proposed_settings = dict(proposed_settings)
        self._current_chain_settings = (
            dict(current_chain_settings) if current_chain_settings is not None else None
        )
        self._proposed_chain_settings = (
            dict(proposed_chain_settings)
            if proposed_chain_settings is not None
            else None
        )
        self._requested_playback_device = playback_device
        self._requested_playback_device_key = (
            playback_device_key or _stored_preview_device_key(self)
        )
        self._outputs: list[DeviceInfo] = []
        self._result: ComparisonRenderResult | None = None
        self._worker: ListeningComparisonWorker | None = None
        self._restart_after_cancel = False
        self._close_requested = False
        self._close_result = False
        self._decision: bool | None = None
        self._player = PreviewPlayer()
        self._player_loaded_result: ComparisonRenderResult | None = None
        self._opened_device_key: str | None = None
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(50)
        self._poll_timer.timeout.connect(self._poll_playback_state)
        self._playing_clip_key: str | None = None
        # The device behind each choice of the output list; the prompt and the notice are None.
        self._choice_devices: list[DeviceInfo | None] = []

        self._load_error = self._setup_ui()
        if self._load_error is not None:
            # Nothing renders or plays; exec() says why and closes.
            logger.error("Listening comparison did not open: %s", self._load_error)
            return
        # The scene's own minimum grows with the text size; the dialog opens at least that wide.
        minimum_width = max(480, int(self.rootObject().property("minimumWidth")))
        self.fit_to_screen(
            preferred_width=max(680, minimum_width),
            preferred_height=560,
            minimum_width=minimum_width,
            minimum_height=360,
        )
        self._refresh_playback_devices()
        self._start_render()
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._wait_for_worker)

    def _setup_ui(self) -> str | None:
        """Build the view model and load the scene; return why it did not load, or None."""
        self.view_model = ListeningComparisonView(
            clips=self._CLIPS,
            pick_output=self._on_output_changed,
            refresh=self._refresh_playback_devices,
            stop=self._stop_playback,
            level_match=self._on_level_match_changed,
            play=self._play_clip,
            keep=lambda: self._request_close(True),
            reject=lambda: self._request_close(False),
            parent=self,
        )
        self.view_model.set_page(
            scope="Same captured passage; playback is optional. Keep the rendered "
            "proposal or close to discard it.",
            scopeWarning="Each processed clip follows its configured mode and enabled stages.",
        )
        return load_scene(
            self,
            QML_DIR / "ListeningComparison.qml",
            quick_theme(),
            {"vm": self.view_model},
            name=self._CONTENT_NAME,
        )

    def exec(self) -> int:
        if self._load_error is not None:
            dialogs.critical(
                self.owner,
                self.title(),
                f"This window could not open.\n\n{self._load_error}",
            )
            self._decision = False
            return int(DialogCode.Rejected)
        return super().exec()

    def _refresh_playback_devices(self) -> None:
        self._stop_playback()
        requested_key = _device_key(self._requested_playback_device)
        requested_key_text = requested_key.lower() if requested_key is not None else None
        if requested_key_text is None and self._requested_playback_device_key:
            requested_key_text = self._requested_playback_device_key.strip().lower()
        choices = ["Choose headphones or speakers…"]
        devices: list[DeviceInfo | None] = [None]
        try:
            self._outputs = list(list_output_devices())
        except Exception:
            logger.warning("Failed to enumerate output devices", exc_info=True)
            self._outputs = []
        selected_index = 0
        for index, device in enumerate(self._outputs):
            choices.append(device.name)
            devices.append(device)
            device_key = _device_key(device)
            if requested_key_text is not None and device_key is not None and (
                device_key.lower() == requested_key_text
            ):
                selected_index = index + 1
        if not self._outputs:
            choices.append("No playback devices detected")
            devices.append(None)
            self.view_model.set_page(outputEnabled=False)
            self.view_model.set_status(_NO_PLAYBACK_DEVICE_TEXT, "warn")
        else:
            self.view_model.set_page(outputEnabled=True)
            if self.view_model.status_text == _NO_PLAYBACK_DEVICE_TEXT:
                self.view_model.set_status("")
            if not selected_index and requested_key_text is not None:
                self.view_model.set_status(
                    "The saved preview device is unavailable. Choose another output.", "warn"
                )
        self._choice_devices = devices
        self.view_model.set_outputs(choices, selected_index)
        self._update_playback_buttons()

    def _current_playback_device(self) -> DeviceInfo | None:
        index = self.view_model.output_index
        return self._choice_devices[index] if 0 <= index < len(self._choice_devices) else None

    def _on_output_changed(self) -> None:
        self._stop_playback()
        device = self._current_playback_device()
        if device is not None:
            self._requested_playback_device = device
            self._requested_playback_device_key = _device_key(device)
            self._opened_device_key = None
            saved = _persist_preview_device(self, device)
            if saved is False:
                self.view_model.set_status(
                    "Preview device selected for this session, but saving it failed.", "warn"
                )
        self._update_playback_buttons()

    def _on_audio_outputs_changed(self) -> None:
        self._refresh_playback_devices()

    def _update_playback_buttons(self) -> None:
        enabled = self._result is not None and self._current_playback_device() is not None
        self.view_model.set_page(
            playEnabled=enabled,
            stopEnabled=self._playing_clip_key is not None,
        )

    def _start_render(self) -> None:
        if self._close_requested:
            return
        if self._worker is not None and self._worker.isRunning():
            self._restart_after_cancel = True
            self._worker.stop()
            return
        self._result = None
        self.view_model.set_page(
            keepEnabled=False, playEnabled=False, progress=0, progressText="Rendering comparison..."
        )
        self._worker = ListeningComparisonWorker(
            self._audio_data,
            self._sample_rate,
            self._current_settings,
            self._proposed_settings,
            current_chain_settings=self._current_chain_settings,
            proposed_chain_settings=self._proposed_chain_settings,
            # Level matching is a playback preference.  Keeping rendering
            # independent of it makes toggling instant and preserves the same
            # DSP result for every A/B pass.
            level_match=False,
            parent=self,
        )
        worker = self._worker
        worker.progress.connect(self._on_render_progress)
        worker.result_ready.connect(self._on_render_ready)
        worker.failed.connect(self._on_render_failed)
        worker.canceled.connect(self._on_render_canceled)
        worker.finished.connect(lambda finished_worker=worker: self._on_worker_finished(finished_worker))
        worker.start()

    def _on_level_match_changed(self, enabled: bool) -> None:
        self._stop_playback()
        try:
            self._player.set_level_match(bool(enabled))
        except Exception:
            logger.debug("Failed to update preview level match", exc_info=True)
        if self._result is not None:
            self._show_clip_details(self._result)
            self.view_model.set_status(
                "Speech level matching applied to the next preview playback.", "info"
            )

    def _show_clip_details(self, result: ComparisonRenderResult) -> None:
        level_match = self.view_model.level_match
        safety_gain = _preview_safety_gain(result, level_match=level_match)
        for key, _label in self._CLIPS:
            self.view_model.set_detail(
                key,
                self._clip_details(
                    getattr(result, key),
                    level_match=level_match,
                    common_safety_gain_db=safety_gain,
                    rendered_level_matched=result.level_match,
                ),
            )

    def _on_render_progress(self, message: str, percentage: int) -> None:
        self.view_model.set_page(progressText=message, progress=int(percentage))

    def _load_player_clips(self, result: ComparisonRenderResult) -> None:
        gains_db = {
            clip.label: _preview_level_match_gain(
                clip,
                level_match=True,
                rendered_level_matched=result.level_match,
            )
            for clip in result.clips
        }
        level_match_safety = _preview_safety_gain(result, level_match=True)
        raw_safety = _preview_safety_gain(result, level_match=False)
        self._player.load_clips(
            {clip.label: clip.samples for clip in result.clips},
            int(result.sample_rate),
            level_match_gains_db=gains_db,
            level_match_safety_gain_db=level_match_safety,
            raw_safety_gain_db=raw_safety,
        )
        self._player.set_level_match(bool(self.view_model.level_match))
        self._player_loaded_result = result

    def _on_render_ready(self, result: ComparisonRenderResult) -> None:
        if self._close_requested or self._restart_after_cancel:
            return
        self._result = result
        try:
            self._load_player_clips(result)
        except Exception:
            logger.debug("Failed to preload preview clips", exc_info=True)
        self.view_model.set_page(progress=100, progressText="Comparison ready", keepEnabled=True)
        self._show_clip_details(result)
        self._update_playback_buttons()
        self.view_model.set_page(scopeWarning="\n".join(
            f"{clip.label.capitalize()}: {clip.render_scope}; "
            + ", ".join(clip.rendered_stages)
            for clip in (result.current, result.proposed)
        ))
        self.view_model.set_status(
            f"{result.scope_label}. Native delay compensation: "
            f"{result.alignment_ms:.1f} ms. "
            f"Speech level source: {result.speech_detection}. "
            "The original clip is the unchanged capture; processed clips use "
            "the same captured microphone signal.",
            "ok" if result.native_authoritative else "warn",
        )

    def _on_render_failed(self, error: str) -> None:
        if self._close_requested:
            return
        self._result = None
        self.view_model.set_page(progressText="Comparison failed")
        self.view_model.set_status(f"Could not render listening comparison: {error}", "bad")

    def _on_render_canceled(self) -> None:
        self.view_model.set_page(progressText="Comparison canceled")

    def _on_worker_finished(self, worker: ListeningComparisonWorker) -> None:
        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        if self._close_requested:
            self._finish_close()
        elif self._restart_after_cancel:
            self._restart_after_cancel = False
            self._start_render()

    @staticmethod
    def _clip_details(
        clip: RenderedComparisonClip,
        *,
        level_match: bool = False,
        common_safety_gain_db: float | None = None,
        rendered_level_matched: bool = False,
    ) -> str:
        match_gain = (
            float(clip.level_match_gain_db)
            if level_match
            and rendered_level_matched
            and clip.label != "original"
            else _preview_level_match_gain(
                clip,
                level_match=level_match,
                rendered_level_matched=rendered_level_matched,
            )
        )
        match = (
            f"preview gain {match_gain:+.1f} dB; "
            if level_match and match_gain
            else ""
        )
        if level_match:
            safety_gain = clip.safety_gain_db + (common_safety_gain_db or 0.0)
            return (
                f"Actual level vs original: {clip.actual_level_delta_db:+.1f} dB; "
                f"{match}remaining level difference "
                f"{clip.actual_level_delta_db + match_gain:+.1f} dB; "
                f"shared peak safety gain {safety_gain:+.1f} dB"
            )
        return (
            f"Actual level vs original: {clip.actual_level_delta_db:+.1f} dB; "
            f"{match}safety gain {clip.safety_gain_db:+.1f} dB; "
            f"playback peak {clip.peak_db:.1f} dBFS"
        )

    def _play_clip(self, key: str, *, start_sample: int = 0) -> None:
        result = self._result
        device = self._current_playback_device()
        if result is None or device is None:
            return
        clip = result.clip(key)
        try:
            if self._playing_clip_key is not None and self._player.is_playing():
                self._player.switch_clip(key)
                self._playing_clip_key = key
                self.view_model.set_status(
                    f"Playing {clip.label} on {device.name}.", "info"
                )
                self._update_playback_buttons()
                return

            if self._player_loaded_result is not result:
                self._load_player_clips(result)
            device_key = _device_key(device)
            if self._opened_device_key != device_key:
                self._player.open_device(
                    endpoint_id=getattr(device, "endpoint_id", None),
                    device_name=getattr(device, "name", None),
                    name_ordinal=int(getattr(device, "name_ordinal", 0) or 0),
                )
                self._opened_device_key = device_key
            self._player.set_level_match(bool(self.view_model.level_match))
            start_sec = (
                max(0, int(start_sample)) / float(result.sample_rate)
                if start_sample > 0
                else 0.0
            )
            self._player.play(key, start_seconds=start_sec)
            self._playing_clip_key = key
            self._poll_timer.start()
            self.view_model.set_status(f"Playing {clip.label} on {device.name}.", "info")
            self._update_playback_buttons()
        except Exception as error:
            self._stop_playback()
            self.view_model.set_status(f"Playback failed: {error}", "bad")

    def _poll_playback_state(self) -> None:
        if self._playing_clip_key is None:
            self._poll_timer.stop()
            return
        try:
            state = self._player.state()
            if state == "error":
                error = self._player.last_error() or "audio output failed"
                self._stop_playback()
                self.view_model.set_status(f"Playback failed: {error}", "bad")
            elif state in ("finished", "stopped"):
                self._stop_playback()
        except Exception as error:
            self._stop_playback()
            self.view_model.set_status(f"Playback failed: {error}", "bad")

    def _stop_playback(self) -> None:
        self._poll_timer.stop()
        try:
            self._player.stop()
        except Exception:
            logger.debug("Failed to stop preview player", exc_info=True)
        self._playing_clip_key = None
        self.view_model.set_page(stopEnabled=False)

    def _wait_for_worker(self) -> None:
        self._request_close(False)
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait()
        self._finish_close()

    def _request_close(self, accepted: bool) -> None:
        if self._close_requested:
            return
        self._close_requested = True
        self._close_result = bool(accepted)
        self._restart_after_cancel = False
        self._stop_playback()
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop()
            self.view_model.set_page(
                keepEnabled=False, rejectEnabled=False, progressText="Canceling comparison..."
            )
            return
        self._finish_close()

    def _finish_close(self) -> None:
        if not self._close_requested:
            return
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            self._player.close()
        except Exception:
            logger.debug("Failed to close preview player", exc_info=True)
        self._opened_device_key = None
        self._player_loaded_result = None
        self._audio_data = empty_f32()
        self._result = None
        self._decision = self._close_result
        self._close_requested = False
        SceneDialog.done(self, int(DialogCode.Accepted if self._close_result else DialogCode.Rejected))

    def closeEvent(self, event) -> None:
        if session_is_ending():
            # A veto here would stop Windows from signing out: stop playback and the render, close.
            self._wait_for_worker()
            event.accept()
            return
        self._request_close(False)
        event.ignore()

    def accept(self) -> None:
        self._request_close(True)

    def reject(self) -> None:
        self._request_close(False)

    @property
    def decision(self) -> bool | None:
        return self._decision

    @property
    def load_error(self) -> str | None:
        """Why the scene did not load, or None; a dialog that did not load decides nothing."""
        return self._load_error


class RawProcessedDialog(ListeningComparisonDialog):
    """Play one capture raw or through the current settings; nothing to decide."""

    _CLIPS = (("original", "Raw"), ("current", "Processed"))
    _TITLE = "Test my sound"
    _CONTENT_NAME = "Test my sound content"

    def __init__(
        self,
        parent=None,
        *,
        audio_data: FloatInput,
        sample_rate: int,
        settings: Mapping[str, Any],
        chain_settings: Mapping[str, Any] | None = None,
        playback_device: DeviceInfo | Any | None = None,
        playback_device_key: str | None = None,
    ) -> None:
        # shortcut: the shared worker renders the same settings twice (current
        # and proposed), add a single-render path to render_comparison if a
        # five-second clip ever takes noticeably long.
        super().__init__(
            parent,
            audio_data=audio_data,
            sample_rate=sample_rate,
            current_settings=settings,
            proposed_settings=settings,
            current_chain_settings=chain_settings,
            proposed_chain_settings=chain_settings,
            playback_device=playback_device,
            playback_device_key=playback_device_key,
        )

    def _setup_ui(self) -> str | None:
        reason = super()._setup_ui()
        self.view_model.set_page(
            pageName="Test my sound page",
            title="Test my sound",
            scope="This is one recording of your microphone. Raw is what the "
            "microphone picked up. Processed is the same recording with your "
            "current settings.",
            scopeWarning="Preparing the processed clip.",
            keepShown=False,
            rejectText="Close",
            rejectName="Close test my sound",
        )
        return reason

    def _play_clip(self, key: str, *, start_sample: int = 0) -> None:
        # The playing clip's button reads Stop, so pressing it again stops.
        if key == self._playing_clip_key:
            self._stop_playback()
            return
        super()._play_clip(key, start_sample=start_sample)

    def _update_playback_buttons(self) -> None:
        super()._update_playback_buttons()
        self._show_playing_clip()

    def _stop_playback(self) -> None:
        super()._stop_playback()
        self._show_playing_clip()

    def _show_playing_clip(self) -> None:
        playing = self._playing_clip_key
        for key, label in self._CLIPS:
            self.view_model.set_play_label(key, f"Stop {label}" if key == playing else f"Play {label}")
        names = dict(self._CLIPS)
        if playing in names:
            self.view_model.set_status(f"Playing: {names[playing]}", "info")
        elif self.view_model.status_text.startswith("Playing: "):
            self.view_model.set_status("Playback stopped.")

    def _on_render_ready(self, result: ComparisonRenderResult) -> None:
        super()._on_render_ready(result)
        if self._result is not result:
            return
        stages = ", ".join(result.current.rendered_stages) or "none"
        self.view_model.set_page(
            progressText="Ready to play",
            scopeWarning=f"Stages applied to the processed clip: {stages}.",
        )
        self.view_model.set_status(
            "Play each clip to hear the difference. You can switch while one is playing.", "ok"
        )

    def _on_render_failed(self, error: str) -> None:
        super()._on_render_failed(error)
        if self._close_requested:
            return
        self.view_model.set_page(progressText="Processing failed")
        self.view_model.set_status(f"Could not process the recording: {error}")


TEST_CAPTURE_SECONDS = 5.0
_TEST_MY_SOUND_REASON = "test_my_sound"


def _show_recording_progress(dialog: SceneDialog) -> RecordingProgressView:
    """Give the recording window its scene; raise when the scene does not load."""
    view = RecordingProgressView(
        prompt=f"Recording. Speak normally for {TEST_CAPTURE_SECONDS:.0f} seconds.",
        cancel=dialog.reject,
        parent=dialog,
    )
    reason = load_scene(
        dialog,
        QML_DIR / "RecordingProgress.qml",
        quick_theme(),
        {"vm": view},
        name="Test my sound recording",
    )
    if reason is not None:
        raise RuntimeError(f"The recording window could not open: {reason}")
    dialog.setMinimumSize(dialog.initialSize())
    return view


def _record_test_clip(window: Any, lease: AudioLease) -> FloatBuffer | None:
    """Record one raw clip behind a modal progress dialog; None when canceled."""
    session = CaptureSession(window.processor, lease)
    session.start(TEST_CAPTURE_SECONDS, before_cleanup=True)

    dialog = SceneDialog(window, "Test my sound")
    failures: list[str] = []
    timer = QTimer(dialog)
    timer.setInterval(50)
    try:
        view = _show_recording_progress(dialog)

        def poll() -> None:
            try:
                progress = float(window.processor.recording_progress())
                failure = session.failure_reason(progress)
                if failure is not None:
                    raise RuntimeError(failure)
                view.set_progress(int(progress * 100))
                if progress >= 1.0 or window.processor.is_recording_complete():
                    timer.stop()
                    dialog.accept()
            except Exception as exc:
                timer.stop()
                failures.append(str(exc))
                dialog.reject()

        timer.timeout.connect(poll)
        timer.start()
        accepted = dialog.exec() == int(DialogCode.Accepted)
        if failures:
            raise RuntimeError(failures[0])
        if not accepted:
            return None
        audio = session.stop_recording()
        return as_f32_array(audio)
    finally:
        timer.stop()
        session.cleanup()
        dialog.deleteLater()


def open_test_my_sound(window: Any) -> None:
    """Record a short clip, then let the user play it raw and processed."""

    def fail(message: str) -> None:
        dialogs.warning(window, "Test my sound", message)

    processor = getattr(window, "processor", None)
    if processor is None:
        fail("Audio processing is not available.")
        return
    selected = selected_device_identities(window)
    if selected[0] is None:
        fail("No microphone is selected. Choose an input device, then try again.")
        return

    try:
        lease = window.engine_session.borrow(_TEST_MY_SOUND_REASON)
    except RouteMismatch:
        fail(
            "Processing is running on different devices than the ones "
            "selected. Stop and start processing, then try again."
        )
        return
    except AudioUnavailable as exc:
        fail(
            unavailable_text(
                exc,
                "Could not start the microphone.",
                "Check that your devices are connected and not in use by another app.",
            )
        )
        return

    try:
        try:
            audio = _record_test_clip(window, lease)
            sample_rate = processor_sample_rate(window)
        finally:
            report = lease.release()
        if report.error is not None:
            raise report.error
    except Exception as exc:
        fail(f"Recording did not work.\n\n{exc}")
        return
    if audio is None:
        return
    if len(audio) == 0:
        fail("The recording was empty. Check the microphone and try again.")
        return

    try:
        dialog = RawProcessedDialog(
            window,
            audio_data=audio,
            sample_rate=sample_rate,
            settings=window.eq_state.get_settings(),
            chain_settings=chain_settings(
                window, full_chain=True, input_pre_filtered=False
            ),
        )
    except Exception as exc:
        fail(f"Could not prepare the processed clip.\n\n{exc}")
        return
    # Keep the preview out of the live output while it plays near the microphone.
    window.engine_session.hold_mute(_TEST_MY_SOUND_REASON, True)
    try:
        dialog.exec()
    finally:
        window.engine_session.hold_mute(_TEST_MY_SOUND_REASON, False)
        dialog.deleteLater()


__all__ = [
    "ListeningComparisonDialog",
    "ListeningComparisonWorker",
    "RawProcessedDialog",
    "open_test_my_sound",
]

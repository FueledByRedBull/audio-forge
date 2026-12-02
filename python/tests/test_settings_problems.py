"""Settings that did not save, and startup problems, stay on the warning banner until resolved."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PySide6.QtCore import Qt

from mic_eq.config import AppConfig, BUILTIN_PRESETS, DeviceIdentity
from mic_eq.ui import main_window
from mic_eq.ui.main_window import MainWindow
from mic_eq.ui.processing_configuration import PresetOrigin


def _load_builtin(window: MainWindow, key: str) -> bool:
    return window._report_load(window.configuration.load(BUILTIN_PRESETS[key], PresetOrigin(key=key), remember=True))


def _banner(window: Any):
    return window.shell_texts["config_warning_banner"]


def _device(name: str, endpoint_id: str, direction: str, *, default: bool = True):
    return SimpleNamespace(
        name=name, is_default=default, endpoint_id=endpoint_id, host_api="WASAPI",
        sample_rate=48_000, channels=2, name_ordinal=0, direction=direction,
    )


@pytest.fixture
def start_window(qapp, monkeypatch):
    """Builds a window from a config; the windows are closed at the end of the test."""
    windows: list[MainWindow] = []

    def build(config: AppConfig, *, inputs=(), outputs=(), saves=None) -> MainWindow:
        """``saves`` collects ``last_preset`` as it is at each save of the config."""
        monkeypatch.setattr(main_window, "load_config", lambda: config)
        monkeypatch.setattr(
            main_window,
            "save_config",
            lambda saved: (saves.append(saved.last_preset) if saves is not None else None) or True,
        )
        monkeypatch.setattr(main_window, "list_presets", lambda: [])
        monkeypatch.setattr(main_window, "list_input_devices", lambda: list(inputs))
        monkeypatch.setattr(main_window, "list_output_devices", lambda: list(outputs))
        window = MainWindow()
        windows.append(window)
        return window

    yield build
    for window in windows:
        window.close()
        window.deleteLater()
    qapp.processEvents()


def test_a_failed_save_stays_on_the_banner_until_a_save_works(isolated_main_window, monkeypatch):
    window: Any = isolated_main_window
    saves = {"works": False}
    monkeypatch.setattr(main_window, "save_config", lambda _config: saves["works"])
    assert not _banner(window).shown

    window._on_user_mute_toggled(True)
    window.status_message.showMessage("Output unmuted", 1)  # the strip moves on; the banner does not

    assert _banner(window).shown and "could not be saved" in _banner(window).text
    assert window._save_config_safely() is False and _banner(window).shown

    saves["works"] = True
    assert window._save_config_safely() is True
    assert not _banner(window).shown and _banner(window).text == ""


def test_a_save_that_raises_is_reported_the_same_way(isolated_main_window, monkeypatch):
    window: Any = isolated_main_window

    def locked(_config):
        raise PermissionError("config.json is locked")

    monkeypatch.setattr(main_window, "save_config", locked)

    assert window._save_config_safely() is False
    assert _banner(window).shown and "could not be saved" in _banner(window).text
    monkeypatch.setattr(main_window, "save_config", lambda _config: True)  # closing saves too


def test_a_save_problem_is_added_to_the_load_warning_and_leaves_it_when_resolved(
    start_window, monkeypatch
):
    config = AppConfig()
    config.load_warning = "AudioForge found an invalid config.json."
    window = start_window(config)
    assert _banner(window).text == "AudioForge found an invalid config.json."

    monkeypatch.setattr(main_window, "save_config", lambda _config: False)
    window._save_config_safely()
    assert _banner(window).text.startswith("AudioForge found an invalid config.json.\n")
    assert "could not be saved" in _banner(window).text

    monkeypatch.setattr(main_window, "save_config", lambda _config: True)
    window._save_config_safely()
    assert _banner(window).text == "AudioForge found an invalid config.json." and _banner(window).shown


def test_a_missing_last_preset_stays_on_the_banner_until_a_preset_is_saved(start_window, qapp):
    window = start_window(AppConfig(last_preset="builtin:no_such_preset"))
    qapp.processEvents()
    window.status_message.showMessage("Ready")  # the strip has moved on

    assert _banner(window).shown and "no_such_preset" in _banner(window).text

    key = next(iter(BUILTIN_PRESETS))
    assert _load_builtin(window, key)  # another preset is no fix
    assert _banner(window).shown and "no_such_preset" in _banner(window).text

    assert window._save_preset_file(window.configuration.current) is not None
    assert not _banner(window).shown


def test_a_missing_last_preset_is_resolved_when_that_preset_loads(start_window, monkeypatch):
    window = start_window(AppConfig(last_preset="builtin:ghost"))
    assert _banner(window).shown

    monkeypatch.setitem(BUILTIN_PRESETS, "ghost", next(iter(BUILTIN_PRESETS.values())))
    assert _load_builtin(window, "ghost")

    assert not _banner(window).shown


def test_the_startup_preset_problem_outlasts_other_and_automatic_loads(start_window, monkeypatch):
    window = start_window(AppConfig(startup_preset="builtin:ghost"))
    assert _banner(window).shown and "ghost" in _banner(window).text
    key = next(iter(BUILTIN_PRESETS))

    assert _load_builtin(window, key)
    # A route-bound preset, loaded by itself.
    assert window._report_load(window.configuration.load_id(f"builtin:{key}", remember=False))
    assert _banner(window).shown and "ghost" in _banner(window).text

    monkeypatch.setitem(BUILTIN_PRESETS, "ghost", BUILTIN_PRESETS[key])
    assert _load_builtin(window, "ghost")
    assert not _banner(window).shown


def test_choosing_another_startup_preset_resolves_its_problem(start_window):
    window = start_window(AppConfig(startup_preset="builtin:ghost"))
    assert _banner(window).shown

    window._set_startup_preset("")

    assert not _banner(window).shown


def test_a_saved_device_that_is_unplugged_stays_on_the_banner_until_it_is_back(
    start_window, monkeypatch
):
    mic = DeviceIdentity(name="USB Mic", endpoint_id="usb-mic", direction="input", host_api="WASAPI")
    config = AppConfig(last_input_device="USB Mic", last_input_device_identity=mic)
    window = start_window(
        config,
        inputs=[_device("Built-in Mic", "builtin", "input")],
        outputs=[_device("Speakers", "spk", "output")],
    )
    window.status_message.showMessage("Ready")

    assert _banner(window).shown and "USB Mic" in _banner(window).text

    monkeypatch.setattr(
        main_window, "list_input_devices",
        lambda: [_device("Built-in Mic", "builtin", "input", default=False),
                 _device("USB Mic", "usb-mic", "input")],
    )
    window._refresh_devices()
    assert window.input_choice.currentData().endpoint_id == "usb-mic"
    assert not _banner(window).shown


def test_choosing_a_replacement_destination_clears_its_banner_line(start_window):
    cable = DeviceIdentity(name="Virtual Cable", endpoint_id="cable", direction="output", host_api="WASAPI")
    config = AppConfig(last_output_device="Virtual Cable", last_output_device_identity=cable)
    window = start_window(
        config,
        inputs=[_device("Mic", "mic", "input")],
        outputs=[_device("Speakers", "spk", "output")],
    )
    assert _banner(window).shown and "Virtual Cable" in _banner(window).text

    window.output_choice.setCurrentIndex(0)

    assert not _banner(window).shown


def _write_old_preset(folder, filename, *, name="Old Warm", stamp="1.11.0"):
    import json

    from mic_eq.config import Preset

    payload = Preset(name=name).to_dict()
    payload["version"] = stamp
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_startup_preset_refused_for_age_shows_the_resave_advice(start_window):
    from mic_eq.config import get_presets_dir

    _write_old_preset(get_presets_dir(), "old.json")
    window = start_window(AppConfig(startup_preset="custom-file:old.json"))

    assert "AudioForge 1.23.0" in _banner(window).text
    assert "save it again" in _banner(window).text
    assert "could not be loaded" not in _banner(window).text
    assert window.config.startup_preset == "custom-file:old.json"


def test_a_startup_preset_that_is_invalid_for_another_reason_keeps_the_generic_message(
    start_window,
):
    from mic_eq.config import get_presets_dir

    (get_presets_dir() / "bad.json").write_text("{not json", encoding="utf-8")
    window = start_window(AppConfig(startup_preset="custom-file:bad.json"))

    assert "could not be loaded" in _banner(window).text
    assert "1.23.0" not in _banner(window).text


def test_a_last_used_preset_refused_for_age_keeps_its_reference_and_shows_why(start_window):
    from mic_eq.config import get_presets_dir

    path = _write_old_preset(get_presets_dir(), "old.json")
    saves: list[str] = []
    window = start_window(AppConfig(last_preset=str(path)), saves=saves)

    assert "" not in saves
    assert window.config.last_preset == str(path)
    assert "AudioForge 1.23.0" in _banner(window).text
    assert "save it again" in _banner(window).text


def test_a_route_bound_preset_refused_for_age_shows_why_instead_of_unavailable(
    start_window, monkeypatch
):
    from mic_eq.config import DevicePresetBinding, get_presets_dir

    _write_old_preset(get_presets_dir(), "old.json")
    window = start_window(AppConfig())
    monkeypatch.setattr(window, "_current_device_route_key", lambda: "route")
    window.config.device_preset_bindings["route"] = DevicePresetBinding("custom-file:old.json")

    assert window._apply_bound_preset_for_current_route() is False

    message = str(window.status_message.text)
    assert "AudioForge 1.23.0" in message and "unavailable" not in message


def test_a_route_bound_preset_missing_for_another_reason_stays_unavailable(
    start_window, monkeypatch
):
    from mic_eq.config import DevicePresetBinding

    window = start_window(AppConfig())
    monkeypatch.setattr(window, "_current_device_route_key", lambda: "route")
    window.config.device_preset_bindings["route"] = DevicePresetBinding("custom-file:gone.json")

    assert window._apply_bound_preset_for_current_route() is False

    assert "unavailable" in str(window.status_message.text)


def _open_presets_menu(window: Any) -> None:
    menu = window._refused_presets_action.associatedObjects()[0]
    menu.aboutToShow.emit()


@pytest.fixture
def shown_boxes(monkeypatch):
    """The message boxes the window would have opened, as (text, format)."""
    boxes: list[tuple[str, Qt.TextFormat]] = []
    monkeypatch.setattr(
        main_window.dialogs.MessageDialog,
        "exec",
        lambda box: boxes.append(
            (box.text, Qt.TextFormat.RichText if box.rich else Qt.TextFormat.PlainText)
        ) or box.result(),
    )
    return boxes


def test_presets_refused_for_age_do_not_raise_a_notice_at_startup(start_window):
    from mic_eq.config import get_preset_imports_dir, get_presets_dir

    _write_old_preset(get_presets_dir(), "old.json")
    _write_old_preset(get_preset_imports_dir(), "older.json", name="Older", stamp="1.10.0")
    window = start_window(AppConfig())

    assert "older AudioForge" not in _banner(window).text
    assert "can't be opened" not in _banner(window).text


def test_the_presets_menu_counts_and_lists_the_presets_refused_for_age(start_window, shown_boxes):
    from mic_eq.config import get_preset_imports_dir, get_presets_dir

    _write_old_preset(get_presets_dir(), "old.json")
    _write_old_preset(get_preset_imports_dir(), "older.json", name="<b>Older</b>", stamp="1.10.0")
    (get_presets_dir() / "garbage.json").write_text("{not json", encoding="utf-8")
    window: Any = start_window(AppConfig())
    _open_presets_menu(window)

    action = window._refused_presets_action
    assert action.isVisible()
    assert action.text() == "Presets That &Can't Be Opened (2)..."
    action.trigger()
    [(text, text_format)] = shown_boxes
    assert text.split("\n\n")[1].splitlines() == ["Old Warm", "<b>Older</b>"]
    assert "AudioForge 1.23.0" in text
    assert text_format == Qt.TextFormat.PlainText


def test_the_presets_menu_entry_follows_the_folder_and_hides_without_refused_presets(start_window):
    from mic_eq.config import get_presets_dir

    (get_presets_dir() / "garbage.json").write_text("{not json", encoding="utf-8")
    window: Any = start_window(AppConfig())
    _open_presets_menu(window)
    assert not window._refused_presets_action.isVisible()

    old = _write_old_preset(get_presets_dir(), "old.json")
    _open_presets_menu(window)
    assert window._refused_presets_action.isVisible()
    assert window._refused_presets_action.text() == "Presets That &Can't Be Opened (1)..."

    old.unlink()
    _open_presets_menu(window)
    assert not window._refused_presets_action.isVisible()


def test_a_long_list_of_refused_presets_is_cut_with_a_count(start_window, shown_boxes):
    from mic_eq.config import get_presets_dir

    for index in range(main_window.MAX_LISTED_REFUSED_PRESETS + 3):
        _write_old_preset(get_presets_dir(), f"old{index:02}.json", name=f"Old {index:02}")
    window: Any = start_window(AppConfig())
    _open_presets_menu(window)
    window._refused_presets_action.trigger()

    listed = shown_boxes[0][0].split("\n\n")[1].splitlines()
    assert len(listed) == main_window.MAX_LISTED_REFUSED_PRESETS + 1
    assert listed[0] == "Old 00"
    assert listed[-1] == "and 3 more"


def test_no_box_opens_when_the_refused_presets_are_gone(start_window, shown_boxes):
    window: Any = start_window(AppConfig())

    window._show_refused_presets()

    assert shown_boxes == []


def test_a_route_preset_the_engine_refused_does_not_borrow_an_old_files_advice(
    start_window, monkeypatch
):
    from mic_eq.config import DevicePresetBinding, Preset, get_presets_dir

    good = get_presets_dir() / "warm.json"
    good.write_text(__import__("json").dumps(Preset(name="Warm").to_dict()), encoding="utf-8")
    _write_old_preset(get_presets_dir(), "old-warm.json", name="Warm")
    window = start_window(AppConfig())
    monkeypatch.setattr(main_window, "list_presets", lambda: [("Warm", good)])
    monkeypatch.setattr(main_window.dialogs, "critical", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(window, "_current_device_route_key", lambda: "route")
    window.config.device_preset_bindings["route"] = DevicePresetBinding("custom:Warm")

    def refuse(_preset):
        raise RuntimeError("the engine refused the preset")

    monkeypatch.setattr(window.configuration, "apply", refuse)

    assert window._apply_bound_preset_for_current_route() is False

    message = str(window.status_message.text)
    assert "unavailable" in message and "1.23.0" not in message

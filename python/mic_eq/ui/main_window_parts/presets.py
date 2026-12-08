"""Presets: saving and loading them, the startup and per-route choices, and undo/redo."""
# The methods annotate ``self`` as the window that inherits them, which is not a supertype of the mixin.
# pyright: reportGeneralTypeIssues=false

import json
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QUrl
from PySide6.QtGui import QAction, QDesktopServices

from ...config import (
    BUILTIN_PRESETS,
    LAST_CONVERTING_VERSION,
    PRESET_FORMAT_VERSION,
    DevicePresetBinding,
    Preset,
    PresetValidationError,
    find_presets_refused_for_age,
    get_presets_dir,
    import_preset,
    list_presets,
    load_preset,
    save_preset,
)
from .. import dialogs
from ..processing_configuration import (
    CONFIGURATION_MUTE,
    LoadOutcome,
    LoadStatus,
    PresetOrigin,
)
from ..startup_presets import (
    STARTUP_CUSTOM_FILE_PREFIX,
    STARTUP_CUSTOM_PREFIX,
    refusal_reason_for_preset_id,
    route_preset_selection as _route_custom_preset_selection,
    startup_custom_file_id as _startup_custom_file_id,
    startup_preset_display_name as _startup_preset_display_name,
    startup_preset_selection as _startup_preset_selection,
)
from .shared import MAX_LISTED_REFUSED_PRESETS, logger

if TYPE_CHECKING:
    from ..main_window import MainWindow


class _WindowPresetLibrary:
    """The presets on disk and the built-in ones, as the processing configuration reads them."""

    def builtin(self, key: str) -> Preset | None:
        return BUILTIN_PRESETS.get(key)

    def custom(self) -> list[tuple[str, Path]]:
        return list_presets()

    def read(self, path: Path) -> Preset:
        return load_preset(path)

    def exists(self, path: Path) -> bool:
        return path.exists()


class PresetsMixin:
    """The Presets menu's commands, the startup and route preset menus, and the edit history."""

    def _set_startup_preset(self: "MainWindow", preset_id: str):
        """Set the startup preset and update checked states.

        Args:
            preset_id: Stable preset ID to load on startup (empty string = Last Used)
        """
        previous = self.config.startup_preset
        self.config.startup_preset = preset_id

        saved = self._save_config_safely()
        if not saved:
            self.config.startup_preset = previous
            self.status_message.showMessage(
                "Startup preset could not be saved; previous selection kept", 6000
            )
            self._update_startup_preset_menu(previous)
            return
        self._set_problem("startup_preset", None)

        if preset_id:
            _normalized_id, custom_preset = _startup_preset_selection(
                preset_id, list_presets()
            )
            preset_name = (
                custom_preset[0]
                if custom_preset is not None
                else _startup_preset_display_name(preset_id)
            )
            message = f"Startup preset set to {preset_name}"
        else:
            message = "Startup preset set to Last Used"
        self.status_message.showMessage(message, 5000)

        self._update_startup_preset_menu(preset_id)

    def _update_startup_preset_menu(self: "MainWindow", preset_id: str | None = None) -> None:
        selected_id = (
            self.config.startup_preset if preset_id is None else preset_id
        )
        for action in self._startup_preset_menu.actions():
            if action.isCheckable():
                action.setChecked(str(action.data() or "") == selected_id)

    def _refresh_startup_preset_menu(self: "MainWindow") -> None:
        custom_presets = list_presets()
        for action in self._startup_custom_actions:
            self._startup_preset_menu.removeAction(action)
            action.deleteLater()
        self._startup_custom_actions.clear()

        startup_preset_id, _custom_preset = _startup_preset_selection(
            self.config.startup_preset, custom_presets
        )
        for name, filepath in custom_presets:
            action = QAction(name, self)
            action.setCheckable(True)
            preset_id = _startup_custom_file_id(filepath.name)
            action.setData(preset_id)
            action.triggered.connect(
                lambda _checked, item_id=preset_id: self._set_startup_preset(item_id)
            )
            self._startup_preset_menu.addAction(action)
            self._startup_custom_actions.append(action)

        self._update_startup_preset_menu(startup_preset_id)

    def _on_auto_apply_device_presets_toggled(self: "MainWindow", checked: bool) -> None:
        self.config.auto_apply_device_presets = bool(checked)
        saved = self._save_config_safely()
        if checked:
            self._apply_bound_preset_for_current_route()
        if not saved:
            state = "enabled" if checked else "disabled"
            self.status_message.showMessage(
                f"Automatic route presets {state} for this session, "
                "but the preference could not be saved",
                6000,
            )

    def _bind_current_route_preset(self: "MainWindow", preset_id: str) -> None:
        route_key = self._current_device_route_key()
        if route_key is None:
            self.status_message.showMessage(
                "Connect and select both route devices before binding a preset", 5000
            )
            return
        previous = self.config.device_preset_bindings.get(route_key)
        self.config.device_preset_bindings[route_key] = DevicePresetBinding(
            preset_id=preset_id,
            provenance="explicit_user",
        )
        if not self._save_config_safely():
            if previous is None:
                self.config.device_preset_bindings.pop(route_key, None)
            else:
                self.config.device_preset_bindings[route_key] = previous
            self._update_device_preset_menu()
            self.status_message.showMessage(
                "Preset binding could not be saved; previous binding kept",
                6000,
            )
            return
        self._update_device_preset_menu()
        _normalized_id, custom_preset = _startup_preset_selection(
            preset_id, list_presets()
        )
        preset_name = (
            custom_preset[0]
            if custom_preset is not None
            else _startup_preset_display_name(preset_id)
        )
        self.status_message.showMessage(
            f"Bound {preset_name} to this device route",
            5000,
        )

    def _clear_current_route_preset(self: "MainWindow") -> None:
        route_key = self._current_device_route_key()
        if route_key is None:
            return
        removed = self.config.device_preset_bindings.pop(route_key, None)
        if removed is not None:
            if not self._save_config_safely():
                self.config.device_preset_bindings[route_key] = removed
                self._update_device_preset_menu()
                self.status_message.showMessage(
                    "Preset binding could not be cleared because the change could not be saved",
                    6000,
                )
                return
        self._update_device_preset_menu()
        self.status_message.showMessage("Cleared the preset binding for this route", 4000)

    def _refresh_device_preset_menu(self: "MainWindow") -> None:
        custom_presets = list_presets()
        for action in self._device_custom_actions:
            self._device_preset_menu.removeAction(action)
            action.deleteLater()
            self._device_preset_actions.pop(str(action.data() or ""), None)
        self._device_custom_actions.clear()
        if self._device_custom_separator is not None:
            self._device_preset_menu.removeAction(self._device_custom_separator)
            self._device_custom_separator.deleteLater()
            self._device_custom_separator = None

        if custom_presets:
            self._device_custom_separator = self._device_preset_menu.addSeparator()
        for name, filepath in custom_presets:
            preset_id = _startup_custom_file_id(filepath.name)
            action = QAction(name, self)
            action.setCheckable(True)
            action.setData(preset_id)
            action.triggered.connect(
                lambda _checked, item_id=preset_id: self._bind_current_route_preset(
                    item_id
                )
            )
            self._device_preset_menu.addAction(action)
            self._device_custom_actions.append(action)
            self._device_preset_actions[preset_id] = action

        self._update_device_preset_menu()

    def _update_device_preset_menu(self: "MainWindow") -> None:
        route_key = self._current_device_route_key()
        binding = (
            self.config.device_preset_bindings.get(route_key)
            if route_key is not None
            else None
        )
        selected_id = binding.preset_id if binding is not None else ""
        if selected_id.startswith(
            (STARTUP_CUSTOM_PREFIX, STARTUP_CUSTOM_FILE_PREFIX)
        ):
            selection = _route_custom_preset_selection(selected_id, list_presets())
            selected_id = selection[0] if selection is not None else ""
        self._clear_route_preset_action.setChecked(binding is None)
        self._clear_route_preset_action.setEnabled(route_key is not None)
        for preset_id, action in self._device_preset_actions.items():
            action.setChecked(preset_id == selected_id)
            action.setEnabled(route_key is not None)

    @staticmethod
    def _age_refusal(preset_id: str, status: LoadStatus) -> str | None:
        """Why a preset that was not found was refused for its age, if it was."""
        if status is not LoadStatus.MISSING:
            return None
        return refusal_reason_for_preset_id(preset_id, find_presets_refused_for_age())

    def _apply_bound_preset_for_current_route(self: "MainWindow") -> bool:
        if not self.config.auto_apply_device_presets:
            return False
        route_key = self._current_device_route_key()
        if route_key is None:
            return False
        binding = self.config.device_preset_bindings.get(route_key)
        if binding is None:
            return False
        outcome = self.configuration.load_id(binding.preset_id, remember=False)
        if outcome.read_failed:
            logger.warning("Failed to apply route preset", exc_info=outcome.error)
        loaded = self._report_load(outcome)
        if outcome.status is LoadStatus.CANCELLED:
            return False
        if loaded:
            selection = _route_custom_preset_selection(
                binding.preset_id, list_presets()
            )
            preset_name = (
                selection[1][0]
                if selection is not None
                else _startup_preset_display_name(binding.preset_id)
            )
            if selection is not None and selection[0] != binding.preset_id:
                self.config.device_preset_bindings[route_key] = DevicePresetBinding(
                    preset_id=selection[0], provenance=binding.provenance
                )
                if not self._save_config_safely():
                    self.config.device_preset_bindings[route_key] = binding
            self.status_message.showMessage(
                f"Route preset: {preset_name}",
                5000,
            )
        else:
            refusal = self._age_refusal(binding.preset_id, outcome.status)
            self.status_message.showMessage(
                f"The preset bound to this route was not opened; existing settings were kept. {refusal}"
                if refusal
                else "The preset bound to this route is unavailable; existing settings were kept",
                6000,
            )
        return loaded

    def _refresh_refused_presets_action(self: "MainWindow") -> None:
        """Count the presets in a format too old to open; the entry hides when there are none."""
        count = len(find_presets_refused_for_age())
        self._refused_presets_action.setText(f"Presets That &Can't Be Opened ({count})...")
        self._refused_presets_action.setVisible(count > 0)

    def _show_refused_presets(self: "MainWindow") -> None:
        refused = find_presets_refused_for_age()
        if not refused:
            return
        shown = [item.name for item in refused[:MAX_LISTED_REFUSED_PRESETS]]
        if len(refused) > len(shown):
            shown.append(f"and {len(refused) - len(shown)} more")
        # Names come from files; a message is plain text, so any markup in them stays inert.
        dialogs.information(
            self,
            "Presets That Can't Be Opened",
            "These presets are in a format this version no longer converts. "
            f"To keep one, open it in AudioForge {LAST_CONVERTING_VERSION} and save it "
            "again.\n\n" + "\n".join(shown),
        )

    def _update_history_actions(self: "MainWindow") -> None:
        history = self.configuration.history
        undo_label = history.undo_label
        redo_label = history.redo_label
        if self._undo_action is not None:
            self._undo_action.setEnabled(history.can_undo)
            self._undo_action.setText(f"&Undo {undo_label}" if undo_label else "&Undo")
        if self._redo_action is not None:
            self._redo_action.setEnabled(history.can_redo)
            self._redo_action.setText(f"&Redo {redo_label}" if redo_label else "&Redo")
        self.redo_button_action.setEnabled(history.can_redo)
        if self._undo_auto_eq_button_action is not None:
            self._undo_auto_eq_button_action.setEnabled(history.can_undo)
            self._undo_auto_eq_button_action.setToolTip(
                f"Undo {undo_label} (Ctrl+Z)"
                if undo_label
                else "No processing-configuration edit to undo"
            )
        self.history_chip.refresh()

    def undo_configuration(self: "MainWindow") -> None:
        """Undo one validated processing-configuration snapshot."""
        try:
            undone_label = self.configuration.undo()
        except Exception as error:
            logger.warning("Configuration undo failed", exc_info=True)
            dialogs.warning(
                self,
                "Undo Failed",
                f"The previous configuration could not be restored:\n{error}",
            )
            return
        if undone_label is None:
            self.status_message.showMessage("No configuration change to undo", 3000)
        else:
            self.status_message.showMessage(f"Undid: {undone_label}", 3000)
        self._update_history_actions()

    def redo_configuration(self: "MainWindow") -> None:
        """Redo one validated processing-configuration snapshot."""
        try:
            redone_label = self.configuration.redo()
        except Exception as error:
            logger.warning("Configuration redo failed", exc_info=True)
            dialogs.warning(
                self,
                "Redo Failed",
                f"The next configuration could not be restored:\n{error}",
            )
            return
        if redone_label is None:
            self.status_message.showMessage("No configuration change to redo", 3000)
        else:
            self.status_message.showMessage(f"Redid: {redone_label}", 3000)
        self._update_history_actions()

    def _prompt_save_current_preset(
        self: "MainWindow",
        *,
        title: str,
        question: str,
        preset_name: str,
        description: str,
    ) -> None:
        if dialogs.question(self, title, question, default="Yes") != "Yes":
            return

        preset = self._get_saveable_preset()
        if preset is None:
            return
        preset.name = preset_name
        preset.description = description
        preset.version = PRESET_FORMAT_VERSION
        self._save_preset_file(preset)

    def _get_saveable_preset(self: "MainWindow") -> Preset | None:
        """Save accepted sound, never an interactive write still awaiting the DSP."""
        try:
            self.configuration.flush_writes()
        except RuntimeError:
            return None
        if self._configuration_host.mute_held(CONFIGURATION_MUTE):
            self.status_message.showMessage("Restore a complete configuration before saving", 7000)
            return None
        return self.configuration.current

    def _save_preset_file(self: "MainWindow", preset: Preset, *, filepath: Path | None = None) -> Path | None:
        try:
            try:
                filepath = save_preset(preset, filepath=filepath, overwrite=filepath is not None)
            except FileExistsError:
                confirm_reply = dialogs.question(
                    self,
                    "Overwrite Preset?",
                    f"A preset file for '{preset.name}' already exists. Overwrite?",
                    default="No",
                )
                if confirm_reply != "Yes":
                    return None
                filepath = save_preset(preset, overwrite=True)

            persisted = self.configuration.mark_saved(preset, filepath)
            self._set_problem("last_preset", None)
            message = f"Preset saved: {filepath.name}"
            if self._processing_mode() == "raw":
                message += "; Raw Monitor is session-only and was not stored in the preset"
            if not persisted:
                message += "; could not remember it for the next launch"
            self.status_message.showMessage(message, 6000 if not persisted else 3000)
            return filepath
        except (IOError, OSError, TypeError, ValueError) as exc:
            logger.warning("Preset save failed", exc_info=True)
            dialogs.critical(
                self,
                "Error",
                f"Failed to save preset:\n{exc}\n\n"
                "Check you have write permission to the presets folder.",
            )
            return None

    def _report_load(self: "MainWindow", outcome: LoadOutcome) -> bool:
        """Tell the user how a preset load went; True when it loaded."""
        configuration = self.configuration
        if outcome.status is LoadStatus.NOT_APPLIED and not outcome.read_failed:
            if configuration.history_started and self.__dict__.get("_login_startup_deadline") is None:
                dialogs.critical(self, "Preset Not Applied", str(outcome.error))
            else:
                self.config.load_warning = "\n".join(filter(None, (
                    self.config.load_warning, f"Could not restore preset: {outcome.error}"
                )))
        if not outcome.loaded or outcome.preset is None:
            return False
        preset, origin = outcome.preset, outcome.origin
        if configuration.history_started and not configuration.replaying:
            loaded = {origin.builtin_id} if origin.builtin_id is not None else set()
            if origin.path is not None:
                loaded |= {
                    str(origin.path),
                    _startup_custom_file_id(origin.path.name),
                    f"{STARTUP_CUSTOM_PREFIX}{preset.name}",
                }
            for key, failed_id in self.__dict__.get("_failed_presets", {}).items():
                if failed_id in loaded:
                    self._set_problem(key, None)
        message = f"Loaded preset: {preset.name}"
        if not outcome.remembered:
            message += "; applied for this session, but could not be remembered for the next launch"
        self.status_message.showMessage(message, 3000 if outcome.remembered else 6000)
        return True

    def _ask_to_save_sound_changes(self: "MainWindow") -> bool:
        """Ask before unsaved sound changes are replaced; True to go on."""
        question = "Save your sound changes before continuing?"
        if self._processing_mode() == "raw":
            question += "\nRaw Monitor is session-only and will not be restored from a preset."
        reply = dialogs.question(
            self, "Unsaved Sound Changes",
            question,
            ("Save", "Discard", "Cancel"),
            default="Save",
        )
        if reply == "Save":
            return self._save_preset()
        return reply == "Discard"

    def _save_preset(self: "MainWindow") -> bool:
        """Update an owned preset; imported and built-in sounds require Save As."""
        identity = self.configuration.identity
        path = identity.path
        if path is None or Path(path).resolve().parent != get_presets_dir().resolve():
            return self._save_preset_as()
        preset = self._get_saveable_preset()
        if preset is None:
            return False
        preset.name = identity.name
        preset.description = identity.description
        return self._save_preset_file(preset, filepath=Path(path)) is not None

    def _save_preset_as(self: "MainWindow") -> bool:
        identity = self.configuration.identity
        name = dialogs.get_text(self, "Save Preset As", "Preset name:", identity.name)
        if name is None or not name.strip():
            return False
        preset = self._get_saveable_preset()
        if preset is None:
            return False
        preset.name = name.strip()
        preset.description = identity.description
        return self._save_preset_file(preset) is not None

    def _load_preset(self: "MainWindow"):
        """Load a preset from file."""
        presets_dir = get_presets_dir()

        filepath = dialogs.open_file_name(
            self,
            "Load Preset",
            str(presets_dir),
            ["JSON Files (*.json)", "All Files (*.*)"],
        )

        if not filepath:
            return

        try:
            requested_path = Path(filepath)
            try:
                preset = load_preset(requested_path)
                preset_path = requested_path
            except PresetValidationError:
                preset, preset_path = import_preset(requested_path)
            self._report_load(self.configuration.load(preset, PresetOrigin(path=preset_path), remember=True))
        except PresetValidationError as e:
            # Actionable error for validation failures
            logger.warning("Preset validation failed", exc_info=True)
            dialogs.warning(
                self,
                "Invalid Preset",
                f"Could not load preset:\n\n{e}\n\n"
                "Please check the preset file and correct the invalid values.",
            )
        except json.JSONDecodeError as e:
            # Actionable error for malformed JSON
            logger.warning("Preset JSON decode failed", exc_info=True)
            dialogs.warning(
                self,
                "Invalid Preset File",
                f"The preset file is not valid JSON:\n\n"
                f"Error at line {e.lineno}: {e.msg}\n\n"
                "Please check the file format or try a different preset.",
            )
        except Exception as e:
            # Fallback for unexpected errors with actionable guidance
            logger.exception("Preset load failed")
            dialogs.critical(
                self,
                "Error Loading Preset",
                f"Failed to load preset:\n\n{type(e).__name__}: {e}\n\n"
                "If this problem persists, try:\n"
                "1. Check that the file exists and is readable\n"
                "2. Verify the file is a valid AudioForge preset\n"
                "3. Try loading a different preset",
            )

    def _open_presets_folder(self: "MainWindow"):
        """Open the presets folder in the file explorer."""
        presets_dir = get_presets_dir()
        if not presets_dir.is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(presets_dir))):
            dialogs.warning(
                self,
                "Presets Folder",
                f"Unable to open the presets folder. Check: {presets_dir}",
            )

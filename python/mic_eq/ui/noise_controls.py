"""QML presentation of shared noise suppression settings."""

from __future__ import annotations

import math
from collections.abc import Callable

from PySide6.QtCore import QObject, Property, Signal, Slot

from .control_specs import CONTROL_RANGES, control_spec
from .noise_suppression_state import NoiseSuppressionState

DEEPFILTER_MODELS = frozenset({"deepfilter", "deepfilter-ll"})


class NoiseControl(QObject):
    """Expose the toggle, model picker, strength, attenuation limit and latency to QML."""

    changed = Signal()

    def __init__(
        self, state: NoiseSuppressionState, key: str, parent: QObject,
        pick_model: Callable[[int], None] | None = None,
    ):
        super().__init__(parent)
        self._state, self._key, self._pick_model = state, key, pick_model
        atten_spec = control_spec("rnnoise", "attenuation_limit_db")
        self._atten_range = tuple(
            CONTROL_RANGES.get("rnnoise", {}).get("attenuation_limit_db", (6.0, 30.0))
        )
        self._name, self._tip = {
            "enabled": (
                "Enable noise suppression",
                "Enable or disable the selected suppression backend.",
            ),
            "model": (
                "Noise suppression backend",
                "Choose the suppression backend.\n"
                "RNNoise: low latency baseline.\n"
                "DeepFilterNet LL: low latency with stronger cleanup.\n"
                "DeepFilterNet: stronger cleanup at about 35 ms.",
            ),
            "strength": (
                "Noise suppression strength",
                "Processing strength for the selected backend (0% dry, 100% fully processed).",
            ),
            "attenuation_limit_db": (atten_spec.accessible_name, atten_spec.tooltip),
            "latency": ("", ""),
        }[key]
        state.changed.connect(self.changed)

    def _is_deepfilter_model(self) -> bool:
        return self._state.get_settings()["model"] in DEEPFILTER_MODELS

    name = Property(str, lambda self: self._name, constant=True)

    @Property(str, notify=changed)
    def toolTip(self) -> str:
        if self._key == "attenuation_limit_db" and not self._is_deepfilter_model():
            return "Available only when a DeepFilterNet model is selected (RNNoise has no attenuation limit)."
        return self._tip

    @Property(float, constant=True)
    def minimum(self) -> float:
        if self._key == "attenuation_limit_db":
            return float(self._atten_range[0])
        return 0.0

    @Property(float, constant=True)
    def maximum(self) -> float:
        if self._key == "strength":
            return 100.0
        if self._key == "attenuation_limit_db":
            return float(self._atten_range[1])
        return 1.0

    step = Property(
        float,
        lambda self: 1.0 if self._key in {"strength", "attenuation_limit_db"} else 0.0,
        constant=True,
    )

    @Property(bool, notify=changed)
    def enabled(self) -> bool:
        if self._key == "attenuation_limit_db":
            return self._is_deepfilter_model()
        return True

    shown = Property(bool, lambda self: True, constant=True)
    checked = Property(
        bool, lambda self: self._key == "enabled" and bool(self._state.get_settings()["enabled"]),
        notify=changed,
    )

    @Property(float, notify=changed)
    def value(self) -> float:
        if self._key == "strength":
            return float(round(float(self._state.get_settings()["strength"]) * 100))
        if self._key == "attenuation_limit_db":
            return float(round(float(self._state.get_settings()["attenuation_limit_db"])))
        return 0.0

    items = Property(
        list, lambda self: [display for _, display in self._state.models] if self._key == "model" else [],
        constant=True,
    )
    index = Property(
        int, lambda self: next((
            index for index, (model, _) in enumerate(self._state.models)
            if model == self._state.get_settings()["model"]
        ), -1) if self._key == "model" else -1,
        notify=changed,
    )

    @Property(str, notify=changed)
    def text(self) -> str:
        if self._key == "latency":
            return self._state.latency_text
        if self._key == "strength":
            return f"{round(float(self._state.get_settings()['strength']) * 100)}%"
        if self._key == "attenuation_limit_db":
            return f"{round(float(self._state.get_settings()['attenuation_limit_db']))} dB"
        if self._key == "model":
            return next((
                display for model, display in self._state.models
                if model == self._state.get_settings()["model"]
            ), "")
        return ""

    @Slot()
    def click(self) -> None:
        try:
            if self._key == "enabled":
                self._state.set_value("enabled", not self.checked)
        except (ValueError, RuntimeError):
            pass
        finally:
            self.changed.emit()

    @Slot(int)
    def setIndex(self, index: int) -> None:
        try:
            if self._key == "model" and self._pick_model is not None:
                self._pick_model(index)  # the window reports the switch
        except (ValueError, RuntimeError):
            # The window reports a refused switch; the picker must read back its value.
            pass
        finally:
            self.changed.emit()

    @Slot(float)
    def setValue(self, value: float) -> None:
        try:
            if self._key == "strength" and math.isfinite(value):
                self._state.set_value("strength", round(min(100.0, max(0.0, value))) / 100)
            elif self._key == "attenuation_limit_db" and self.enabled and math.isfinite(value):
                lo, hi = self._atten_range
                clamped = float(round(min(float(hi), max(float(lo), value))))
                self._state.set_value("attenuation_limit_db", clamped)
        except (ValueError, RuntimeError):
            pass
        finally:
            self.changed.emit()

    @Slot(str)
    def setText(self, text: str) -> None:
        try:
            cleaned = (
                text.replace("dB", "")
                .replace("db", "")
                .replace("%", "")
                .replace(",", ".")
                .strip()
            )
            self.setValue(float(cleaned))
        except ValueError:
            self.changed.emit()

    @Slot()
    def released(self) -> None:
        self.changed.emit()

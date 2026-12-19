"""Tests for live dynamic EQ curve animation, signal separation, and rendering."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QSizeF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtTest import QSignalSpy

from mic_eq import AudioProcessor
from mic_eq.ui import eq_graph
from mic_eq.ui.eq_graph import EQGraphGeometry, EQGraphModel, EQGraphRenderer
from mic_eq.ui.eq_presentation import EQPresentation
from mic_eq.ui.eq_quick_graph import EQGraphItem
from mic_eq.ui.eq_state import EQState
from mic_eq.ui.theme import PALETTE, qcolor

WIDTH, HEIGHT = 900, 300
FLAT = [("bell", 1000.0, 0.0, 1.0, 12, True)] * 10


def _model_with(bands, *, correction=(), enabled=True, dynamic_bands=None) -> EQGraphModel:
    model = EQGraphModel()
    model.set_all_params(
        bands,
        correction=correction,
        enabled=enabled,
        dynamic_bands=dynamic_bands,
    )
    return model


def _with_band(bands, index: int, **fields):
    names = ("filter_type", "frequency_hz", "gain_db", "q", "slope", "enabled")
    band = dict(zip(names, bands[index], strict=True)) | fields
    return [*bands[:index], tuple(band[name] for name in names), *bands[index + 1 :]]


def _paint(model: EQGraphModel, *, handles: bool = True, show: str = "total") -> QImage:
    image = QImage(WIDTH, HEIGHT, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    painter = QPainter(image)
    EQGraphRenderer.paint(painter, model, WIDTH, HEIGHT, handles=handles, show=show)
    painter.end()
    return image


def _color_distance(pixel, color_hex: str) -> int:
    target = qcolor(color_hex)
    return (
        abs(pixel.red() - target.red())
        + abs(pixel.green() - target.green())
        + abs(pixel.blue() - target.blue())
    )


def test_dynamic_gains_emit_only_dynamic_changed_and_skip_full_recompute(qapp, monkeypatch):
    tone = _with_band(FLAT, 1, frequency_hz=180.0, gain_db=2.0, q=1.4)
    auto = _with_band(FLAT, 4, frequency_hz=1200.0, gain_db=1.5, q=1.0)
    model = _model_with(tone, correction=auto)

    freq_points_obj = model.freq_points
    handle_db_obj = model.handle_db
    input_filter_obj = model.input_filter_db
    correction_obj = model.correction_response_db
    warnings_obj = model.interaction_warnings
    static_band_1 = list(model.static_band_curves_db[1])
    static_tone = list(model.static_tone_response_db)
    static_total = list(model.static_total_response_db)

    changed_spy = QSignalSpy(model.changed)
    dynamic_spy = QSignalSpy(model.dynamicChanged)
    desc_spy = QSignalSpy(model.accessibleDescriptionChanged)

    native_calls = 0
    real_response = eq_graph.eq_magnitude_response_v2

    def counting_response(*args, **kwargs):
        nonlocal native_calls
        native_calls += 1
        return real_response(*args, **kwargs)

    def fail_full_update():
        raise AssertionError("_update_response must not run during set_dynamic_gains")

    def fail_quality(*_args, **_kwargs):
        raise AssertionError("evaluate_eq_quality must not run during set_dynamic_gains")

    monkeypatch.setattr(eq_graph, "eq_magnitude_response_v2", counting_response)
    monkeypatch.setattr(eq_graph, "evaluate_eq_quality", fail_quality)
    monkeypatch.setattr(model, "_update_response", fail_full_update)

    model.set_dynamic_gains([0.0, -4.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    assert dynamic_spy.count() == 1
    assert changed_spy.count() == 0
    assert desc_spy.count() == 0
    assert native_calls == 1

    # Static references and unrelated arrays stay intact.
    assert model.freq_points is freq_points_obj
    assert model.handle_db is handle_db_obj
    assert model.input_filter_db is input_filter_obj
    assert model.correction_response_db is correction_obj
    assert model.interaction_warnings is warnings_obj
    assert model.static_band_curves_db[1] == static_band_1
    assert model.static_tone_response_db == static_tone
    assert model.static_total_response_db == static_total

    # Live curves match the sum of exact parts.
    assert model.band_curves_db[1] != static_band_1
    assert model.tone_response_db != static_tone
    assert model.total_response_db != static_total
    parts = [curve for curve in model.band_curves_db if curve] + [
        model.correction_response_db,
        model.input_filter_db,
    ]
    assert model.total_response_db == pytest.approx(
        [sum(values) for values in zip(*parts, strict=True)], abs=1e-9
    )

    # Returning to idle emits dynamicChanged, makes zero native calls, and restores static refs.
    native_calls = 0
    model.set_dynamic_gains(None)
    assert dynamic_spy.count() == 2
    assert changed_spy.count() == 0
    assert native_calls == 0
    assert model.band_curves_db[1] == static_band_1
    assert model.tone_response_db == pytest.approx(static_tone, abs=1e-9)
    assert model.total_response_db == pytest.approx(static_total, abs=1e-9)


def test_dynamic_gains_normalize_and_filter_noise_deltas(qapp):
    bands = _with_band(FLAT, 0, filter_type="high_pass", frequency_hz=80.0, enabled=True)
    bands = _with_band(bands, 2, filter_type="bell", frequency_hz=300.0, enabled=False)
    bands = _with_band(bands, 3, filter_type="notch", frequency_hz=600.0, enabled=True)
    model = _model_with(bands)
    spy = QSignalSpy(model.dynamicChanged)

    # Non-gain, disabled, non-finite, and invalid values are zeroed out.
    model.set_dynamic_gains(
        [-5.0, float("nan"), -4.0, -3.0, -2.5, float("inf"), "bad", float("-inf"), 0.0, 0.0]
    )
    assert spy.count() == 1
    assert model.dynamic_gains_db == [0.0, 0.0, 0.0, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Delta < 0.03 dB while active is ignored.
    model.set_dynamic_gains([0.0, 0.0, 0.0, 0.0, -2.52, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert spy.count() == 1
    assert model.dynamic_gains_db[4] == -2.5

    # Delta >= 0.03 dB updates.
    model.set_dynamic_gains([0.0, 0.0, 0.0, 0.0, -2.54, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert spy.count() == 2
    assert model.dynamic_gains_db[4] == pytest.approx(-2.54)

    # Tiny residual transitioning to idle still updates and emits.
    model.set_dynamic_gains([0.0, 0.0, 0.0, 0.0, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert spy.count() == 3
    model.set_dynamic_gains([0.0] * 10)
    assert spy.count() == 4
    assert model.dynamic_gains_db == [0.0] * 10


def test_response_at_matches_live_dynamic_curve(qapp):
    tone = _with_band(FLAT, 1, frequency_hz=180.0, gain_db=1.0, q=1.4)
    auto = _with_band(FLAT, 4, frequency_hz=1200.0, gain_db=2.0, q=1.2)
    model = _model_with(tone, correction=auto)
    static_tone = model.response_at(180.0, "tone")
    static_total = model.response_at(180.0, "total")
    static_auto = model.response_at(180.0, "auto_eq")

    model.set_dynamic_gains([0.0, -4.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert model.response_at(180.0, "tone") == pytest.approx(static_tone - 4.5, abs=0.05)
    assert model.response_at(180.0, "total") == pytest.approx(static_total - 4.5, abs=0.05)
    assert model.response_at(180.0, "auto_eq") == pytest.approx(static_auto, abs=1e-9)

    model.set_engine_mode("bypass")
    assert model.response_at(180.0, "total") == pytest.approx(
        model._input_filter([180.0])[0], abs=1e-9
    )


def test_quick_graph_repaints_on_dynamic_changed_without_handles_changed(qapp, monkeypatch):
    model1 = EQGraphModel()
    model2 = EQGraphModel()
    item = EQGraphItem()
    item.setSize(QSizeF(WIDTH, HEIGHT))
    item.setProperty("graph", model1)

    updates = 0
    real_update = item.update

    def counting_update(*args, **kwargs):
        nonlocal updates
        updates += 1
        return real_update(*args, **kwargs)

    visible = False
    monkeypatch.setattr(item, "isVisible", lambda: visible)
    monkeypatch.setattr(item, "update", counting_update)
    handles_spy = QSignalSpy(item.handlesChanged)

    # While hidden, dynamicChanged marks _dirty instead of calling update or emitting handlesChanged.
    model1.set_dynamic_gains([0.0, -3.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert handles_spy.count() == 0
    assert item._dirty is True
    assert updates == 0

    # Becoming visible flushes the deferred repaint.
    visible = True
    item._on_visible_changed()
    assert item._dirty is False
    assert updates == 1

    # While visible, dynamicChanged repaints directly without emitting handlesChanged.
    model1.set_dynamic_gains([0.0, -2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert handles_spy.count() == 0
    assert updates == 2

    # Swapping graphs emits handlesChanged once via graphChanged and disconnects old model.
    visible = False
    item._dirty = False
    item.setProperty("graph", model2)
    assert handles_spy.count() == 1
    item._dirty = False
    model1.set_dynamic_gains([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert item._dirty is False
    model2.set_dynamic_gains([0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert item._dirty is True
    assert handles_spy.count() == 1


def test_eq_presentation_passes_dynamic_band_specs_to_graph_model(qapp):
    processor = AudioProcessor()
    try:
        state = EQState(processor)
        presentation = EQPresentation(state)
        state.apply_proximity_mud_tamer()
        specs = presentation.graph_model.dynamic_band_specs
        assert len(specs) == 10
        assert specs[1] == (True, -4.5, -22.0)
        assert specs[0][0] is False
        presentation.deleteLater()
        qapp.processEvents()
    finally:
        processor.stop()


def test_renderer_draws_dynamic_range_bracket_excursion_fill_and_live_stem(qapp):
    tone = _with_band(FLAT, 1, frequency_hz=200.0, gain_db=3.0, q=1.2)
    dyn_specs = [(False, -4.0, -24.0)] * 10
    dyn_specs[1] = (True, -6.0, -24.0)
    color_hex = PALETTE.eq_band_colors[1]

    static_plain = _paint(_model_with(tone))
    with_bracket = _paint(_model_with(tone, dynamic_bands=dyn_specs))

    hx, hy = EQGraphGeometry.band_handle_position(tone, 1, WIDTH, HEIGHT)
    target_y = EQGraphGeometry.gain_to_y(3.0 - 6.0, WIDTH, HEIGHT)
    ix = round(hx)
    mid_guide_y = round((hy + target_y) / 2.0)

    # Bracket guide appears in silence with dynamic_enabled=True.
    assert with_bracket.pixelColor(ix, mid_guide_y) != static_plain.pixelColor(ix, mid_guide_y)
    # No bracket in auto_eq view or when handles=False.
    assert _paint(_model_with(tone, dynamic_bands=dyn_specs), show="auto_eq").pixelColor(
        ix, mid_guide_y
    ) == _paint(_model_with(tone), show="auto_eq").pixelColor(ix, mid_guide_y)
    assert _paint(_model_with(tone, dynamic_bands=dyn_specs), handles=False).pixelColor(
        ix, mid_guide_y
    ) == _paint(_model_with(tone), handles=False).pixelColor(ix, mid_guide_y)

    # Active dynamic excursion draws shaded fill, subtle static reference, stem, and live dot.
    active = _model_with(tone, dynamic_bands=dyn_specs)
    active.set_dynamic_gains([0.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    active_img = _paint(active)
    live_y = round(EQGraphGeometry.gain_to_y(3.0 - 4.0, WIDTH, HEIGHT))

    assert _color_distance(active_img.pixelColor(ix, live_y), color_hex) < 60
    # Shaded fill differs off-center between static curve (+3 dB) and live curve (-1 dB).
    sample_x = round(EQGraphGeometry.frequency_to_x(260.0, WIDTH, HEIGHT))
    sample_y = round(EQGraphGeometry.gain_to_y(0.5, WIDTH, HEIGHT))
    assert active_img.pixelColor(sample_x, sample_y) != with_bracket.pixelColor(
        sample_x, sample_y
    )

    # Bypass stops live excursion fill and live stem/dot.
    active.set_engine_mode("bypass")
    bypass_img = _paint(active)
    assert bypass_img.pixelColor(ix, live_y) != active_img.pixelColor(ix, live_y)
    assert _color_distance(bypass_img.pixelColor(ix, live_y), color_hex) > 90


def test_renderer_shelf_dynamic_bracket_uses_shelf_handle_ratio(qapp):
    tone = _with_band(FLAT, 0, filter_type="low_shelf", frequency_hz=200.0, gain_db=4.0, q=0.7)
    dyn_specs = [(False, -4.0, -24.0)] * 10
    dyn_specs[0] = (True, -4.0, -24.0)
    model = _model_with(tone, dynamic_bands=dyn_specs)
    baseline = _paint(_model_with(tone))
    with_bracket = _paint(model)

    hx, hy = model.band_handle_position(0, WIDTH, HEIGHT)
    ix = round(hx)
    # Handle sits at +2 dB (half of +4 dB); a -4 dB range extends DOWN to 0 dB, never up.
    down_y = round(hy + 12)
    up_y = round(hy - 12)
    assert with_bracket.pixelColor(ix, down_y) != baseline.pixelColor(ix, down_y)
    assert with_bracket.pixelColor(ix, up_y) == baseline.pixelColor(ix, up_y)
    # Confirm live excursion moves down by exact ratio * offset.
    model.set_dynamic_gains([-4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    live_y = round(
        EQGraphGeometry.gain_to_y(
            model.handle_db[0] + (-4.0) * EQGraphGeometry.SHELF_HANDLE_RATIO, WIDTH, HEIGHT
        )
    )
    assert live_y > hy
    assert _color_distance(
        _paint(model).pixelColor(ix, live_y), PALETTE.eq_band_colors[0]
    ) < 60

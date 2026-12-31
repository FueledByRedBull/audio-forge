"""Shared data, geometry, interaction, and painting for the EQ response graph."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
from itertools import count

from PySide6.QtCore import Property, QLineF, QObject, QPointF, QRect, QRectF, Qt, Signal, Slot
from PySide6.QtGui import (
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QLinearGradient,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)

from mic_eq import (
    compute_eq_graph_curves,
    eq_magnitude_response_v2,
    input_prefilter_response_db,
)
from mic_eq.analysis.eq_quality import (
    MAX_BOOST_WARNING_DB,
    EqInteractionWarning,
    evaluate_eq_quality,
    max_boost_warning_severity,
)
from mic_eq.array_utils import FloatInput, empty_f32
from mic_eq.config import EQSettings
from .chain_presentation import PREFILTER_HIGHPASS_HZ
from .eq_state import EQ_FILTER_OPTIONS
from .theme import PALETTE, RADIUS_CONTROL, TYPE_TICK_PX, painter_font, qcolor


# A band that is off: the native response gives it exactly 0 dB.
OFF_BAND: tuple[str, float, float, float, int, bool] = ("bell", 1000.0, 0.0, 1.0, 12, False)

FILTER_NAMES = {filter_type: name for name, filter_type in EQ_FILTER_OPTIONS}
# The processing modes in which the EQ does not run, as the graph names them.
NOT_RUNNING_MODES = {"bypass": "Bypass", "raw": "Raw monitor"}


@dataclass(frozen=True)
class GraphView:
    """One choice of what the graph shows, and the legend of what it then draws."""

    key: str
    text: str
    tip: str
    # The thick curve: the total or the tone sum; the Auto-EQ view draws none.
    thick: bool
    # The user's bands: their curves, their handles and the edits made on the graph.
    bands: bool
    # The Auto-EQ layer, dashed, with the rings at its bands.
    auto_eq: bool
    # The input filter, dotted; with it the thick curve is what the signal gets.
    input_filter: bool
    # Each line drawn, in words and in the style the legend draws beside them.
    legend: tuple[tuple[str, str], ...]


HIGH_PASS_LEGEND = (f"High-pass {PREFILTER_HIGHPASS_HZ} Hz", "dotted")
# Drawn behind every view while the stream runs, so no view lists it; the legend adds it.
ANALYSER_LEGEND = {"text": "Input analyser", "lineStyle": "fill"}
# What the graph shows: everything the signal gets, the user's bands, or the Auto-EQ layer.
GRAPH_VIEWS = (
    GraphView(
        "total", "Total", "What you hear: every EQ layer with the input filter",
        thick=True, bands=True, auto_eq=True, input_filter=True,
        legend=(
            ("Total (what you hear)", "solid"), ("Auto-EQ", "dashed"), HIGH_PASS_LEGEND, ("Bands", "dot"),
        ),
    ),
    GraphView(
        "tone", "Tone", "Your bands and their sum, without the Auto-EQ layer",
        thick=True, bands=True, auto_eq=False, input_filter=False,
        legend=(("Tone (your bands)", "solid"), ("Bands", "dot")),
    ),
    GraphView(
        "auto_eq", "Auto-EQ", "The Auto-EQ correction alone",
        thick=False, bands=False, auto_eq=True, input_filter=False,
        legend=(("Auto-EQ", "dashed"), ("Auto-EQ bands", "ring")),
    ),
)
SHOW_LAYERS = tuple(view.key for view in GRAPH_VIEWS)
_VIEWS_BY_KEY = {view.key: view for view in GRAPH_VIEWS}


def graph_view(show: str) -> GraphView:
    """The view ``show`` names, one of ``SHOW_LAYERS``; any other value is a ValueError."""
    try:
        return _VIEWS_BY_KEY[show]
    except (KeyError, TypeError):
        raise ValueError(f"unknown EQ graph layer: {show!r}") from None


NO_BANDS = empty_f32()
ANALYSER_DESCRIPTION = "The input analyser shows the microphone spectrum behind the curves."
GRAPH_HELP = (
    "Click and drag a band handle. Left and right change frequency; "
    "up and down change gain for bell and shelf filters. Use left bracket "
    "and right bracket to select a band from the keyboard. Double-click a "
    "handle, or press Delete or Backspace on the selected band, to reset it. "
    "Moving the pointer over the graph reads out "
    "the frequency and level of the thick curve. "
    "The thick curve is what the signal really gets: the input filter "
    "plus every EQ filter that is on, or the input filter alone when "
    "the EQ switch is off. Thin colored curves are the bands, the "
    "dashed curve is the Auto-EQ layer and the dotted curve is the "
    "input filter: the DC blocker and an 80 Hz high-pass. Adaptive input "
    "cleanup keeps that high-pass, but follows the signal beyond it: it "
    "raises the high-pass to 100 or 120 Hz when it detects rumble and notches "
    "hum, and neither is drawn."
)


def format_frequency_hz(frequency_hz: float, *, exact: bool = False) -> str:
    """Hz below a kilohertz, else kHz with three digits.

    ``exact`` keeps whole hertz, as a band's frequency box shows them: kHz is
    used only when it loses none.
    """
    hertz = round(frequency_hz)
    khz = f"{frequency_hz / 1000.0:.3g}"
    if frequency_hz >= 1000.0 and not (exact and round(float(khz) * 1000.0) != hertz):
        return f"{khz} kHz"
    return f"{hertz} Hz"


LEVEL_LINES_DB = (-12, -6, 0, 6, 12)


def numbered_levels(plot_height: float) -> tuple[int, ...]:
    """The level lines that carry their number.

    A short plot, as on the Overview, draws its lines closer than a line of
    text is tall; there only the ends and 0 dB are numbered.
    """
    step_db = LEVEL_LINES_DB[1] - LEVEL_LINES_DB[0]
    line_gap = plot_height * step_db / (EQGraphGeometry.DISPLAY_DB_MAX - EQGraphGeometry.DISPLAY_DB_MIN)
    # Two pixels of air between one number and the next.
    return LEVEL_LINES_DB if line_gap >= TYPE_TICK_PX + 2 else (LEVEL_LINES_DB[0], 0, LEVEL_LINES_DB[-1])


class EQGraphGeometry:
    """Size-dependent coordinate mapping and handle hit testing."""

    # Two lines over the plot, the regions parted by thin dividers: the region's name, and under
    # it what a change there is heard as.
    REGION_STRIP_HEIGHT = 40
    REGIONS = (
        ("Sub bass", 20.0, 60.0, "rumble"),
        ("Bass", 60.0, 250.0, "warmth"),
        ("Low mids", 250.0, 500.0, "boxiness"),
        ("Mid range", 500.0, 2000.0, "body"),
        ("Upper mids", 2000.0, 6000.0, "clarity"),
        ("Highs", 6000.0, 20000.0, "air / hiss"),
    )
    # A narrower plot shows the names alone.
    HINT_MIN_PLOT_WIDTH = 560.0

    MARGIN_LEFT = 40
    MARGIN_RIGHT = 10
    MARGIN_TOP = 52
    MARGIN_BOTTOM = 20
    FREQUENCY_MIN_HZ = 20.0
    FREQUENCY_MAX_HZ = 20_000.0
    GAIN_MIN_DB = -12.0
    GAIN_MAX_DB = 12.0
    DISPLAY_DB_MIN = -15.0
    DISPLAY_DB_MAX = 15.0
    HANDLE_RADIUS = 5.0
    SELECTED_HANDLE_RADIUS = 6.0
    # The ring around the selected handle, apart from it by a gap of the ground.
    SELECTION_RING_RADIUS = 11.0
    HIT_RADIUS = 11.0
    GAIN_FILTER_TYPES = frozenset({"bell", "low_shelf", "high_shelf"})
    # A shelf's own curve is at half its gain at the corner, where its handle
    # sits: the handle follows the pointer and the gain moves twice as far.
    SHELF_HANDLE_RATIO = 0.5

    @classmethod
    def plot_size(cls, width: float, height: float) -> tuple[float, float]:
        return (
            max(1.0, float(width) - cls.MARGIN_LEFT - cls.MARGIN_RIGHT),
            max(1.0, float(height) - cls.MARGIN_TOP - cls.MARGIN_BOTTOM),
        )

    @classmethod
    def frequency_to_x(cls, frequency_hz: float, width: float, height: float) -> float:
        plot_width, _plot_height = cls.plot_size(width, height)
        frequency = min(
            cls.FREQUENCY_MAX_HZ,
            max(cls.FREQUENCY_MIN_HZ, float(frequency_hz)),
        )
        normalized = (
            math.log10(frequency) - math.log10(cls.FREQUENCY_MIN_HZ)
        ) / (
            math.log10(cls.FREQUENCY_MAX_HZ)
            - math.log10(cls.FREQUENCY_MIN_HZ)
        )
        return cls.MARGIN_LEFT + normalized * plot_width

    @classmethod
    def x_to_frequency(cls, x: float, width: float, height: float) -> float:
        plot_width, _plot_height = cls.plot_size(width, height)
        normalized = min(1.0, max(0.0, (float(x) - cls.MARGIN_LEFT) / plot_width))
        log_frequency = math.log10(cls.FREQUENCY_MIN_HZ) + normalized * (
            math.log10(cls.FREQUENCY_MAX_HZ) - math.log10(cls.FREQUENCY_MIN_HZ)
        )
        return float(round(10.0**log_frequency))

    @classmethod
    def gain_to_y(cls, gain_db: float, width: float, height: float) -> float:
        _plot_width, plot_height = cls.plot_size(width, height)
        gain = min(cls.GAIN_MAX_DB, max(cls.GAIN_MIN_DB, float(gain_db)))
        normalized = (cls.DISPLAY_DB_MAX - gain) / (
            cls.DISPLAY_DB_MAX - cls.DISPLAY_DB_MIN
        )
        return cls.MARGIN_TOP + normalized * plot_height

    # The input analyser has its own vertical scale, apart from the EQ's dB axis: dBFS maps
    # linearly, -90 dBFS at the plot's floor and -18 dBFS at the 0 dB line half way up, so
    # ordinary speech fills the lower two thirds. Anything louder runs off the top.
    ANALYSER_FLOOR_DBFS = -90.0
    ANALYSER_ZERO_LINE_DBFS = -18.0

    @classmethod
    def analyser_to_y(cls, level_dbfs: float, width: float, height: float) -> float:
        """Where the input analyser draws ``level_dbfs``, between the plot's top and floor."""
        _plot_width, plot_height = cls.plot_size(width, height)
        # How far up from the floor the 0 dB line sits, as a fraction of the plot's height.
        zero_line = -cls.DISPLAY_DB_MIN / (cls.DISPLAY_DB_MAX - cls.DISPLAY_DB_MIN)
        rise = (float(level_dbfs) - cls.ANALYSER_FLOOR_DBFS) / (
            cls.ANALYSER_ZERO_LINE_DBFS - cls.ANALYSER_FLOOR_DBFS
        )
        return cls.MARGIN_TOP + plot_height * (1.0 - min(1.0, max(0.0, zero_line * rise)))

    @classmethod
    def y_to_db(cls, y: float, width: float, height: float) -> float:
        _plot_width, plot_height = cls.plot_size(width, height)
        normalized = min(
            1.0,
            max(0.0, (float(y) - cls.MARGIN_TOP) / plot_height),
        )
        return cls.DISPLAY_DB_MAX - normalized * (
            cls.DISPLAY_DB_MAX - cls.DISPLAY_DB_MIN
        )

    @classmethod
    def y_to_gain(cls, y: float, width: float, height: float) -> float:
        clamped = min(cls.GAIN_MAX_DB, max(cls.GAIN_MIN_DB, cls.y_to_db(y, width, height)))
        return round(clamped * 10.0) / 10.0

    @classmethod
    def band_handle_position(
        cls,
        bands: list[tuple],
        band_index: int,
        width: float,
        height: float,
        handle_db: list[float] | None = None,
    ) -> tuple[float, float]:
        """Where a handle is drawn: on its band's own curve at its frequency.

        ``handle_db`` is that curve's height per band, as ``EQGraphModel``
        keeps it. Without it the handle sits at the band's gain, which is
        where a bell's curve is.
        """
        filter_type, frequency, gain, _q, _slope, _enabled = bands[band_index]
        if handle_db is not None:
            handle_gain = handle_db[band_index]
        else:
            handle_gain = gain if filter_type in cls.GAIN_FILTER_TYPES else 0.0
        return (
            cls.frequency_to_x(frequency, width, height),
            cls.gain_to_y(handle_gain, width, height),
        )

    @classmethod
    def nearest_band_handle(
        cls,
        bands: list[tuple],
        x: float,
        y: float,
        width: float,
        height: float,
        handle_db: list[float] | None = None,
    ) -> int | None:
        nearest: tuple[float, int] | None = None
        for index in range(len(bands)):
            handle_x, handle_y = cls.band_handle_position(
                bands, index, width, height, handle_db
            )
            distance = math.hypot(float(x) - handle_x, float(y) - handle_y)
            if distance > cls.HIT_RADIUS:
                continue
            candidate = (distance, index)
            if nearest is None or candidate < nearest:
                nearest = candidate
        return nearest[1] if nearest else None


# Monotonic process-wide revision tokens for curve and frequency-grid caches;
# avoids id() reuse bugs and per-paint float tuple hashing.
_CURVE_VERSION_COUNTER = count(1)


class EQGraphModel(QObject):
    """One EQ graph snapshot and interaction state."""

    changed = Signal()
    # The pointer moved over the graph, or took or let go of a handle; nothing else
    # did, so no repaint of a recomputed response rides on it.
    hoverChanged = Signal()
    bandResetRequested = Signal(int)
    bandDragStarted = Signal(int)
    bandDragged = Signal(int, float, float)
    bandDragFinished = Signal(int, float, float)
    bandDragCancelled = Signal(int, float, float)
    bandSelected = Signal(int)
    # The accessible description changed at rest: not on every step of a drag,
    # which a screen reader would announce one by one.
    accessibleDescriptionChanged = Signal()
    # The input analyser's levels or its presence changed; no response is recomputed for it.
    spectrumChanged = Signal()
    # Live dynamic EQ gain offsets moved curves without altering handles or static state.
    dynamicChanged = Signal()

    GEOMETRY = EQGraphGeometry
    GAIN_FILTER_TYPES = EQGraphGeometry.GAIN_FILTER_TYPES

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self.sample_rate = 48_000.0
        self.bands = [
            (
                band.filter_type,
                band.frequency_hz,
                band.gain_db,
                band.q,
                band.slope_db_per_octave,
                band.enabled,
            )
            for band in EQSettings().bands
        ]
        self.band_markers: list[float] = []
        self.correction_bands: list[tuple] = []
        self.dynamic_gains_db: list[float] = [0.0] * len(self.bands)
        self.dynamic_band_specs: list[tuple[bool, float, float]] = [
            (False, -4.0, -24.0)
        ] * len(self.bands)
        # Static reference curves before live dynamic offsets are applied.
        self.static_band_curves_db: list[list[float]] = [[] for _ in self.bands]
        self.static_tone_response_db: list[float] = []
        self.static_total_response_db: list[float] = []
        # response_db is what the EQ stage is set to do: the tone bands that
        # are on plus the Auto-EQ layer, whether or not the EQ switch is on.
        # The curves below are its parts; a band that is off has none, so it
        # cannot reach the total.
        self.band_curves_db: list[list[float]] = [[] for _ in self.bands]
        # Where each band's handle rides: its own curve at its own frequency,
        # whether or not the band is on, within the gain range.
        self.handle_db: list[float] = [0.0] * len(self.bands)
        self.correction_response_db: list[float] = []
        # total_response_db is what the signal really gets: the fixed input
        # conditioning that comes before the EQ, plus the EQ unless its switch
        # is off. Only the part of the conditioning that does not follow the
        # signal can be drawn (the DC blocker and the 80 Hz high-pass that
        # cleanup starts from); see input_prefilter_response_db.
        self.eq_enabled = True
        # What the processor runs: "bypass" skips the EQ, "raw" skips the input
        # filter as well. The bands stay editable and drawn either way.
        self.engine_mode = "normal"
        self.cleanup_mode = "off"
        self.input_filter_db: list[float] = []
        self.total_response_db: list[float] = []
        self.interaction_warnings: list[EqInteractionWarning] = []
        # The input analyser behind the curves: a level in dBFS for each band centre, or None.
        self.input_spectrum_db: FloatInput | None = None
        self.input_spectrum_hz: FloatInput = NO_BANDS
        self._selected_band_index: int | None = None
        self._drag_band_index: int | None = None
        self._drag_origin: tuple[float, float] | None = None
        self._drag_press = (0.0, 0.0)
        self._drag_handle = (0.0, 0.0)
        self.hover: tuple[int, int] | None = None
        # The band whose handle the pointer is on, where a press would take it.
        self.hovered_band_index: int | None = None
        self._base_freq_points = self.generate_log_frequencies(20, 20_000, 100)
        self._drag_started = False
        self.freq_points = list(self._base_freq_points)
        self._freq_version = next(_CURVE_VERSION_COUNTER)
        self._curve_version = next(_CURVE_VERSION_COUNTER)
        self.response_db = [0.0] * len(self.freq_points)
        # The user's bands alone, without the Auto-EQ layer.
        self.tone_response_db = self.response_db
        self._update_response()
        self._description = self.accessible_description()
        self.changed.connect(self._refresh_description)
        self.bandDragFinished.connect(self._refresh_description)

    @staticmethod
    def generate_log_frequencies(
        f_min: float, f_max: float, num_points: int
    ) -> list[float]:
        log_min = math.log10(f_min)
        log_max = math.log10(f_max)
        step = (log_max - log_min) / (num_points - 1)
        return [10 ** (log_min + i * step) for i in range(num_points)]

    @property
    def selected_band_index(self) -> int | None:
        return self._selected_band_index

    @property
    def eq_running(self) -> bool:
        return self.eq_enabled and self.engine_mode == "normal"

    @property
    def not_running_label(self) -> str:
        mode = NOT_RUNNING_MODES.get(self.engine_mode)
        return f"EQ not running: {mode}" if mode else ""

    @property
    def dragging_band_index(self) -> int | None:
        """The band a drag is moving; a press that has not travelled yet is no drag."""
        return self._drag_band_index if self._drag_started else None

    @property
    def pressed_band_index(self) -> int | None:
        """The band the pointer holds, from the press on: it is lit before it has travelled."""
        return self._drag_band_index

    def select_band(self, band_index: int) -> None:
        if band_index == self._selected_band_index:
            return
        self._selected_band_index = band_index
        self._curve_version = next(_CURVE_VERSION_COUNTER)
        self.changed.emit()
        self.bandSelected.emit(band_index)

    def _band_numbers(self, index: int) -> list[str]:
        """Frequency, then gain and Q for the filters that have them."""
        filter_type, frequency, gain, q, _slope, _enabled = self.bands[index]
        numbers = [format_frequency_hz(frequency, exact=True)]
        if filter_type in self.GAIN_FILTER_TYPES:
            numbers.append(f"{gain:+.1f} dB")
        if not filter_type.endswith("_pass"):
            numbers.append(f"Q {q:.2g}")
        return numbers

    def band_readout(self, index: int) -> str:
        return "  ".join([f"Band {index + 1}", *self._band_numbers(index)])

    def _selection_summary(self) -> str:
        index = self._selected_band_index
        if index is None:
            return ""
        band = self.bands[index]
        parts = [FILTER_NAMES[band[0]], *self._band_numbers(index), "on" if band[5] else "off"]
        return f"Band {index + 1} selected: {', '.join(parts)}."

    def accessible_description(self) -> str:
        not_running = self.not_running_label
        if not_running:
            skipped = "The EQ and the input filter are" if self.engine_mode == "raw" else "The EQ is"
            thick = "flat" if self.engine_mode == "raw" else "the input filter alone"
            not_running += (
                f". {skipped} skipped in this mode; the thin band curves show what "
                f"the EQ would do, and the thick curve is {thick}."
            )
        analyser = ANALYSER_DESCRIPTION if self.input_spectrum_db is not None else ""
        return " ".join(
            part for part in (GRAPH_HELP, not_running, analyser, self._selection_summary()) if part
        )

    @Slot()
    @Slot(int, float, float)
    def _refresh_description(self, *_drag_end) -> None:
        description = self.accessible_description()
        if self.dragging_band_index is None and description != self._description:
            self._description = description
            self.accessibleDescriptionChanged.emit()

    def _announced_description(self) -> str:
        return self._description

    accessibleDescription = Property(
        str, _announced_description, notify=accessibleDescriptionChanged
    )

    def set_input_spectrum(
        self,
        levels_db: FloatInput,
        frequencies_hz: FloatInput,
    ) -> None:
        """Show the input analyser: a level in dBFS for each band centre.

        The model keeps both arrays as given, not copies, so the caller may
        refill ``levels_db`` in place and call this again for each new reading.
        """
        if len(levels_db) != len(frequencies_hz):
            raise ValueError("the analyser needs one level for each band frequency")
        appeared = self.input_spectrum_db is None
        self.input_spectrum_db = levels_db
        self.input_spectrum_hz = frequencies_hz
        if appeared:
            self._refresh_description()  # said once, not on every reading
        self.spectrumChanged.emit()

    def clear_input_spectrum(self) -> None:
        """Stop showing the input analyser."""
        if self.input_spectrum_db is None:
            return
        self.input_spectrum_db = None
        self.input_spectrum_hz = NO_BANDS
        self._refresh_description()
        self.spectrumChanged.emit()

    def set_engine_mode(self, mode: str) -> None:
        """Follow what the processor runs: normal, bypass or raw monitor."""
        if mode not in ("normal", *NOT_RUNNING_MODES):
            raise ValueError(f"unknown processing mode: {mode!r}")
        if mode == self.engine_mode:
            return
        self.engine_mode = mode
        self._update_response()
        self.changed.emit()

    def band_handle_position(
        self, band_index: int, width: float, height: float
    ) -> tuple[float, float]:
        return self.GEOMETRY.band_handle_position(
            self.bands, band_index, width, height, self.handle_db
        )

    def nearest_band_handle(
        self, x: float, y: float, width: float, height: float
    ) -> int | None:
        return self.GEOMETRY.nearest_band_handle(
            self.bands, x, y, width, height, self.handle_db
        )

    def response_at(self, frequency_hz: float, show: str = "total") -> float:
        """The curve ``show`` draws at one frequency, evaluated there and not read off the drawn points.

        A narrow peak is off by up to a dB between two drawn points. This costs
        about 0.01 ms, and it leaves the stored response alone. The total is
        what the signal gets; the tone and the Auto-EQ layer are each what that
        layer is set to do.
        """
        view = graph_view(show)
        frequencies = [frequency_hz]
        stages = (
            self._effective_bands() if view.bands else (),
            self.correction_bands if view.auto_eq else (),
        )
        eq = sum(
            eq_magnitude_response_v2(frequencies, stage, self.sample_rate)[0]
            for stage in stages
            if stage
        )
        if not view.input_filter:
            return eq
        return self._input_filter(frequencies)[0] + (eq if self.eq_running else 0.0)

    def thick_response_db(self, show: str) -> list[float] | None:
        """The thick curve ``show`` draws: the total, the tone sum, or None in the Auto-EQ view."""
        view = graph_view(show)
        if not view.thick:
            return None
        return self.total_response_db if view.input_filter else self.tone_response_db

    def set_hover(self, x: float, y: float, width: float, height: float) -> None:
        geometry = self.GEOMETRY
        plot_width, plot_height = geometry.plot_size(width, height)
        inside = (
            geometry.MARGIN_LEFT <= x <= geometry.MARGIN_LEFT + plot_width
            and geometry.MARGIN_TOP <= y <= geometry.MARGIN_TOP + plot_height
        )
        self._set_hover(
            (round(x), round(y)) if inside else None,
            self.nearest_band_handle(x, y, width, height),
        )

    def clear_hover(self) -> None:
        self._set_hover(None, None)

    def _set_hover(self, hover: tuple[int, int] | None, band: int | None) -> None:
        if (hover, band) != (self.hover, self.hovered_band_index):
            self.hover = hover
            self.hovered_band_index = band
            self.hoverChanged.emit()

    def set_all_params(
        self, bands, *, correction=(), enabled=True, dynamic_bands=None
    ) -> None:
        """Accept native typed tuples or legacy (frequency, gain, Q) tuples."""
        self.correction_bands = list(correction)
        self.eq_enabled = bool(enabled)
        for index, band in enumerate(bands):
            if index >= len(self.bands):
                break
            if len(band) == 3:
                frequency, gain_db, q = band
                filter_type = (
                    "low_shelf"
                    if index == 0
                    else "high_shelf"
                    if index == 9
                    else "bell"
                )
                self.bands[index] = (
                    filter_type,
                    float(frequency),
                    float(gain_db),
                    float(q),
                    12,
                    True,
                )
            elif len(band) == 6:
                filter_type, frequency, gain_db, q, slope, enabled = band
                self.bands[index] = (
                    str(filter_type),
                    float(frequency),
                    float(gain_db),
                    float(q),
                    int(slope),
                    bool(enabled),
                )
            else:
                raise ValueError("EQ bands must contain either 3 or 6 typed fields")
        if dynamic_bands is not None:
            specs: list[tuple[bool, float, float]] = []
            for index in range(len(self.bands)):
                if index < len(dynamic_bands):
                    dyn_enabled, dyn_range, dyn_threshold = dynamic_bands[index]
                    range_val = float(dyn_range)
                    threshold_val = float(dyn_threshold)
                    specs.append(
                        (
                            bool(dyn_enabled),
                            range_val if math.isfinite(range_val) else 0.0,
                            threshold_val if math.isfinite(threshold_val) else -24.0,
                        )
                    )
                else:
                    specs.append((False, -4.0, -24.0))
            self.dynamic_band_specs = specs
        self._update_response()
        self.changed.emit()

    def set_input_conditioning(self, cleanup_mode: str, sample_rate: float) -> None:
        """Follow what the processor runs: its cleanup mode and sample rate."""
        if (cleanup_mode, float(sample_rate)) == (self.cleanup_mode, self.sample_rate):
            return
        self.cleanup_mode = cleanup_mode
        self.sample_rate = float(sample_rate)
        self._update_response()
        self.changed.emit()

    def set_band_markers(self, frequencies_hz) -> None:
        markers = [float(freq) for freq in frequencies_hz]
        if markers == self.band_markers:
            return
        self.band_markers = markers
        self.changed.emit()

    def clear_band_markers(self) -> None:
        if not self.band_markers:
            return
        self.band_markers = []
        self.changed.emit()

    def mouse_press(self, x: float, y: float, width: float, height: float) -> bool:
        """Take a handle; it drags once the pointer has travelled the platform's drag distance."""
        band_index = self.nearest_band_handle(x, y, width, height)
        if band_index is None:
            return False
        self._drag_band_index = band_index
        self._drag_started = False
        band = self.bands[band_index]
        self._drag_origin = (float(band[1]), float(band[2]))
        self._drag_press = (x, y)
        self._drag_handle = self.band_handle_position(band_index, width, height)
        # After the hold is set, so a view of the change already sees the handle held.
        self.select_band(band_index)
        self.hoverChanged.emit()
        return True

    def _request_reset(self, band_index: int) -> None:
        self.cancel_drag()
        self.select_band(band_index)
        self.bandResetRequested.emit(band_index)

    def request_band_reset(
        self, x: float, y: float, width: float, height: float
    ) -> bool:
        """A double-click: ask for the band whose handle is under the pointer.

        Qt Quick delivers a double-click's second press as a press first, so a
        drag may be open; it ends unchanged, and its release then writes nothing.
        """
        band_index = self.nearest_band_handle(x, y, width, height)
        if band_index is None:
            return False
        self._request_reset(band_index)
        return True

    def mouse_move(self, x: float, y: float, width: float, height: float) -> bool:
        """Track the pointer for the readout; True while it drags a band."""
        self.set_hover(x, y, width, height)
        if self._drag_band_index is None:
            return False
        if not self._drag_started:
            press_x, press_y = self._drag_press
            distance = QGuiApplication.styleHints().startDragDistance()
            if math.hypot(x - press_x, y - press_y) < distance:
                return True
            self._drag_started = True
            self.bandDragStarted.emit(self._drag_band_index)
        frequency, gain = self._update_dragged_band(x, y, width, height)
        self.bandDragged.emit(self._drag_band_index, frequency, gain)
        return True

    def mouse_release(
        self, x: float, y: float, width: float, height: float
    ) -> bool:
        if self._drag_band_index is None:
            return False
        if self._drag_started:
            self._update_dragged_band(x, y, width, height)
        # The handle has come to the pointer, so the pointer is on it.
        self.set_hover(x, y, width, height)
        return self.finish_drag()

    def finish_drag(self) -> bool:
        """End the active drag where the band stands."""
        band_index = self._drag_band_index
        if band_index is None:
            return False
        _filter_type, frequency, gain, *_ = self.bands[band_index]
        started, self._drag_started = self._drag_started, False
        self._drag_band_index = None
        self._drag_origin = None
        self.hoverChanged.emit()
        if started:
            self.bandDragFinished.emit(band_index, frequency, gain)
        return True

    def cancel_drag(self) -> bool:
        """End the active drag by putting the band back where it was pressed."""
        band_index, origin = self._drag_band_index, self._drag_origin
        if band_index is None or origin is None:
            return False
        if not self._drag_started:
            self._drag_band_index = None
            self._drag_origin = None
            self.hoverChanged.emit()
            return True
        frequency, gain = origin
        filter_type, _frequency, _gain, q, slope, enabled = self.bands[band_index]
        self.bands[band_index] = (filter_type, frequency, gain, q, slope, enabled)
        self._drag_started = False
        self._drag_band_index = None
        self._drag_origin = None
        self._update_response()
        self.changed.emit()
        self.bandDragCancelled.emit(band_index, frequency, gain)
        return True

    def key_press(self, key: int, modifiers: Qt.KeyboardModifier) -> bool:
        if key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            direction = -1 if key == Qt.Key.Key_BracketLeft else 1
            current = self._selected_band_index
            self.select_band(
                0 if current is None else (current + direction) % len(self.bands)
            )
            return True
        if self._selected_band_index is None:
            return False
        if key == Qt.Key.Key_Escape and self.cancel_drag():
            return True
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self._request_reset(self._selected_band_index)
            return True
        if key not in (
            Qt.Key.Key_Left,
            Qt.Key.Key_Right,
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
        ):
            return False
        band_index = self._selected_band_index
        filter_type, frequency, gain, q, slope, enabled = self.bands[band_index]
        coarse = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            direction = -1.0 if key == Qt.Key.Key_Left else 1.0
            octave_step = (1.0 / 12.0) if coarse else (1.0 / 48.0)
            frequency = min(
                self.GEOMETRY.FREQUENCY_MAX_HZ,
                max(
                    self.GEOMETRY.FREQUENCY_MIN_HZ,
                    round(frequency * 2.0 ** (direction * octave_step)),
                ),
            )
        elif filter_type in self.GAIN_FILTER_TYPES:
            direction = 1.0 if key == Qt.Key.Key_Up else -1.0
            gain_step = 1.0 if coarse else 0.1
            gain = min(
                self.GEOMETRY.GAIN_MAX_DB,
                max(
                    self.GEOMETRY.GAIN_MIN_DB,
                    round((gain + direction * gain_step) * 10.0) / 10.0,
                ),
            )
        self.bands[band_index] = (
            filter_type,
            float(frequency),
            float(gain),
            q,
            slope,
            enabled,
        )
        self._update_response()
        self.changed.emit()
        self.bandDragStarted.emit(band_index)
        self.bandDragged.emit(band_index, float(frequency), float(gain))
        self.bandDragFinished.emit(band_index, float(frequency), float(gain))
        return True

    def _drag_parameters(
        self, x: float, y: float, width: float, height: float
    ) -> tuple[float, float]:
        origin = self._drag_origin
        if self._drag_band_index is None or origin is None:
            raise RuntimeError("no EQ band drag is active")
        # The handle moves by the pointer's travel, so a press that was not
        # dead centre does not jump, and a click leaves the band as it was.
        if (x, y) == self._drag_press:
            return origin
        geometry = self.GEOMETRY
        filter_type = self.bands[self._drag_band_index][0]
        press_x, press_y = self._drag_press
        handle_x, handle_y = self._drag_handle
        frequency = geometry.x_to_frequency(handle_x + (x - press_x), width, height)
        gain = origin[1]
        if filter_type in self.GAIN_FILTER_TYPES:
            travel_db = geometry.y_to_db(
                handle_y + (y - press_y), width, height
            ) - geometry.y_to_db(handle_y, width, height)
            if filter_type.endswith("_shelf"):
                travel_db /= geometry.SHELF_HANDLE_RATIO
            gain = min(
                geometry.GAIN_MAX_DB,
                max(geometry.GAIN_MIN_DB, round((gain + travel_db) * 10.0) / 10.0),
            )
        return frequency, float(gain)

    def _update_dragged_band(
        self, x: float, y: float, width: float, height: float
    ) -> tuple[float, float]:
        if self._drag_band_index is None:
            raise RuntimeError("no EQ band drag is active")
        frequency, gain = self._drag_parameters(x, y, width, height)
        filter_type, _old_frequency, _old_gain, q, slope, enabled = self.bands[
            self._drag_band_index
        ]
        self.bands[self._drag_band_index] = (
            filter_type,
            frequency,
            gain,
            q,
            slope,
            enabled,
        )
        self._update_response()
        self.changed.emit()
        return frequency, gain

    def set_dynamic_gains(self, gains_db) -> None:
        """Apply live per-band dynamic gain offsets to the displayed curves without altering handles."""
        normalized: list[float] = []
        for index, band in enumerate(self.bands):
            filter_type, _freq, _gain, _q, _slope, enabled = band
            if not enabled or filter_type not in self.GAIN_FILTER_TYPES:
                normalized.append(0.0)
                continue
            raw = gains_db[index] if gains_db is not None and index < len(gains_db) else 0.0
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError):
                value = 0.0
            normalized.append(value if math.isfinite(value) else 0.0)
        if all(
            abs(new - old) < 0.03
            for new, old in zip(normalized, self.dynamic_gains_db, strict=True)
        ) and any(normalized) == any(self.dynamic_gains_db):
            return
        self.dynamic_gains_db = normalized
        self._update_dynamic_response()
        self.dynamicChanged.emit()

    def _effective_bands(self) -> list[tuple]:
        if not any(self.dynamic_gains_db):
            return self.bands
        effective: list[tuple] = []
        for band, offset in zip(self.bands, self.dynamic_gains_db, strict=True):
            filter_type, freq, gain, q, slope, enabled = band
            if enabled and filter_type in self.GAIN_FILTER_TYPES and abs(offset) >= 1e-6:
                gain = max(-30.0, min(30.0, gain + offset))
            effective.append((filter_type, freq, gain, q, slope, enabled))
        return effective

    def _update_dynamic_response(self) -> None:
        """Update live band, tone, EQ, and total curves from cached static curves and dynamic offsets."""
        self._curve_version = next(_CURVE_VERSION_COUNTER)
        if not any(abs(offset) >= 1e-6 for offset in self.dynamic_gains_db):
            self.band_curves_db = self.static_band_curves_db
            self.tone_response_db = self.static_tone_response_db
            if self.correction_response_db:
                self.response_db = [
                    tone + measured
                    for tone, measured in zip(
                        self.static_tone_response_db,
                        self.correction_response_db,
                        strict=True,
                    )
                ]
            else:
                self.response_db = self.static_tone_response_db
            self.total_response_db = self.static_total_response_db
            return

        effective_bands = self._effective_bands()
        active_indices = [
            index
            for index, (band, static_curve, offset) in enumerate(
                zip(
                    effective_bands,
                    self.static_band_curves_db,
                    self.dynamic_gains_db,
                    strict=True,
                )
            )
            if (
                band[5]
                and band[0] in self.GAIN_FILTER_TYPES
                and abs(offset) >= 1e-6
                and static_curve
            )
        ]

        if not active_indices:
            self.band_curves_db = self.static_band_curves_db
            self.tone_response_db = self.static_tone_response_db
            if self.correction_response_db:
                self.response_db = [
                    tone + measured
                    for tone, measured in zip(
                        self.static_tone_response_db,
                        self.correction_response_db,
                        strict=True,
                    )
                ]
            else:
                self.response_db = self.static_tone_response_db
            self.total_response_db = self.static_total_response_db
            return

        if len(active_indices) > 1:
            # Batch multiple simultaneous dynamic bands into a single native call
            # while keeping static curve/handle/warning references unchanged.
            curves = compute_eq_graph_curves(
                self._base_freq_points,
                self.bands,
                self.sample_rate,
                correction_bands=self.correction_bands or None,
                cleanup_mode=self.cleanup_mode,
                engine_mode=self.engine_mode,
                eq_enabled=self.eq_enabled,
                dynamic_gains_db=self.dynamic_gains_db,
                handle_min_db=self.GEOMETRY.GAIN_MIN_DB,
                handle_max_db=self.GEOMETRY.GAIN_MAX_DB,
            )
            if len(curves.freq_points) == len(self.freq_points):
                self.band_curves_db = curves.band_curves_db
                self.tone_response_db = curves.tone_response_db
                self.response_db = curves.response_db
                self.total_response_db = curves.total_response_db
                return

        live_curves = list(self.static_band_curves_db)
        delta_tone: list[float] = [0.0] * len(self.freq_points)
        for index in active_indices:
            static_curve = self.static_band_curves_db[index]
            live_curve = self._response(
                self._band_alone(index, source=effective_bands)
            )
            live_curves[index] = live_curve
            for i, (live_db, static_db) in enumerate(
                zip(live_curve, static_curve, strict=True)
            ):
                delta_tone[i] += live_db - static_db

        self.band_curves_db = live_curves
        self.tone_response_db = [
            static_db + diff
            for static_db, diff in zip(
                self.static_tone_response_db, delta_tone, strict=True
            )
        ]
        if self.correction_response_db:
            self.response_db = [
                tone + measured
                for tone, measured in zip(
                    self.tone_response_db, self.correction_response_db, strict=True
                )
            ]
        else:
            self.response_db = self.tone_response_db
        self.total_response_db = (
            [
                total_db + diff
                for total_db, diff in zip(
                    self.static_total_response_db, delta_tone, strict=True
                )
            ]
            if self.eq_running
            else self.static_total_response_db
        )

    def _update_response(self) -> None:
        # Compute every static curve, handle height, input filter, and dynamic
        # excursion response in one native call.
        curves = compute_eq_graph_curves(
            self._base_freq_points,
            self.bands,
            self.sample_rate,
            correction_bands=self.correction_bands or None,
            cleanup_mode=self.cleanup_mode,
            engine_mode=self.engine_mode,
            eq_enabled=self.eq_enabled,
            dynamic_gains_db=self.dynamic_gains_db,
            handle_min_db=self.GEOMETRY.GAIN_MIN_DB,
            handle_max_db=self.GEOMETRY.GAIN_MAX_DB,
        )
        if curves.freq_points != self.freq_points:
            self._freq_version = next(_CURVE_VERSION_COUNTER)
        self.freq_points = curves.freq_points
        self._curve_version = next(_CURVE_VERSION_COUNTER)
        self.static_tone_response_db = curves.static_tone_response_db
        self.correction_response_db = curves.correction_response_db
        self.static_band_curves_db = curves.static_band_curves_db
        self.band_curves_db = curves.band_curves_db
        self.tone_response_db = curves.tone_response_db
        self.response_db = curves.response_db
        self.handle_db = curves.handle_db
        self.input_filter_db = curves.input_filter_db
        self.static_total_response_db = curves.static_total_response_db
        self.total_response_db = curves.total_response_db
        static_response_db = (
            [
                tone + measured
                for tone, measured in zip(
                    self.static_tone_response_db,
                    self.correction_response_db,
                    strict=True,
                )
            ]
            if self.correction_response_db
            else self.static_tone_response_db
        )
        warnings = []
        for stage in (self.bands, self.correction_bands):
            if not stage:
                continue
            warnings.extend(
                evaluate_eq_quality(
                    [band[1] for band in stage],
                    [band[2] for band in stage],
                    [band[3] for band in stage],
                    self.sample_rate,
                    filter_types=[band[0] for band in stage],
                    enabled=[band[5] for band in stage],
                    slopes_db_per_octave=[band[4] for band in stage],
                ).warnings
            )
        max_index = max(
            range(len(static_response_db)), key=static_response_db.__getitem__
        )
        max_boost_db = static_response_db[max_index]
        if max_boost_db > MAX_BOOST_WARNING_DB and not any(
            warning.kind == "max_boost" for warning in warnings
        ):
            warnings.append(
                EqInteractionWarning(
                    "max_boost",
                    float(self.freq_points[max_index]),
                    max_boost_warning_severity(max_boost_db),
                    "Combined boost is high",
                )
            )
        warnings.sort(key=lambda warning: warning.severity, reverse=True)
        self.interaction_warnings = warnings

    def _input_filter(self, frequencies: list[float]) -> list[float]:
        """The input conditioning as the engine applies it in the current mode."""
        if self.engine_mode == "raw":
            return [0.0] * len(frequencies)
        # Adaptive cleanup runs on the full path only; bypass keeps the fixed
        # high-pass, which is where cleanup starts too.
        cleanup = "off" if self.engine_mode == "bypass" else self.cleanup_mode
        return list(input_prefilter_response_db(frequencies, cleanup, self.sample_rate))

    def _response(self, bands: list[tuple]) -> list[float]:
        return list(
            eq_magnitude_response_v2(self.freq_points, bands, self.sample_rate)
        )

    def _band_alone(
        self, index: int, *, enabled: bool | None = None, source: list[tuple] | None = None
    ) -> list[tuple]:
        """The tone stage with every other band off: one band's own response."""
        bands_source: list[tuple] = self.bands if source is None else source
        bands: list[tuple] = [OFF_BAND] * len(bands_source)
        band = bands_source[index]
        bands[index] = band if enabled is None else (*band[:5], enabled)
        return bands


class EQGraphRenderer:
    """Paint one graph model into a QPainter."""

    GEOMETRY = EQGraphGeometry
    TOTAL_WIDTH = 2.0
    # A soft glow under the thick curve: wider strokes, fainter outward.
    GLOW = ((7.0, 14), (4.0, 30))
    SELECTED_BAND_WIDTH = 2.6
    SELECTED_BAND_FILL_ALPHA = 68
    UNSELECTED_BAND_OPACITY = 0.22
    BAND_WIDTH = 1.2
    # The fill between the thick curve and 0 dB is faint, about 7 % white at
    # the axis, and fades out toward the top and the bottom of the plot.
    FILL_ALPHA = 18
    AXIS_TOLERANCE_DB = 0.3
    # The input analyser's area is strongest at its top edge and almost gone at the plot's floor.
    ANALYSER_FILL_TOP_ALPHA = 107
    ANALYSER_FILL_FLOOR_ALPHA = 8
    ANALYSER_LINE_WIDTH = 1.2
    CASING_WIDTH = 3.0
    MUTED_OPACITY = 0.4
    LABEL_PX = 13
    REGION_PX = 14
    # The strip's dividers stop short of its top edge and of the plot.
    REGION_INSET = 6
    # A handle that is on sits in a ring of the graph's ground, which keeps it apart from the curves.
    HANDLE_RING_WIDTH = 2.0
    SELECTION_RING_WIDTH = 1.5
    # Keyboard focus ring around the selected band handle, clear of the selection ring.
    HANDLE_FOCUS_RING_WIDTH = 2.0
    HANDLE_FOCUS_RING_RADIUS_OFFSET = 4.0
    HANDLE_FOCUS_TICK_GAP = 1.5
    HANDLE_FOCUS_TICK_LENGTH = 3.0
    HANDLE_FOCUS_TICK_WIDTH = 1.5
    # A handle's halo: how far it reaches past the handle, and its alpha, under the pointer
    # and while held.
    HALO_HOVER = (3.0, 70)
    HALO_HELD = (5.0, 120)
    MARKER_RADIUS = 3.5
    WARNING_TRIANGLE_HALF_WIDTH = 4.5
    WARNING_TRIANGLE_HEIGHT = 7.5
    WARNING_MIN_LABEL_PLOT_WIDTH = 260.0
    # Dynamic EQ excursion visuals: static range bracket, live stem/dot, and filled excursion.
    DYNAMIC_MIN_OFFSET_DB = 0.08
    DYNAMIC_MIN_RANGE_DB = 0.1
    DYNAMIC_FILL_ALPHA = 30
    DYNAMIC_FILL_SELECTED_ALPHA = 46
    DYNAMIC_REF_OPACITY = 0.45
    DYNAMIC_GUIDE_ALPHA = 90
    DYNAMIC_GUIDE_WIDTH = 1.5
    DYNAMIC_TICK_WIDTH = 3.0
    DYNAMIC_STEM_ALPHA = 220
    DYNAMIC_STEM_WIDTH = 2.0
    DYNAMIC_DOT_RADIUS = 3.0
    # The high-pass corner's name sits top-left inside the plot, clear of the analyser fill.
    HIGH_PASS_LABEL = f"High-pass {PREFILTER_HIGHPASS_HZ} Hz"
    HIGH_PASS_LABEL_OFFSET = (10.0, 16.0)
    # A shorter plot, as the overview's preview, keeps the corner unnamed: the words would sit on the curves.
    HIGH_PASS_LABEL_MIN_PLOT_HEIGHT = 120.0
    LABEL_PADDING = (8.0, 4.0)
    READOUT_GAP = 14.0
    CAPTION_INSET = 6.0
    _BACKGROUND_CACHE_MAX = 8
    _CURVES_CACHE_MAX = 8
    _XS_CACHE_MAX = 8
    _background_cache: dict[tuple, QPixmap] = {}
    _curves_cache: dict[tuple, QPixmap] = {}
    _xs_cache: dict[tuple[int, int, int, int], list[float]] = {}

    @staticmethod
    def _font_cache_key() -> tuple[str, float, int, int]:
        app_font = QGuiApplication.font()
        return (
            app_font.family(),
            app_font.pointSizeF(),
            app_font.pixelSize(),
            int(app_font.weight()),
        )

    @classmethod
    def _cached_xs(cls, model: EQGraphModel, width: int, height: int) -> list[float]:
        key = (model._freq_version, width, height, len(model.freq_points))
        cached = cls._xs_cache.get(key)
        if cached is not None:
            return cached
        geometry = cls.GEOMETRY
        plot_width, _plot_height = geometry.plot_size(width, height)
        log_min = math.log10(geometry.FREQUENCY_MIN_HZ)
        log_max = math.log10(geometry.FREQUENCY_MAX_HZ)
        scale = plot_width / (log_max - log_min)
        margin_left = geometry.MARGIN_LEFT
        f_min = geometry.FREQUENCY_MIN_HZ
        f_max = geometry.FREQUENCY_MAX_HZ
        xs = [
            margin_left + (math.log10(f_max if f > f_max else (f_min if f < f_min else float(f))) - log_min) * scale
            for f in model.freq_points
        ]
        if len(cls._xs_cache) >= cls._XS_CACHE_MAX:
            cls._xs_cache.pop(next(iter(cls._xs_cache)), None)
        cls._xs_cache[key] = xs
        return xs

    @classmethod
    def _paint_background_layer(cls, painter: QPainter, width: int, height: int) -> None:
        geometry = cls.GEOMETRY
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor(PALETTE.data_surface))
        painter.drawRoundedRect(QRect(0, 0, width, height), RADIUS_CONTROL, RADIUS_CONTROL)

        margin_left = geometry.MARGIN_LEFT
        margin_right = geometry.MARGIN_RIGHT
        margin_top = geometry.MARGIN_TOP
        margin_bottom = geometry.MARGIN_BOTTOM
        plot_height = height - margin_top - margin_bottom
        db_min = geometry.DISPLAY_DB_MIN
        db_max = geometry.DISPLAY_DB_MAX
        db_range = db_max - db_min

        def db_to_y(db: float) -> float:
            normalized = (db_max - db) / db_range
            return margin_top + normalized * plot_height

        def freq_to_x(freq: float) -> float:
            return geometry.frequency_to_x(freq, width, height)

        cls._paint_regions(painter, width, height)

        # Level lines across and frequency lines down; the 0 dB line stands out.
        grid_pen = QPen(qcolor(PALETTE.data_grid), 1)
        zero_pen = QPen(qcolor(PALETTE.border_strong), 1)
        painter.setFont(painter_font(13, floor=12))
        right_aligned = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        centered = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter
        numbered = numbered_levels(plot_height)
        for db in LEVEL_LINES_DB:
            y = db_to_y(db)
            painter.setPen(zero_pen if db == 0 else grid_pen)
            painter.drawLine(margin_left, int(y), width - margin_right, int(y))
            if db not in numbered:
                continue
            painter.setPen(qcolor(PALETTE.data_text if db == 0 else PALETTE.data_text_muted))
            painter.drawText(
                QRectF(0, int(y) - 9, margin_left - 7, 18),
                right_aligned,
                "0 dB" if db == 0 else f"{db:+d}",
            )

        for freq in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000):
            x = freq_to_x(freq)
            painter.setPen(grid_pen)
            painter.drawLine(int(x), margin_top, int(x), height - margin_bottom)
            painter.setPen(qcolor(PALETTE.data_text_muted))
            label = f"{freq // 1000}k" if freq >= 1000 else str(freq)
            box = QRectF(x - 22, height - margin_bottom, 44, margin_bottom)
            box.moveRight(min(box.right(), width - 1.0))
            painter.drawText(box, centered, label)

    @classmethod
    def _cached_background(
        cls,
        width: int,
        height: int,
        dpr: float,
        font_key: tuple[str, float, int, int] | None = None,
    ) -> QPixmap | None:
        if font_key is None:
            font_key = cls._font_cache_key()
        cache_key = (width, height, dpr, PALETTE, font_key)
        cached = cls._background_cache.get(cache_key)
        if cached is not None:
            return cached
        px_w = max(1, round(width * dpr))
        px_h = max(1, round(height * dpr))
        pixmap = QPixmap(px_w, px_h)
        if pixmap.isNull():
            return None
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        bg_painter = QPainter(pixmap)
        if not bg_painter.isActive():
            return None
        cls._paint_background_layer(bg_painter, width, height)
        bg_painter.end()
        if len(cls._background_cache) >= cls._BACKGROUND_CACHE_MAX:
            oldest = next(iter(cls._background_cache))
            cls._background_cache.pop(oldest, None)
        cls._background_cache[cache_key] = pixmap
        return pixmap

    @classmethod
    def _cached_curves(
        cls,
        model: EQGraphModel,
        width: int,
        height: int,
        dpr: float,
        show: str,
        font_key: tuple[str, float, int, int] | None = None,
    ) -> QPixmap | None:
        if font_key is None:
            font_key = cls._font_cache_key()
        cache_key = (
            width,
            height,
            dpr,
            show,
            PALETTE,
            font_key,
            model._curve_version,
            model.eq_running,
            model.selected_band_index,
            model.hovered_band_index if graph_view(show).bands else None,
            model.engine_mode,
            model.cleanup_mode,
        )
        cached = cls._curves_cache.get(cache_key)
        if cached is not None:
            return cached
        px_w = max(1, round(width * dpr))
        px_h = max(1, round(height * dpr))
        pixmap = QPixmap(px_w, px_h)
        if pixmap.isNull():
            return None
        pixmap.setDevicePixelRatio(dpr)
        pixmap.fill(Qt.GlobalColor.transparent)
        curves_painter = QPainter(pixmap)
        if not curves_painter.isActive():
            return None
        curves_painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cls._paint_curves_foreground(curves_painter, model, width, height, show)
        curves_painter.end()
        if len(cls._curves_cache) >= cls._CURVES_CACHE_MAX:
            cls._curves_cache.pop(next(iter(cls._curves_cache)), None)
        cls._curves_cache[cache_key] = pixmap
        return pixmap

    @classmethod
    def paint(
        cls,
        painter: QPainter,
        model: EQGraphModel,
        width: float,
        height: float,
        *,
        handles: bool = True,
        show: str = "total",
        keyboard_focused: bool = False,
    ) -> None:
        """``handles`` False paints the curves only, as a preview that cannot be edited.

        ``show`` picks the layers, one of ``SHOW_LAYERS``: the total draws what
        the signal gets with every layer; the tone draws the user's bands and
        their sum; the Auto-EQ draws the correction layer alone.
        """
        view = graph_view(show)
        geometry = cls.GEOMETRY
        width = max(1, int(round(width)))
        height = max(1, int(round(height)))
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        is_plain_painter = type(painter) is QPainter
        font_key: tuple[str, float, int, int] | None = None
        dpr = 1.0
        if is_plain_painter:
            device = painter.device()
            raw_dpr = float(device.devicePixelRatio()) if device is not None else 1.0
            dpr = raw_dpr if raw_dpr > 0.0 and math.isfinite(raw_dpr) else 1.0
            font_key = cls._font_cache_key()
            background = cls._cached_background(width, height, dpr, font_key)
        else:
            background = None
        if background is not None:
            painter.drawPixmap(0, 0, background)
        else:
            cls._paint_background_layer(painter, width, height)

        margin_top = geometry.MARGIN_TOP
        margin_bottom = geometry.MARGIN_BOTTOM
        plot_height = height - margin_top - margin_bottom
        db_min = geometry.DISPLAY_DB_MIN
        db_max = geometry.DISPLAY_DB_MAX
        db_range = db_max - db_min

        def db_to_y(db: float) -> float:
            normalized = (db_max - db) / db_range
            return margin_top + normalized * plot_height

        def freq_to_x(freq: float) -> float:
            return geometry.frequency_to_x(freq, width, height)

        plot = cls._plot_rect(width, height)
        if is_plain_painter:
            if model.input_spectrum_db is not None:
                painter.save()
                painter.setClipRect(plot)
                cls._paint_analyser(painter, model, plot, width, height)
                painter.restore()
            curves = cls._cached_curves(model, width, height, dpr, show, font_key)
            if curves is not None:
                painter.drawPixmap(0, 0, curves)
            else:
                cls._paint_curves_foreground(painter, model, width, height, show)
        else:
            cls._paint_curves(painter, model, width, height, show)

        caption = cls.caption_layout(model, width, height)
        if caption is not None:
            cls._paint_label(painter, *caption, PALETTE.data_text)

        if model.band_markers and view.auto_eq:
            # Open rings on the Auto-EQ layer at its bands, or on the total without one.
            carrier = (
                model.correction_response_db
                if model.correction_response_db
                else model.total_response_db
            )
            painter.setPen(QPen(qcolor(PALETTE.data_marker), 1.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for frequency in model.band_markers:
                if not geometry.FREQUENCY_MIN_HZ <= frequency <= geometry.FREQUENCY_MAX_HZ:
                    continue
                above = bisect_left(model.freq_points, frequency)
                nearest_index = min(
                    range(max(above - 1, 0), min(above + 1, len(model.freq_points))),
                    key=lambda index: abs(model.freq_points[index] - frequency),
                )
                center = QPointF(freq_to_x(frequency), db_to_y(carrier[nearest_index]))
                painter.drawEllipse(center, cls.MARKER_RADIUS, cls.MARKER_RADIUS)

        if model.interaction_warnings:
            painter.save()
            painter.setClipRect(plot)
            half_w = cls.WARNING_TRIANGLE_HALF_WIDTH
            tri_h = cls.WARNING_TRIANGLE_HEIGHT
            tri_top = margin_top + 4.0
            high_font = painter_font(13, weight=QFont.Weight.DemiBold)
            mod_font = painter_font(13, weight=QFont.Weight.Medium)
            show_warn_labels = plot.width() >= cls.WARNING_MIN_LABEL_PLOT_WIDTH
            used_rects: list[QRectF] = []
            if caption is not None:
                used_rects.append(caption[1].adjusted(-4.0, -2.0, 4.0, 2.0))
            if (
                view.input_filter
                and cls._active_runs(model.input_filter_db)
                and plot.height() >= cls.HIGH_PASS_LABEL_MIN_PLOT_HEIGHT
            ):
                dx, dy = cls.HIGH_PASS_LABEL_OFFSET
                hp_metrics = QFontMetricsF(painter_font(cls.LABEL_PX))
                hp_w = hp_metrics.horizontalAdvance(cls.HIGH_PASS_LABEL)
                used_rects.append(
                    QRectF(plot.left() + dx - 2.0, plot.top() + dy - hp_metrics.ascent() - 2.0, hp_w + 4.0, hp_metrics.height() + 4.0)
                )
            # Pre-register all warning marker bounding boxes first so an earlier warning's
            # pill never collides with a neighboring warning's marker (e.g. 2.4 kHz vs 4.4 kHz).
            visible_warnings: list[tuple[EqInteractionWarning, float]] = []
            for warning in model.interaction_warnings[:6]:
                frequency = warning.frequency_hz
                if not geometry.FREQUENCY_MIN_HZ <= frequency <= geometry.FREQUENCY_MAX_HZ:
                    continue
                x = min(plot.right() - half_w - 1.0, max(plot.left() + half_w + 1.0, freq_to_x(frequency)))
                visible_warnings.append((warning, x))
                used_rects.append(QRectF(x - half_w - 3.0, tri_top - 2.0, 2.0 * half_w + 6.0, tri_h + 6.0))
            for warning, x in visible_warnings:
                frequency = warning.frequency_hz
                severity = getattr(warning, "severity", None)
                is_high = isinstance(severity, (int, float)) and severity >= 0.55
                warn_color = PALETTE.status_bad_text if is_high else PALETTE.data_warning
                pill_surface = PALETTE.status_bad_surface if is_high else PALETTE.status_warn_surface
                pill_border = PALETTE.status_bad_border if is_high else PALETTE.status_warn_border
                # Vertical guide linking the peak warning marker directly to the response curve.
                curve_db = model.response_at(frequency, show)
                curve_y = min(plot.bottom() - 4.0, max(tri_top + tri_h + 6.0, db_to_y(curve_db)))
                guide_pen = QPen(qcolor(warn_color, alpha=110 if is_high else 80), 1.0)
                guide_pen.setStyle(Qt.PenStyle.CustomDashLine)
                guide_pen.setDashPattern([3.0, 3.0] if is_high else [1.5, 3.5])
                painter.setPen(guide_pen)
                painter.drawLine(QLineF(x, tri_top + tri_h + 2.0, x, curve_y - 4.0))
                if is_high:
                    painter.setPen(QPen(qcolor(PALETTE.data_surface), 1.2))
                    painter.setBrush(qcolor(warn_color, alpha=235))
                    painter.drawEllipse(QPointF(x, curve_y), 3.4, 3.4)
                    # High severity: filled inverted coral-red warning triangle with subtle halo.
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(qcolor(warn_color, alpha=52))
                    painter.drawPolygon(
                        QPolygonF([
                            QPointF(x - half_w - 1.5, tri_top - 1.0),
                            QPointF(x + half_w + 1.5, tri_top - 1.0),
                            QPointF(x, tri_top + tri_h + 2.0),
                        ])
                    )
                    painter.setBrush(qcolor(warn_color, alpha=240))
                    painter.drawPolygon(
                        QPolygonF([
                            QPointF(x - half_w, tri_top),
                            QPointF(x + half_w, tri_top),
                            QPointF(x, tri_top + tri_h),
                        ])
                    )
                else:
                    painter.setPen(QPen(qcolor(warn_color, alpha=220), 1.4))
                    painter.setBrush(qcolor(PALETTE.data_surface))
                    painter.drawEllipse(QPointF(x, curve_y), 3.2, 3.2)
                    # Moderate severity: crisp amber diamond marker distinguishing caution from high severity.
                    cy = tri_top + tri_h * 0.5
                    r = half_w
                    painter.setPen(QPen(qcolor(warn_color, alpha=235), 1.5))
                    painter.setBrush(qcolor(pill_surface, alpha=230))
                    painter.drawPolygon(
                        QPolygonF([
                            QPointF(x, cy - r),
                            QPointF(x + r, cy),
                            QPointF(x, cy + r),
                            QPointF(x - r, cy),
                        ])
                    )
                if not show_warn_labels:
                    continue
                warn_font = high_font if is_high else mod_font
                warn_metrics = QFontMetricsF(warn_font)
                painter.setFont(warn_font)
                base_label = format_frequency_hz(frequency)
                mag_part = f" \u00b7 {curve_db:+.1f} dB" if abs(curve_db) >= 1.0 else ""
                if isinstance(severity, (int, float)):
                    sev_tag = "high" if is_high else "moderate"
                    labels_to_try: tuple[str, ...] = (
                        f"{base_label}{mag_part} \u00b7 {sev_tag}",
                        f"{base_label} \u00b7 {sev_tag}",
                        base_label,
                    )
                else:
                    labels_to_try = (f"{base_label}{mag_part}", base_label)
                placed = False
                for label in labels_to_try:
                    label_w = warn_metrics.horizontalAdvance(label)
                    label_h = warn_metrics.height()
                    pill_w = label_w + 12.0
                    pill_h = label_h + 4.0
                    label_y = tri_top + (tri_h - pill_h) / 2.0
                    candidates = (
                        QRectF(x + half_w + 6.0, label_y, pill_w, pill_h),
                        QRectF(x - half_w - 6.0 - pill_w, label_y, pill_w, pill_h),
                    )
                    for candidate in candidates:
                        if candidate.left() < plot.left() + 2.0 or candidate.right() > plot.right() - 2.0:
                            continue
                        if any(candidate.intersects(used) for used in used_rects):
                            continue
                        painter.setPen(QPen(qcolor(pill_border, alpha=210), 1.0))
                        painter.setBrush(qcolor(pill_surface, alpha=225))
                        painter.drawRoundedRect(candidate, 4.0, 4.0)
                        painter.setPen(qcolor(warn_color, alpha=245))
                        painter.drawText(
                            candidate,
                            Qt.AlignmentFlag.AlignCenter,
                            label,
                        )
                        used_rects.append(candidate.adjusted(-3.0, -1.0, 3.0, 1.0))
                        placed = True
                        break
                    if placed:
                        break
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.restore()

        if not handles or not view.bands:
            painter.restore()
            return
        ring = cls.HANDLE_RING_WIDTH
        surface_color = qcolor(PALETTE.data_surface)
        ring_pen = QPen(surface_color, ring)
        selected_ring_pen = QPen(qcolor(PALETTE.data_handle_selected), cls.SELECTION_RING_WIDTH)
        # The selected handle last, so its ring lies over its neighbours.
        selected_index = model.selected_band_index
        for index in sorted(range(len(model.bands)), key=lambda i: i == selected_index):
            x, y = model.band_handle_position(index, width, height)
            selected = index == selected_index
            filter_type = model.bands[index][0]
            enabled = bool(model.bands[index][5])
            color_hex = PALETTE.eq_band_colors[index % len(PALETTE.eq_band_colors)]
            fill = qcolor(color_hex)
            radius = geometry.SELECTED_HANDLE_RADIUS if selected else geometry.HANDLE_RADIUS
            center = QPointF(x, y)
            live_dot_y: float | None = None
            if (
                enabled
                and filter_type in geometry.GAIN_FILTER_TYPES
                and index < len(model.dynamic_band_specs)
            ):
                dyn_enabled, dyn_range_db, _dyn_threshold = model.dynamic_band_specs[index]
                if dyn_enabled and abs(dyn_range_db) >= cls.DYNAMIC_MIN_RANGE_DB:
                    ratio = (
                        geometry.SHELF_HANDLE_RATIO
                        if filter_type.endswith("_shelf")
                        else 1.0
                    )
                    base_db = model.handle_db[index]
                    target_y = min(
                        plot.bottom(),
                        max(
                            plot.top(),
                            geometry.gain_to_y(base_db + dyn_range_db * ratio, width, height),
                        ),
                    )
                    guide_pen = QPen(qcolor(color_hex, alpha=cls.DYNAMIC_GUIDE_ALPHA), cls.DYNAMIC_GUIDE_WIDTH)
                    guide_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                    painter.setPen(guide_pen)
                    painter.drawLine(QLineF(x, y, x, target_y))
                    half_tick = cls.DYNAMIC_TICK_WIDTH / 2.0
                    painter.drawLine(QLineF(x - half_tick, target_y, x + half_tick, target_y))
                    live_offset = (
                        model.dynamic_gains_db[index]
                        if index < len(model.dynamic_gains_db)
                        else 0.0
                    )
                    if model.eq_running and abs(live_offset) >= cls.DYNAMIC_MIN_OFFSET_DB:
                        live_y = min(
                            plot.bottom(),
                            max(
                                plot.top(),
                                geometry.gain_to_y(
                                    base_db + live_offset * ratio, width, height
                                ),
                            ),
                        )
                        stem_pen = QPen(
                            qcolor(color_hex, alpha=cls.DYNAMIC_STEM_ALPHA),
                            cls.DYNAMIC_STEM_WIDTH,
                        )
                        stem_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                        painter.setPen(stem_pen)
                        painter.drawLine(QLineF(x, y, x, live_y))
                        live_dot_y = live_y
            # A halo in the band's colour: faint under the pointer, stronger once it holds the handle.
            draw_r = (
                (7.2 if index + 1 >= 10 else 6.3) if selected else (7.0 if index + 1 >= 10 else 6.0)
            ) if enabled else radius
            draw_ring = 1.2 if enabled else ring
            held = index == model.pressed_band_index
            if held or index == model.hovered_band_index:
                halo_reach, halo_alpha = cls.HALO_HELD if held else cls.HALO_HOVER
                outer = geometry.SELECTION_RING_RADIUS if selected else draw_r + draw_ring
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(qcolor(color_hex, alpha=halo_alpha))
                painter.drawEllipse(center, outer + halo_reach, outer + halo_reach)
            if selected:
                if keyboard_focused:
                    inner_ring_pen = QPen(qcolor(PALETTE.data_handle_selected), 1.2)
                    painter.setPen(inner_ring_pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(
                        center,
                        geometry.SELECTION_RING_RADIUS - 2.0,
                        geometry.SELECTION_RING_RADIUS - 2.0,
                    )
                    focus_pen = QPen(qcolor(PALETTE.focus_ring), cls.HANDLE_FOCUS_RING_WIDTH)
                    painter.setPen(focus_pen)
                    painter.drawEllipse(
                        center, geometry.SELECTION_RING_RADIUS, geometry.SELECTION_RING_RADIUS
                    )
                else:
                    painter.setPen(selected_ring_pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(
                        center, geometry.SELECTION_RING_RADIUS, geometry.SELECTION_RING_RADIUS
                    )
            if selected or enabled:
                # Enabled Tone handles render as crisp numbered Pro-Q 4 discs cleanly inside
                # the hover halo and selection ring; disabled selected bands keep the hollow disc.
                painter.setPen(QPen(surface_color, draw_ring) if enabled else ring_pen)
                painter.setBrush(fill if enabled else surface_color)
                painter.drawEllipse(center, draw_r + draw_ring / 2, draw_r + draw_ring / 2)
                if enabled:
                    num_font = painter_font(12, weight=QFont.Weight.Bold)
                    painter.setFont(num_font)
                    painter.setPen(qcolor(PALETTE.text_on_data_color))
                    painter.drawText(
                        QRectF(x - draw_r, y - draw_r, draw_r * 2.0, draw_r * 2.0),
                        Qt.AlignmentFlag.AlignCenter,
                        str(index + 1),
                    )
            if not enabled:
                painter.setPen(QPen(fill, 1.5))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(center, radius, radius)
            if live_dot_y is not None:
                painter.setPen(QPen(surface_color, 1.0))
                painter.setBrush(qcolor(color_hex, alpha=cls.DYNAMIC_STEM_ALPHA))
                painter.drawEllipse(
                    QPointF(x, live_dot_y), cls.DYNAMIC_DOT_RADIUS, cls.DYNAMIC_DOT_RADIUS
                )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        cls._paint_readout(painter, model, width, height, show)
        painter.restore()

    @classmethod
    def _paint_regions(cls, painter: QPainter, width: int, height: int) -> None:
        """The strip of named regions over the plot, parted by thin dividers.

        Each name carries its hint under it when the plot is wide; a name that
        does not fit its region is left out.
        """
        geometry = cls.GEOMETRY
        top, bottom = cls.REGION_INSET, geometry.REGION_STRIP_HEIGHT - 2
        middle = (top + bottom) / 2
        plot_width, _plot_height = geometry.plot_size(width, height)
        hinted = plot_width >= geometry.HINT_MIN_PLOT_WIDTH
        title_font = painter_font(cls.REGION_PX, weight=QFont.Weight.DemiBold)
        hint_font = painter_font(13)
        room_for_title = QFontMetricsF(title_font).horizontalAdvance
        room_for_hint = QFontMetricsF(hint_font).horizontalAdvance
        painter.save()
        for index, (name, low_hz, high_hz, hint) in enumerate(geometry.REGIONS):
            left = geometry.frequency_to_x(low_hz, width, height)
            right = geometry.frequency_to_x(high_hz, width, height)
            if index:
                painter.setPen(QPen(qcolor(PALETTE.data_grid), 1))
                painter.drawLine(QLineF(int(left) + 0.5, top, int(left) + 0.5, bottom))
            room = right - left
            if room_for_title(name) >= room - 4:
                continue
            if hinted and room_for_hint(hint) < room - 4:
                painter.setFont(title_font)
                painter.setPen(qcolor(PALETTE.data_text, alpha=225))
                painter.drawText(
                    QRectF(left, top, room, middle - top),
                    Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, name,
                )
                painter.setFont(hint_font)
                painter.setPen(qcolor(PALETTE.data_text_muted))
                painter.drawText(
                    QRectF(left, middle, room, bottom - middle),
                    Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, hint,
                )
            else:
                painter.setFont(title_font)
                painter.setPen(qcolor(PALETTE.data_text, alpha=225))
                painter.drawText(
                    QRectF(left, top, room, bottom - top), Qt.AlignmentFlag.AlignCenter, name
                )
        painter.restore()

    @classmethod
    def _plot_rect(cls, width: float, height: float) -> QRectF:
        geometry = cls.GEOMETRY
        return QRectF(
            geometry.MARGIN_LEFT,
            geometry.MARGIN_TOP,
            *geometry.plot_size(width, height),
        )

    @classmethod
    def _label_font(cls) -> QFont:
        return painter_font(cls.LABEL_PX, weight=QFont.Weight.DemiBold)

    @classmethod
    def _label_size(cls, text: str) -> tuple[float, float]:
        metrics = QFontMetricsF(cls._label_font())
        pad_x, pad_y = cls.LABEL_PADDING
        return metrics.horizontalAdvance(text) + 2 * pad_x, metrics.height() + 2 * pad_y

    @classmethod
    def _curve_obstacle_points(
        cls, model: EQGraphModel, width: float, height: float, show: str
    ) -> list[tuple[float, float]]:
        """Sample the visible thick curve in pixel coordinates for readout collision avoidance."""
        view = graph_view(show)
        curve = (
            model.total_response_db
            if view.thick and show == "total"
            else model.tone_response_db
            if view.thick
            else model.correction_response_db
        )
        if not curve or len(curve) != len(model.freq_points):
            return []
        geometry = cls.GEOMETRY
        plot = cls._plot_rect(width, height)
        db_max = geometry.DISPLAY_DB_MAX
        db_range = db_max - geometry.DISPLAY_DB_MIN
        step = max(1, len(curve) // 120)
        pts: list[tuple[float, float]] = []
        for idx in range(0, len(curve), step):
            x = geometry.frequency_to_x(model.freq_points[idx], width, height)
            y = plot.top() + (db_max - curve[idx]) * plot.height() / db_range
            pts.append((x, y))
        return pts

    @classmethod
    def _place_handle_readout(
        cls,
        model: EQGraphModel,
        band_index: int,
        anchor: QPointF,
        box_width: float,
        box_height: float,
        plot: QRectF,
        width: float,
        height: float,
        show: str = "total",
    ) -> QRectF:
        """Place a band readout cleanly in open space without occluding handles, warnings, or the curve."""
        geometry = cls.GEOMETRY
        clearance = geometry.SELECTION_RING_RADIUS + cls.READOUT_GAP
        gap = cls.READOUT_GAP
        right_edge = plot.right() - box_width - 22.0
        # Reserve the top warning band when warnings exist so pills never collide with warning tags.
        warn_floor = plot.top() + (cls.WARNING_TRIANGLE_HEIGHT + 24.0 if model.interaction_warnings else 4.0)
        candidates = (
            (anchor.x() - box_width / 2.0, anchor.y() - clearance - box_height),
            (anchor.x() - gap - box_width, anchor.y() - clearance - box_height),
            (anchor.x() + gap, anchor.y() - clearance - box_height),
            (right_edge, anchor.y() - clearance - box_height - 26.0),
            (right_edge, anchor.y() - clearance - box_height - 52.0),
            (anchor.x() - box_width / 2.0, anchor.y() - clearance - box_height - 32.0),
            (anchor.x() - box_width / 2.0, anchor.y() - clearance - box_height - 60.0),
            (right_edge, warn_floor + 8.0),
            (anchor.x() - box_width / 2.0, anchor.y() + clearance),
            (anchor.x() - gap - box_width, anchor.y() + clearance),
            (anchor.x() + gap, anchor.y() + clearance),
            (right_edge, anchor.y() + clearance + 28.0),
        )
        selected_index = model.selected_band_index
        obstacles: list[QRectF] = []
        for idx in range(len(model.bands)):
            hx, hy = model.band_handle_position(idx, width, height)
            pad = (
                geometry.SELECTION_RING_RADIUS + 4.0
                if idx == band_index or idx == selected_index
                else geometry.HANDLE_RADIUS + 5.0
            )
            obstacles.append(QRectF(hx - pad, hy - pad, 2.0 * pad, 2.0 * pad))
        if model.interaction_warnings:
            for warning in model.interaction_warnings[:6]:
                freq = getattr(warning, "frequency_hz", 0.0)
                if geometry.FREQUENCY_MIN_HZ <= freq <= geometry.FREQUENCY_MAX_HZ:
                    wx = geometry.frequency_to_x(freq, width, height)
                    obstacles.append(QRectF(wx - 70.0, plot.top(), 140.0, cls.WARNING_TRIANGLE_HEIGHT + 24.0))

        curve_pts = cls._curve_obstacle_points(model, width, height, show)

        best_rect: QRectF | None = None
        best_cost = (10**9, 10**9, 10**9)
        for idx, (raw_x, raw_y) in enumerate(candidates):
            x = min(max(raw_x, plot.left() + 4.0), plot.right() - box_width - 16.0)
            y = min(max(raw_y, plot.top() + 4.0), plot.bottom() - box_height - 4.0)
            rect = QRectF(x, y, box_width, box_height)
            handle_hits = sum(1 for obstacle in obstacles if rect.intersects(obstacle))
            padded = rect.adjusted(-4.0, -5.0, 4.0, 5.0)
            curve_hits = sum(
                1 for cx, cy in curve_pts if padded.left() <= cx <= padded.right() and padded.top() <= cy <= padded.bottom()
            )
            cost = (handle_hits, curve_hits, idx)
            if cost < best_cost:
                best_cost = cost
                best_rect = rect
            if handle_hits == 0 and curve_hits == 0:
                return rect
        return best_rect if best_rect is not None else QRectF(plot.left(), plot.top(), box_width, box_height)

    @classmethod
    def readout_layout(
        cls, model: EQGraphModel, width: float, height: float, show: str = "total"
    ) -> tuple[str, QRectF] | None:
        """The readout's text and box: a dragged/hovered band's exact numbers, else the shown curve under the pointer.

        The box sits a fixed gap from its anchor, above and to the right, on
        the other side where that would leave the plot. When anchored to a band
        handle it sits cleanly above the ring and shifts away from neighbors.
        """
        geometry = cls.GEOMETRY
        view = graph_view(show)
        plot = cls._plot_rect(width, height)
        dragged = model.dragging_band_index
        if dragged is not None:
            text = model.band_readout(dragged)
            anchor = QPointF(*model.band_handle_position(dragged, width, height))
            box_width, box_height = cls._label_size(text)
            return text, cls._place_handle_readout(
                model, dragged, anchor, box_width, box_height, plot, width, height, show
            )
        if model.hover is not None and model.hovered_band_index is not None and view.bands:
            hovered_band = model.hovered_band_index
            text = model.band_readout(hovered_band)
            anchor = QPointF(*model.band_handle_position(hovered_band, width, height))
            box_width, box_height = cls._label_size(text)
            return text, cls._place_handle_readout(
                model, hovered_band, anchor, box_width, box_height, plot, width, height, show
            )
        if model.hover is not None:
            hover_x, hover_y = model.hover
            frequency = geometry.x_to_frequency(hover_x, width, height)
            level = round(model.response_at(frequency, show), 1)
            shown = f"{level:+.1f}" if level else "0.0"
            text = f"{format_frequency_hz(frequency, exact=True)}  {shown} dB"
            anchor = QPointF(hover_x, hover_y)
        else:
            return None
        box_width, box_height = cls._label_size(text)
        x = anchor.x() + cls.READOUT_GAP
        if x + box_width > plot.right():
            x = anchor.x() - cls.READOUT_GAP - box_width
        y = anchor.y() - cls.READOUT_GAP - box_height
        if y < plot.top():
            y = anchor.y() + cls.READOUT_GAP
        x = min(max(x, plot.left()), plot.right() - box_width)
        y = min(max(y, plot.top()), plot.bottom() - box_height)
        return text, QRectF(x, y, box_width, box_height)

    @classmethod
    def caption_layout(
        cls, model: EQGraphModel, width: float, height: float
    ) -> tuple[str, QRectF] | None:
        """The "EQ not running" caption in the first plot corner no handle is near."""
        text = model.not_running_label
        if not text:
            return None
        box_width, box_height = cls._label_size(text)
        plot = cls._plot_rect(width, height)
        inset = cls.CAPTION_INSET
        left, top = plot.left() + inset, plot.top() + inset
        right, bottom = plot.right() - box_width - inset, plot.bottom() - box_height - inset
        boxes = [
            QRectF(x, y, box_width, box_height)
            for x, y in ((right, top), (left, top), (right, bottom), (left, bottom))
        ]
        reach = cls.GEOMETRY.HANDLE_RADIUS + 2.0
        handles = [
            QPointF(*model.band_handle_position(index, width, height))
            for index in range(len(model.bands))
        ]
        free = next(
            (
                box
                for box in boxes
                if not any(
                    box.adjusted(-reach, -reach, reach, reach).contains(handle)
                    for handle in handles
                )
            ),
            boxes[0],
        )
        return text, free

    @classmethod
    def _paint_handle_leader(
        cls, painter: QPainter, anchor: QPointF, box: QRectF, band_index: int
    ) -> None:
        """Draw a subtle vertical leader when a handle readout shifts clear of the response curve."""
        ring_r = cls.GEOMETRY.SELECTION_RING_RADIUS + 3.0
        if box.bottom() < anchor.y() - ring_r - 6.0:
            sx = min(max(anchor.x(), box.left() + 8.0), box.right() - 8.0)
            y0, y1 = box.bottom() + 1.0, anchor.y() - ring_r
        elif box.top() > anchor.y() + ring_r + 6.0:
            sx = min(max(anchor.x(), box.left() + 8.0), box.right() - 8.0)
            y0, y1 = anchor.y() + ring_r, box.top() - 1.0
        else:
            return
        color = PALETTE.eq_band_colors[band_index % len(PALETTE.eq_band_colors)]
        painter.save()
        pen = QPen(qcolor(color, alpha=135), 1.0)
        pen.setStyle(Qt.PenStyle.CustomDashLine)
        pen.setDashPattern([2.5, 2.5])
        painter.setPen(pen)
        painter.drawLine(QLineF(sx, y0, anchor.x(), y1))
        painter.restore()

    @classmethod
    def _paint_label(
        cls, painter: QPainter, text: str, box: QRectF, color: str
    ) -> None:
        painter.save()
        painter.setFont(cls._label_font())
        painter.setPen(QPen(qcolor(PALETTE.border_strong), 1))
        painter.setBrush(qcolor(PALETTE.data_surface_raised))
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(qcolor(color))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    @classmethod
    def _format_handle_readout(cls, model: EQGraphModel, index: int) -> str:
        """Format a band handle readout with middle dots and 1-decimal Q matching the editor."""
        filter_type, frequency, gain, q, _slope, _enabled = model.bands[index]
        parts = [f"Band {index + 1}", format_frequency_hz(frequency, exact=True)]
        if filter_type in model.GAIN_FILTER_TYPES:
            parts.append(f"{gain:+.1f} dB" if abs(gain) >= 0.05 else "0.0 dB")
        if not filter_type.endswith("_pass"):
            parts.append(f"Q {q:.1f}")
        return " \u00b7 ".join(parts)

    @classmethod
    def _paint_readout(
        cls, painter: QPainter, model: EQGraphModel, width: int, height: int, show: str
    ) -> None:
        view = graph_view(show)
        dragged = model.dragging_band_index
        if dragged is not None:
            text = cls._format_handle_readout(model, dragged)
            anchor = QPointF(*model.band_handle_position(dragged, width, height))
            box_width, box_height = cls._label_size(text)
            plot = cls._plot_rect(width, height)
            box = cls._place_handle_readout(
                model, dragged, anchor, box_width, box_height, plot, width, height, show
            )
            cls._paint_handle_leader(painter, anchor, box, dragged)
            cls._paint_label(painter, text, box, PALETTE.data_text)
            return
        if model.hover is not None and model.hovered_band_index is not None and view.bands:
            hovered_band = model.hovered_band_index
            text = cls._format_handle_readout(model, hovered_band)
            anchor = QPointF(*model.band_handle_position(hovered_band, width, height))
            box_width, box_height = cls._label_size(text)
            plot = cls._plot_rect(width, height)
            box = cls._place_handle_readout(
                model, hovered_band, anchor, box_width, box_height, plot, width, height, show
            )
            cls._paint_handle_leader(painter, anchor, box, hovered_band)
            cls._paint_label(painter, text, box, PALETTE.data_text)
            return
        layout = cls.readout_layout(model, width, height, show)
        if layout is None:
            return
        if model.hover is not None:
            # A guide and a dot on the shown curve, so the number has a place on it.
            geometry = cls.GEOMETRY
            x, _y = model.hover
            plot = cls._plot_rect(width, height)
            db = model.response_at(geometry.x_to_frequency(x, width, height), show)
            curve_y = plot.top() + (geometry.DISPLAY_DB_MAX - db) * plot.height() / (
                geometry.DISPLAY_DB_MAX - geometry.DISPLAY_DB_MIN
            )
            painter.setPen(QPen(qcolor(PALETTE.data_text_muted, alpha=120), 1))
            painter.drawLine(QLineF(x, plot.top(), x, plot.bottom()))
            painter.setPen(QPen(qcolor(PALETTE.data_curve), 2))
            painter.setBrush(qcolor(PALETTE.data_surface))
            painter.drawEllipse(
                QPointF(x, min(max(curve_y, plot.top()), plot.bottom())), 3.5, 3.5
            )
        cls._paint_label(painter, *layout, PALETTE.data_text)

    @classmethod
    @lru_cache(maxsize=8)
    def _fill_gradient(cls, top: float, bottom: float, color: str) -> QLinearGradient:
        """The fill under the thick curve, built once for each plot and curve color."""
        fill = QLinearGradient(0.0, top, 0.0, bottom)
        fill.setColorAt(0.0, qcolor(color, alpha=0))
        fill.setColorAt(0.5, qcolor(color, alpha=cls.FILL_ALPHA))
        fill.setColorAt(1.0, qcolor(color, alpha=0))
        return fill

    @staticmethod
    def _active_runs(values: list[float]) -> list[range]:
        """Segments of one band's curve where it leaves the 0 dB axis.

        A bell is flat far from its centre; drawing that part would only lay a
        colored stripe over the axis. Each run keeps one point of the axis on
        either side so it still meets it. Segment ``i`` joins points ``i`` and
        ``i + 1``.
        """
        runs: list[range] = []
        first: int | None = None
        for index, db in enumerate(values):
            if abs(db) >= EQGraphRenderer.AXIS_TOLERANCE_DB:
                if first is None:
                    first = max(index - 1, 0)
            elif first is not None:
                runs.append(range(first, index))
                first = None
        if first is not None:
            runs.append(range(first, len(values) - 1))
        return runs

    @classmethod
    def _paint_analyser(
        cls, painter: QPainter, model: EQGraphModel, plot: QRectF, width: int, height: int
    ) -> None:
        """The input spectrum as an area from the plot's floor, behind every curve; nothing without one."""
        levels, frequencies = model.input_spectrum_db, model.input_spectrum_hz
        geometry = cls.GEOMETRY
        if levels is None or not len(levels) or max(levels) <= geometry.ANALYSER_FLOOR_DBFS:
            return
        # The first and last levels carry on to the plot's edges, so the area leaves no gap there.
        plot_width = plot.width()
        plot_height = plot.height()
        margin_left = geometry.MARGIN_LEFT
        margin_top = geometry.MARGIN_TOP
        f_min = geometry.FREQUENCY_MIN_HZ
        f_max = geometry.FREQUENCY_MAX_HZ
        log_min = math.log10(f_min)
        log_scale = plot_width / (math.log10(f_max) - log_min)
        zero_line = -geometry.DISPLAY_DB_MIN / (geometry.DISPLAY_DB_MAX - geometry.DISPLAY_DB_MIN)
        floor_dbfs = geometry.ANALYSER_FLOOR_DBFS
        inv_dbfs_span = zero_line / (geometry.ANALYSER_ZERO_LINE_DBFS - floor_dbfs)
        points = [
            QPointF(
                margin_left + (math.log10(f_max if frequency > f_max else (f_min if frequency < f_min else float(frequency))) - log_min) * log_scale,
                margin_top + plot_height * (1.0 - min(1.0, max(0.0, (float(level) - floor_dbfs) * inv_dbfs_span))),
            )
            for frequency, level in zip(frequencies, levels)
        ]
        points = [QPointF(plot.left(), points[0].y()), *points, QPointF(plot.right(), points[-1].y())]
        crest = min(point.y() for point in points)
        fill = QLinearGradient(0.0, crest, 0.0, plot.bottom())
        fill.setColorAt(0.0, qcolor(PALETTE.analyser_fill, alpha=cls.ANALYSER_FILL_TOP_ALPHA))
        fill.setColorAt(1.0, qcolor(PALETTE.analyser_fill, alpha=cls.ANALYSER_FILL_FLOOR_ALPHA))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPolygon(
            QPolygonF([QPointF(plot.left(), plot.bottom()), *points, QPointF(plot.right(), plot.bottom())])
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        line = QPen(qcolor(PALETTE.analyser_line), cls.ANALYSER_LINE_WIDTH)
        line.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(line)
        painter.drawPolyline(QPolygonF(points))
        if plot_width >= 300.0 and plot_height >= 120.0:
            # Separate the plot floor cleanly from the X-axis footer.
            baseline_y = int(plot.bottom()) - 1
            painter.setPen(QPen(qcolor(PALETTE.data_grid), 1))
            painter.drawLine(int(plot.left()), baseline_y, int(plot.right()), baseline_y)

    @classmethod
    def _paint_dynamic_excursions(
        cls,
        painter: QPainter,
        model: EQGraphModel,
        xs: list[float],
        ys,
        segments,
        pen,
    ) -> None:
        """Shade between static and live curves and draw the subtle static reference underneath."""
        if not model.eq_running:
            return
        selected = model.selected_band_index
        for index in sorted(range(len(model.band_curves_db)), key=lambda i: i == selected):
            if (
                index >= len(model.bands)
                or not model.bands[index][5]
                or index >= len(model.dynamic_gains_db)
                or abs(model.dynamic_gains_db[index]) < cls.DYNAMIC_MIN_OFFSET_DB
                or index >= len(model.static_band_curves_db)
            ):
                continue
            static_curve = model.static_band_curves_db[index]
            live_curve = model.band_curves_db[index]
            if not static_curve or not live_curve or len(static_curve) != len(xs) or len(live_curve) != len(xs):
                continue
            color_hex = PALETTE.eq_band_colors[index % len(PALETTE.eq_band_colors)]
            static_y = ys(static_curve)
            live_y = ys(live_curve)
            fill_alpha = (
                cls.DYNAMIC_FILL_SELECTED_ALPHA
                if index == selected
                else cls.DYNAMIC_FILL_ALPHA
            )
            polygon = QPolygonF(
                [QPointF(x, sy) for x, sy in zip(xs, static_y, strict=True)]
                + [
                    QPointF(x, ly)
                    for x, ly in reversed(list(zip(xs, live_y, strict=True)))
                ]
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(color_hex, alpha=fill_alpha))
            painter.drawPolygon(polygon)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setOpacity(cls.DYNAMIC_REF_OPACITY)
            painter.setPen(pen(color_hex, cls.BAND_WIDTH))
            for run in cls._active_runs(static_curve):
                painter.drawLines(segments(static_y, run))
            painter.setOpacity(1.0)

    @classmethod
    def _paint_curves(
        cls,
        painter: QPainter,
        model: EQGraphModel,
        width: int,
        height: int,
        show: str,
    ) -> None:
        """Draw the analyser behind the curves, then the curves foreground."""
        plot = cls._plot_rect(width, height)
        painter.save()
        painter.setClipRect(plot)
        cls._paint_analyser(painter, model, plot, width, height)
        painter.restore()
        cls._paint_curves_foreground(painter, model, width, height, show)

    @classmethod
    def _paint_curves_foreground(
        cls,
        painter: QPainter,
        model: EQGraphModel,
        width: int,
        height: int,
        show: str,
    ) -> None:
        """Draw, back to front: the fill, each band, the input filter, the thick curve, the Auto-EQ layer.

        The thick curve is the total, or with ``show`` "tone" the sum of the
        user's bands; "auto_eq" draws the Auto-EQ layer alone. With the EQ
        switch off the bands and the Auto-EQ layer are muted: they are what
        the EQ would do, and the total no longer includes them.
        """
        geometry = cls.GEOMETRY
        plot_width, plot_height = geometry.plot_size(width, height)
        top = geometry.MARGIN_TOP
        pixels_per_db = plot_height / (geometry.DISPLAY_DB_MAX - geometry.DISPLAY_DB_MIN)
        xs = cls._cached_xs(model, width, height)

        def ys(values: list[float]) -> list[float]:
            return [top + (geometry.DISPLAY_DB_MAX - db) * pixels_per_db for db in values]

        def segments(y: list[float], which=None) -> list[QLineF]:
            # Qt strokes a polyline with a slow general path, but draws plain
            # square-capped lines fast; the caps overlap, so the joins show no seam.
            return [
                QLineF(xs[i], y[i], xs[i + 1], y[i + 1])
                for i in (range(len(y) - 1) if which is None else which)
            ]

        def pen(color: str, line_width: float, cap=Qt.PenCapStyle.SquareCap) -> QPen:
            return QPen(
                qcolor(color),
                line_width,
                Qt.PenStyle.SolidLine,
                cap,
                Qt.PenJoinStyle.RoundJoin,
            )

        painter.save()
        plot = QRectF(geometry.MARGIN_LEFT, top, plot_width, plot_height)
        painter.setClipRect(plot)
        zero_y = top + geometry.DISPLAY_DB_MAX * pixels_per_db
        view = graph_view(show)
        thick = model.thick_response_db(show)
        # The tone is what the EQ would do; it is muted, as the bands are, when the EQ does not run.
        thick_muted = not view.input_filter and not model.eq_running
        if thick is not None:
            line = [QPointF(x, y) for x, y in zip(xs, ys(thick))]
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(cls._fill_gradient(plot.top(), plot.bottom(), PALETTE.data_curve))
            painter.setOpacity(cls.MUTED_OPACITY if thick_muted else 1.0)
            painter.drawPolygon(
                QPolygonF([QPointF(xs[0], zero_y), *line, QPointF(xs[-1], zero_y)])
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setOpacity(1.0)

        if view.bands:
            cls._paint_dynamic_excursions(painter, model, xs, ys, segments, pen)
            base_opacity = 1.0 if model.eq_running else cls.MUTED_OPACITY
            selected = model.selected_band_index
            hovered = model.hovered_band_index
            has_focus_band = selected is not None or hovered is not None
            fill_band = hovered if hovered is not None else selected
            if (
                fill_band is not None
                and 0 <= fill_band < len(model.band_curves_db)
                and model.band_curves_db[fill_band]
            ):
                fill_ys = ys(model.band_curves_db[fill_band])
                fill_color = PALETTE.eq_band_colors[fill_band % len(PALETTE.eq_band_colors)]
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(qcolor(fill_color, alpha=cls.SELECTED_BAND_FILL_ALPHA))
                painter.setOpacity(base_opacity)
                painter.drawPolygon(
                    QPolygonF(
                        [QPointF(xs[0], zero_y)]
                        + [QPointF(x, y) for x, y in zip(xs, fill_ys, strict=True)]
                        + [QPointF(xs[-1], zero_y)]
                    )
                )
                painter.setBrush(Qt.BrushStyle.NoBrush)
            # Unselected bands stay subtle context; selected then hovered draw on top.
            for index in sorted(
                range(len(model.band_curves_db)),
                key=lambda i: (i == hovered, i == selected),
            ):
                curve = model.band_curves_db[index]
                if not curve:
                    continue
                is_active = index == selected or index == hovered
                painter.setOpacity(
                    base_opacity
                    if (is_active or not has_focus_band)
                    else base_opacity * cls.UNSELECTED_BAND_OPACITY
                )
                painter.setPen(
                    pen(
                        PALETTE.eq_band_colors[index % len(PALETTE.eq_band_colors)],
                        cls.SELECTED_BAND_WIDTH if is_active else cls.BAND_WIDTH,
                    )
                )
                for run in cls._active_runs(curve):
                    painter.drawLines(segments(ys(curve), run))
            painter.setOpacity(1.0)

        if view.input_filter:
            # Uniform crisp round dots at every alternate segment midpoint: stays dotted even
            # on the steep 80 Hz roll-off and matches the legend without merging with Auto-EQ.
            conditioning = ys(model.input_filter_db)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor(PALETTE.data_text_muted))
            runs = cls._active_runs(model.input_filter_db)
            max_seg = len(xs) - 1
            for run in runs:
                for i in run[::2]:
                    if i >= max_seg:
                        break
                    mx = 0.5 * (xs[i] + xs[i + 1])
                    my = 0.5 * (conditioning[i] + conditioning[i + 1])
                    painter.drawEllipse(QPointF(mx, my), 1.35, 1.35)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            if runs and plot.height() >= cls.HIGH_PASS_LABEL_MIN_PLOT_HEIGHT:
                # Named top-left inside the plot, clear of the bottom analyser fill.
                painter.setFont(painter_font(cls.LABEL_PX))
                painter.setPen(qcolor(PALETTE.data_text_muted))
                dx, dy = cls.HIGH_PASS_LABEL_OFFSET
                painter.drawText(
                    QPointF(plot.left() + dx, plot.top() + dy),
                    cls.HIGH_PASS_LABEL,
                )

        if thick is not None:
            painter.setOpacity(cls.MUTED_OPACITY if thick_muted else 1.0)
            for glow_width, alpha in cls.GLOW:
                glow = QPen(qcolor(PALETTE.data_curve, alpha=alpha), glow_width)
                glow.setCapStyle(Qt.PenCapStyle.RoundCap)
                glow.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(glow)
                painter.drawPolyline(QPolygonF(line))
            painter.setPen(pen(PALETTE.data_curve, cls.TOTAL_WIDTH, Qt.PenCapStyle.RoundCap))
            painter.drawPolyline(QPolygonF(line))
            painter.setOpacity(1.0)

        if model.correction_response_db and view.auto_eq:
            # Dashed by leaving out every third segment, which costs a fraction
            # of stroking a dashed polyline. The dark casing keeps the dashes
            # visible on top of the total when the tone layer is flat and the
            # two coincide.
            if not model.eq_running:
                painter.setOpacity(cls.MUTED_OPACITY)
            correction = ys(model.correction_response_db)
            dashes = segments(correction, [i for i in range(len(xs) - 1) if i % 3 != 2])
            painter.setPen(pen(PALETTE.data_surface, cls.CASING_WIDTH))
            painter.drawLines(dashes)
            painter.setPen(pen(PALETTE.data_text, cls.BAND_WIDTH))
            painter.drawLines(dashes)
        painter.restore()

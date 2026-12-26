"""Zero-NumPy numeric buffer helpers built on Python's stdlib ``array`` and ``math``.

These helpers replace runtime NumPy container operations across ``mic_eq`` so the
shipped application no longer depends on ``numpy`` or ``libscipy_openblas``. All
functions accept ``array.array``, ``memoryview``, ``list``/``tuple``, and (in dev
tests and evaluation tools) ``numpy.ndarray`` via the PEP 3118 buffer protocol.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable, Iterator, Sequence
import math
import statistics
from typing import Any, Protocol, TypeAlias, cast


class _NumericBuffer(Protocol):
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[Any]: ...
    def __getitem__(self, index: Any, /) -> Any: ...
    def __buffer__(self, flags: int, /) -> memoryview: ...


FloatBuffer: TypeAlias = array[float]
FloatInput: TypeAlias = array[Any] | _NumericBuffer | Sequence[float]


def empty_f32() -> array:
    """Return an empty C-contiguous float32 array."""
    return array("f")


def empty_f64() -> array:
    """Return an empty C-contiguous float64 array."""
    return array("d")


def zeros_f32(length: int) -> array:
    """Return a zero-initialized float32 array of ``length`` elements."""
    if length <= 0:
        return array("f")
    out = array("f")
    out.frombytes(bytes(length * 4))
    return out


def zeros_f64(length: int) -> array:
    """Return a zero-initialized float64 array of ``length`` elements."""
    if length <= 0:
        return array("d")
    out = array("d")
    out.frombytes(bytes(length * 8))
    return out


_NUMERIC_MV_FORMATS = frozenset(("f", "d", "b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "?"))
_INT_MV_FORMATS = frozenset(("b", "B", "h", "H", "i", "I", "l", "L", "q", "Q", "?"))


def _iter_flat_numbers(data: Any) -> Iterable[float]:
    """Yield numeric values in C order from nested sequences or buffers."""
    if isinstance(data, (int, float, bool)):
        yield float(data)
        return
    if isinstance(data, array):
        yield from data
        return
    if isinstance(data, memoryview):
        if data.ndim <= 1:
            yield from data
        else:
            yield from data.cast("B") if data.format == "B" else _iter_flat_numbers(data.tolist())
        return
    if hasattr(data, "__buffer__") or hasattr(data, "__array_interface__"):
        try:
            mv = memoryview(data)
        except TypeError:
            mv = None
        if mv is not None:
            try:
                if mv.ndim == 0:
                    yield float(cast(Any, mv.tolist()))
                    return
                if mv.ndim == 1 and mv.format in _NUMERIC_MV_FORMATS:
                    yield from mv
                    return
                yield from _iter_flat_numbers(mv.tolist())
                return
            finally:
                mv.release()
    for item in data:
        if isinstance(item, (int, float, bool)):
            yield float(item)
        else:
            yield from _iter_flat_numbers(item)


def as_f32_array(data: Any, *, copy: bool = False) -> array:
    """Convert a 1D/N-D buffer or sequence to a flat C-contiguous ``array('f')``."""
    if isinstance(data, array):
        if data.typecode == "f":
            return array("f", data) if copy else data
        if data.typecode not in ("u", "w"):
            return array("f", data)
    if not isinstance(data, (bytes, bytearray, str)):
        try:
            mv = memoryview(data)
        except TypeError:
            mv = None
        if mv is not None:
            try:
                if mv.format == "f" and mv.c_contiguous:
                    out = array("f")
                    if mv.nbytes:
                        out.frombytes(mv.cast("B") if mv.ndim >= 1 else mv.tobytes("C"))
                    return out
                if mv.ndim == 1 and mv.format in _NUMERIC_MV_FORMATS:
                    return array("f", mv)
            finally:
                mv.release()
    if isinstance(data, (list, tuple)):
        try:
            return array("f", data)
        except TypeError:
            pass
    return array("f", _iter_flat_numbers(data))


def as_f64_array(data: Any, *, copy: bool = False) -> array:
    """Convert a 1D/N-D buffer or sequence to a flat C-contiguous ``array('d')``."""
    if isinstance(data, array):
        if data.typecode == "d":
            return array("d", data) if copy else data
        if data.typecode not in ("u", "w"):
            return array("d", data)
    if not isinstance(data, (bytes, bytearray, str)):
        try:
            mv = memoryview(data)
        except TypeError:
            mv = None
        if mv is not None:
            try:
                if mv.format == "d" and mv.c_contiguous:
                    out = array("d")
                    if mv.nbytes:
                        out.frombytes(mv.cast("B") if mv.ndim >= 1 else mv.tobytes("C"))
                    return out
                if mv.ndim == 1 and mv.format in _NUMERIC_MV_FORMATS:
                    return array("d", mv)
            finally:
                mv.release()
    if isinstance(data, (list, tuple)):
        try:
            return array("d", data)
        except TypeError:
            pass
    return array("d", _iter_flat_numbers(data))


def as_i64_array(data: Any, *, copy: bool = False) -> array:
    """Convert a 1D/N-D buffer or sequence to a flat C-contiguous ``array('q')``."""
    if isinstance(data, array):
        if data.typecode == "q":
            return array("q", data) if copy else data
        if data.typecode in ("f", "d"):
            return array("q", (int(v) for v in data))
        if data.typecode not in ("u", "w"):
            try:
                return array("q", data)
            except (TypeError, OverflowError):
                pass
    if not isinstance(data, (bytes, bytearray, str)):
        try:
            mv = memoryview(data)
        except TypeError:
            mv = None
        if mv is not None:
            try:
                if mv.format == "q" and mv.c_contiguous:
                    out = array("q")
                    if mv.nbytes:
                        out.frombytes(mv.cast("B") if mv.ndim >= 1 else mv.tobytes("C"))
                    return out
                if mv.ndim == 1 and mv.format in _INT_MV_FORMATS:
                    try:
                        return array("q", mv)
                    except (TypeError, OverflowError):
                        pass
                if mv.ndim == 1 and mv.format in ("f", "d"):
                    return array("q", (int(v) for v in mv))
            finally:
                mv.release()
    if isinstance(data, (list, tuple)):
        try:
            return array("q", data)
        except (TypeError, OverflowError):
            pass
    return array("q", (int(v) for v in _iter_flat_numbers(data)))


def as_bool_list(data: Any) -> list[bool]:
    """Convert a 1D buffer or sequence to ``list[bool]``."""
    if isinstance(data, list) and all(isinstance(v, bool) for v in data):
        return data
    return [bool(v) for v in _iter_flat_numbers(data)]


def all_finite(data: Any) -> bool:
    """Return True if every element in ``data`` is finite (matches ``np.isfinite(x).all()``)."""
    return all(math.isfinite(v) for v in _iter_flat_numbers(data))


def geomspace(start: float, stop: float, num: int) -> array:
    """Return ``num`` logarithmically spaced float64 points from ``start`` to ``stop`` inclusive."""
    if num <= 0:
        return array("d")
    if num == 1:
        return array("d", [float(start)])
    log_start = math.log(float(start))
    log_stop = math.log(float(stop))
    step = (log_stop - log_start) / float(num - 1)
    vals = [math.exp(log_start + step * i) for i in range(num)]
    vals[0] = float(start)
    vals[-1] = float(stop)
    return array("d", vals)


def clip_scalar(value: float, low: float, high: float) -> float:
    """Clamp a scalar float to ``[low, high]`` (preserving NaN)."""
    v = float(value)
    if math.isnan(v):
        return v
    if v < low:
        return float(low)
    if v > high:
        return float(high)
    return v


def median_float(values: Sequence[float] | Iterable[float]) -> float:
    """Return the median of a non-empty sequence of numbers as ``float``."""
    return float(statistics.median(values))


def allclose(a: Any, b: Any, *, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    """Elementwise approximate equality matching ``np.allclose`` semantics for 1D/flat values."""
    va = list(_iter_flat_numbers(a))
    vb = list(_iter_flat_numbers(b))
    if len(va) != len(vb):
        return False
    for x, y in zip(va, vb, strict=True):
        if math.isnan(x) or math.isnan(y):
            return False
        if x == y:
            continue
        if math.isinf(x) or math.isinf(y):
            return False
        if abs(x - y) > atol + rtol * abs(y):
            return False
    return True


def rms_and_peak_db(samples: Any, *, floor: float = 1e-6) -> tuple[float, float]:
    """Compute ``(rms_db, peak_db)`` over a non-empty float buffer."""
    arr = as_f32_array(samples)
    if not arr:
        floor_db = 20.0 * math.log10(floor)
        return floor_db, floor_db
    sum_sq = 0.0
    peak = 0.0
    for s in arr:
        v = float(s)
        sum_sq += v * v
        a = abs(v)
        if a > peak:
            peak = a
    rms = math.sqrt(sum_sq / len(arr))
    return 20.0 * math.log10(max(rms, floor)), 20.0 * math.log10(max(peak, floor))

"""Differential tests comparing Rust config JSON codecs against stdlib json."""

from __future__ import annotations

import itertools
import json
import math
import random
import struct
from typing import Any

import pytest

from mic_eq import mic_eq_core

MAX_JSON_DEPTH = 128

INDENT_OPTIONS = (None, 0, 2, 4)
SORT_KEYS_OPTIONS = (False, True)
ENSURE_ASCII_OPTIONS = (False, True)
DUMP_OPTION_COMBOS = list(
    itertools.product(INDENT_OPTIONS, SORT_KEYS_OPTIONS, ENSURE_ASCII_OPTIONS)
)

SPECIAL_FLOATS = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.1,
    0.2,
    0.3,
    1e-4,
    -1e-4,
    math.nextafter(1e-4, 0.0),
    1e-5,
    -1e-5,
    1e15,
    math.nextafter(1e16, 0.0),
    1e16,
    -1e16,
    5e-324,
    -5e-324,
    2.2250738585072014e-308,
    1.7976931348623157e308,
    -1.7976931348623157e308,
    math.pi,
    -math.pi,
    math.e,
]

SPECIAL_STRINGS = [
    "",
    "plain ascii",
    "".join(chr(c) for c in range(0x20)),
    '"\\/\b\f\n\r\t\x7f',
    "caf\u00e9",
    "\u4e2d\u6587\u65e5\u672c\u8a9e",
    "\u2603\u2764\ufeff\u2028\u2029",
    "\U0001f600\U0001d11e\U0010ffff",
    "mixed\x00\u00e9\U0001f680\"\\\nend",
]

BOUNDARY_INTS = [
    0,
    1,
    -1,
    42,
    -(1 << 63),
    (1 << 63) - 1,
    -(1 << 63) - 1,
    1 << 63,
    10**50,
    -(10**50),
    10**400,
    -(10**400),
]


def _stdlib_dumps(value: Any, *, indent: int | None, sort_keys: bool, ensure_ascii: bool) -> str:
    separators = (",", ":") if indent is None else (",", ": ")
    return json.dumps(
        value,
        indent=indent,
        sort_keys=sort_keys,
        ensure_ascii=ensure_ascii,
        allow_nan=False,
        separators=separators,
    )


def _assert_same_value(actual: Any, expected: Any, *, sorted_keys: bool = False) -> None:
    assert type(actual) is type(expected), f"type mismatch: {actual!r} ({type(actual)}) vs {expected!r} ({type(expected)})"
    if isinstance(expected, float):
        assert math.isfinite(actual) and math.isfinite(expected)
        assert actual == expected
        assert math.copysign(1.0, actual) == math.copysign(1.0, expected)
        assert struct.pack("<d", actual) == struct.pack("<d", expected)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for item_actual, item_expected in zip(actual, expected, strict=True):
            _assert_same_value(item_actual, item_expected, sorted_keys=sorted_keys)
    elif isinstance(expected, dict):
        expected_keys = sorted(expected.keys()) if sorted_keys else list(expected.keys())
        assert list(actual.keys()) == expected_keys
        for key in expected_keys:
            _assert_same_value(actual[key], expected[key], sorted_keys=sorted_keys)
    else:
        assert actual == expected


def _seeded_finite_floats(seed: int, count: int) -> list[float]:
    rng = random.Random(seed)
    floats: list[float] = []
    while len(floats) < count:
        bits = rng.getrandbits(64)
        exponent = (bits >> 52) & 0x7FF
        if exponent == 0x7FF:
            continue
        value = struct.unpack("<d", struct.pack("<Q", bits))[0]
        assert math.isfinite(value)
        floats.append(value)
    return floats


def _random_string(rng: random.Random) -> str:
    length = rng.randint(0, 12)
    chars: list[str] = []
    for _ in range(length):
        bucket = rng.randrange(5)
        if bucket == 0:
            chars.append(chr(rng.randint(0, 0x1F)))
        elif bucket == 1:
            chars.append(rng.choice(['"', "\\", "/", "\x7f", "'", ":", ",", "{", "}"]))
        elif bucket == 2:
            chars.append(chr(rng.randint(0x20, 0x7E)))
        elif bucket == 3:
            cp = rng.randint(0x80, 0xFFFF)
            while 0xD800 <= cp <= 0xDFFF:
                cp = rng.randint(0x80, 0xFFFF)
            chars.append(chr(cp))
        else:
            chars.append(chr(rng.randint(0x10000, 0x10FFFF)))
    return "".join(chars)


def _random_json_tree(rng: random.Random, depth: int = 0) -> Any:
    if depth >= 10:
        kind = rng.randrange(5)
    else:
        kind = rng.randrange(7)
    if kind == 0:
        return None
    if kind == 1:
        return rng.choice((True, False))
    if kind == 2:
        return rng.choice(BOUNDARY_INTS) if rng.random() < 0.25 else rng.randint(-10**9, 10**9)
    if kind == 3:
        if rng.random() < 0.25:
            return rng.choice(SPECIAL_FLOATS)
        bits = rng.getrandbits(64)
        while ((bits >> 52) & 0x7FF) == 0x7FF:
            bits = rng.getrandbits(64)
        return struct.unpack("<d", struct.pack("<Q", bits))[0]
    if kind == 4:
        return _random_string(rng)
    if kind == 5:
        size = rng.randint(0, 4)
        return [_random_json_tree(rng, depth + 1) for _ in range(size)]
    size = rng.randint(0, 4)
    return {_random_string(rng): _random_json_tree(rng, depth + 1) for _ in range(size)}


@pytest.mark.parametrize(("indent", "sort_keys", "ensure_ascii"), DUMP_OPTION_COMBOS)
def test_dumps_matches_stdlib_across_all_option_combinations(
    indent: int | None, sort_keys: bool, ensure_ascii: bool
) -> None:
    payload = {
        "z_unicode": SPECIAL_STRINGS,
        "a_ints": BOUNDARY_INTS,
        "m_floats": SPECIAL_FLOATS,
        "b_bools": [True, False, None],
        "\u4e2d\u6587": {"\U0001f600": -0.0, "\x00": 0.0, "nested": [[], {}]},
        "empty_obj": {},
        "empty_arr": [],
    }

    expected = _stdlib_dumps(payload, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
    actual = mic_eq_core.config_json_dumps(
        payload, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii
    )
    assert actual == expected
    _assert_same_value(mic_eq_core.config_json_loads(actual), json.loads(expected))


def test_special_and_seeded_finite_floats_match_stdlib_including_negative_zero() -> None:
    values = SPECIAL_FLOATS + _seeded_finite_floats(seed=20261226, count=500)
    assert len(values) == len(SPECIAL_FLOATS) + 500
    assert any(v == 0.0 and math.copysign(1.0, v) < 0.0 for v in values)

    for value in values:
        expected_text = _stdlib_dumps(value, indent=None, sort_keys=False, ensure_ascii=True)
        actual_text = mic_eq_core.config_json_dumps(
            value, indent=None, sort_keys=False, ensure_ascii=True
        )
        assert actual_text == expected_text
        _assert_same_value(mic_eq_core.config_json_loads(expected_text), json.loads(expected_text))
        _assert_same_value(mic_eq_core.config_json_loads(actual_text), value)


def test_strings_controls_bmp_astral_and_surrogate_pairs() -> None:
    for text in SPECIAL_STRINGS:
        for ensure_ascii in ENSURE_ASCII_OPTIONS:
            encoded = _stdlib_dumps(text, indent=None, sort_keys=False, ensure_ascii=ensure_ascii)
            assert mic_eq_core.config_json_dumps(text, ensure_ascii=ensure_ascii) == encoded
            _assert_same_value(mic_eq_core.config_json_loads(encoded), json.loads(encoded))

    # Valid UTF-16 surrogate pair escape sequence decodes to U+1F600.
    surrogate_pair_json = '"\\ud83d\\ude00"'
    _assert_same_value(
        mic_eq_core.config_json_loads(surrogate_pair_json),
        json.loads(surrogate_pair_json),
    )


def test_i64_boundaries_bigints_and_negative_zero_integer() -> None:
    for value in BOUNDARY_INTS:
        encoded = _stdlib_dumps(value, indent=None, sort_keys=False, ensure_ascii=True)
        assert mic_eq_core.config_json_dumps(value) == encoded
        _assert_same_value(mic_eq_core.config_json_loads(encoded), json.loads(encoded))

    _assert_same_value(mic_eq_core.config_json_loads("-0"), json.loads("-0"))


def test_duplicate_object_keys_use_last_value_matching_stdlib() -> None:
    text = '{"a": 1, "b": 2, "a": 3, "c": {"k": "first", "k": "last"}, "a": 4}'
    _assert_same_value(mic_eq_core.config_json_loads(text), json.loads(text))


def test_300_seeded_random_json_trees_match_stdlib() -> None:
    rng = random.Random(1337007)
    for idx in range(300):
        tree = _random_json_tree(rng)
        indent, sort_keys, ensure_ascii = DUMP_OPTION_COMBOS[idx % len(DUMP_OPTION_COMBOS)]
        expected = _stdlib_dumps(tree, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii)
        actual = mic_eq_core.config_json_dumps(
            tree, indent=indent, sort_keys=sort_keys, ensure_ascii=ensure_ascii
        )
        assert actual == expected
        _assert_same_value(mic_eq_core.config_json_loads(expected), json.loads(expected))
        _assert_same_value(mic_eq_core.config_json_loads(actual), tree, sorted_keys=sort_keys)


@pytest.mark.parametrize("bad_json", ["NaN", "Infinity", "-Infinity", "-NaN", '{"x": NaN}', "[Infinity]"])
def test_strict_loads_rejects_non_standard_constants(bad_json: str) -> None:
    with pytest.raises(ValueError):
        mic_eq_core.config_json_loads(bad_json)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf"), {"x": float("nan")}])
def test_strict_dumps_rejects_non_finite_floats(bad_value: Any) -> None:
    with pytest.raises(ValueError):
        mic_eq_core.config_json_dumps(bad_value)


@pytest.mark.parametrize("overflow_json", ["1e999", "-1e999", '{"n": 1e309}'])
def test_strict_loads_rejects_non_finite_float_overflow(overflow_json: str) -> None:
    with pytest.raises(ValueError):
        mic_eq_core.config_json_loads(overflow_json)


@pytest.mark.parametrize(
    "bad_surrogate_json",
    [
        '"\\ud800"',
        '"\\udfff"',
        '"\\ud800\\u0041"',
        '"\\ud800\\ud800"',
    ],
)
def test_strict_loads_rejects_lone_surrogates(bad_surrogate_json: str) -> None:
    with pytest.raises(ValueError):
        mic_eq_core.config_json_loads(bad_surrogate_json)


def test_strict_depth_limit_enforced_for_loads_and_dumps() -> None:
    ok_arrays = "[" * MAX_JSON_DEPTH + "]" * MAX_JSON_DEPTH
    too_deep_arrays = "[" * (MAX_JSON_DEPTH + 1) + "]" * (MAX_JSON_DEPTH + 1)

    parsed = mic_eq_core.config_json_loads(ok_arrays)
    assert isinstance(parsed, list)
    with pytest.raises(ValueError, match="depth"):
        mic_eq_core.config_json_loads(too_deep_arrays)

    ok_objects = '{"a":' * MAX_JSON_DEPTH + "1" + "}" * MAX_JSON_DEPTH
    too_deep_objects = '{"a":' * (MAX_JSON_DEPTH + 1) + "1" + "}" * (MAX_JSON_DEPTH + 1)
    parsed_obj = mic_eq_core.config_json_loads(ok_objects)
    assert isinstance(parsed_obj, dict)
    with pytest.raises(ValueError, match="depth"):
        mic_eq_core.config_json_loads(too_deep_objects)

    nested_ok: Any = 0
    for _ in range(MAX_JSON_DEPTH):
        nested_ok = [nested_ok]
    assert mic_eq_core.config_json_dumps(nested_ok) == "[" * MAX_JSON_DEPTH + "0" + "]" * MAX_JSON_DEPTH

    nested_too_deep = [nested_ok]
    with pytest.raises(ValueError, match="depth"):
        mic_eq_core.config_json_dumps(nested_too_deep)

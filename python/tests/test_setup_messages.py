"""The plain wording for the reasons the setup analysis gives."""

from __future__ import annotations

import ast
import functools
import re
from pathlib import Path

import pytest

from mic_eq.ui.setup_messages import is_mapped, plain_error, plain_reason, plain_reasons

REPO_ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = Path(__file__).resolve().parents[1] / "mic_eq" / "analysis"
RUST_ANALYSIS = REPO_ROOT / "rust-core" / "src" / "analysis"
MODULES = (
    "voice_setup.py",
    "noise_reference.py",
    "failure_detection.py",
    "joint_tuning.py",
    "compressor_calibration.py",
    "auto_eq_parts/optimizer.py",
    "auto_eq_parts/headroom.py",
)
RUST_MODULES = (
    "noise_reference.rs",
    "failure_detection.rs",
    "joint_tuning.rs",
    "compressor_cal.rs",
    "optimizer.rs",
    "headroom.rs",
    "voice_setup_features.rs",
    "voice_setup_verify.rs",
    "voice_setup.rs",
)
_RUST_PUSH_REASON_RE = re.compile(
    r"\b(?P<recv>[A-Za-z0-9_]*reasons[A-Za-z0-9_]*)\s*\.push\(\s*(?:format!\(\s*)?\"(?P<lit>(?:[^\"\\]|\\.)*)\"",
    re.DOTALL,
)
_RUST_UNAVAILABLE_RE = re.compile(
    r"\bunavailable_result\([^;]*?\"(?P<lit>(?:[^\"\\]|\\.)*)\"",
    re.DOTALL,
)
_RUST_HELPER_REASON_RE = re.compile(
    r"(?<!fn )\b(?:verification_outcome|add_abstention)\([^;]*?\"(?P<lit>(?:[^\"\\]|\\.)*)\"",
    re.DOTALL,
)
_RUST_COMP_P95_FN_RE = re.compile(
    r"pub fn compressor_p95_target_status\b.*?\n\}",
    re.DOTALL,
)
_RUST_SOME_STR_RE = re.compile(
    r"Some\(\s*(?:format!\(\s*)?\"(?P<lit>(?:[^\"\\]|\\.)*)\"",
    re.DOTALL,
)
_RUST_FMT_PLACEHOLDER_RE = re.compile(r"\{[^{}]*\}")
# Words the analysis uses among itself that a person setting up a microphone should not meet.
JARGON = (
    "p95", "VAD", "dBTP", "candidate", "holdout", "held-out", "incumbent", "stationary",
    "transient", "full-chain", "DSP", "SNR", "predefined", "validation", "pre-gain",
)


def _sample(node: ast.AST) -> str:
    """The text a literal reason produces, with every formatted value as 1.5."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            str(part.value) if isinstance(part, ast.Constant) else "1.5" for part in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _sample(node.left) + _sample(node.right)
    return "1.5"


def _literals(node: ast.AST) -> list[str]:
    """Every reason text an expression can produce."""
    if isinstance(node, ast.IfExp):
        return _literals(node.body) + _literals(node.orelse)
    if isinstance(node, ast.Dict):
        return [text for value in node.values for text in _literals(value)]
    if isinstance(node, ast.GeneratorExp):
        return _literals(node.elt)
    if isinstance(node, ast.Subscript):
        return _literals(node.value)
    if isinstance(node, (ast.List, ast.Tuple)):
        return [text for element in node.elts for text in _literals(element)]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join":
        return [text for arg in node.args for text in _literals(arg)]
    if isinstance(node, ast.Constant):
        return [node.value] if isinstance(node.value, str) else []
    if isinstance(node, (ast.JoinedStr, ast.BinOp)):
        return [_sample(node)]
    return []


def _name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


@functools.cache
def _reason_literals() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}

    def add(module: str, texts: list[str]) -> None:
        for text in texts:
            # Codes such as "accepted" are not sentences, and a bare placeholder says nothing.
            if " " in text.strip() and text.strip("1.5 :") != "":
                found.setdefault(text, set()).add(module)

    for module in MODULES:
        tree = ast.parse((ANALYSIS / module).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = _name(node.func)
                receiver = _name(node.func.value) if isinstance(node.func, ast.Attribute) else ""
                if name in ("append", "extend") and "reasons" in receiver:
                    # Findings kept for a log or a developer, not for the person.
                    if receiver not in ("hard_fail_reasons", "soft_failures"):
                        add(module, [t for arg in node.args for t in _literals(arg)])
                elif name == "_verification_outcome" and len(node.args) > 1:
                    add(module, _literals(node.args[1]))
                elif name == "_add_abstention" and len(node.args) > 1:
                    add(module, _literals(node.args[1]))
                elif name == "_unavailable_result":
                    for keyword in node.keywords:
                        if keyword.arg == "reason":
                            add(module, _literals(keyword.value))
            elif isinstance(node, ast.Assign) and module in (
                "failure_detection.py",
                "auto_eq_parts/headroom.py",
            ):
                if any(_name(target) == "reason" for target in node.targets):
                    add(module, _literals(node.value))
            elif isinstance(node, ast.FunctionDef) and node.name == "_compressor_p95_target_status":
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Return) and isinstance(inner.value, ast.Tuple):
                        add(module, _literals(inner.value.elts[1]))
    for rust_module in RUST_MODULES:
        rust_path = RUST_ANALYSIS / rust_module
        if not rust_path.exists():
            continue
        source = rust_path.read_text(encoding="utf-8").split("#[cfg(test)]", 1)[0]
        def add_rust_literal(raw_lit: str) -> None:
            cleaned = re.sub(r"\\\r?\n\s*", "", raw_lit)
            add(rust_module, [_RUST_FMT_PLACEHOLDER_RE.sub("1.5", cleaned)])

        for match in _RUST_PUSH_REASON_RE.finditer(source):
            if match.group("recv") in ("hard_fail_reasons", "soft_failures"):
                continue
            add_rust_literal(match.group("lit"))
        for match in _RUST_UNAVAILABLE_RE.finditer(source):
            add_rust_literal(match.group("lit"))
        for match in _RUST_HELPER_REASON_RE.finditer(source):
            add_rust_literal(match.group("lit"))
        if rust_module == "compressor_cal.rs":
            fn_match = _RUST_COMP_P95_FN_RE.search(source)
            if fn_match is not None:
                for lit_match in _RUST_SOME_STR_RE.finditer(fn_match.group(0)):
                    add_rust_literal(lit_match.group("lit"))
    # The silent-reference reason is a module constant appended by name.
    from mic_eq.analysis.noise_reference import SILENT_REFERENCE_REASON

    found.setdefault(SILENT_REFERENCE_REASON, set()).add("noise_reference.py")
    return found


def test_the_walk_finds_the_reasons_the_analysis_gives():
    literals = _reason_literals()

    # A handful from each source, so a broken walk cannot pass by finding nothing.
    for expected in (
        "too little VAD-active speech",
        "room-noise capture is not stationary",
        "compressor p95 gain reduction target is unavailable",
        "no candidate passed every predefined gate",
        "relative noise floor increased by 1.5 dB",
        "no validated correction improved the target safely",
    ):
        assert expected in literals, expected
    assert len(literals) > 60


def test_every_reason_the_analysis_gives_has_a_plain_sentence():
    unmapped = sorted(text for text in _reason_literals() if not is_mapped(text))

    assert unmapped == [], (
        "These analysis reasons have no entry in setup_messages (or auto_eq_explanation); "
        f"add one so the person never reads them raw: {unmapped}"
    )


def test_the_plain_sentences_are_plain_and_finished():
    for text in _reason_literals():
        plain = plain_reason(text)
        assert plain.endswith((".", ")")), (text, plain)
        assert not any(word.lower() in plain.lower() for word in JARGON), (text, plain)


def test_known_bad_wording_is_replaced_and_numbers_are_kept():
    raw = "compressor p95 gain reduction target is unavailable"
    assert "compressor could not be tuned" in plain_reason(raw) and "rough guess" in plain_reason(raw)
    assert plain_reason(
        "compressor p95 gain reduction target missed: measured 2.70 dB, target 3.50 dB (±0.75 dB)"
    ).startswith("The compressor evens out your voice by 2.70 dB; the chosen style aims for 3.50 dB.")
    assert "typed candidate" not in plain_reason(
        "full-chain validation failed: typed candidate EQ settings are unavailable (ValueError: x)"
    )
    raw = "room-noise capture is not stationary"
    assert "room noise was not steady" in plain_reason(raw)
    assert "6 dB" in plain_reason(
        "the microphone level leaves too little headroom; lower the input gain by about 6 dB"
    )


def test_an_unknown_reason_is_shown_as_it_was_given():
    assert not is_mapped("something the analysis learned later")
    assert plain_reason("something the analysis learned later") == "something the analysis learned later"
    assert plain_reasons(["a new reason", "a new reason"]) == ["a new reason"]


def test_reasons_that_say_the_same_thing_are_said_once():
    reasons = [
        "room-noise capture is not stationary",
        "room-noise capture contains strong transients",
        "too little VAD-active speech",
        "room-noise capture is not stationary",
    ]

    plain = plain_reasons(reasons)

    assert len(plain) == 3 and len(set(plain)) == 3


@pytest.mark.parametrize(
    ("raw", "claim"),
    [
        ("Audio capture exceeded its 15-second time limit.", "The microphone stopped sending sound."),
        ("No audio capture progress was received.", "The microphone stopped sending sound."),
        ("Recording failed - no audio data", "The microphone stopped sending sound."),
        ("Room-noise capture was too short for setup.", "The room-noise recording was too short."),
        ("Voice capture was too short for setup.", "The voice recording was too short."),
        ("Audio too short for FFT: need 4096 samples, got 100", "The recording was too short"),
        ("chain setting is not a finite number: nan", "The settings being checked hold an invalid value."),
        ("chain setting is not a boolean: 'false'", "The settings being checked hold an invalid value."),
        ("chain setting is not an integer: 'x'", "The settings being checked hold an invalid value."),
    ],
)
def test_known_errors_are_explained(raw, claim):
    plain = plain_error(raw)
    assert plain != raw and plain.startswith(claim)


def test_an_invalid_chain_setting_does_not_ask_for_a_new_recording():
    plain = plain_error("chain setting is not a finite number: nan")

    assert "Reset the affected controls" in plain and "Record again" not in plain


def test_an_unknown_error_keeps_its_text():
    plain = plain_error("disk exploded")

    assert "disk exploded" in plain and plain != "disk exploded"


# A reason the analysis builds from a runtime value, so no literal shows it to the walk.
_COMPOSED_REASONS = (
    "full-chain validation failed: typed candidate EQ settings are unavailable (ValueError: x)",
)


def test_every_rule_can_be_reached_by_some_reason():
    from mic_eq.ui.setup_messages import _COMPILED_REASONS

    reached: set[int] = set()
    for text in (*_reason_literals(), *_COMPOSED_REASONS):
        first = next(
            (i for i, (pattern, _) in enumerate(_COMPILED_REASONS) if pattern.fullmatch(text.strip())),
            None,
        )
        if first is not None:
            reached.add(first)

    shadowed = [pattern.pattern for i, (pattern, _) in enumerate(_COMPILED_REASONS) if i not in reached]
    assert shadowed == [], f"An earlier rule answers every reason these rules were written for: {shadowed}"


def test_a_changed_sample_rate_gets_its_own_restart_advice():
    raw = "sample rate changed between noise and voice captures"
    assert plain_reason(raw) != raw
    assert "The sample rate changed" in plain_reason(raw)
    assert "Restart processing and record both again" in plain_reason(raw)


def test_a_reason_never_says_what_became_of_the_previous_settings():
    # Only the dialog knows whether they were put back.
    for text in _reason_literals():
        assert "put back" not in plain_reason(text), text


@pytest.mark.parametrize(
    "reason",
    [
        "insufficient repeatable voiced windows",
        "capture quality score is too low",
        "noise-referenced SNR is too low",
        "room-noise reference is invalid",
    ],
)
def test_a_tone_step_abstention_says_what_to_do(reason):
    sentence = plain_reason(reason)

    assert sentence.endswith(".") and ("Record again" in sentence or "Move closer" in sentence)




def test_the_verification_summary_reports_the_tone_error_before_and_after():
    from mic_eq.ui.setup_messages import verification_summary

    result = {
        "spectral_target_error_before_db": 0.8,
        "spectral_target_error_after_db": 0.9,
        "compressor_gain_reduction_p95_db": 3.0,
    }

    assert verification_summary(result).startswith(
        "Tone: 0.8 dB from the preset before, 0.9 dB after. The compressor evened out your voice by 3.0 dB. "
    )


# The four clauses that withhold automatic loudness say it in test_setup_review.py
# (test_each_clause_that_vetoes_the_capture_gets_its_own_line); these are the other lines.
@pytest.mark.parametrize(
    "found",
    [
        {"noise_referenced_snr_db": 7.0},
        {"capture_confidence": 0.3},
        {"noise_reference_quality": {"status": "questionable", "reasons": ["room-noise capture is silent"]}},
        {},
    ],
    ids=["snr-under-8", "capture-quality", "questionable-room-noise", "unnamed"],
)
def test_the_weak_capture_lines_say_the_settings_are_suggestions_only(found):
    from mic_eq.ui.setup_messages import capture_issue_lines

    lines = capture_issue_lines({"weak_capture": True, **found}, {"makeup_gain_db": 2.0})

    assert lines
    assert all("suggestions only" in line for line in lines)


def test_a_questionable_room_noise_line_says_what_was_kept_not_suggestions_only():
    from mic_eq.ui.setup_messages import capture_issue_codes, capture_issue_lines

    diagnostics = {"noise_reference_quality": {"status": "questionable", "reasons": ["room-noise capture is not stationary"]}}
    (line,) = capture_issue_lines(diagnostics, {"makeup_gain_db": 2.0})

    assert capture_issue_codes(diagnostics) == ["noise_reference_not_usable"]
    assert "noise suppression and gate were left as they are" in line
    assert "automatic loudness was not switched on (makeup is fixed at 2.0 dB)." in line
    assert "suggestions only" not in line
    assert line.endswith("Record the room noise again without talking.")

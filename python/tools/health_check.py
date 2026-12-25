"""
AudioForge headless health check.

Runs the processor for a specified duration and validates callback health.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path


# Normal clock-drift retiming counters are observational, not failures. True
# recovery, callback, overflow, short-write, and backlog-loss counters stay strict.
_ZERO_REQUIRED_DIAGNOSTICS = (
    "input_dropped_samples",
    "input_backlog_dropped_samples",
    "input_backlog_recovery_count",
    "input_callback_error_count",
    "lock_contention_count",
    "output_callback_error_count",
    "output_recovery_count",
    "output_recovery_event_count",
    "output_short_write_dropped_samples",
    "output_underrun_streak",
    "rt_buffer_overflow_count",
    "rt_error_code",
    "stream_restart_count",
    "suppressor_non_finite_count",
)

# --allow-recovery tolerates these; every other counter stays strict.
_RECOVERY_DIAGNOSTICS = frozenset(
    {"output_recovery_count", "output_recovery_event_count", "stream_restart_count"}
)

# DeepFilterNet inference runs on a worker thread. The engine seeds its EWMA
# transit estimate at WORKER_TRANSIT_SAMPLES (240 samples, 5 ms at 48 kHz) and
# updates it from measured offer-to-take transit clamped to
# [MIN_TRANSIT_EWMA_SAMPLES, 2400] (1 ms .. 50 ms). On native ONNX Runtime the
# EWMA settles well below the initial 240-sample seed (around ~59 samples /
# 1.23 ms), so the lower bound uses MIN_TRANSIT_EWMA_SAMPLES while the upper
# backlog ceiling still anchors on the initial 240-sample seed. Both constants
# mirror rust-core/src/dsp/deepfilter_ffi/worker.rs.
MIN_TRANSIT_EWMA_SAMPLES = 48
DEEPFILTER_WORKER_TRANSIT_SAMPLES = 240

# Intrinsic model latencies in 48 kHz samples before worker transit or input
# frame remainder.
SUPPRESSOR_MODEL_LATENCY_SAMPLES = {
    "rnnoise": 480,
    "deepfilter-ll": 480,
    "deepfilter": 1_440,
}

# Lower bound of valid `suppressor_latency_samples`: EWMA-backed DeepFilterNet
# workers can settle down to MIN_TRANSIT_EWMA_SAMPLES (1 ms), while RNNoise runs
# inline with no worker transit share.
SUPPRESSOR_MIN_LATENCY_SAMPLES = {
    "rnnoise": SUPPRESSOR_MODEL_LATENCY_SAMPLES["rnnoise"],
    "deepfilter-ll": (
        SUPPRESSOR_MODEL_LATENCY_SAMPLES["deepfilter-ll"] + MIN_TRANSIT_EWMA_SAMPLES
    ),
    "deepfilter": (
        SUPPRESSOR_MODEL_LATENCY_SAMPLES["deepfilter"] + MIN_TRANSIT_EWMA_SAMPLES
    ),
}

# Initial nominal `suppressor_latency_samples` published before the worker EWMA
# settles (model latency plus the initial WORKER_TRANSIT_SAMPLES seed for
# DeepFilterNet; RNNoise runs inline). A worker that is behind adds a frame
# (480) for each frame it has held longer than 10 ms, pushing the figure out of
# the window of `_suppressor_latency_is_valid`: that is how the checks see a
# backlog.
SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES = {
    "rnnoise": SUPPRESSOR_MODEL_LATENCY_SAMPLES["rnnoise"],
    "deepfilter-ll": (
        SUPPRESSOR_MODEL_LATENCY_SAMPLES["deepfilter-ll"]
        + DEEPFILTER_WORKER_TRANSIT_SAMPLES
    ),
    "deepfilter": (
        SUPPRESSOR_MODEL_LATENCY_SAMPLES["deepfilter"]
        + DEEPFILTER_WORKER_TRANSIT_SAMPLES
    ),
}


def _critical_diagnostic_failures(
    diagnostics: dict,
    *,
    output_underrun_baseline: int | None,
    ignored_zero_diagnostics: frozenset[str] = frozenset(),
) -> list[str]:
    failures: list[str] = []
    for key in _ZERO_REQUIRED_DIAGNOSTICS:
        if key in ignored_zero_diagnostics:
            continue
        if key not in diagnostics:
            failures.append(f"{key}=missing")
            continue
        try:
            value = int(diagnostics[key] or 0)
        except (TypeError, ValueError):
            failures.append(f"{key}=invalid")
            continue
        if value != 0:
            failures.append(f"{key}={value}")

    failures.extend(_backend_diagnostic_failures(diagnostics))
    if output_underrun_baseline is not None:
        final_underruns = diagnostics.get("output_underrun_total")
        if not isinstance(final_underruns, (int, float)):
            failures.append("output_underrun_total=missing_or_invalid")
        else:
            final_underrun_count = int(final_underruns)
            if final_underrun_count != output_underrun_baseline:
                failures.append(
                    "output_underrun_total="
                    f"{final_underrun_count} (baseline {output_underrun_baseline})"
                )
    return failures


def _backend_diagnostic_failures(diagnostics: dict) -> list[str]:
    failures: list[str] = []
    if not bool(diagnostics.get("noise_backend_available", False)):
        failures.append("noise_backend_available=false")
    if bool(diagnostics.get("noise_backend_failed", False)):
        failures.append("noise_backend_failed=true")
    if diagnostics.get("last_stream_error"):
        failures.append("last_stream_error=set")
    return failures


def _input_sample_rate_diagnostic_failures(diagnostics: dict) -> list[str]:
    value = diagnostics.get("input_sample_rate")
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        return ["input_sample_rate=missing_or_invalid"]
    return []


def _selected_noise_model_failures(
    diagnostics: dict, *, expected_model: str | None
) -> list[str]:
    if expected_model is None:
        return []
    failures: list[str] = []
    if diagnostics.get("noise_model") != expected_model:
        failures.append(f"noise_model={diagnostics.get('noise_model')!r}")
    if expected_model == "deepfilter":
        if not _suppressor_latency_is_valid(
            diagnostics.get("suppressor_latency_samples"),
            SUPPRESSOR_PUBLISHED_LATENCY_SAMPLES["deepfilter"],
            min_samples=SUPPRESSOR_MIN_LATENCY_SAMPLES["deepfilter"],
        ):
            failures.append(
                "suppressor_latency_samples="
                f"{diagnostics.get('suppressor_latency_samples')!r}"
            )
        inference_frames = diagnostics.get("suppressor_successful_inference_frames")
        if (
            not isinstance(inference_frames, (int, float))
            or not math.isfinite(float(inference_frames))
            or float(inference_frames) <= 0
        ):
            failures.append("suppressor_successful_inference_frames=0")
        output_true_peak_db = diagnostics.get("output_true_peak_db")
        if (
            not isinstance(output_true_peak_db, (int, float))
            or not math.isfinite(float(output_true_peak_db))
        ):
            failures.append(f"output_true_peak_db={output_true_peak_db!r}")
    return failures


def _suppressor_latency_is_valid(
    value: object,
    base_samples: int,
    *,
    min_samples: int | None = None,
) -> bool:
    """Allow EWMA transit down to `min_samples` and one frame above `base_samples`."""
    lower = base_samples if min_samples is None else min_samples
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and lower <= float(value) < base_samples + 480
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="AudioForge headless health check.")
    parser.add_argument(
        "--duration",
        type=float,
        default=600.0,
        help="Total runtime in seconds (default 600).",
    )
    parser.add_argument(
        "--poll",
        type=float,
        default=0.5,
        help="Polling interval in seconds (default 0.5).",
    )
    parser.add_argument(
        "--max-callback-age",
        type=int,
        default=2000,
        help="Max allowed callback age in ms (default 2000).",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=5.0,
        help="Warmup grace in seconds for callbacks to appear (default 5).",
    )
    parser.add_argument(
        "--allow-recovery",
        action="store_true",
        help="Allow auto-recovery events without failing.",
    )
    parser.add_argument(
        "--input-device", type=str, default=None, help="Input device name."
    )
    parser.add_argument(
        "--output-device", type=str, default=None, help="Output device name."
    )
    parser.add_argument(
        "--bundle-root",
        type=Path,
        help="load the native runtime and model assets from this extracted bundle",
    )
    parser.add_argument(
        "--noise-model",
        choices=("rnnoise", "deepfilter-ll", "deepfilter"),
        help="require this suppressor model for the sustained run",
    )
    args = parser.parse_args()

    if args.noise_model in {"deepfilter-ll", "deepfilter"}:
        os.environ["AUDIOFORGE_ENABLE_DEEPFILTER"] = "1"
    if args.bundle_root is None:
        from mic_eq import AudioProcessor

        processor_class = AudioProcessor
    else:
        from bundle_runtime import load_bundled_core

        processor_class = load_bundled_core(args.bundle_root).AudioProcessor
    processor = processor_class()
    try:
        if args.noise_model is not None and not processor.set_noise_model(
            args.noise_model
        ):
            print(f"Health check failed: cannot select {args.noise_model}.")
            return 8
        result = processor.start(args.input_device, args.output_device)
        print(f"Started processor: {result}")

        start = time.monotonic()
        warmup_start = start
        last_restart_count = 0
        max_input_age = 0
        max_output_age = 0
        output_underrun_baseline: int | None = None

        def print_summary(diagnostics: dict) -> None:
            print(
                "Health summary: "
                f"max_input_age_ms={max_input_age} "
                f"max_output_age_ms={max_output_age} "
                f"restarts={last_restart_count} "
                f"underrun_baseline={output_underrun_baseline} "
                f"diagnostics={json.dumps(diagnostics, sort_keys=True, separators=(',', ':'))}"
            )

        try:
            last_restart_count = processor.get_stream_restart_count()
        except Exception:
            last_restart_count = 0

        while time.monotonic() - start < args.duration:
            try:
                input_age = processor.get_input_callback_age_ms()
                output_age = processor.get_output_callback_age_ms()
            except Exception as exc:
                print(f"Health check error: {type(exc).__name__}: {exc}")
                return 3

            try:
                recovery_result = processor.service_recovery()
            except Exception:
                recovery_result = None

            if recovery_result is False:
                err_msg = ""
                try:
                    err_msg = processor.get_last_stream_error() or ""
                except Exception:
                    err_msg = ""
                if err_msg:
                    print(f"Health check failed: auto-recovery failed ({err_msg}).")
                else:
                    print("Health check failed: auto-recovery failed.")
                return 4

            try:
                current_restart_count = processor.get_stream_restart_count()
            except Exception:
                current_restart_count = last_restart_count

            if current_restart_count > last_restart_count:
                warmup_start = time.monotonic()

            now = time.monotonic()
            in_warmup = (now - warmup_start) < args.warmup
            unknown_age_threshold = 1 << 63
            input_unknown = input_age >= unknown_age_threshold
            output_unknown = output_age >= unknown_age_threshold

            if in_warmup and (input_unknown or output_unknown):
                last_restart_count = current_restart_count
                time.sleep(args.poll)
                continue

            if not in_warmup:
                current_diagnostics = dict(processor.get_runtime_diagnostics())
                if output_underrun_baseline is None:
                    output_underrun_baseline = int(
                        current_diagnostics.get("output_underrun_total", 0) or 0
                    )
                early_failures = _backend_diagnostic_failures(current_diagnostics)
                early_failures.extend(
                    _input_sample_rate_diagnostic_failures(current_diagnostics)
                )
                if early_failures:
                    print_summary(current_diagnostics)
                    print(
                        "Health check failed: critical runtime diagnostics were not clean "
                        f"({', '.join(early_failures)})."
                    )
                    return 6

            if not in_warmup and (input_unknown or output_unknown):
                unknown_parts = []
                if input_unknown:
                    unknown_parts.append("input")
                if output_unknown:
                    unknown_parts.append("output")
                missing = "/".join(unknown_parts)
                print(
                    "Health check failed: callback never observed "
                    f"({missing}) after {args.warmup:.1f}s warmup."
                )
                return 5

            if not input_unknown:
                max_input_age = max(max_input_age, int(input_age))
            if not output_unknown:
                max_output_age = max(max_output_age, int(output_age))

            if input_age > args.max_callback_age or output_age > args.max_callback_age:
                print(
                    "Health check failed: callback age exceeded "
                    f"(input={input_age}ms, output={output_age}ms)."
                )
                return 1

            if not args.allow_recovery and current_restart_count > last_restart_count:
                print(
                    "Health check failed: auto-recovery triggered "
                    f"(restarts={current_restart_count})."
                )
                return 2

            last_restart_count = current_restart_count
            time.sleep(args.poll)

        diagnostics = dict(processor.get_runtime_diagnostics())
        if output_underrun_baseline is None:
            print("Health check failed: no post-warmup underrun baseline was recorded.")
            return 7
        print_summary(diagnostics)
        diagnostic_failures = _critical_diagnostic_failures(
            diagnostics,
            output_underrun_baseline=output_underrun_baseline,
            ignored_zero_diagnostics=(
                _RECOVERY_DIAGNOSTICS if args.allow_recovery else frozenset()
            ),
        )
        diagnostic_failures.extend(_input_sample_rate_diagnostic_failures(diagnostics))
        diagnostic_failures.extend(
            _selected_noise_model_failures(
                diagnostics,
                expected_model=args.noise_model,
            )
        )
        if diagnostic_failures:
            print(
                "Health check failed: critical runtime diagnostics were not clean "
                f"({', '.join(diagnostic_failures)})."
            )
            return 6
        print("Health check passed.")
        return 0
    except Exception as exc:
        print(f"Health check error: {type(exc).__name__}: {exc}")
        return 3
    finally:
        try:
            processor.stop()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())

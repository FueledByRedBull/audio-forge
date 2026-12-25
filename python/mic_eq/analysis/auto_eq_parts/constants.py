"""Shared constants for Auto-EQ analysis."""

import os

DEBUG = os.environ.get("AUDIOFORGE_DEBUG", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
SAMPLE_RATE = 48_000.0
NUM_EQ_BANDS = 10
GAIN_MIN_DB = -12.0
GAIN_MAX_DB = 12.0
LAMBDA_G = 0.35
LAMBDA_TILT = 0.08


def debug_log(message: str) -> None:
    if DEBUG:
        print(message)

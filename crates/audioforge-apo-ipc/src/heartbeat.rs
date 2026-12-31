//! Heartbeat and post-reboot liveness detection for `audioforge_apo.dll`.

use crate::abi::{ApoTelemetry, APO_STATUS_UNLOADED};
use std::time::{SystemTime, UNIX_EPOCH};

/// Tolerance in milliseconds when comparing estimated boot epochs across processes.
///
/// Covers cross-process rounding jitter and modest NTP adjustments while still
/// rejecting reboots and stale pre-reboot state.
pub const BOOT_EPOCH_TOLERANCE_MS: u64 = 120_000;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetTickCount64() -> u64;
}

/// Return monotonic uptime milliseconds matching `GetTickCount64()` on Windows.
///
/// Always returns `>= 1` because `0` is reserved for uninitialized heartbeat
/// fields in [`ApoTelemetry`].
#[inline]
pub fn current_tick_ms() -> u64 {
    #[cfg(windows)]
    {
        // SAFETY: Pure clock query taking no arguments and returning uptime in ms.
        unsafe { GetTickCount64() }.max(1)
    }
    #[cfg(not(windows))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        (START.get_or_init(Instant::now).elapsed().as_millis() as u64).saturating_add(1)
    }
}

/// Compute a continuous per-boot epoch identifier from wall-clock Unix time and uptime tick.
///
/// Returns the estimated boot epoch in milliseconds clamped to `>= 1` (`0` is reserved
/// for uninitialized state). Comparing with [`BOOT_EPOCH_TOLERANCE_MS`] avoids the
/// discontinuity of fixed-width bucket rounding.
#[inline]
pub fn compute_boot_id_hash(unix_now_ms: u64, uptime_tick_ms: u64) -> u64 {
    unix_now_ms.saturating_sub(uptime_tick_ms).max(1)
}

/// Return the current OS boot session hash.
#[inline]
pub fn current_boot_id_hash() -> u64 {
    let unix_now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    compute_boot_id_hash(unix_now_ms, current_tick_ms())
}

/// Determine whether the APO heartbeat inside `telemetry` represents a live current-boot instance.
///
/// Returns `false` if:
/// - `telemetry.apo_heartbeat_ms == 0`
/// - `telemetry.apo_status == APO_STATUS_UNLOADED` (`0`)
/// - `telemetry.boot_id_hash == 0` or `current_boot_hash == 0`
/// - `telemetry.boot_id_hash.abs_diff(current_boot_hash) > BOOT_EPOCH_TOLERANCE_MS`
/// - `now_tick_ms < telemetry.apo_heartbeat_ms` (tick counter reset after reboot)
/// - `now_tick_ms.saturating_sub(telemetry.apo_heartbeat_ms) > max_age_ms`
#[inline]
pub fn is_apo_alive(
    telemetry: &ApoTelemetry,
    now_tick_ms: u64,
    current_boot_hash: u64,
    max_age_ms: u64,
) -> bool {
    if telemetry.apo_heartbeat_ms == 0 {
        return false;
    }
    if telemetry.apo_status == APO_STATUS_UNLOADED {
        return false;
    }
    if telemetry.boot_id_hash == 0 || current_boot_hash == 0 {
        return false;
    }
    if telemetry.boot_id_hash.abs_diff(current_boot_hash) > BOOT_EPOCH_TOLERANCE_MS {
        return false;
    }
    if now_tick_ms < telemetry.apo_heartbeat_ms {
        return false;
    }
    now_tick_ms.saturating_sub(telemetry.apo_heartbeat_ms) <= max_age_ms
}

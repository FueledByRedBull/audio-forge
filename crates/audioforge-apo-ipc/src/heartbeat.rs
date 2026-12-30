//! Heartbeat and post-reboot liveness detection for `audioforge_apo.dll`.

use crate::abi::{ApoTelemetry, APO_STATUS_UNLOADED};
use std::time::{SystemTime, UNIX_EPOCH};

/// Wall-clock bucket size used to keep `boot_id_hash` stable across processes in one boot.
const BOOT_BUCKET_MS: u64 = 30_000;

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetTickCount64() -> u64;
}

/// Return monotonic uptime milliseconds matching `GetTickCount64()` on Windows.
#[inline]
pub fn current_tick_ms() -> u64 {
    #[cfg(windows)]
    {
        // SAFETY: Pure clock query taking no arguments and returning uptime in ms.
        unsafe { GetTickCount64() }
    }
    #[cfg(not(windows))]
    {
        use std::sync::OnceLock;
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_millis() as u64
    }
}

/// Deterministic SplitMix64 hash that never returns `0` (reserved for uninitialized state).
#[inline]
fn mix_boot_bucket(bucket: u64) -> u64 {
    let mut z = bucket.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z == 0 {
        1
    } else {
        z
    }
}

/// Compute a stable per-boot identifier hash from wall-clock Unix time and uptime tick.
///
/// The estimated boot epoch is rounded to the nearest 30-second bucket so separate
/// processes (`audiodg.exe`, `audioforge-tray.exe`, UI) agree within the same boot
/// session while fast reboots produce a different hash.
#[inline]
pub fn compute_boot_id_hash(unix_now_ms: u64, uptime_tick_ms: u64) -> u64 {
    let boot_epoch_ms = unix_now_ms.saturating_sub(uptime_tick_ms);
    let rounded_bucket = boot_epoch_ms.saturating_add(BOOT_BUCKET_MS / 2) / BOOT_BUCKET_MS;
    mix_boot_bucket(rounded_bucket)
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
/// - `telemetry.boot_id_hash != current_boot_hash`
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
    if telemetry.boot_id_hash != current_boot_hash {
        return false;
    }
    if now_tick_ms < telemetry.apo_heartbeat_ms {
        return false;
    }
    now_tick_ms.saturating_sub(telemetry.apo_heartbeat_ms) <= max_age_ms
}

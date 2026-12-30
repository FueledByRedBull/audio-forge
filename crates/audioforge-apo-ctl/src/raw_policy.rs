//! `AUDCLNT_STREAMOPTIONS_RAW` bypass policy parser, patcher, and registry
//! watcher (`PKEY_Devices_AudioDevice_RawProcessingSupported`).
//!
//! Verified against live Windows `MMDevices\Audio\Capture\*\Properties`
//! `REG_BINARY` values:
//!
//! ```text
//! Offset  Value          Meaning
//! 0..2    0x0B, 0x00     VARTYPE = VT_BOOL (0x000B, little-endian)
//! 2..4    0x00, 0x00     Upper 16 bits of serialized 32-bit VARTYPE
//! 4..8    0x01, 0x00...  Serialized PROPVARIANT header flags (preserved verbatim)
//! 8..10   0xFF, 0xFF     VARIANT_BOOL (0xFFFF = enabled/TRUE, 0x0000 = disabled/FALSE)
//! 10..12  0x00, 0x00     Trailing padding bytes (preserved verbatim)
//! ```

use std::io;
use std::sync::atomic::AtomicBool;

/// Exact byte length of a serialized `VT_BOOL` `PROPVARIANT` registry blob.
pub const RAW_PROPVARIANT_LEN: usize = 12;

/// Win32 `VT_BOOL` variant type tag.
pub const VT_BOOL: u16 = 0x000B;

/// Serialized `VARIANT_TRUE` (`-1i16` / `0xFFFF` LE).
pub const VARIANT_BOOL_TRUE: [u8; 2] = [0xFF, 0xFF];

/// Serialized `VARIANT_FALSE` (`0i16` / `0x0000` LE).
pub const VARIANT_BOOL_FALSE: [u8; 2] = [0x00, 0x00];

/// Construct a canonical 12-byte serialized `VT_BOOL` blob matching the
/// observed Windows `MMDevices` layout (`0B 00 00 00 01 00 00 00 xx xx 00 00`).
pub const fn canonical_raw_processing_blob(enabled: bool) -> [u8; RAW_PROPVARIANT_LEN] {
    let flag = if enabled {
        VARIANT_BOOL_TRUE
    } else {
        VARIANT_BOOL_FALSE
    };
    [
        0x0B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, flag[0], flag[1], 0x00, 0x00,
    ]
}

fn validate_raw_blob(blob: &[u8]) -> Result<(), String> {
    if blob.len() != RAW_PROPVARIANT_LEN {
        return Err(format!(
            "invalid RawProcessingSupported blob length: expected {RAW_PROPVARIANT_LEN}, got {}",
            blob.len()
        ));
    }
    let vt = u16::from_le_bytes([blob[0], blob[1]]);
    if vt != VT_BOOL {
        return Err(format!(
            "invalid RawProcessingSupported VARTYPE: expected 0x{VT_BOOL:04X} (VT_BOOL), got 0x{vt:04X}"
        ));
    }
    if blob[2] != 0 || blob[3] != 0 {
        return Err(format!(
            "invalid RawProcessingSupported VARTYPE upper bytes: expected [00, 00], got [{:02X}, {:02X}]",
            blob[2], blob[3]
        ));
    }
    Ok(())
}

/// Parse whether `PKEY_Devices_AudioDevice_RawProcessingSupported` is enabled.
///
/// Rejects malformed lengths, non-`VT_BOOL` headers, and non-canonical
/// `VARIANT_BOOL` values outside `0x0000` / `0xFFFF`.
pub fn is_raw_processing_enabled(blob: &[u8]) -> Result<bool, String> {
    validate_raw_blob(blob)?;
    match [blob[8], blob[9]] {
        VARIANT_BOOL_FALSE => Ok(false),
        VARIANT_BOOL_TRUE => Ok(true),
        other => Err(format!(
            "invalid RawProcessingSupported VARIANT_BOOL bytes: [{:02X}, {:02X}] (expected 00 00 or FF FF)",
            other[0], other[1]
        )),
    }
}

/// Return a patched 12-byte blob with bytes `8..10` set to `VARIANT_TRUE` or
/// `VARIANT_FALSE`, preserving all header (`0..8`) and trailing (`10..12`)
/// bytes verbatim.
pub fn set_raw_processing_enabled(
    blob: &[u8],
    enabled: bool,
) -> Result<[u8; RAW_PROPVARIANT_LEN], String> {
    // Validate length, VARTYPE header, and existing VARIANT_BOOL field first.
    let _ = is_raw_processing_enabled(blob)?;
    let mut out = [0_u8; RAW_PROPVARIANT_LEN];
    out.copy_from_slice(blob);
    let flag = if enabled {
        VARIANT_BOOL_TRUE
    } else {
        VARIANT_BOOL_FALSE
    };
    out[8] = flag[0];
    out[9] = flag[1];
    Ok(out)
}

/// Return `true` if `current` and `prior` are both valid 12-byte `VT_BOOL`
/// blobs with identical non-bool header (`0..8`) and trailing (`10..12`) bytes.
pub fn raw_header_matches(current: &[u8], prior: &[u8]) -> bool {
    if is_raw_processing_enabled(current).is_err() || is_raw_processing_enabled(prior).is_err() {
        return false;
    }
    current[..8] == prior[..8] && current[10..12] == prior[10..12]
}

/// Watch a capture endpoint's `Properties` key via `RegNotifyChangeKeyValue`
/// and invoke `on_reset` whenever `PKEY_Devices_AudioDevice_RawProcessingSupported`
/// flips back to enabled (e.g. after Endpoint Builder or Windows Update resets).
///
/// Stops cleanly within ~250 ms when `stop` becomes `true`.
#[cfg(windows)]
pub fn watch_capture_properties_for_raw_reset<F>(
    endpoint_id: &str,
    stop: &AtomicBool,
    mut on_reset: F,
) -> io::Result<()>
where
    F: FnMut(),
{
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::Ordering;

    use crate::clsid::{
        endpoint_properties_key, PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED,
    };

    type Handle = *mut c_void;
    type Hkey = *mut c_void;
    type Bool = i32;

    const HKEY_LOCAL_MACHINE: Hkey = 0x8000_0002_u32 as i32 as isize as Hkey;
    const KEY_QUERY_VALUE: u32 = 0x0001;
    const KEY_NOTIFY: u32 = 0x0010;
    const KEY_WOW64_64KEY: u32 = 0x0100;
    const REG_NOTIFY_CHANGE_LAST_SET: u32 = 0x0000_0004;
    const REG_BINARY: u32 = 3;
    const ERROR_FILE_NOT_FOUND: i32 = 2;
    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_TIMEOUT: u32 = 258;
    const WATCH_POLL_TIMEOUT_MS: u32 = 250;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateEventW(
            lp_event_attributes: *const c_void,
            b_manual_reset: Bool,
            b_initial_state: Bool,
            lp_name: *const u16,
        ) -> Handle;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegOpenKeyExW(
            h_key: Hkey,
            lp_sub_key: *const u16,
            ul_options: u32,
            sam_desired: u32,
            phk_result: *mut Hkey,
        ) -> i32;
        fn RegQueryValueExW(
            h_key: Hkey,
            lp_value_name: *const u16,
            lp_reserved: *mut u32,
            lp_type: *mut u32,
            lp_data: *mut u8,
            lpcb_data: *mut u32,
        ) -> i32;
        fn RegNotifyChangeKeyValue(
            h_key: Hkey,
            b_watch_subtree: Bool,
            dw_notify_filter: u32,
            h_event: Handle,
            f_asynchronous: Bool,
        ) -> i32;
        fn RegCloseKey(h_key: Hkey) -> i32;
    }

    struct OwnedRegKey(Hkey);
    impl Drop for OwnedRegKey {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned registry key handle opened by RegOpenKeyExW.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { RegCloseKey(self.0) };
            }
        }
    }

    struct OwnedHandle(Handle);
    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned event handle created by CreateEventW.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    let to_wide = |s: &str| -> io::Result<Vec<u16>> {
        if s.contains('\0') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "registry string contains interior NUL",
            ));
        }
        Ok(std::ffi::OsStr::new(s)
            .encode_wide()
            .chain(std::iter::once(0))
            .collect())
    };

    let props_key = endpoint_properties_key(endpoint_id)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    let wide_key = to_wide(&props_key)?;
    let wide_value = to_wide(PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED)?;

    let mut raw_key: Hkey = null_mut();
    // SAFETY: Standard HKLM read/notify key open; closed by OwnedRegKey.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            wide_key.as_ptr(),
            0,
            KEY_QUERY_VALUE | KEY_NOTIFY | KEY_WOW64_64KEY,
            &mut raw_key,
        )
    };
    if status != 0 || raw_key.is_null() {
        return Err(io::Error::from_raw_os_error(status));
    }
    let key = OwnedRegKey(raw_key);

    // SAFETY: Anonymous auto-reset event created for asynchronous key notification.
    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
    let raw_event = unsafe { CreateEventW(null(), 0, 0, null()) };
    if raw_event.is_null() {
        return Err(io::Error::last_os_error());
    }
    let event = OwnedHandle(raw_event);

    let mut armed = false;
    while !stop.load(Ordering::Acquire) {
        if !armed {
            // SAFETY: Key and event handles remain valid for the entire wait loop.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let notify_status = unsafe {
                RegNotifyChangeKeyValue(key.0, 0, REG_NOTIFY_CHANGE_LAST_SET, event.0, 1)
            };
            if notify_status != 0 {
                return Err(io::Error::from_raw_os_error(notify_status));
            }
            armed = true;
        }

        // SAFETY: Valid owned event handle with bounded timeout.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let wait = unsafe { WaitForSingleObject(event.0, WATCH_POLL_TIMEOUT_MS) };
        match wait {
            WAIT_TIMEOUT => continue,
            WAIT_OBJECT_0 => {
                // One-shot registration must be re-armed after firing.
                armed = false;
                if stop.load(Ordering::Acquire) {
                    break;
                }
                let mut reg_type = 0_u32;
                let mut buf = [0_u8; RAW_PROPVARIANT_LEN];
                let mut buf_len = buf.len() as u32;
                // SAFETY: Buffer holds RAW_PROPVARIANT_LEN bytes matching `buf_len`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let qstatus = unsafe {
                    RegQueryValueExW(
                        key.0,
                        wide_value.as_ptr(),
                        null_mut(),
                        &mut reg_type,
                        buf.as_mut_ptr(),
                        &mut buf_len,
                    )
                };
                if qstatus == ERROR_FILE_NOT_FOUND {
                    continue;
                }
                if qstatus == 0
                    && reg_type == REG_BINARY
                    && buf_len as usize == RAW_PROPVARIANT_LEN
                    && is_raw_processing_enabled(&buf) == Ok(true)
                {
                    on_reset();
                }
            }
            _ => return Err(io::Error::last_os_error()),
        }
    }

    Ok(())
}

/// Non-Windows stub for `watch_capture_properties_for_raw_reset`.
#[cfg(not(windows))]
pub fn watch_capture_properties_for_raw_reset<F>(
    _endpoint_id: &str,
    _stop: &AtomicBool,
    _on_reset: F,
) -> io::Result<()>
where
    F: FnMut(),
{
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "registry watching is only supported on Windows",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_windows_enabled_and_disabled_blobs() {
        // Exact value observed on live Win11 MMDevices\Audio\Capture\*\Properties.
        let enabled = [
            0x0B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
        ];
        assert_eq!(is_raw_processing_enabled(&enabled), Ok(true));

        let disabled = set_raw_processing_enabled(&enabled, false).unwrap();
        assert_eq!(
            disabled,
            [0x0B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]
        );
        assert_eq!(is_raw_processing_enabled(&disabled), Ok(false));

        let re_enabled = set_raw_processing_enabled(&disabled, true).unwrap();
        assert_eq!(re_enabled, enabled);
    }

    #[test]
    fn preserves_non_bool_header_and_trailing_bytes_verbatim() {
        let custom_header = [
            0x0B, 0x00, 0x00, 0x00, 0xAA, 0xBB, 0xCC, 0xDD, 0xFF, 0xFF, 0x12, 0x34,
        ];
        let disabled = set_raw_processing_enabled(&custom_header, false).unwrap();
        assert_eq!(&disabled[..8], &custom_header[..8]);
        assert_eq!(&disabled[8..10], &[0x00, 0x00]);
        assert_eq!(&disabled[10..12], &[0x12, 0x34]);
        assert!(raw_header_matches(&disabled, &custom_header));

        let mismatched = [
            0x0B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x12, 0x34,
        ];
        assert!(!raw_header_matches(&mismatched, &custom_header));
    }

    #[test]
    fn rejects_invalid_length_header_and_bool_values() {
        assert!(is_raw_processing_enabled(&[]).is_err());
        assert!(is_raw_processing_enabled(&[0x0B; 11]).is_err());
        assert!(is_raw_processing_enabled(&[0x0B; 13]).is_err());

        // Wrong VARTYPE (VT_UI4 = 0x0013 instead of VT_BOOL = 0x000B).
        let wrong_vt = [
            0x13, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        ];
        assert!(is_raw_processing_enabled(&wrong_vt).is_err());
        assert!(set_raw_processing_enabled(&wrong_vt, false).is_err());

        // Non-zero upper VARTYPE bytes.
        let bad_upper = [
            0x0B, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0x00, 0x00,
        ];
        assert!(is_raw_processing_enabled(&bad_upper).is_err());

        // Ambiguous VARIANT_BOOL value (0x0001 instead of 0x0000 or 0xFFFF).
        let bad_bool = [
            0x0B, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        ];
        assert!(is_raw_processing_enabled(&bad_bool).is_err());
        assert!(set_raw_processing_enabled(&bad_bool, false).is_err());
    }
}

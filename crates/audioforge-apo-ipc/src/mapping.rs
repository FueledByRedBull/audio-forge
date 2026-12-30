//! File-backed memory mapping for `%ProgramData%\AudioForge\state.bin`.
//!
//! Uses an unnamed file-backed `CreateFileMappingW` / `MapViewOfFile` view on
//! Windows with an explicit SDDL (`STATE_SDDL`) so `audiodg.exe` (`LOCAL SERVICE`)
//! and the interactive user share state without `SeCreateGlobalPrivilege`.

use crate::abi::{ApoParams, ApoTelemetry, SharedApoState};
#[cfg(windows)]
use crate::abi::{STATE_DIR_SDDL, STATE_SDDL};
use crate::heartbeat::{current_boot_id_hash, current_tick_ms, is_apo_alive};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

/// Return the default shared-memory state file path for the current platform.
pub fn default_state_path() -> PathBuf {
    #[cfg(windows)]
    {
        let base = std::env::var_os("PROGRAMDATA")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"));
        base.join("AudioForge").join("state.bin")
    }
    #[cfg(not(windows))]
    {
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .unwrap_or_else(std::env::temp_dir);
        base.join("AudioForge").join("state.bin")
    }
}

/// Explicitly apply [`crate::abi::STATE_SDDL`] to `path` and [`crate::abi::STATE_DIR_SDDL`]
/// to its parent directory when it is `%ProgramData%\AudioForge`.
///
/// On Windows, `ERROR_ACCESS_DENIED` from `SetNamedSecurityInfoW` is treated as non-fatal
/// (for example when a non-elevated user opens an already-admin-secured `state.bin`).
/// On non-Windows targets this is a no-op returning `Ok(())`.
pub fn ensure_state_sddl(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        let file_sd = imp::build_security_descriptor(STATE_SDDL)?;
        let dir_sd = imp::build_security_descriptor(STATE_DIR_SDDL)?;
        imp::apply_state_sddl(path, &file_sd, &dir_sd)
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        Ok(())
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use core::ffi::c_void;
    use core::marker::PhantomData;
    use core::mem::{align_of, size_of};
    use core::ptr::{null, null_mut};
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;

    type Bool = i32;
    type Handle = *mut c_void;

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: Bool,
    }

    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const FILE_SHARE_WRITE: u32 = 0x0000_0002;
    const OPEN_ALWAYS: u32 = 4;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_BEGIN: u32 = 0;
    const PAGE_READWRITE: u32 = 0x0000_0004;
    const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
    const SDDL_REVISION_1: u32 = 1;
    const ERROR_SUCCESS: u32 = 0;
    const ERROR_ACCESS_DENIED: u32 = 5;
    const ERROR_ALREADY_EXISTS: i32 = 183;
    const SE_FILE_OBJECT: u32 = 1;
    const DACL_SECURITY_INFORMATION: u32 = 0x0000_0004;
    const WAIT_OBJECT_0: u32 = 0x0000_0000;
    const WAIT_ABANDONED: u32 = 0x0000_0080;
    const WRITER_MUTEX_TIMEOUT_MS: u32 = 250;
    const INVALID_HANDLE_VALUE: Handle = (-1_isize) as Handle;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateDirectoryW(
            lp_path_name: *const u16,
            lp_security_attributes: *const SecurityAttributes,
        ) -> Bool;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const SecurityAttributes,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: Handle,
        ) -> Handle;
        fn GetFileSizeEx(h_file: Handle, lp_file_size: *mut i64) -> Bool;
        fn SetFilePointerEx(
            h_file: Handle,
            li_distance_to_move: i64,
            lp_new_file_pointer: *mut i64,
            dw_move_method: u32,
        ) -> Bool;
        fn SetEndOfFile(h_file: Handle) -> Bool;
        fn CreateFileMappingW(
            h_file: Handle,
            lp_file_mapping_attributes: *const SecurityAttributes,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> Handle;
        fn MapViewOfFile(
            h_file_mapping_object: Handle,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> Bool;
        fn CreateMutexW(
            lp_mutex_attributes: *const SecurityAttributes,
            b_initial_owner: Bool,
            lp_name: *const u16,
        ) -> Handle;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn ReleaseMutex(h_mutex: Handle) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
        fn LocalFree(h_mem: *mut c_void) -> *mut c_void;
    }

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> Bool;
        fn GetSecurityDescriptorDacl(
            p_security_descriptor: *mut c_void,
            lpb_dacl_present: *mut Bool,
            p_dacl: *mut *mut c_void,
            lpb_dacl_defaulted: *mut Bool,
        ) -> Bool;
        fn SetNamedSecurityInfoW(
            p_object_name: *mut u16,
            object_type: u32,
            security_info: u32,
            psid_owner: *mut c_void,
            psid_group: *mut c_void,
            p_dacl: *mut c_void,
            p_sacl: *mut c_void,
        ) -> u32;
    }

    struct OwnedHandle(Handle);

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                // SAFETY: Owned handle returned by a successful Win32 call.
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    pub(super) struct OwnedSecurityDescriptor(*mut c_void);

    impl Drop for OwnedSecurityDescriptor {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                // SAFETY: Buffer allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW.
                unsafe { LocalFree(self.0) };
            }
        }
    }

    pub(super) struct NamedMutex(OwnedHandle);

    // SAFETY: Win32 mutex kernel handles are safe to share across threads; each thread
    // acquires and releases ownership via a `!Send` stack-scoped `NamedMutexGuard`.
    unsafe impl Send for NamedMutex {}
    unsafe impl Sync for NamedMutex {}

    pub(super) struct NamedMutexGuard<'a> {
        handle: Handle,
        _marker: PhantomData<&'a NamedMutex>,
        _not_send: PhantomData<*mut ()>,
    }

    impl Drop for NamedMutexGuard<'_> {
        fn drop(&mut self) {
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            // SAFETY: Constructed only when `WaitForSingleObject` returned `WAIT_OBJECT_0`
            // or `WAIT_ABANDONED` on this thread, and `_not_send` keeps drop on the same thread.
            unsafe { ReleaseMutex(self.handle) };
        }
    }

    fn fnv1a_64_lowercased_path(path: &Path) -> u64 {
        let lower = path.to_string_lossy().to_lowercase();
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in lower.as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3_u64);
        }
        hash
    }

    impl NamedMutex {
        pub(super) fn for_path(path: &Path) -> Result<Self, String> {
            let hash = fnv1a_64_lowercased_path(path);
            let name = format!("Local\\AudioForge.ApoStateWriter.{hash:016x}");
            let wide = to_wide_os(OsStr::new(&name))?;
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 mutex name. Default security
            // descriptor keeps the session-local mutex accessible to UI and tray host.
            let raw = unsafe { CreateMutexW(null(), 0, wide.as_ptr()) };
            if raw.is_null() {
                return Err(format!(
                    "CreateMutexW({name}) failed: {}",
                    io::Error::last_os_error()
                ));
            }
            Ok(Self(OwnedHandle(raw)))
        }

        pub(super) fn lock(&self) -> Option<NamedMutexGuard<'_>> {
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            // SAFETY: `self.0.0` is an owned valid Win32 mutex handle.
            let status = unsafe { WaitForSingleObject(self.0 .0, WRITER_MUTEX_TIMEOUT_MS) };
            match status {
                WAIT_OBJECT_0 | WAIT_ABANDONED => Some(NamedMutexGuard {
                    handle: self.0 .0,
                    _marker: PhantomData,
                    _not_send: PhantomData,
                }),
                _ => None,
            }
        }
    }

    fn to_wide_os(value: &OsStr) -> Result<Vec<u16>, String> {
        let wide: Vec<u16> = value.encode_wide().collect();
        if wide.contains(&0) {
            return Err("path contains interior NUL character".to_owned());
        }
        let mut out = Vec::with_capacity(wide.len() + 1);
        out.extend_from_slice(&wide);
        out.push(0);
        Ok(out)
    }

    pub(super) fn build_security_descriptor(sddl: &str) -> Result<OwnedSecurityDescriptor, String> {
        let wide = to_wide_os(OsStr::new(sddl))?;
        let mut sd: *mut c_void = null_mut();
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        // SAFETY: `wide` is NUL-terminated UTF-16 and `sd` is a valid output slot.
        let ok = unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                wide.as_ptr(),
                SDDL_REVISION_1,
                &mut sd,
                null_mut(),
            )
        };
        if ok == 0 || sd.is_null() {
            return Err(format!(
                "ConvertStringSecurityDescriptorToSecurityDescriptorW failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(OwnedSecurityDescriptor(sd))
    }

    fn extract_dacl(sd: &OwnedSecurityDescriptor, label: &str) -> Result<*mut c_void, String> {
        let mut dacl_present: Bool = 0;
        let mut dacl: *mut c_void = null_mut();
        let mut dacl_defaulted: Bool = 0;
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        // SAFETY: `sd.0` is a live security descriptor allocated by
        // `ConvertStringSecurityDescriptorToSecurityDescriptorW`.
        let ok = unsafe {
            GetSecurityDescriptorDacl(sd.0, &mut dacl_present, &mut dacl, &mut dacl_defaulted)
        };
        if ok == 0 {
            return Err(format!(
                "GetSecurityDescriptorDacl failed: {}",
                io::Error::last_os_error()
            ));
        }
        if dacl_present == 0 || dacl.is_null() {
            return Err(format!("{label} did not yield a present DACL"));
        }
        Ok(dacl)
    }

    fn normalize_windows_dir(path: &Path) -> String {
        path.to_string_lossy()
            .replace('/', "\\")
            .trim_end_matches('\\')
            .to_lowercase()
    }

    fn is_programdata_audioforge_dir(parent: &Path) -> bool {
        let expected = default_state_path();
        let Some(expected_parent) = expected.parent() else {
            return false;
        };
        normalize_windows_dir(parent) == normalize_windows_dir(expected_parent)
    }

    fn apply_dacl_to_path(target: &Path, dacl: *mut c_void) -> Result<(), String> {
        let mut wide = to_wide_os(target.as_os_str())?;
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        // SAFETY: `wide` is NUL-terminated UTF-16 and `dacl` points into a live
        // `OwnedSecurityDescriptor`.
        let status = unsafe {
            SetNamedSecurityInfoW(
                wide.as_mut_ptr(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                null_mut(),
                null_mut(),
                dacl,
                null_mut(),
            )
        };
        if status == ERROR_SUCCESS || status == ERROR_ACCESS_DENIED {
            return Ok(());
        }
        Err(format!(
            "SetNamedSecurityInfoW({}) failed: {}",
            target.display(),
            io::Error::from_raw_os_error(status as i32)
        ))
    }

    pub(super) fn apply_state_sddl(
        path: &Path,
        file_sd: &OwnedSecurityDescriptor,
        dir_sd: &OwnedSecurityDescriptor,
    ) -> Result<(), String> {
        let file_dacl = extract_dacl(file_sd, "STATE_SDDL")?;
        let dir_dacl = extract_dacl(dir_sd, "STATE_DIR_SDDL")?;
        // Apply `STATE_SDDL` (IU/LS GRGW) to `state.bin` first, then lock down
        // `%ProgramData%\AudioForge` to `STATE_DIR_SDDL` (IU/LS GRGX only).
        apply_dacl_to_path(path, file_dacl)?;
        if let Some(parent) = path.parent() {
            if is_programdata_audioforge_dir(parent) && parent.is_dir() {
                apply_dacl_to_path(parent, dir_dacl)?;
            }
        }
        Ok(())
    }

    fn ensure_parent_dir(parent: &Path, sa: Option<&SecurityAttributes>) -> Result<(), String> {
        if parent.as_os_str().is_empty() || parent.is_dir() {
            return Ok(());
        }
        let mut ancestors = Vec::new();
        let mut cursor = Some(parent);
        while let Some(dir) = cursor {
            if dir.as_os_str().is_empty() || dir.is_dir() {
                break;
            }
            ancestors.push(dir);
            cursor = dir.parent();
        }
        let sa_ptr = sa.map_or(null(), |attrs| attrs as *const SecurityAttributes);
        for dir in ancestors.into_iter().rev() {
            let wide = to_wide_os(dir.as_os_str())?;
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            // SAFETY: Valid NUL-terminated path and optional security descriptor pointer.
            let ok = unsafe { CreateDirectoryW(wide.as_ptr(), sa_ptr) };
            if ok == 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(ERROR_ALREADY_EXISTS) {
                    continue;
                }
                if sa.is_some() && err.raw_os_error() == Some(ERROR_ACCESS_DENIED as i32) {
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    // SAFETY: Valid NUL-terminated path; retry with default ACL when a
                    // standard user cannot apply an admin-only directory security descriptor.
                    let retry_ok = unsafe { CreateDirectoryW(wide.as_ptr(), null()) };
                    if retry_ok != 0
                        || io::Error::last_os_error().raw_os_error() == Some(ERROR_ALREADY_EXISTS)
                    {
                        continue;
                    }
                }
                return Err(format!("CreateDirectoryW({}) failed: {err}", dir.display()));
            }
        }
        Ok(())
    }

    pub(super) struct MappingHandle {
        ptr: *mut SharedApoState,
        _mapping: OwnedHandle,
        _file: OwnedHandle,
    }

    // SAFETY: The mapped `SharedApoState` is synchronized via atomic seqlock counters.
    unsafe impl Send for MappingHandle {}
    unsafe impl Sync for MappingHandle {}

    impl MappingHandle {
        pub(super) fn state(&self) -> &SharedApoState {
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            // SAFETY: `ptr` is non-null, properly aligned, and mapped for `size_of::<SharedApoState>()`.
            unsafe { &*self.ptr }
        }

        pub(super) fn open(path: &Path, apply_programdata_sddl: bool) -> Result<Self, String> {
            let file_sd_holder = if apply_programdata_sddl {
                Some(build_security_descriptor(STATE_SDDL)?)
            } else {
                None
            };
            let dir_sd_holder = if apply_programdata_sddl {
                Some(build_security_descriptor(STATE_DIR_SDDL)?)
            } else {
                None
            };
            let file_sa = file_sd_holder.as_ref().map(|sd| SecurityAttributes {
                n_length: size_of::<SecurityAttributes>() as u32,
                lp_security_descriptor: sd.0,
                b_inherit_handle: 0,
            });
            let file_sa_ptr = file_sa
                .as_ref()
                .map_or(null(), |attrs| attrs as *const SecurityAttributes);

            if let Some(parent) = path.parent() {
                // Create the parent directory with default inherited ACL first so a
                // non-elevated creator can still create `state.bin`, and never grant
                // `STATE_SDDL` (IU/LS GRGW) to the directory. `apply_state_sddl`
                // restricts `%ProgramData%\AudioForge` to `STATE_DIR_SDDL` right after
                // `state.bin` is created/opened.
                ensure_parent_dir(parent, None)?;
            }

            let wide_path = to_wide_os(path.as_os_str())?;
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            // SAFETY: Valid NUL-terminated path and optional security descriptor pointer.
            let raw_file = unsafe {
                CreateFileW(
                    wide_path.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    file_sa_ptr,
                    OPEN_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL,
                    null_mut(),
                )
            };
            if raw_file == INVALID_HANDLE_VALUE || raw_file.is_null() {
                return Err(format!(
                    "CreateFileW({}) failed: {}",
                    path.display(),
                    io::Error::last_os_error()
                ));
            }
            let file = OwnedHandle(raw_file);

            if let (Some(file_sd), Some(dir_sd)) = (file_sd_holder.as_ref(), dir_sd_holder.as_ref())
            {
                // `CreateFileW(..., OPEN_ALWAYS, file_sa_ptr)` ignores `file_sa_ptr` for existing
                // files; explicitly apply `STATE_SDDL` to `state.bin` and `STATE_DIR_SDDL` to
                // `%ProgramData%\AudioForge` after `state.bin` exists.
                apply_state_sddl(path, file_sd, dir_sd)?;
            }

            let required_size = size_of::<SharedApoState>() as i64;
            let mut current_size = 0_i64;
            // SAFETY: `file.0` is an open valid file handle.
            if unsafe { GetFileSizeEx(file.0, &mut current_size) } == 0 {
                return Err(format!(
                    "GetFileSizeEx({}) failed: {}",
                    path.display(),
                    io::Error::last_os_error()
                ));
            }
            if current_size < required_size {
                // SAFETY: Extend backing file to hold full `SharedApoState` (NTFS zero-fills).
                if unsafe { SetFilePointerEx(file.0, required_size, null_mut(), FILE_BEGIN) } == 0 {
                    return Err(format!(
                        "SetFilePointerEx({}) failed: {}",
                        path.display(),
                        io::Error::last_os_error()
                    ));
                }
                // SAFETY: Paired with `SetFilePointerEx` above on an open writable file.
                if unsafe { SetEndOfFile(file.0) } == 0 {
                    return Err(format!(
                        "SetEndOfFile({}) failed: {}",
                        path.display(),
                        io::Error::last_os_error()
                    ));
                }
            }

            let size_low = size_of::<SharedApoState>() as u32;
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            // SAFETY: Unnamed file-backed mapping requires no `Global\` privilege.
            let raw_mapping = unsafe {
                CreateFileMappingW(file.0, file_sa_ptr, PAGE_READWRITE, 0, size_low, null())
            };
            if raw_mapping.is_null() {
                return Err(format!(
                    "CreateFileMappingW({}) failed: {}",
                    path.display(),
                    io::Error::last_os_error()
                ));
            }
            let mapping = OwnedHandle(raw_mapping);

            // SAFETY: `mapping.0` is a valid `PAGE_READWRITE` section of size `size_of::<SharedApoState>()`.
            let raw_view = unsafe {
                MapViewOfFile(
                    mapping.0,
                    FILE_MAP_ALL_ACCESS,
                    0,
                    0,
                    size_of::<SharedApoState>(),
                )
            };
            if raw_view.is_null() {
                return Err(format!(
                    "MapViewOfFile({}) failed: {}",
                    path.display(),
                    io::Error::last_os_error()
                ));
            }
            if !(raw_view as usize).is_multiple_of(align_of::<SharedApoState>()) {
                // SAFETY: Unmap misaligned view before returning error.
                unsafe { UnmapViewOfFile(raw_view) };
                return Err("MapViewOfFile returned misaligned pointer".to_owned());
            }

            let ptr = raw_view.cast::<SharedApoState>();
            // SAFETY: Initialize the mapped region via raw pointer before creating any `&SharedApoState`.
            unsafe { SharedApoState::ensure_initialized_ptr(ptr) };
            let handle = Self {
                ptr,
                _mapping: mapping,
                _file: file,
            };
            Ok(handle)
        }
    }

    impl Drop for MappingHandle {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: Unmaps the view before `_mapping` and `_file` handles are dropped.
                unsafe { UnmapViewOfFile(self.ptr.cast()) };
                self.ptr = null_mut();
            }
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    use core::mem::offset_of;
    use core::mem::size_of;
    use core::sync::atomic::Ordering;
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};
    use std::sync::Mutex;

    pub(super) struct MappingHandle {
        state: Box<SharedApoState>,
        file: Mutex<File>,
    }

    impl MappingHandle {
        pub(super) fn state(&self) -> &SharedApoState {
            &self.state
        }

        pub(super) fn open(path: &Path, _apply_programdata_sddl: bool) -> Result<Self, String> {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|err| {
                        format!("create_dir_all({}) failed: {err}", parent.display())
                    })?;
                }
            }
            let mut file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(path)
                .map_err(|err| format!("open({}) failed: {err}", path.display()))?;

            let required = size_of::<SharedApoState>();
            let len = file
                .metadata()
                .map_err(|err| format!("metadata({}) failed: {err}", path.display()))?
                .len() as usize;

            let mut state = Box::new(SharedApoState::default());
            if len >= required {
                let mut raw = vec![0_u8; required];
                file.seek(SeekFrom::Start(0))
                    .and_then(|_| file.read_exact(&mut raw))
                    .map_err(|err| format!("read({}) failed: {err}", path.display()))?;
                // SAFETY: `state` is uniquely owned here before sharing any `&SharedApoState`.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        raw.as_ptr(),
                        (&mut *state as *mut SharedApoState).cast::<u8>(),
                        required,
                    );
                }
            } else {
                file.set_len(required as u64)
                    .map_err(|err| format!("set_len({}) failed: {err}", path.display()))?;
            }

            let was_valid = state.validate_header();
            state.ensure_initialized();
            let handle = Self {
                state,
                file: Mutex::new(file),
            };
            if !was_valid {
                handle.flush_to_disk();
            }
            Ok(handle)
        }

        pub(super) fn flush_to_disk(&self) {
            let Ok(mut file) = self.file.lock() else {
                return;
            };
            let len = size_of::<SharedApoState>();
            let mut raw = vec![0_u8; len];
            // SAFETY: Snapshots the raw `SharedApoState` bytes for portable test persistence.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (&*self.state as *const SharedApoState).cast::<u8>(),
                    raw.as_mut_ptr(),
                    len,
                );
            }
            let _ = file
                .seek(SeekFrom::Start(0))
                .and_then(|_| file.write_all(&raw));
        }

        pub(super) fn reload_from_disk(&self) {
            let Ok(mut file) = self.file.lock() else {
                return;
            };
            let len = size_of::<SharedApoState>();
            let mut raw = vec![0_u8; len];
            if file
                .seek(SeekFrom::Start(0))
                .and_then(|_| file.read_exact(&mut raw))
                .is_ok()
            {
                let params_off = offset_of!(SharedApoState, params);
                let params_len = size_of::<ApoParams>();
                let params_seq_off = offset_of!(SharedApoState, params_seq);
                let telemetry_off = offset_of!(SharedApoState, telemetry);
                let telemetry_len = size_of::<ApoTelemetry>();
                let telemetry_seq_off = offset_of!(SharedApoState, telemetry_seq);
                let params_seq =
                    u64::from_ne_bytes(raw[params_seq_off..params_seq_off + 8].try_into().unwrap());
                let telemetry_seq = u64::from_ne_bytes(
                    raw[telemetry_seq_off..telemetry_seq_off + 8]
                        .try_into()
                        .unwrap(),
                );
                // SAFETY: Only updates interior-mutable `UnsafeCell` payloads and `AtomicU64` counters.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        raw.as_ptr().add(params_off),
                        self.state.params.get().cast::<u8>(),
                        params_len,
                    );
                    self.state.params_seq.store(params_seq, Ordering::Release);
                    core::ptr::copy_nonoverlapping(
                        raw.as_ptr().add(telemetry_off),
                        self.state.telemetry.get().cast::<u8>(),
                        telemetry_len,
                    );
                    self.state
                        .telemetry_seq
                        .store(telemetry_seq, Ordering::Release);
                }
            }
        }
    }
}

enum Backing {
    InMemory(Box<SharedApoState>),
    Mapped(imp::MappingHandle),
}

enum WriterLock {
    InProcess(Mutex<()>),
    #[cfg(windows)]
    Named(imp::NamedMutex),
}

#[allow(dead_code)]
enum WriterGuard<'a> {
    InProcess(MutexGuard<'a, ()>),
    #[cfg(windows)]
    Named(Option<imp::NamedMutexGuard<'a>>),
}

/// Handle to a mapped `SharedApoState` (file-backed mmap on Windows, portable file/heap fallback elsewhere).
pub struct MappedApoState {
    backing: Backing,
    writer_lock: WriterLock,
    path: Option<PathBuf>,
}

impl MappedApoState {
    /// Open or create a file-backed `SharedApoState`.
    ///
    /// On Windows, when `apply_programdata_sddl` is `true`, applies [`crate::abi::STATE_SDDL`]
    /// to `state.bin` and its mapping section, and applies [`crate::abi::STATE_DIR_SDDL`]
    /// (read+traverse only for `LOCAL SERVICE` / Interactive Users) to `%ProgramData%\AudioForge`
    /// after creating/opening `state.bin`.
    pub fn open_or_create(path: &Path, apply_programdata_sddl: bool) -> Result<Self, String> {
        let handle = imp::MappingHandle::open(path, apply_programdata_sddl)?;
        #[cfg(windows)]
        let writer_lock = WriterLock::Named(imp::NamedMutex::for_path(path)?);
        #[cfg(not(windows))]
        let writer_lock = WriterLock::InProcess(Mutex::new(()));
        Ok(Self {
            backing: Backing::Mapped(handle),
            writer_lock,
            path: Some(path.to_path_buf()),
        })
    }

    /// Open an existing `state.bin` mapping (or create it if absent), used by `audioforge_apo.dll`.
    pub fn open_existing(path: &Path) -> Result<Self, String> {
        Self::open_or_create(path, false)
    }

    /// Allocate an isolated in-memory `SharedApoState` for deterministic unit tests.
    pub fn new_in_memory() -> Self {
        Self {
            backing: Backing::InMemory(Box::default()),
            writer_lock: WriterLock::InProcess(Mutex::new(())),
            path: None,
        }
    }

    #[inline]
    fn lock_writer(&self) -> WriterGuard<'_> {
        match &self.writer_lock {
            WriterLock::InProcess(mutex) => WriterGuard::InProcess(
                mutex
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            ),
            #[cfg(windows)]
            WriterLock::Named(named) => WriterGuard::Named(named.lock()),
        }
    }

    /// Return the backing file path, or `None` for in-memory test mappings.
    #[inline]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Borrow the underlying [`SharedApoState`].
    #[inline]
    pub fn state(&self) -> &SharedApoState {
        match &self.backing {
            Backing::InMemory(boxed) => boxed,
            Backing::Mapped(handle) => handle.state(),
        }
    }

    /// Validate the header magic, ABI version, and struct size.
    #[inline]
    pub fn validate_header(&self) -> bool {
        self.state().validate_header()
    }

    /// Write a complete [`ApoParams`] snapshot serialized by the writer mutex and seqlock.
    #[inline]
    pub fn write_params(&self, params: &ApoParams) {
        let _guard = self.lock_writer();
        self.state().write_params(params);
        #[cfg(not(windows))]
        if let Backing::Mapped(handle) = &self.backing {
            handle.flush_to_disk();
        }
    }

    /// Atomically read-modify-write [`ApoParams`] under the writer mutex and a single seqlock cycle.
    #[inline]
    pub fn update_params<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut ApoParams) -> R,
    {
        let _guard = self.lock_writer();
        #[cfg(not(windows))]
        if let Backing::Mapped(handle) = &self.backing {
            handle.reload_from_disk();
        }
        let result = self.state().update_params(f);
        #[cfg(not(windows))]
        if let Backing::Mapped(handle) = &self.backing {
            handle.flush_to_disk();
        }
        result
    }

    /// Read [`ApoParams`] along with its exact validated even seqlock sequence number.
    #[inline]
    pub fn try_read_params_with_seq(&self) -> Option<(u64, ApoParams)> {
        #[cfg(not(windows))]
        if let Backing::Mapped(handle) = &self.backing {
            handle.reload_from_disk();
        }
        self.state().try_read_params_with_seq()
    }

    /// Read [`ApoParams`] with bounded, spin-free seqlock retries.
    #[inline]
    pub fn try_read_params(&self) -> Option<ApoParams> {
        self.try_read_params_with_seq().map(|(_, p)| p)
    }

    /// Attempt a wait-free write of [`ApoTelemetry`] via `telemetry_seq`.
    ///
    /// Returns `false` immediately if another realtime APO instance owns the publish slot.
    #[inline]
    pub fn try_write_telemetry(&self, telemetry: &ApoTelemetry) -> bool {
        let wrote = self.state().try_write_telemetry(telemetry);
        #[cfg(not(windows))]
        if wrote {
            if let Backing::Mapped(handle) = &self.backing {
                handle.flush_to_disk();
            }
        }
        wrote
    }

    /// Write a complete [`ApoTelemetry`] snapshot via wait-free seqlock.
    #[inline]
    pub fn write_telemetry(&self, telemetry: &ApoTelemetry) {
        let _ = self.try_write_telemetry(telemetry);
    }

    /// Read [`ApoTelemetry`] with bounded, spin-free seqlock retries.
    #[inline]
    pub fn try_read_telemetry(&self) -> Option<ApoTelemetry> {
        #[cfg(not(windows))]
        if let Backing::Mapped(handle) = &self.backing {
            handle.reload_from_disk();
        }
        self.state().try_read_telemetry()
    }

    /// Atomically flip `output_muted` in `params`, returning the new muted state.
    #[inline]
    pub fn toggle_output_muted(&self) -> Option<bool> {
        Some(self.update_params(|params| {
            let new_muted = params.output_muted == 0;
            params.output_muted = u8::from(new_muted);
            new_muted
        }))
    }

    /// Convenience check returning whether the APO telemetry heartbeat is live right now.
    pub fn is_alive(&self, max_age_ms: u64) -> bool {
        let Some(telemetry) = self.try_read_telemetry() else {
            return false;
        };
        is_apo_alive(
            &telemetry,
            current_tick_ms(),
            current_boot_id_hash(),
            max_age_ms,
        )
    }
}

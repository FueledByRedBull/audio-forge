//! Native Win32 named-pipe server and one-shot client for
//! `\\.\pipe\AudioForge.SingleInstance.v1.<scope>`.

use crate::protocol::IpcCommand;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Callback invoked for each parsed command received over the named pipe.
///
/// The returned string (if non-empty) is written back as a newline-delimited response.
pub type CommandHandler = Arc<dyn Fn(IpcCommand) -> String + Send + Sync + 'static>;

#[cfg(windows)]
mod imp {
    use super::*;
    use crate::protocol::{current_user_sid, is_valid_sid_string, parse_command};
    use core::ffi::c_void;
    use core::mem::size_of;
    use core::ptr::{null, null_mut};
    use std::ffi::OsStr;
    use std::io;
    use std::os::windows::ffi::OsStrExt;
    use std::os::windows::io::AsRawHandle;
    use std::sync::atomic::Ordering;
    use std::thread::{self, JoinHandle};
    use std::time::{Duration, Instant};

    type Bool = i32;
    type Handle = *mut c_void;

    #[repr(C)]
    struct SecurityAttributes {
        n_length: u32,
        lp_security_descriptor: *mut c_void,
        b_inherit_handle: Bool,
    }

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: Handle,
    }

    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
    const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_REJECT_REMOTE_CLIENTS: u32 = 0x0000_0008;
    const GENERIC_READ: u32 = 0x8000_0000;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const OPEN_EXISTING: u32 = 3;
    const SDDL_REVISION_1: u32 = 1;
    const ERROR_PIPE_CONNECTED: i32 = 535;
    const ERROR_PIPE_BUSY: i32 = 231;
    const ERROR_IO_PENDING: i32 = 997;
    const ERROR_OPERATION_ABORTED: i32 = 995;
    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;
    const INVALID_HANDLE_VALUE: Handle = (-1_isize) as Handle;
    const MAX_COMMAND_BYTES: usize = 2048;
    const MAX_RESPONSE_BYTES: usize = 4096;
    const DEFAULT_PIPE_TIMEOUT_MS: u32 = 2_000;
    const STOP_WAKE_TIMEOUT_MS: u64 = 150;
    const STOP_CANCEL_TIMEOUT_MS: u64 = 350;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *const SecurityAttributes,
        ) -> Handle;
        fn ConnectNamedPipe(h_named_pipe: Handle, lp_overlapped: *mut c_void) -> Bool;
        fn DisconnectNamedPipe(h_named_pipe: Handle) -> Bool;
        fn ReadFile(
            h_file: Handle,
            lp_buffer: *mut u8,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> Bool;
        fn WriteFile(
            h_file: Handle,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> Bool;
        fn FlushFileBuffers(h_file: Handle) -> Bool;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const SecurityAttributes,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: Handle,
        ) -> Handle;
        fn WaitNamedPipeW(lp_named_pipe_name: *const u16, n_time_out: u32) -> Bool;
        fn CreateEventW(
            lp_event_attributes: *const SecurityAttributes,
            b_manual_reset: Bool,
            b_initial_state: Bool,
            lp_name: *const u16,
        ) -> Handle;
        fn ResetEvent(h_event: Handle) -> Bool;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn GetOverlappedResult(
            h_file: Handle,
            lp_overlapped: *mut Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            b_wait: Bool,
        ) -> Bool;
        fn CancelIo(h_file: Handle) -> Bool;
        fn CancelSynchronousIo(h_thread: *mut c_void) -> Bool;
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
    }

    pub(super) struct OwnedHandle(Handle);

    // SAFETY: Win32 named-pipe kernel handles are safe to transfer across threads.
    unsafe impl Send for OwnedHandle {}

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: Owned handle from a successful Win32 call.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    struct OwnedSecurityDescriptor(*mut c_void);

    impl Drop for OwnedSecurityDescriptor {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Buffer allocated by ConvertStringSecurityDescriptorToSecurityDescriptorW.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { LocalFree(self.0) };
            }
        }
    }

    fn to_wide(value: &str) -> Result<Vec<u16>, String> {
        if value.contains('\0') {
            return Err("pipe name contains interior NUL character".to_owned());
        }
        Ok(OsStr::new(value)
            .encode_wide()
            .chain(core::iter::once(0))
            .collect())
    }

    fn build_pipe_sddl() -> String {
        if let Some(sid) = current_user_sid().filter(|s| is_valid_sid_string(s)) {
            format!("D:(A;;GA;;;SY)(A;;GA;;;{sid})")
        } else {
            // Fall back to SYSTEM + Owner Rights (the creating user token).
            "D:(A;;GA;;;SY)(A;;GA;;;OW)".to_owned()
        }
    }

    fn build_sd(sddl: &str) -> Result<OwnedSecurityDescriptor, String> {
        let wide = to_wide(sddl)?;
        let mut sd: *mut c_void = null_mut();
        // SAFETY: Valid NUL-terminated SDDL string and output pointer.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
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

    fn write_all(pipe: Handle, payload: &[u8]) -> bool {
        let mut offset = 0_usize;
        while offset < payload.len() {
            let mut written = 0_u32;
            let chunk = &payload[offset..];
            // SAFETY: Valid open duplex pipe handle and slice bounded by `chunk.len()`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ok = unsafe {
                WriteFile(
                    pipe,
                    chunk.as_ptr(),
                    chunk.len().min(u32::MAX as usize) as u32,
                    &mut written,
                    null_mut(),
                )
            };
            if ok == 0 || written == 0 {
                return false;
            }
            offset += written as usize;
        }
        true
    }

    fn wait_overlapped(
        pipe: Handle,
        ov: &mut Overlapped,
        event: Handle,
        deadline: Instant,
    ) -> Result<u32, String> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let wait_ms = remaining.as_millis().min(u32::MAX as u128) as u32;
        // SAFETY: Valid manual-reset event handle associated with `ov`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let wait_res = unsafe { WaitForSingleObject(event, wait_ms) };
        if wait_res == WAIT_OBJECT_0 {
            let mut transferred = 0_u32;
            // SAFETY: Event is signaled so the overlapped operation has completed.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ok = unsafe { GetOverlappedResult(pipe, ov, &mut transferred, 0) };
            if ok == 0 {
                return Err(io::Error::last_os_error().to_string());
            }
            return Ok(transferred);
        }
        // SAFETY: Cancel pending I/O and wait synchronously before returning so
        // the kernel does not touch `ov` or the caller's buffer after return.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            CancelIo(pipe);
            let mut dummy = 0_u32;
            let _ = GetOverlappedResult(pipe, ov, &mut dummy, 1);
        }
        if wait_res == WAIT_TIMEOUT {
            Err("timed out".to_owned())
        } else {
            Err(io::Error::last_os_error().to_string())
        }
    }

    fn write_all_overlapped(
        pipe: Handle,
        event: Handle,
        payload: &[u8],
        deadline: Instant,
    ) -> Result<(), String> {
        let mut offset = 0_usize;
        while offset < payload.len() {
            if Instant::now() >= deadline {
                return Err("timed out".to_owned());
            }
            // SAFETY: Valid manual-reset event handle.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { ResetEvent(event) };
            let mut ov = Overlapped {
                internal: 0,
                internal_high: 0,
                offset: 0,
                offset_high: 0,
                h_event: event,
            };
            let chunk = &payload[offset..];
            let mut written = 0_u32;
            // SAFETY: Valid overlapped pipe handle, live slice, and live `ov`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let ok = unsafe {
                WriteFile(
                    pipe,
                    chunk.as_ptr(),
                    chunk.len().min(u32::MAX as usize) as u32,
                    &mut written,
                    (&mut ov as *mut Overlapped).cast(),
                )
            };
            let transferred = if ok != 0 {
                if written > 0 {
                    written
                } else {
                    let mut count = 0_u32;
                    // SAFETY: Synchronous completion; read authoritative byte count without waiting.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    let done = unsafe { GetOverlappedResult(pipe, &mut ov, &mut count, 0) };
                    if done == 0 {
                        return Err(io::Error::last_os_error().to_string());
                    }
                    count
                }
            } else {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(ERROR_IO_PENDING) {
                    wait_overlapped(pipe, &mut ov, event, deadline)?
                } else {
                    return Err(err.to_string());
                }
            };
            if transferred == 0 {
                return Err("pipe write transferred 0 bytes".to_owned());
            }
            offset += transferred as usize;
        }
        Ok(())
    }

    fn read_once_overlapped(
        pipe: Handle,
        event: Handle,
        buf: &mut [u8],
        deadline: Instant,
    ) -> Result<usize, String> {
        if Instant::now() >= deadline {
            return Err("timed out".to_owned());
        }
        // SAFETY: Valid manual-reset event handle.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { ResetEvent(event) };
        let mut ov = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: event,
        };
        let mut read = 0_u32;
        // SAFETY: Valid overlapped pipe handle, writable buffer, and live `ov`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let ok = unsafe {
            ReadFile(
                pipe,
                buf.as_mut_ptr(),
                buf.len().min(u32::MAX as usize) as u32,
                &mut read,
                (&mut ov as *mut Overlapped).cast(),
            )
        };
        if ok != 0 {
            if read > 0 {
                Ok(read as usize)
            } else {
                let mut count = 0_u32;
                // SAFETY: Synchronous completion; read authoritative byte count without waiting.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let done = unsafe { GetOverlappedResult(pipe, &mut ov, &mut count, 0) };
                if done == 0 {
                    return Err(io::Error::last_os_error().to_string());
                }
                Ok(count as usize)
            }
        } else {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(ERROR_IO_PENDING) {
                wait_overlapped(pipe, &mut ov, event, deadline).map(|n| n as usize)
            } else {
                Err(err.to_string())
            }
        }
    }

    pub(super) fn send_command_with_timeout(
        pipe_name: &str,
        command: &str,
        timeout_ms: u32,
    ) -> Result<String, String> {
        let wide_name = to_wide(pipe_name)?;
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        let raw_client = loop {
            // SAFETY: Connects to local per-user named pipe with overlapped I/O so
            // caller-supplied timeouts bound both writes and reads.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let candidate = unsafe {
                CreateFileW(
                    wide_name.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    null(),
                    OPEN_EXISTING,
                    FILE_FLAG_OVERLAPPED,
                    null_mut(),
                )
            };
            if candidate != INVALID_HANDLE_VALUE && !candidate.is_null() {
                break candidate;
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(ERROR_PIPE_BUSY) {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(format!("timed out connecting to pipe '{pipe_name}': {err}"));
                }
                let wait_ms = remaining.as_millis().clamp(1, u32::MAX as u128) as u32;
                // SAFETY: Wait for the single-instance pipe to finish its current client.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { WaitNamedPipeW(wide_name.as_ptr(), wait_ms) };
                continue;
            }
            return Err(format!("failed to connect to pipe '{pipe_name}': {err}"));
        };
        let client = OwnedHandle(raw_client);

        // SAFETY: Create a manual-reset unnamed event for overlapped I/O.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let raw_event = unsafe { CreateEventW(null(), 1, 0, null()) };
        if raw_event.is_null() {
            return Err(format!(
                "failed to create overlapped I/O event for pipe '{pipe_name}': {}",
                io::Error::last_os_error()
            ));
        }
        let event = OwnedHandle(raw_event);

        let mut wire = command.to_owned();
        if !wire.ends_with('\n') {
            wire.push('\n');
        }
        write_all_overlapped(client.0, event.0, wire.as_bytes(), deadline)
            .map_err(|err| format!("failed to write command to pipe '{pipe_name}': {err}"))?;

        let mut buf = [0_u8; MAX_RESPONSE_BYTES];
        let bytes_read = read_once_overlapped(client.0, event.0, &mut buf, deadline)
            .map_err(|err| format!("failed to read response from pipe '{pipe_name}': {err}"))?;
        let raw = &buf[..bytes_read];
        let first_line = raw.split(|&b| b == b'\n').next().unwrap_or(raw);
        Ok(String::from_utf8_lossy(first_line).trim().to_owned())
    }

    pub(super) fn send_command(pipe_name: &str, command: &str) -> Result<String, String> {
        send_command_with_timeout(pipe_name, command, DEFAULT_PIPE_TIMEOUT_MS)
    }

    fn handle_client(pipe: Handle, handler: &CommandHandler, stop_flag: &AtomicBool) {
        let mut buf = [0_u8; MAX_COMMAND_BYTES];
        let mut bytes_read = 0_u32;
        // SAFETY: Valid connected pipe handle and writable buffer of length `buf.len()`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let ok = unsafe {
            ReadFile(
                pipe,
                buf.as_mut_ptr(),
                buf.len() as u32,
                &mut bytes_read,
                null_mut(),
            )
        };
        if ok == 0 {
            let err = io::Error::last_os_error().raw_os_error();
            if stop_flag.load(Ordering::Acquire) || err == Some(ERROR_OPERATION_ABORTED) {
                return;
            }
        }
        if stop_flag.load(Ordering::Acquire) {
            return;
        }

        let command = if ok == 0 || bytes_read == 0 {
            // Matches `SingleInstanceCoordinator`: connecting without payload means activate.
            Some(IpcCommand::Activate)
        } else {
            let raw = &buf[..(bytes_read as usize)];
            let first_line = raw.split(|&b| b == b'\n').next().unwrap_or(raw);
            let text = String::from_utf8_lossy(first_line);
            if text.trim().is_empty() {
                Some(IpcCommand::Activate)
            } else {
                parse_command(&text)
            }
        };

        let response = match command {
            Some(cmd) => handler(cmd),
            None => r#"{"ok":false,"error":"unknown_command"}"#.to_owned(),
        };

        if !response.is_empty() && !stop_flag.load(Ordering::Acquire) {
            let mut wire = response;
            if !wire.ends_with('\n') {
                wire.push('\n');
            }
            let _ = write_all(pipe, wire.as_bytes());
            // SAFETY: Ensure response bytes reach the client before disconnecting.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { FlushFileBuffers(pipe) };
        }
    }

    #[cfg(test)]
    pub(super) fn open_client_for_test(pipe_name: &str) -> Result<OwnedHandle, String> {
        let wide_name = to_wide(pipe_name)?;
        // SAFETY: Connects to local per-user named pipe created by `PipeServer::start`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let raw_client = unsafe {
            CreateFileW(
                wide_name.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                null(),
                OPEN_EXISTING,
                0,
                null_mut(),
            )
        };
        if raw_client == INVALID_HANDLE_VALUE || raw_client.is_null() {
            return Err(format!(
                "CreateFileW({pipe_name}) failed: {}",
                io::Error::last_os_error()
            ));
        }
        Ok(OwnedHandle(raw_client))
    }

    pub(super) struct ServerInner {
        stop_flag: Arc<AtomicBool>,
        pipe_name: String,
        thread: Option<JoinHandle<()>>,
    }

    impl ServerInner {
        pub(super) fn start(pipe_name: String, handler: CommandHandler) -> Result<Self, String> {
            let wide_name = to_wide(&pipe_name)?;
            let sd = build_sd(&build_pipe_sddl())?;
            let sa = SecurityAttributes {
                n_length: size_of::<SecurityAttributes>() as u32,
                lp_security_descriptor: sd.0,
                b_inherit_handle: 0,
            };

            // SAFETY: Create a single-instance duplex local-only named pipe secured to user + SYSTEM.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let raw_pipe = unsafe {
                CreateNamedPipeW(
                    wide_name.as_ptr(),
                    PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE,
                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                    1,
                    4096,
                    4096,
                    500,
                    &sa,
                )
            };
            if raw_pipe == INVALID_HANDLE_VALUE || raw_pipe.is_null() {
                return Err(format!(
                    "CreateNamedPipeW({pipe_name}) failed: {}",
                    io::Error::last_os_error()
                ));
            }
            let pipe = OwnedHandle(raw_pipe);

            let stop_flag = Arc::new(AtomicBool::new(false));
            let worker_stop = Arc::clone(&stop_flag);
            let thread = thread::Builder::new()
                .name("audioforge-tray-pipe".to_owned())
                .spawn(move || {
                    let pipe = pipe;
                    while !worker_stop.load(Ordering::Acquire) {
                        // SAFETY: Valid server pipe handle created above.
                        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                        let connected = unsafe { ConnectNamedPipe(pipe.0, null_mut()) };
                        if connected == 0 {
                            let err = io::Error::last_os_error().raw_os_error();
                            if err != Some(ERROR_PIPE_CONNECTED) {
                                if worker_stop.load(Ordering::Acquire) {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(25));
                                continue;
                            }
                        }
                        if worker_stop.load(Ordering::Acquire) {
                            // SAFETY: Disconnect wake-up client before exiting loop.
                            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                            unsafe { DisconnectNamedPipe(pipe.0) };
                            break;
                        }
                        handle_client(pipe.0, &handler, &worker_stop);
                        // SAFETY: Prepare pipe instance for the next client.
                        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                        unsafe { DisconnectNamedPipe(pipe.0) };
                    }
                })
                .map_err(|err| format!("failed to spawn pipe server thread: {err}"))?;

            Ok(Self {
                stop_flag,
                pipe_name,
                thread: Some(thread),
            })
        }

        pub(super) fn stop(&mut self) {
            self.stop_flag.store(true, Ordering::Release);
            let Some(thread) = self.thread.take() else {
                return;
            };
            let wake_deadline = Instant::now() + Duration::from_millis(STOP_WAKE_TIMEOUT_MS);
            if let Ok(wide_name) = to_wide(&self.pipe_name) {
                let mut woke = false;
                while !thread.is_finished() && Instant::now() < wake_deadline {
                    // SAFETY: Connect briefly as the same user to unblock `ConnectNamedPipe`.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    let client = unsafe {
                        CreateFileW(
                            wide_name.as_ptr(),
                            GENERIC_READ | GENERIC_WRITE,
                            0,
                            null(),
                            OPEN_EXISTING,
                            0,
                            null_mut(),
                        )
                    };
                    if client != INVALID_HANDLE_VALUE && !client.is_null() {
                        // SAFETY: Close the wake-up client handle immediately.
                        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                        unsafe { CloseHandle(client) };
                        woke = true;
                        break;
                    }
                    let err = io::Error::last_os_error().raw_os_error();
                    if err == Some(ERROR_PIPE_BUSY) {
                        // SAFETY: Wait briefly until the pipe returns to listening state.
                        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                        unsafe { WaitNamedPipeW(wide_name.as_ptr(), 25) };
                    } else {
                        thread::sleep(Duration::from_millis(10));
                    }
                }
                if woke {
                    while !thread.is_finished() && Instant::now() < wake_deadline {
                        thread::sleep(Duration::from_millis(5));
                    }
                }
            }

            // If a stalled client is still holding the pipe open inside `ReadFile`
            // or `ConnectNamedPipe`, cancel synchronous I/O on the worker thread so
            // `join()` returns promptly instead of deadlocking.
            let cancel_deadline = Instant::now() + Duration::from_millis(STOP_CANCEL_TIMEOUT_MS);
            while !thread.is_finished() && Instant::now() < cancel_deadline {
                let raw_thread = thread.as_raw_handle();
                if !raw_thread.is_null() {
                    // SAFETY: `thread` is a valid live thread handle owned by `JoinHandle`.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    unsafe { CancelSynchronousIo(raw_thread) };
                }
                thread::sleep(Duration::from_millis(15));
            }
            let _ = thread.join();
        }
    }

    impl Drop for ServerInner {
        fn drop(&mut self) {
            self.stop();
        }
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;

    pub(super) fn send_command_with_timeout(
        _pipe_name: &str,
        _command: &str,
        _timeout_ms: u32,
    ) -> Result<String, String> {
        Err("named-pipe client is only supported on Windows".to_owned())
    }

    pub(super) fn send_command(_pipe_name: &str, _command: &str) -> Result<String, String> {
        Err("named-pipe client is only supported on Windows".to_owned())
    }

    pub(super) struct ServerInner {
        _stop_flag: Arc<AtomicBool>,
    }

    impl ServerInner {
        pub(super) fn start(_pipe_name: String, _handler: CommandHandler) -> Result<Self, String> {
            Ok(Self {
                _stop_flag: Arc::new(AtomicBool::new(false)),
            })
        }

        pub(super) fn stop(&mut self) {}
    }
}

/// Send a single newline-delimited command to `pipe_name` with a bounded timeout in milliseconds.
pub fn send_pipe_command_to(
    pipe_name: &str,
    line: &str,
    timeout_ms: u32,
) -> Result<String, String> {
    imp::send_command_with_timeout(pipe_name, line, timeout_ms)
}

/// Send a single newline-delimited command to the running tray host pipe and return its response.
pub fn send_pipe_command(pipe_name: &str, command: &str) -> Result<String, String> {
    imp::send_command(pipe_name, command)
}

/// Handle to the running single-instance named pipe server.
pub struct PipeServer {
    inner: imp::ServerInner,
    pipe_name: String,
}

impl PipeServer {
    /// Start listening on `pipe_name` and dispatch incoming commands to `handler`.
    pub fn start(pipe_name: impl Into<String>, handler: CommandHandler) -> Result<Self, String> {
        let pipe_name = pipe_name.into();
        let inner = imp::ServerInner::start(pipe_name.clone(), handler)?;
        Ok(Self { inner, pipe_name })
    }

    /// Return the active pipe path.
    pub fn pipe_name(&self) -> &str {
        &self.pipe_name
    }

    /// Stop the server thread cleanly.
    pub fn stop(&mut self) {
        self.inner.stop();
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    #[test]
    fn stop_unblocks_stalled_client_within_one_second() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let pipe_name = format!(
            r"\\.\pipe\AudioForge.TrayPipeTest.{}.{unique}",
            std::process::id()
        );
        let calls = Arc::new(AtomicUsize::new(0));
        let handler_calls = Arc::clone(&calls);
        let handler: CommandHandler = Arc::new(move |_cmd| {
            handler_calls.fetch_add(1, Ordering::AcqRel);
            r#"{"ok":true}"#.to_owned()
        });

        let mut server = PipeServer::start(pipe_name.clone(), handler).expect("start pipe server");

        // Connect as a stalled client that never writes any bytes.
        let _stalled = imp::open_client_for_test(&pipe_name).expect("connect stalled client");

        // Give the worker thread a moment to enter `ReadFile` on the stalled client.
        thread::sleep(Duration::from_millis(50));

        let start = Instant::now();
        server.stop();
        let elapsed = start.elapsed();

        assert!(
            elapsed < Duration::from_secs(1),
            "PipeServer::stop() took too long with stalled client: {elapsed:?}"
        );
        assert_eq!(calls.load(Ordering::Acquire), 0);
    }

    #[test]
    fn send_pipe_command_to_round_trips_command() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let pipe_name = format!(
            r"\\.\pipe\AudioForge.TrayPipeTest.Cmd.{}.{unique}",
            std::process::id()
        );
        let handler: CommandHandler = Arc::new(|cmd| match cmd {
            IpcCommand::Status => r#"{"ok":true,"alive":true}"#.to_owned(),
            _ => r#"{"ok":false}"#.to_owned(),
        });

        let mut server = PipeServer::start(pipe_name.clone(), handler).expect("start pipe server");
        let resp = send_pipe_command_to(&pipe_name, "status\n", 400).expect("send command");
        assert_eq!(resp, r#"{"ok":true,"alive":true}"#);
        server.stop();
    }
}

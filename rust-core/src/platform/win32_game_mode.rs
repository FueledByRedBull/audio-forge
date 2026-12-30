//! Zero-`OpenProcess` foreground game detector.
//!
//! Clean-room MIT implementation conceptually inspired by Veylo's
//! `GameDetector.cs` (MIT).
//!
//! Resolves the foreground window's PID via `CreateToolhelp32Snapshot`
//! (`TH32CS_SNAPPROCESS`) instead of `OpenProcess`, avoiding handle opens
//! against anti-cheat protected game processes (Vanguard, EAC, BattlEye).
//!
//! **OFF-RT ONLY:** Never call from audio callbacks or the DSP loop.

/// Configuration lists controlling foreground game matching.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GameDetectorConfig {
    /// Additional executable names (or paths) that should always match as games.
    pub extra_exes: Vec<String>,
    /// Executable names (or paths) that must never match as games.
    pub ignore_exes: Vec<String>,
}

/// Detected foreground game process metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForegroundGameInfo {
    /// Operating-system process identifier owning the foreground window.
    pub process_id: u32,
    /// Process executable file name (e.g. `"cs2.exe"`).
    pub exe_name: String,
    /// Matching rule identifier (e.g. `"known-game"`, `"unreal-shipping"`).
    pub matched_reason: String,
    /// Whether the foreground window covers its monitor's full or work rect.
    pub is_fullscreen: bool,
}

/// Curated list of common PC game executables (lowercase basenames).
const KNOWN_GAME_EXES: &[&str] = &[
    "cs2.exe",
    "csgo.exe",
    "valorant-win64-shipping.exe",
    "fortniteclient-win64-shipping.exe",
    "r5apex.exe",
    "overwatch.exe",
    "league of legends.exe",
    "dota2.exe",
    "eldenring.exe",
    "cyberpunk2077.exe",
    "gta5.exe",
    "gta5_enhanced.exe",
    "helldivers2.exe",
    "cod.exe",
    "modernwarfare.exe",
    "blackops6.exe",
    "minecraft.exe",
    "minecraft.windows.exe",
    "bg3.exe",
    "bg3_dx11.exe",
    "starfield.exe",
    "balatro.exe",
    "pathofexile.exe",
    "pathofexile_x64.exe",
    "pathofexile2.exe",
    "pathofexile2_x64.exe",
    "warframe.x64.exe",
    "destiny2.exe",
    "tslgame.exe",
    "rainbowsix.exe",
    "rainbowsix_vulkan.exe",
    "rainbowsix_dx11.exe",
    "escapefromtarkov.exe",
    "rustclient.exe",
    "deadbydaylight-win64-shipping.exe",
    "rocketleague.exe",
    "diablo iv.exe",
    "wow.exe",
    "wowclassic.exe",
    "ffxiv_dx11.exe",
    "genshinimpact.exe",
    "starrail.exe",
    "zenlesszonezero.exe",
    "palworld-win64-shipping.exe",
    "marvel-win64-shipping.exe",
    "marvelrivals-win64-shipping.exe",
    "monsterhunterwilds.exe",
    "thewitcher3.exe",
    "reddead2.exe",
    "rdr2.exe",
    "hades.exe",
    "hades2.exe",
    "hollow_knight.exe",
    "terraria.exe",
    "stardew valley.exe",
    "factorio.exe",
    "subnautica.exe",
    "valheim.exe",
    "deeprockgalactic-win64-shipping.exe",
    "fsd-win64-shipping.exe",
    "thefinals.exe",
    "discovery.exe",
    "deadlock.exe",
    "hl2.exe",
    "tf_win64.exe",
    "left4dead2.exe",
    "portal2.exe",
    "arma3_x64.exe",
    "squad.exe",
    "dayz_x64.exe",
    "b1-win64-shipping.exe",
];

/// Built-in non-game desktop, browser, editor, and media processes excluded
/// from the fullscreen heuristic.
const FULLSCREEN_NON_GAME_EXES: &[&str] = &[
    "explorer.exe",
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "opera.exe",
    "opera_gx.exe",
    "vivaldi.exe",
    "zen.exe",
    "arc.exe",
    "librewolf.exe",
    "waterfox.exe",
    "floorp.exe",
    "code.exe",
    "cursor.exe",
    "windsurf.exe",
    "t3code.exe",
    "devenv.exe",
    "obsidian.exe",
    "notion.exe",
    "obs64.exe",
    "obs32.exe",
    "obs.exe",
    "discord.exe",
    "discordptb.exe",
    "discordcanary.exe",
    "slack.exe",
    "teams.exe",
    "ms-teams.exe",
    "zoom.exe",
    "telegram.exe",
    "vlc.exe",
    "mpv.exe",
    "potplayermini64.exe",
    "mpc-hc64.exe",
    "mpc-be64.exe",
    "spotify.exe",
    "audioforge.exe",
    "windowsterminal.exe",
    "wt.exe",
    "powershell.exe",
    "pwsh.exe",
    "cmd.exe",
    "notepad.exe",
    "notepad++.exe",
    "taskmgr.exe",
    "dwm.exe",
    "shellexperiencehost.exe",
    "searchhost.exe",
    "startmenuexperiencehost.exe",
    "applicationframehost.exe",
    "lockapp.exe",
    "svchost.exe",
];

fn normalize_exe_name(path_or_name: &str) -> String {
    path_or_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(path_or_name)
        .trim()
        .to_ascii_lowercase()
}

fn list_contains_exe(list: &[String], normalized_target: &str) -> bool {
    list.iter()
        .any(|entry| normalize_exe_name(entry) == normalized_target)
}

/// Evaluate whether a foreground executable matches game-mode detection rules.
///
/// Precedence:
/// 1. Empty executable names return `None`.
/// 2. User `ignore_exes` always take precedence and return `None`.
/// 3. User `extra_exes` always match (`"user-list"`).
/// 4. Built-in known game list (`"known-game"`).
/// 5. `javaw.exe` when fullscreen (`"known-game-fullscreen"`).
/// 6. Unreal Engine `*-win64-shipping.exe` pattern (`"unreal-shipping"`).
/// 7. Fullscreen heuristic for apps outside the built-in non-game ignore list
///    (`"fullscreen-heuristic"`).
pub fn match_foreground_process(
    exe_name: &str,
    is_fullscreen: bool,
    extra_exes: &[String],
    ignore_exes: &[String],
) -> Option<String> {
    let lower = normalize_exe_name(exe_name);
    if lower.is_empty() {
        return None;
    }

    if list_contains_exe(ignore_exes, &lower) {
        return None;
    }
    if list_contains_exe(extra_exes, &lower) {
        return Some("user-list".to_string());
    }
    if KNOWN_GAME_EXES.contains(&lower.as_str()) {
        return Some("known-game".to_string());
    }
    if lower == "javaw.exe" && is_fullscreen {
        return Some("known-game-fullscreen".to_string());
    }
    if let Some(prefix) = lower.strip_suffix("-win64-shipping.exe") {
        if !prefix.is_empty() {
            return Some("unreal-shipping".to_string());
        }
    }
    if is_fullscreen && !FULLSCREEN_NON_GAME_EXES.contains(&lower.as_str()) {
        return Some("fullscreen-heuristic".to_string());
    }
    None
}

#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn is_rect_covering_target(
    window: (i32, i32, i32, i32),
    target: (i32, i32, i32, i32),
    tolerance_px: i32,
) -> bool {
    let (wl, wt, wr, wb) = window;
    let (tl, tt, tr, tb) = target;
    if wr <= wl || wb <= wt || tr <= tl || tb <= tt {
        return false;
    }
    wl <= tl + tolerance_px
        && wt <= tt + tolerance_px
        && wr >= tr - tolerance_px
        && wb >= tb - tolerance_px
}

/// Detect whether the current Windows foreground window belongs to a game.
///
/// Uses `GetForegroundWindow` -> `GetWindowThreadProcessId` ->
/// `CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)` with strictly zero
/// `OpenProcess` calls.
#[cfg(windows)]
pub fn detect_foreground_game(
    extra_exes: &[String],
    ignore_exes: &[String],
) -> Option<ForegroundGameInfo> {
    win32_impl::detect_foreground_game(extra_exes, ignore_exes)
}

/// Non-Windows stub: always returns `None`.
#[cfg(not(windows))]
pub fn detect_foreground_game(
    _extra_exes: &[String],
    _ignore_exes: &[String],
) -> Option<ForegroundGameInfo> {
    None
}

#[cfg(windows)]
mod win32_impl {
    use super::{is_rect_covering_target, match_foreground_process, ForegroundGameInfo};
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStringExt;

    type Bool = i32;
    type Handle = *mut c_void;
    type Hwnd = *mut c_void;
    type Hmonitor = *mut c_void;

    const MAX_PATH: usize = 260;
    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const INVALID_HANDLE_VALUE: Handle = (-1_isize) as Handle;
    const MONITOR_DEFAULTTONEAREST: u32 = 0x0000_0002;
    const FULLSCREEN_TOLERANCE_PX: i32 = 2;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    struct MonitorInfo {
        cb_size: u32,
        rc_monitor: Rect,
        rc_work: Rect,
        dw_flags: u32,
    }

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; MAX_PATH],
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetForegroundWindow() -> Hwnd;
        fn GetWindowThreadProcessId(hwnd: Hwnd, lpdw_process_id: *mut u32) -> u32;
        fn GetWindowRect(hwnd: Hwnd, lp_rect: *mut Rect) -> Bool;
        fn MonitorFromWindow(hwnd: Hwnd, dw_flags: u32) -> Hmonitor;
        fn GetMonitorInfoW(h_monitor: Hmonitor, lpmi: *mut MonitorInfo) -> Bool;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CloseHandle(h_object: Handle) -> Bool;
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> Handle;
        fn Process32FirstW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> Bool;
        fn Process32NextW(h_snapshot: Handle, lppe: *mut ProcessEntry32W) -> Bool;
    }

    struct OwnedHandle(Handle);

    impl Drop for OwnedHandle {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: Valid owned handle returned by CreateToolhelp32Snapshot.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { CloseHandle(self.0) };
            }
        }
    }

    fn from_wide_buf(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        std::ffi::OsString::from_wide(&buf[..len])
            .to_string_lossy()
            .into_owned()
    }

    fn resolve_exe_name_no_open_process(target_pid: u32) -> Option<String> {
        // SAFETY: Snapshot enumeration requires no OpenProcess handle on target PID.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let snap_raw = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snap_raw.is_null() || snap_raw == INVALID_HANDLE_VALUE {
            return None;
        }
        let snap = OwnedHandle(snap_raw);
        let mut entry = ProcessEntry32W {
            dw_size: std::mem::size_of::<ProcessEntry32W>() as u32,
            cnt_usage: 0,
            th32_process_id: 0,
            th32_default_heap_id: 0,
            th32_module_id: 0,
            cnt_threads: 0,
            th32_parent_process_id: 0,
            pc_pri_class_base: 0,
            dw_flags: 0,
            sz_exe_file: [0; MAX_PATH],
        };
        // SAFETY: `entry.dw_size` matches `sizeof(PROCESSENTRY32W)` and `snap` is valid.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        if unsafe { Process32FirstW(snap.0, &mut entry) } == 0 {
            return None;
        }
        loop {
            if entry.th32_process_id == target_pid {
                let name = from_wide_buf(&entry.sz_exe_file);
                return if name.is_empty() { None } else { Some(name) };
            }
            entry.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            // SAFETY: Valid snapshot handle and properly sized `entry`.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            if unsafe { Process32NextW(snap.0, &mut entry) } == 0 {
                return None;
            }
        }
    }

    fn window_is_fullscreen(hwnd: Hwnd) -> bool {
        let mut win = Rect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        // SAFETY: Valid foreground HWND and writable RECT.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        if unsafe { GetWindowRect(hwnd, &mut win) } == 0 {
            return false;
        }
        // SAFETY: Queries the monitor closest to `hwnd`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hmon = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
        if hmon.is_null() {
            return false;
        }
        let mut info = MonitorInfo {
            cb_size: std::mem::size_of::<MonitorInfo>() as u32,
            rc_monitor: Rect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            rc_work: Rect {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            },
            dw_flags: 0,
        };
        // SAFETY: `info.cb_size` matches `sizeof(MONITORINFO)` and `hmon` is non-null.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        if unsafe { GetMonitorInfoW(hmon, &mut info) } == 0 {
            return false;
        }
        let w = (win.left, win.top, win.right, win.bottom);
        let mon = (
            info.rc_monitor.left,
            info.rc_monitor.top,
            info.rc_monitor.right,
            info.rc_monitor.bottom,
        );
        // Only compare against the full monitor rect (`rc_monitor`), not `rc_work`:
        // ordinary maximized desktop apps cover `rc_work`, whereas exclusive or
        // borderless fullscreen games cover the entire monitor including the taskbar.
        is_rect_covering_target(w, mon, FULLSCREEN_TOLERANCE_PX)
    }

    pub(super) fn detect_foreground_game(
        extra_exes: &[String],
        ignore_exes: &[String],
    ) -> Option<ForegroundGameInfo> {
        // SAFETY: Pure query returning the current foreground HWND or null.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hwnd = unsafe { GetForegroundWindow() };
        if hwnd.is_null() {
            return None;
        }
        let mut pid = 0_u32;
        // SAFETY: Valid non-null HWND and writable PID slot.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe { GetWindowThreadProcessId(hwnd, &mut pid) };
        if pid == 0 || pid == std::process::id() {
            return None;
        }
        let exe_name = resolve_exe_name_no_open_process(pid)?;
        let is_fullscreen = window_is_fullscreen(hwnd);
        let matched_reason =
            match_foreground_process(&exe_name, is_fullscreen, extra_exes, ignore_exes)?;
        Some(ForegroundGameInfo {
            process_id: pid,
            exe_name,
            matched_reason,
            is_fullscreen,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_known_games_case_insensitively() {
        assert_eq!(
            match_foreground_process("CS2.EXE", false, &[], &[]),
            Some("known-game".to_string())
        );
        assert_eq!(
            match_foreground_process("C:\\Games\\R5Apex.exe", false, &[], &[]),
            Some("known-game".to_string())
        );
        assert_eq!(
            match_foreground_process("League of Legends.exe", false, &[], &[]),
            Some("known-game".to_string())
        );
        assert_eq!(
            match_foreground_process("Helldivers2.exe", true, &[], &[]),
            Some("known-game".to_string())
        );
    }

    #[test]
    fn matches_unreal_win64_shipping_pattern() {
        assert_eq!(
            match_foreground_process("SomeIndieGame-Win64-Shipping.exe", false, &[], &[]),
            Some("unreal-shipping".to_string())
        );
        assert_eq!(
            match_foreground_process("-win64-shipping.exe", false, &[], &[]),
            None
        );
    }

    #[test]
    fn javaw_matches_only_when_fullscreen() {
        assert_eq!(match_foreground_process("javaw.exe", false, &[], &[]), None);
        assert_eq!(
            match_foreground_process("javaw.exe", true, &[], &[]),
            Some("known-game-fullscreen".to_string())
        );
    }

    #[test]
    fn fullscreen_heuristic_skips_browsers_editors_and_desktop() {
        for exe in [
            "explorer.exe",
            "chrome.exe",
            "msedge.exe",
            "firefox.exe",
            "code.exe",
            "obs64.exe",
            "discord.exe",
            "vlc.exe",
            "AudioForge.exe",
        ] {
            assert_eq!(
                match_foreground_process(exe, true, &[], &[]),
                None,
                "should ignore fullscreen {exe}"
            );
        }

        assert_eq!(
            match_foreground_process("MyUnknownGame.exe", true, &[], &[]),
            Some("fullscreen-heuristic".to_string())
        );
        assert_eq!(
            match_foreground_process("MyUnknownGame.exe", false, &[], &[]),
            None
        );
    }

    #[test]
    fn ignore_list_overrides_user_and_builtin_rules() {
        let extra = vec!["cs2.exe".to_string(), "CustomSim.exe".to_string()];
        let ignore = vec![
            "CS2.EXE".to_string(),
            "mygame-win64-shipping.exe".to_string(),
        ];
        assert_eq!(
            match_foreground_process("cs2.exe", true, &extra, &ignore),
            None
        );
        assert_eq!(
            match_foreground_process("MyGame-Win64-Shipping.exe", true, &extra, &ignore),
            None
        );
        assert_eq!(
            match_foreground_process("customsim.exe", false, &extra, &ignore),
            Some("user-list".to_string())
        );
    }

    #[test]
    fn rect_coverage_handles_exact_and_tolerance_bounds() {
        assert!(is_rect_covering_target(
            (0, 0, 1920, 1080),
            (0, 0, 1920, 1080),
            2
        ));
        assert!(is_rect_covering_target(
            (1, 1, 1919, 1079),
            (0, 0, 1920, 1080),
            2
        ));
        assert!(!is_rect_covering_target(
            (10, 0, 1920, 1080),
            (0, 0, 1920, 1080),
            2
        ));
        assert!(!is_rect_covering_target(
            (0, 0, 0, 0),
            (0, 0, 1920, 1080),
            2
        ));
    }
}

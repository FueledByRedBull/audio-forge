//! Native Win32 click-through layered status pill.
//!
//! Clean-room MIT implementation conceptually inspired by Voise's `overlay.rs`
//! (MIT).
//!
//! - Uses `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`
//!   so mouse clicks pass straight through and focus is never stolen.
//! - Spawns its dedicated Win32 message-loop thread **lazily** on the first
//!   `visible == true` request; if the user never enables the pill, zero
//!   threads, windows, or GDI handles are allocated.
//! - Repaints strictly on state changes (blocks on `GetMessageW` — 0% idle CPU).
//! - Renders a dark translucent pill (`#14171d` @ ~88% alpha) with an
//!   anti-aliased rounded border, colored status dot, and premultiplied-alpha
//!   composited text.

use std::sync::{Arc, Mutex};

/// Screen corner where the status pill is anchored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillCorner {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

/// Visual tone for the status dot inside the pill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillTone {
    Active,
    Muted,
    Bypassed,
    Warning,
    Stopped,
}

/// Complete desired visual state of the floating status pill.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StatusPillState {
    pub visible: bool,
    pub corner: PillCorner,
    pub tone: PillTone,
    pub label: String,
    pub consumer_app: Option<String>,
}

impl Default for StatusPillState {
    fn default() -> Self {
        Self {
            visible: false,
            corner: PillCorner::TopRight,
            tone: PillTone::Stopped,
            label: String::new(),
            consumer_app: None,
        }
    }
}

/// Internal shared state tracking dirty transitions and shutdown.
#[derive(Debug, Clone)]
pub(crate) struct SharedPillState {
    pub(crate) state: StatusPillState,
    pub(crate) dirty: bool,
    pub(crate) closing: bool,
}

impl SharedPillState {
    fn new() -> Self {
        Self {
            state: StatusPillState::default(),
            dirty: false,
            closing: false,
        }
    }
}

/// Apply a candidate state update; returns `true` only when the state changed.
pub(crate) fn apply_state_update(shared: &mut SharedPillState, next: StatusPillState) -> bool {
    if shared.state == next {
        return false;
    }
    shared.state = next;
    shared.dirty = true;
    true
}

/// Map a [`PillTone`] to its RGB accent color.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn tone_rgb(tone: PillTone) -> (u8, u8, u8) {
    match tone {
        PillTone::Active => (0x4C, 0xD9, 0x8B),   // emerald #4cd98b
        PillTone::Muted => (0xB9, 0xA3, 0xF5),    // violet #b9a3f5
        PillTone::Bypassed => (0xE6, 0x9F, 0x5C), // warm amber #e69f5c
        PillTone::Warning => (0xF5, 0xD9, 0x7A),  // amber #f5d97a
        PillTone::Stopped => (0x8B, 0x95, 0xA5),  // muted slate #8b95a5
    }
}

/// Format the pill display text from its label and optional consumer app.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn pill_text(state: &StatusPillState) -> String {
    let label = state.label.trim();
    let consumer = state
        .consumer_app
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match (label.is_empty(), consumer) {
        (false, Some(app)) => format!("{label} \u{00B7} {app}"),
        (false, None) => label.to_string(),
        (true, Some(app)) => app.to_string(),
        (true, None) => "AudioForge".to_string(),
    }
}

/// Compute pill pixel dimensions `(width, height)` for the given display text.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn pill_dimensions(text: &str) -> (i32, i32) {
    let height = 30_i32;
    let char_count = text.chars().count() as i32;
    let raw_width = 40 + char_count * 7;
    (raw_width.clamp(104, 340), height)
}

/// Compute the top-left screen coordinates `(x, y)` of the pill inside a work rect.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pill_origin(
    work_left: i32,
    work_top: i32,
    work_right: i32,
    work_bottom: i32,
    width: i32,
    height: i32,
    corner: PillCorner,
    margin: i32,
) -> (i32, i32) {
    let max_x = (work_right - width).max(work_left);
    let max_y = (work_bottom - height).max(work_top);
    let (x, y) = match corner {
        PillCorner::TopLeft => (work_left + margin, work_top + margin),
        PillCorner::TopRight => (work_right - width - margin, work_top + margin),
        PillCorner::BottomLeft => (work_left + margin, work_bottom - height - margin),
        PillCorner::BottomRight => (work_right - width - margin, work_bottom - height - margin),
    };
    (x.clamp(work_left, max_x), y.clamp(work_top, max_y))
}

/// Signed distance to a rounded rectangle centered at `(cx, cy)` with half-size
/// `(hx, hy)` and corner radius `r`. Negative values are inside.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
fn rounded_rect_sdf(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let dx = (px - cx).abs() - hx + r;
    let dy = (py - cy).abs() - hy + r;
    let outside = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
    let inside = dx.max(dy).min(0.0);
    outside + inside - r
}

/// Rasterize the dark frosted pill background, subtle 1 px border, and status dot
/// into a top-down premultiplied BGRA byte buffer (`width * height * 4` bytes).
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn rasterize_pill_bgra(width: usize, height: usize, dot_rgb: (u8, u8, u8)) -> Vec<u8> {
    let mut buf = vec![0_u8; width.saturating_mul(height).saturating_mul(4)];
    if width == 0 || height == 0 {
        return buf;
    }

    let w = width as f32;
    let h = height as f32;
    let cx = w * 0.5;
    let cy = h * 0.5;
    let hx = (w * 0.5 - 0.5).max(0.5);
    let hy = (h * 0.5 - 0.5).max(0.5);
    let radius = hy;

    // AudioForge surface #14171d @ ~88% opacity (224 / 255).
    const BG_R: f32 = 0x14 as f32 / 255.0;
    const BG_G: f32 = 0x17 as f32 / 255.0;
    const BG_B: f32 = 0x1D as f32 / 255.0;
    const BG_A: f32 = 224.0 / 255.0;

    // Subtle 1 px light border (#ffffff @ 14% alpha).
    const BORDER_A: f32 = 0.14;

    let dot_cx = (h * 0.5).min(w * 0.5);
    let dot_cy = h * 0.5;
    let dot_r = (h * 0.16).clamp(2.5, 5.0);
    let dot_r_f = dot_rgb.0 as f32 / 255.0;
    let dot_g_f = dot_rgb.1 as f32 / 255.0;
    let dot_b_f = dot_rgb.2 as f32 / 255.0;

    for y in 0..height {
        let py = y as f32 + 0.5;
        for x in 0..width {
            let px = x as f32 + 0.5;
            let dist = rounded_rect_sdf(px, py, cx, cy, hx, hy, radius);
            let pill_cov = (0.5 - dist).clamp(0.0, 1.0);
            if pill_cov <= 0.0 {
                continue;
            }

            let mut a = BG_A * pill_cov;
            let mut r = BG_R * a;
            let mut g = BG_G * a;
            let mut b = BG_B * a;

            // Composite subtle 1 px inner border band (-1.0..0.0 px from edge).
            let border_band = (1.0 - (dist + 0.5).abs()).clamp(0.0, 1.0);
            let ba = BORDER_A * border_band * pill_cov;
            if ba > 0.0 {
                let inv = 1.0 - ba;
                r = ba + r * inv;
                g = ba + g * inv;
                b = ba + b * inv;
                a = ba + a * inv;
            }

            // Composite anti-aliased status dot.
            let dx = px - dot_cx;
            let dy = py - dot_cy;
            let dot_dist = (dx * dx + dy * dy).sqrt() - dot_r;
            let dot_cov = (0.5 - dot_dist).clamp(0.0, 1.0) * pill_cov;
            if dot_cov > 0.0 {
                let inv = 1.0 - dot_cov;
                r = dot_r_f * dot_cov + r * inv;
                g = dot_g_f * dot_cov + g * inv;
                b = dot_b_f * dot_cov + b * inv;
                a = dot_cov + a * inv;
            }

            let a_u8 = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
            let r_u8 = ((r.clamp(0.0, 1.0) * 255.0).round() as u8).min(a_u8);
            let g_u8 = ((g.clamp(0.0, 1.0) * 255.0).round() as u8).min(a_u8);
            let b_u8 = ((b.clamp(0.0, 1.0) * 255.0).round() as u8).min(a_u8);

            let idx = (y * width + x) * 4;
            buf[idx] = b_u8;
            buf[idx + 1] = g_u8;
            buf[idx + 2] = r_u8;
            buf[idx + 3] = a_u8;
        }
    }
    buf
}

/// Composite a grayscale text mask (0..=255 coverage per pixel in `mask_bgra`)
/// onto a premultiplied BGRA pill buffer using Porter-Duff `source-over`.
#[cfg_attr(not(any(windows, test)), allow(dead_code))]
pub(crate) fn composite_text_mask(dst_bgra: &mut [u8], mask_bgra: &[u8], text_rgb: (u8, u8, u8)) {
    let sr = text_rgb.0 as f32 / 255.0;
    let sg = text_rgb.1 as f32 / 255.0;
    let sb = text_rgb.2 as f32 / 255.0;
    let count = dst_bgra.len().min(mask_bgra.len()) / 4;
    for i in 0..count {
        let base = i * 4;
        let luma = mask_bgra[base]
            .max(mask_bgra[base + 1])
            .max(mask_bgra[base + 2]);
        if luma == 0 {
            continue;
        }
        let sa = luma as f32 / 255.0;
        let inv = 1.0 - sa;
        let da = dst_bgra[base + 3] as f32 / 255.0;
        let db = dst_bgra[base] as f32 / 255.0;
        let dg = dst_bgra[base + 1] as f32 / 255.0;
        let dr = dst_bgra[base + 2] as f32 / 255.0;

        let out_a = (sa + da * inv).clamp(0.0, 1.0);
        let out_b = (sb * sa + db * inv).clamp(0.0, 1.0);
        let out_g = (sg * sa + dg * inv).clamp(0.0, 1.0);
        let out_r = (sr * sa + dr * inv).clamp(0.0, 1.0);

        let a_u8 = (out_a * 255.0).round() as u8;
        dst_bgra[base] = ((out_b * 255.0).round() as u8).min(a_u8);
        dst_bgra[base + 1] = ((out_g * 255.0).round() as u8).min(a_u8);
        dst_bgra[base + 2] = ((out_r * 255.0).round() as u8).min(a_u8);
        dst_bgra[base + 3] = a_u8;
    }
}

/// Thread-safe handle to a native Win32 click-through floating status pill.
///
/// On non-Windows platforms this is a lightweight no-op storing the latest
/// [`StatusPillState`].
pub struct NativeStatusPill {
    shared: Arc<Mutex<SharedPillState>>,
    #[cfg(windows)]
    worker: Mutex<Option<win32_impl::WorkerHandle>>,
}

impl Default for NativeStatusPill {
    fn default() -> Self {
        Self::new()
    }
}

impl NativeStatusPill {
    /// Create a new hidden status pill handle without spawning any OS thread.
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Mutex::new(SharedPillState::new())),
            #[cfg(windows)]
            worker: Mutex::new(None),
        }
    }

    /// Return a snapshot of the latest requested state.
    pub fn current_state(&self) -> StatusPillState {
        let guard = self
            .shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.state.clone()
    }

    /// Update the status pill state, lazily spawning the Win32 thread on first show.
    ///
    /// Identical consecutive states are ignored without repainting.
    pub fn update(&self, state: StatusPillState) {
        #[cfg(windows)]
        {
            win32_impl::update(&self.shared, &self.worker, state);
        }
        #[cfg(not(windows))]
        {
            let mut guard = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !guard.closing {
                let _ = apply_state_update(&mut guard, state);
            }
        }
    }

    /// Hide the pill without destroying its thread.
    pub fn hide(&self) {
        let mut next = self.current_state();
        next.visible = false;
        self.update(next);
    }

    /// Close the pill window and join its message-loop thread (idempotent).
    pub fn close(&self) {
        #[cfg(windows)]
        {
            win32_impl::close(&self.shared, &self.worker);
        }
        #[cfg(not(windows))]
        {
            let mut guard = self
                .shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.closing = true;
            guard.state.visible = false;
            guard.dirty = false;
        }
    }
}

impl Drop for NativeStatusPill {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(windows)]
mod win32_impl {
    use super::{
        apply_state_update, composite_text_mask, pill_dimensions, pill_origin, pill_text,
        rasterize_pill_bgra, tone_rgb, SharedPillState, StatusPillState,
    };
    use std::ffi::{c_void, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::mpsc::{self, Receiver};
    use std::sync::{Arc, Mutex, PoisonError};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    type Bool = i32;
    type Handle = *mut c_void;
    type Hwnd = *mut c_void;
    type Hinstance = *mut c_void;
    type Hdc = *mut c_void;
    type Hbitmap = *mut c_void;
    type Hfont = *mut c_void;
    type Hmonitor = *mut c_void;
    type WndProc = unsafe extern "system" fn(Hwnd, u32, usize, isize) -> isize;

    const WS_POPUP: u32 = 0x8000_0000;
    const WS_EX_TOPMOST: u32 = 0x0000_0008;
    const WS_EX_TRANSPARENT: u32 = 0x0000_0020;
    const WS_EX_TOOLWINDOW: u32 = 0x0000_0080;
    const WS_EX_LAYERED: u32 = 0x0008_0000;
    const WS_EX_NOACTIVATE: u32 = 0x0800_0000;
    const PILL_EX_STYLE: u32 =
        WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE;

    const CS_HREDRAW: u32 = 0x0002;
    const CS_VREDRAW: u32 = 0x0001;
    const SW_HIDE: i32 = 0;
    const SW_SHOWNOACTIVATE: i32 = 4;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const HWND_TOPMOST: Hwnd = (-1_isize) as Hwnd;

    const WM_DESTROY: u32 = 0x0002;
    const WM_CLOSE: u32 = 0x0010;
    const WM_APP: u32 = 0x8000;
    const WM_APP_UPDATE: u32 = WM_APP + 1;
    const WM_APP_CLOSE: u32 = WM_APP + 2;

    const ULW_ALPHA: u32 = 0x0000_0002;
    const AC_SRC_OVER: u8 = 0x00;
    const AC_SRC_ALPHA: u8 = 0x01;
    const BI_RGB: u32 = 0;
    const DIB_RGB_COLORS: u32 = 0;

    const MONITOR_DEFAULTTOPRIMARY: u32 = 0x0000_0001;
    const SCREEN_MARGIN_PX: i32 = 16;

    const TRANSPARENT_BK: i32 = 1;
    const DT_LEFT: u32 = 0x0000_0000;
    const DT_VCENTER: u32 = 0x0000_0004;
    const DT_SINGLELINE: u32 = 0x0000_0020;
    const DT_NOPREFIX: u32 = 0x0000_0800;
    const DT_END_ELLIPSIS: u32 = 0x0000_8000;

    const FW_SEMIBOLD: i32 = 600;
    const DEFAULT_CHARSET: u32 = 1;
    const OUT_DEFAULT_PRECIS: u32 = 0;
    const CLIP_DEFAULT_PRECIS: u32 = 0;
    const ANTIALIASED_QUALITY: u32 = 4;
    const DEFAULT_PITCH: u32 = 0;
    const FF_SWISS: u32 = 0x20;

    const PILL_TEXT_RGB: (u8, u8, u8) = (0xF0, 0xF3, 0xF7);
    const STARTUP_TIMEOUT: Duration = Duration::from_secs(2);
    const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

    static CLASS_SEQ: AtomicU64 = AtomicU64::new(0);

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Size {
        cx: i32,
        cy: i32,
    }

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
    struct BlendFunction {
        blend_op: u8,
        blend_flags: u8,
        source_constant_alpha: u8,
        alpha_format: u8,
    }

    #[repr(C)]
    struct BitmapInfoHeader {
        bi_size: u32,
        bi_width: i32,
        bi_height: i32,
        bi_planes: u16,
        bi_bit_count: u16,
        bi_compression: u32,
        bi_size_image: u32,
        bi_x_pels_per_meter: i32,
        bi_y_pels_per_meter: i32,
        bi_clr_used: u32,
        bi_clr_important: u32,
    }

    #[repr(C)]
    struct BitmapInfo {
        bmi_header: BitmapInfoHeader,
        bmi_colors: [u32; 1],
    }

    #[repr(C)]
    struct WndClassExW {
        cb_size: u32,
        style: u32,
        lpfn_wnd_proc: WndProc,
        cb_cls_extra: i32,
        cb_wnd_extra: i32,
        h_instance: Hinstance,
        h_icon: Handle,
        h_cursor: Handle,
        hbr_background: Handle,
        lpsz_menu_name: *const u16,
        lpsz_class_name: *const u16,
        h_icon_sm: Handle,
    }

    #[repr(C)]
    struct WinMsg {
        hwnd: Hwnd,
        message: u32,
        w_param: usize,
        l_param: isize,
        time: u32,
        pt_x: i32,
        pt_y: i32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lp_module_name: *const u16) -> Hinstance;
        fn GetCurrentProcessId() -> u32;
    }

    #[link(name = "user32")]
    unsafe extern "system" {
        fn RegisterClassExW(lpwcx: *const WndClassExW) -> u16;
        fn UnregisterClassW(lp_class_name: *const u16, h_instance: Hinstance) -> Bool;
        fn CreateWindowExW(
            dw_ex_style: u32,
            lp_class_name: *const u16,
            lp_window_name: *const u16,
            dw_style: u32,
            x: i32,
            y: i32,
            n_width: i32,
            n_height: i32,
            h_wnd_parent: Hwnd,
            h_menu: Handle,
            h_instance: Hinstance,
            lp_param: *mut c_void,
        ) -> Hwnd;
        fn DestroyWindow(hwnd: Hwnd) -> Bool;
        fn DefWindowProcW(hwnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> isize;
        fn PostQuitMessage(n_exit_code: i32);
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> Bool;
        fn SetWindowPos(
            hwnd: Hwnd,
            hwnd_insert_after: Hwnd,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            u_flags: u32,
        ) -> Bool;
        fn GetMessageW(
            lp_msg: *mut WinMsg,
            hwnd: Hwnd,
            w_msg_filter_min: u32,
            w_msg_filter_max: u32,
        ) -> Bool;
        fn TranslateMessage(lp_msg: *const WinMsg) -> Bool;
        fn DispatchMessageW(lp_msg: *const WinMsg) -> isize;
        fn PostMessageW(hwnd: Hwnd, msg: u32, w_param: usize, l_param: isize) -> Bool;
        fn UpdateLayeredWindow(
            hwnd: Hwnd,
            hdc_dst: Hdc,
            ppt_dst: *const Point,
            psize: *const Size,
            hdc_src: Hdc,
            ppt_src: *const Point,
            cr_key: u32,
            pblend: *const BlendFunction,
            dw_flags: u32,
        ) -> Bool;
        fn MonitorFromWindow(hwnd: Hwnd, dw_flags: u32) -> Hmonitor;
        fn GetMonitorInfoW(h_monitor: Hmonitor, lpmi: *mut MonitorInfo) -> Bool;
        fn DrawTextW(
            hdc: Hdc,
            lpch_text: *const u16,
            cch_text: i32,
            lprc: *mut Rect,
            format: u32,
        ) -> i32;
        fn GetDC(hwnd: Hwnd) -> Hdc;
        fn ReleaseDC(hwnd: Hwnd, hdc: Hdc) -> i32;
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
        fn DeleteDC(hdc: Hdc) -> Bool;
        fn CreateDIBSection(
            hdc: Hdc,
            pbmi: *const BitmapInfo,
            usage: u32,
            ppv_bits: *mut *mut c_void,
            h_section: Handle,
            offset: u32,
        ) -> Hbitmap;
        fn SelectObject(hdc: Hdc, h: Handle) -> Handle;
        fn DeleteObject(ho: Handle) -> Bool;
        fn CreateFontW(
            c_height: i32,
            c_width: i32,
            c_escapement: i32,
            c_orientation: i32,
            c_weight: i32,
            b_italic: u32,
            b_underline: u32,
            b_strike_out: u32,
            i_char_set: u32,
            i_out_precision: u32,
            i_clip_precision: u32,
            i_quality: u32,
            i_pitch_and_family: u32,
            psz_face_name: *const u16,
        ) -> Hfont;
        fn SetBkMode(hdc: Hdc, mode: i32) -> i32;
        fn SetTextColor(hdc: Hdc, color: u32) -> u32;
        fn GdiFlush() -> Bool;
    }

    pub(super) struct WorkerHandle {
        hwnd: usize,
        done: Receiver<()>,
        join: Option<JoinHandle<()>>,
    }

    struct ScreenDc(Hdc);

    impl Drop for ScreenDc {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Screen DC obtained from `GetDC(null_mut())`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { ReleaseDC(null_mut(), self.0) };
            }
        }
    }

    struct MemoryDc(Hdc);

    impl Drop for MemoryDc {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned memory DC created by `CreateCompatibleDC`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { DeleteDC(self.0) };
            }
        }
    }

    struct OwnedGdiObject(Handle);

    impl Drop for OwnedGdiObject {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: Owned GDI object (bitmap/font) no longer selected in any DC.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { DeleteObject(self.0) };
            }
        }
    }

    struct SelectedObject {
        hdc: Hdc,
        prev: Handle,
    }

    impl Drop for SelectedObject {
        fn drop(&mut self) {
            if !self.hdc.is_null() && !self.prev.is_null() {
                // SAFETY: Restores previous GDI object before owned object/DC is deleted.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { SelectObject(self.hdc, self.prev) };
            }
        }
    }

    struct OwnedWindow {
        hwnd: Hwnd,
        class_name: Vec<u16>,
        hinstance: Hinstance,
    }

    impl Drop for OwnedWindow {
        fn drop(&mut self) {
            if !self.hwnd.is_null() {
                // SAFETY: Destroys the pill HWND owned by this thread.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { DestroyWindow(self.hwnd) };
            }
            if !self.class_name.is_empty() {
                // SAFETY: Unregisters the unique class name after its window is destroyed.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { UnregisterClassW(self.class_name.as_ptr(), self.hinstance) };
            }
        }
    }

    fn to_wide(value: &str) -> Vec<u16> {
        OsStr::new(value)
            .encode_wide()
            .filter(|&c| c != 0)
            .chain(std::iter::once(0))
            .collect()
    }

    unsafe extern "system" fn pill_wnd_proc(
        hwnd: Hwnd,
        msg: u32,
        w_param: usize,
        l_param: isize,
    ) -> isize {
        match msg {
            WM_CLOSE => {
                // SAFETY: Standard close handling inside the owning thread.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { DestroyWindow(hwnd) };
                0
            }
            WM_DESTROY => {
                // SAFETY: Terminates the dedicated message loop cleanly.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { PostQuitMessage(0) };
                0
            }
            _ => {
                // SAFETY: Forwards unhandled messages to Win32 default procedure.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                unsafe { DefWindowProcW(hwnd, msg, w_param, l_param) }
            }
        }
    }

    fn primary_work_rect() -> Rect {
        let mut info = MonitorInfo {
            cb_size: std::mem::size_of::<MonitorInfo>() as u32,
            rc_monitor: Rect {
                left: 0,
                top: 0,
                right: 1920,
                bottom: 1080,
            },
            rc_work: Rect {
                left: 0,
                top: 0,
                right: 1920,
                bottom: 1040,
            },
            dw_flags: 0,
        };
        // SAFETY: Requests the primary monitor handle without needing a window.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hmon = unsafe { MonitorFromWindow(null_mut(), MONITOR_DEFAULTTOPRIMARY) };
        if !hmon.is_null() {
            // SAFETY: `info.cb_size` matches `sizeof(MONITORINFO)` and `hmon` is non-null.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { GetMonitorInfoW(hmon, &mut info) };
        }
        info.rc_work
    }

    fn render_and_apply(hwnd: Hwnd, state: &StatusPillState) {
        if !state.visible {
            // SAFETY: Hides the pill without activating it.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { ShowWindow(hwnd, SW_HIDE) };
            return;
        }

        let text = pill_text(state);
        let (width, height) = pill_dimensions(&text);
        let work = primary_work_rect();
        let (x, y) = pill_origin(
            work.left,
            work.top,
            work.right,
            work.bottom,
            width,
            height,
            state.corner,
            SCREEN_MARGIN_PX,
        );

        let mut pill_bgra =
            rasterize_pill_bgra(width as usize, height as usize, tone_rgb(state.tone));

        // SAFETY: Retrieves the screen DC; released automatically by `ScreenDc`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let screen_dc = ScreenDc(unsafe { GetDC(null_mut()) });
        if screen_dc.0.is_null() {
            return;
        }
        // SAFETY: Creates a compatible memory DC; deleted automatically by `MemoryDc`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let mem_dc = MemoryDc(unsafe { CreateCompatibleDC(screen_dc.0) });
        if mem_dc.0.is_null() {
            return;
        }

        let bmi = BitmapInfo {
            bmi_header: BitmapInfoHeader {
                bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                bi_width: width,
                // Negative height selects a top-down DIB matching our raster buffer.
                bi_height: -height,
                bi_planes: 1,
                bi_bit_count: 32,
                bi_compression: BI_RGB,
                bi_size_image: 0,
                bi_x_pels_per_meter: 0,
                bi_y_pels_per_meter: 0,
                bi_clr_used: 0,
                bi_clr_important: 0,
            },
            bmi_colors: [0],
        };

        let mut bits: *mut c_void = null_mut();
        // SAFETY: Allocates a 32-bit top-down DIB section freed by `OwnedGdiObject`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let dib = OwnedGdiObject(unsafe {
            CreateDIBSection(mem_dc.0, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0)
        });
        if dib.0.is_null() || bits.is_null() {
            return;
        }

        // SAFETY: Selects the DIB into `mem_dc`; `prev_bmp` restores before drop.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let _prev_bmp = SelectedObject {
            hdc: mem_dc.0,
            prev: unsafe { SelectObject(mem_dc.0, dib.0) },
        };

        let byte_len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);

        // Pass 1: render crisp white-on-black grayscale text mask using GDI
        // (avoids DrawTextW clobbering alpha bytes in layered windows).
        let face = to_wide("Segoe UI");
        // SAFETY: Creates a temporary UI font freed by `OwnedGdiObject`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let font = OwnedGdiObject(unsafe {
            CreateFontW(
                -13,
                0,
                0,
                0,
                FW_SEMIBOLD,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                DEFAULT_PITCH | FF_SWISS,
                face.as_ptr(),
            )
        });
        if !font.0.is_null() {
            // SAFETY: Selects the font into `mem_dc`; restored before font deletion.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            let _prev_font = SelectedObject {
                hdc: mem_dc.0,
                prev: unsafe { SelectObject(mem_dc.0, font.0) },
            };
            // SAFETY: Zeroes the DIB memory to pure black before drawing the text mask.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                std::ptr::write_bytes(bits.cast::<u8>(), 0, byte_len);
                SetBkMode(mem_dc.0, TRANSPARENT_BK);
                SetTextColor(mem_dc.0, 0x00FF_FFFF);
            }
            let wide_text = to_wide(&text);
            let text_len = wide_text.len().saturating_sub(1) as i32;
            let mut text_rect = Rect {
                left: 28,
                top: 0,
                right: (width - 12).max(28),
                bottom: height,
            };
            // SAFETY: Draws text into our black DIB mask and flushes GDI before reading pixels.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                DrawTextW(
                    mem_dc.0,
                    wide_text.as_ptr(),
                    text_len,
                    &mut text_rect,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | DT_END_ELLIPSIS,
                );
                GdiFlush();
                let mask_slice = std::slice::from_raw_parts(bits.cast::<u8>(), byte_len);
                composite_text_mask(&mut pill_bgra, mask_slice, PILL_TEXT_RGB);
            }
        }

        // Pass 2: upload final premultiplied BGRA pixels to the layered window.
        // SAFETY: `bits` holds at least `byte_len` bytes matching `pill_bgra.len()`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            std::ptr::copy_nonoverlapping(pill_bgra.as_ptr(), bits.cast::<u8>(), byte_len);
            GdiFlush();
        }

        let dst_pt = Point { x, y };
        let src_pt = Point { x: 0, y: 0 };
        let size = Size {
            cx: width,
            cy: height,
        };
        let blend = BlendFunction {
            blend_op: AC_SRC_OVER,
            blend_flags: 0,
            source_constant_alpha: 255,
            alpha_format: AC_SRC_ALPHA,
        };
        // SAFETY: Uploads premultiplied BGRA DIB to the layered pill window without focus.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            UpdateLayeredWindow(
                hwnd,
                screen_dc.0,
                &dst_pt,
                &size,
                mem_dc.0,
                &src_pt,
                0,
                &blend,
                ULW_ALPHA,
            );
            SetWindowPos(
                hwnd,
                HWND_TOPMOST,
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            );
            ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        }
    }

    fn take_dirty_state(shared: &Arc<Mutex<SharedPillState>>) -> Option<StatusPillState> {
        let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.closing || !guard.dirty {
            return None;
        }
        guard.dirty = false;
        Some(guard.state.clone())
    }

    fn run_message_loop(
        shared: Arc<Mutex<SharedPillState>>,
        ready_tx: mpsc::SyncSender<usize>,
        done_tx: mpsc::SyncSender<()>,
        startup_cancelled: Arc<AtomicBool>,
        created_hwnd: Arc<AtomicUsize>,
    ) {
        let _done_signal = DoneSignal(done_tx);
        if startup_cancelled.load(Ordering::Acquire) {
            let _ = ready_tx.try_send(0);
            return;
        }
        // SAFETY: Retrieves current module handle and PID for unique class registration.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let (hinstance, pid) = unsafe { (GetModuleHandleW(null()), GetCurrentProcessId()) };
        let seq = CLASS_SEQ.fetch_add(1, Ordering::Relaxed);
        let class_name = to_wide(&format!("AudioForgeStatusPill_{pid}_{seq}"));
        let window_name = to_wide("AudioForge Status");

        let wc = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfn_wnd_proc: pill_wnd_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinstance,
            h_icon: null_mut(),
            h_cursor: null_mut(),
            hbr_background: null_mut(),
            lpsz_menu_name: null(),
            lpsz_class_name: class_name.as_ptr(),
            h_icon_sm: null_mut(),
        };

        // SAFETY: Valid `WNDCLASSEXW` with unique NUL-terminated class name.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        if unsafe { RegisterClassExW(&wc) } == 0 {
            let _ = ready_tx.try_send(0);
            return;
        }

        // SAFETY: Creates a click-through, topmost, non-activating layered popup window.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let hwnd = unsafe {
            CreateWindowExW(
                PILL_EX_STYLE,
                class_name.as_ptr(),
                window_name.as_ptr(),
                WS_POPUP,
                0,
                0,
                160,
                30,
                null_mut(),
                null_mut(),
                hinstance,
                null_mut(),
            )
        };
        if hwnd.is_null() {
            // SAFETY: Unregister class on window creation failure.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { UnregisterClassW(class_name.as_ptr(), hinstance) };
            let _ = ready_tx.try_send(0);
            return;
        }
        let owned_window = OwnedWindow {
            hwnd,
            class_name,
            hinstance,
        };

        if startup_cancelled.load(Ordering::Acquire) {
            let _ = ready_tx.try_send(0);
            drop(owned_window);
            return;
        }

        created_hwnd.store(owned_window.hwnd as usize, Ordering::SeqCst);
        if startup_cancelled.load(Ordering::SeqCst) {
            let _ = ready_tx.try_send(0);
            drop(owned_window);
            return;
        }

        let _ = ready_tx.try_send(owned_window.hwnd as usize);

        if startup_cancelled.load(Ordering::Acquire) {
            drop(owned_window);
            return;
        }

        // Initial paint in case state became visible before WM_APP_UPDATE arrived.
        if let Some(state) = take_dirty_state(&shared) {
            render_and_apply(owned_window.hwnd, &state);
        }

        let mut msg = WinMsg {
            hwnd: null_mut(),
            message: 0,
            w_param: 0,
            l_param: 0,
            time: 0,
            pt_x: 0,
            pt_y: 0,
        };
        // Blocks inside GetMessageW -> 0.0% idle CPU.
        // SAFETY: Standard thread-local Win32 message loop for the owned pill HWND.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        while unsafe { GetMessageW(&mut msg, null_mut(), 0, 0) } > 0 {
            if msg.message == WM_APP_UPDATE {
                if let Some(state) = take_dirty_state(&shared) {
                    render_and_apply(owned_window.hwnd, &state);
                }
                continue;
            }
            if msg.message == WM_APP_CLOSE {
                break;
            }
            // SAFETY: Dispatches any standard window lifecycle messages.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        drop(owned_window);
    }

    struct DoneSignal(mpsc::SyncSender<()>);

    impl Drop for DoneSignal {
        fn drop(&mut self) {
            let _ = self.0.try_send(());
        }
    }

    pub(super) fn update(
        shared: &Arc<Mutex<SharedPillState>>,
        worker_slot: &Mutex<Option<WorkerHandle>>,
        state: StatusPillState,
    ) {
        let mut worker_guard = worker_slot.lock().unwrap_or_else(PoisonError::into_inner);
        let (changed, should_spawn) = {
            let mut state_guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
            if state_guard.closing {
                return;
            }
            let wants_visible = state.visible;
            let changed = apply_state_update(&mut state_guard, state);
            let should_spawn = worker_guard.is_none() && wants_visible;
            (changed, should_spawn)
        };

        if should_spawn {
            let (ready_tx, ready_rx) = mpsc::sync_channel::<usize>(1);
            let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
            let startup_cancelled = Arc::new(AtomicBool::new(false));
            let created_hwnd = Arc::new(AtomicUsize::new(0));
            let shared_clone = Arc::clone(shared);
            let cancelled_clone = Arc::clone(&startup_cancelled);
            let hwnd_clone = Arc::clone(&created_hwnd);
            let spawned = thread::Builder::new()
                .name("audioforge-status-pill".to_string())
                .spawn(move || {
                    run_message_loop(shared_clone, ready_tx, done_tx, cancelled_clone, hwnd_clone)
                });
            if let Ok(join) = spawned {
                match ready_rx.recv_timeout(STARTUP_TIMEOUT) {
                    Ok(hwnd) if hwnd != 0 => {
                        *worker_guard = Some(WorkerHandle {
                            hwnd,
                            done: done_rx,
                            join: Some(join),
                        });
                    }
                    _ => {
                        startup_cancelled.store(true, Ordering::SeqCst);
                        let late_hwnd = created_hwnd.load(Ordering::SeqCst);
                        if late_hwnd != 0 {
                            // SAFETY: Posts close to a pill HWND created right around startup timeout.
                            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                            unsafe { PostMessageW(late_hwnd as Hwnd, WM_APP_CLOSE, 0, 0) };
                        }
                        if done_rx.recv_timeout(SHUTDOWN_TIMEOUT).is_ok() {
                            let _ = join.join();
                        }
                    }
                }
            }
            return;
        }

        if changed {
            if let Some(worker) = worker_guard.as_ref() {
                if worker.hwnd != 0 {
                    // SAFETY: Posts a wake-up message to the live pill HWND; no blocking.
                    // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                    unsafe { PostMessageW(worker.hwnd as Hwnd, WM_APP_UPDATE, 0, 0) };
                }
            }
        }
    }

    #[cfg(test)]
    pub(super) fn run_message_loop_for_test(
        shared: Arc<Mutex<SharedPillState>>,
        ready_tx: mpsc::SyncSender<usize>,
        done_tx: mpsc::SyncSender<()>,
        startup_cancelled: Arc<AtomicBool>,
        created_hwnd: Arc<AtomicUsize>,
    ) {
        run_message_loop(shared, ready_tx, done_tx, startup_cancelled, created_hwnd);
    }

    pub(super) fn close(
        shared: &Arc<Mutex<SharedPillState>>,
        worker_slot: &Mutex<Option<WorkerHandle>>,
    ) {
        let handle = {
            let mut worker_guard = worker_slot.lock().unwrap_or_else(PoisonError::into_inner);
            {
                let mut state_guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
                state_guard.closing = true;
                state_guard.state.visible = false;
                state_guard.dirty = false;
            }
            worker_guard.take()
        };

        let Some(mut worker) = handle else {
            return;
        };
        if worker.hwnd != 0 {
            // SAFETY: Requests clean message-loop exit on the pill HWND.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe { PostMessageW(worker.hwnd as Hwnd, WM_APP_CLOSE, 0, 0) };
        }
        // Bounded join: wait briefly for thread completion signal before joining.
        if worker.done.recv_timeout(SHUTDOWN_TIMEOUT).is_ok() {
            if let Some(join) = worker.join.take() {
                let _ = join.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pill_origin_places_all_four_corners_inside_work_rect() {
        let (wl, wt, wr, wb) = (0, 0, 1920, 1040);
        let (w, h, m) = (180, 30, 16);

        assert_eq!(
            pill_origin(wl, wt, wr, wb, w, h, PillCorner::TopLeft, m),
            (16, 16)
        );
        assert_eq!(
            pill_origin(wl, wt, wr, wb, w, h, PillCorner::TopRight, m),
            (1724, 16)
        );
        assert_eq!(
            pill_origin(wl, wt, wr, wb, w, h, PillCorner::BottomLeft, m),
            (16, 994)
        );
        assert_eq!(
            pill_origin(wl, wt, wr, wb, w, h, PillCorner::BottomRight, m),
            (1724, 994)
        );
    }

    #[test]
    fn pill_origin_clamps_on_tiny_work_rect() {
        assert_eq!(
            pill_origin(10, 20, 100, 40, 200, 50, PillCorner::BottomRight, 16),
            (10, 20)
        );
    }

    #[test]
    fn rasterized_bgra_has_transparent_corners_opaque_center_and_premultiplied_pixels() {
        let (w, h) = (140_usize, 30_usize);
        let buf = rasterize_pill_bgra(w, h, tone_rgb(PillTone::Active));
        assert_eq!(buf.len(), w * h * 4);

        // Extreme outer corners must be fully transparent.
        for (x, y) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
            let idx = (y * w + x) * 4;
            assert_eq!(buf[idx + 3], 0, "corner ({x}, {y}) alpha must be 0");
        }

        // Center pixel must be visible (~88% alpha).
        let center_idx = ((h / 2) * w + (w / 2)) * 4;
        assert!(buf[center_idx + 3] > 200, "center pixel should be visible");

        // Status dot pixel on the left should be fully opaque emerald.
        let dot_idx = ((h / 2) * w + (h / 2)) * 4;
        assert_eq!(buf[dot_idx + 3], 255);
        assert_eq!(buf[dot_idx + 2], 0x4C); // R
        assert_eq!(buf[dot_idx + 1], 0xD9); // G
        assert_eq!(buf[dot_idx], 0x8B); // B

        // Every pixel must satisfy premultiplied alpha invariant: R,G,B <= A.
        for chunk in buf.chunks_exact(4) {
            let (b, g, r, a) = (chunk[0], chunk[1], chunk[2], chunk[3]);
            assert!(
                b <= a && g <= a && r <= a,
                "non-premultiplied pixel ({r},{g},{b},{a})"
            );
        }
    }

    #[test]
    fn state_dedup_marks_dirty_only_on_change() {
        let mut shared = SharedPillState::new();
        assert!(!shared.dirty);

        let same = StatusPillState::default();
        assert!(!apply_state_update(&mut shared, same));
        assert!(!shared.dirty);

        let active = StatusPillState {
            visible: true,
            corner: PillCorner::TopLeft,
            tone: PillTone::Active,
            label: "Active".to_string(),
            consumer_app: Some("Discord".to_string()),
        };
        assert!(apply_state_update(&mut shared, active.clone()));
        assert!(shared.dirty);

        shared.dirty = false;
        assert!(!apply_state_update(&mut shared, active));
        assert!(!shared.dirty);
    }

    #[test]
    fn pill_text_and_composite_mask_work_cleanly() {
        let state = StatusPillState {
            visible: true,
            corner: PillCorner::TopRight,
            tone: PillTone::Active,
            label: "Live".to_string(),
            consumer_app: Some("Discord".to_string()),
        };
        assert_eq!(pill_text(&state), "Live \u{00B7} Discord");
        assert_eq!(pill_dimensions(""), (104, 30));
        assert_eq!(pill_dimensions("Live \u{00B7} Discord"), (138, 30));
        assert_eq!(pill_dimensions(&"a".repeat(60)), (340, 30));

        let mut dst = vec![0x1D, 0x17, 0x14, 224];
        let mask = vec![255, 255, 255, 0];
        composite_text_mask(&mut dst, &mask, (0xF0, 0xF3, 0xF7));
        assert_eq!(dst, vec![0xF7, 0xF3, 0xF0, 255]);
    }

    #[cfg(windows)]
    #[test]
    fn startup_cancelled_aborts_before_creating_window() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::mpsc;
        use std::time::Duration;

        let shared = Arc::new(Mutex::new(SharedPillState::new()));
        let (ready_tx, ready_rx) = mpsc::sync_channel::<usize>(1);
        let (done_tx, done_rx) = mpsc::sync_channel::<()>(1);
        let startup_cancelled = Arc::new(AtomicBool::new(true));
        let created_hwnd = Arc::new(AtomicUsize::new(0));

        let handle = std::thread::spawn({
            let shared = Arc::clone(&shared);
            let cancelled = Arc::clone(&startup_cancelled);
            let hwnd = Arc::clone(&created_hwnd);
            move || {
                win32_impl::run_message_loop_for_test(shared, ready_tx, done_tx, cancelled, hwnd)
            }
        });

        assert_eq!(
            ready_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            0,
            "cancelled startup must report hwnd 0"
        );
        assert!(
            done_rx.recv_timeout(Duration::from_secs(2)).is_ok(),
            "cancelled startup must exit promptly"
        );
        assert_eq!(created_hwnd.load(Ordering::Acquire), 0);
        handle.join().expect("worker thread exited cleanly");
    }
}

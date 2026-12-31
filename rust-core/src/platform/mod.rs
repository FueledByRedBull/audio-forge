//! Shared OS/desktop platform glue exposed to Python via PyO3.
//!
//! Pure parsing, escaping, and cross-platform helpers live here. Windows COM,
//! registry, hotkey, icon, and accessibility FFI live in [`win32`], and Linux
//! XDG / GTK / D-Bus helpers live in [`linux`].

pub mod linux;
#[cfg(windows)]
pub mod win32;
pub mod win32_game_mode;
pub mod win32_sessions;
pub mod win32_status_pill;
pub mod win32_volume_lock;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::collections::HashMap;

use crate::catch_panic;

pub(crate) const MOD_ALT: u32 = 0x0001;
pub(crate) const MOD_CONTROL: u32 = 0x0002;
pub(crate) const MOD_SHIFT: u32 = 0x0004;
pub(crate) const MOD_WIN: u32 = 0x0008;

/// Parse a compact `Ctrl+Alt+M` shortcut into Win32 `(modifiers, virtual_key)`.
pub(crate) fn parse_global_hotkey_impl(shortcut: &str) -> Result<(u32, u32), String> {
    let parts: Vec<String> = shortcut
        .split('+')
        .map(|part| part.trim().to_ascii_uppercase())
        .collect();
    if parts.len() < 2 || parts.iter().any(String::is_empty) {
        return Err("shortcut must contain a modifier and a key".to_string());
    }

    let mut modifiers = 0_u32;
    for part in &parts[..parts.len() - 1] {
        let modifier = match part.as_str() {
            "ALT" => MOD_ALT,
            "CTRL" | "CONTROL" => MOD_CONTROL,
            "SHIFT" => MOD_SHIFT,
            "WIN" | "WINDOWS" | "META" => MOD_WIN,
            _ => return Err(format!("unsupported hotkey modifier: {part}")),
        };
        modifiers |= modifier;
    }

    let key = &parts[parts.len() - 1];
    let virtual_key = if key.len() == 1 && key.as_bytes()[0].is_ascii_alphanumeric() {
        u32::from(key.as_bytes()[0])
    } else if let Some(vk) = special_virtual_key(key) {
        vk
    } else if let Some(rest) = key.strip_prefix('F') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            let number = rest
                .parse::<u32>()
                .map_err(|_| "function key must be F1 through F24".to_string())?;
            if !(1..=24).contains(&number) {
                return Err("function key must be F1 through F24".to_string());
            }
            0x70 + number - 1
        } else {
            return Err(format!("unsupported hotkey key: {key}"));
        }
    } else {
        return Err(format!("unsupported hotkey key: {key}"));
    };

    Ok((modifiers, virtual_key))
}

fn special_virtual_key(key: &str) -> Option<u32> {
    match key {
        "BACKSPACE" => Some(0x08),
        "TAB" => Some(0x09),
        "ENTER" | "RETURN" => Some(0x0D),
        "ESC" | "ESCAPE" => Some(0x1B),
        "SPACE" => Some(0x20),
        "DELETE" => Some(0x2E),
        "INSERT" => Some(0x2D),
        "HOME" => Some(0x24),
        "END" => Some(0x23),
        "PAGEUP" => Some(0x21),
        "PAGEDOWN" => Some(0x22),
        "UP" => Some(0x26),
        "DOWN" => Some(0x28),
        "LEFT" => Some(0x25),
        "RIGHT" => Some(0x27),
        _ => None,
    }
}

/// Translate a `Ctrl+Alt+M` shortcut into XDG GlobalShortcuts `CTRL+ALT+m` form.
pub(crate) fn portal_trigger_impl(shortcut: &str) -> Result<String, String> {
    let parts: Vec<String> = shortcut
        .split('+')
        .map(|part| part.trim().to_ascii_uppercase())
        .collect();
    if parts.len() < 2 || parts.iter().any(String::is_empty) {
        return Err("shortcut must contain a modifier and a key".to_string());
    }

    let mut out = Vec::with_capacity(parts.len());
    for part in &parts[..parts.len() - 1] {
        let modifier = match part.as_str() {
            "ALT" => "ALT",
            "CTRL" | "CONTROL" => "CTRL",
            "SHIFT" => "SHIFT",
            "WIN" | "WINDOWS" | "META" => "LOGO",
            _ => return Err(format!("unsupported hotkey modifier: {part}")),
        };
        out.push(modifier.to_string());
    }

    let key = &parts[parts.len() - 1];
    let name = if key.len() == 1 && key.as_bytes()[0].is_ascii_alphanumeric() {
        key.to_ascii_lowercase()
    } else if let Some(xkb) = xkb_key_name(key) {
        xkb.to_string()
    } else if let Some(rest) = key.strip_prefix('F') {
        if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
            let number = rest
                .parse::<u32>()
                .map_err(|_| format!("unsupported hotkey key: {key}"))?;
            if !(1..=24).contains(&number) {
                return Err(format!("unsupported hotkey key: {key}"));
            }
            key.clone()
        } else {
            return Err(format!("unsupported hotkey key: {key}"));
        }
    } else {
        return Err(format!("unsupported hotkey key: {key}"));
    };

    out.push(name);
    Ok(out.join("+"))
}

fn xkb_key_name(key: &str) -> Option<&'static str> {
    match key {
        "BACKSPACE" => Some("BackSpace"),
        "TAB" => Some("Tab"),
        "ENTER" | "RETURN" => Some("Return"),
        "ESC" | "ESCAPE" => Some("Escape"),
        "SPACE" => Some("space"),
        "DELETE" => Some("Delete"),
        "INSERT" => Some("Insert"),
        "HOME" => Some("Home"),
        "END" => Some("End"),
        "PAGEUP" => Some("Page_Up"),
        "PAGEDOWN" => Some("Page_Down"),
        "UP" => Some("Up"),
        "DOWN" => Some("Down"),
        "LEFT" => Some("Left"),
        "RIGHT" => Some("Right"),
        _ => None,
    }
}

#[pyfunction]
fn parse_global_hotkey(shortcut: &str) -> PyResult<(u32, u32)> {
    catch_panic(|| parse_global_hotkey_impl(shortcut).map_err(PyValueError::new_err))
}

#[pyfunction]
fn portal_trigger(shortcut: &str) -> PyResult<String> {
    catch_panic(|| portal_trigger_impl(shortcut).map_err(PyValueError::new_err))
}

#[pyfunction]
fn dbus_object_path(app_id: &str) -> PyResult<String> {
    catch_panic(|| Ok(linux::dbus_object_path_impl(app_id)))
}

#[pyfunction]
fn escape_dbus_address_value(value: &str) -> PyResult<String> {
    catch_panic(|| Ok(linux::escape_dbus_address_value_impl(value)))
}

#[pyfunction]
fn resolve_dbus_session_bus_address() -> PyResult<Option<String>> {
    catch_panic(|| Ok(linux::resolve_dbus_session_bus_address_impl()))
}

#[pyfunction]
fn autostart_dir() -> PyResult<String> {
    catch_panic(|| {
        linux::autostart_dir_impl()
            .map(|path| path.to_string_lossy().into_owned())
            .map_err(pyo3::exceptions::PyOSError::new_err)
    })
}

#[pyfunction]
fn desktop_exec_argument(value: &str) -> PyResult<String> {
    catch_panic(|| Ok(linux::desktop_exec_argument_impl(value)))
}

#[pyfunction]
fn parse_desktop_entry_keys(text: &str) -> PyResult<HashMap<String, String>> {
    catch_panic(|| Ok(linux::parse_desktop_entry_keys_impl(text)))
}

#[pyfunction]
fn parse_gtk_animations_ini(text: &str) -> PyResult<Option<bool>> {
    catch_panic(|| Ok(linux::parse_gtk_animations_ini_impl(text)))
}

#[pyfunction]
fn gtk_animations_enabled() -> PyResult<Option<bool>> {
    catch_panic(|| Ok(linux::gtk_animations_enabled_impl()))
}

#[cfg(windows)]
#[pyfunction]
fn windows_user_sid() -> PyResult<String> {
    catch_panic(|| win32::current_user_sid().map_err(PyErr::from))
}

#[cfg(not(windows))]
#[pyfunction]
fn windows_user_sid() -> PyResult<String> {
    catch_panic(|| {
        Err(pyo3::exceptions::PyOSError::new_err(
            "Windows account SID lookup is only available on Windows",
        ))
    })
}

#[cfg(windows)]
#[pyfunction]
fn read_win32_msg(ptr: usize) -> PyResult<(u32, usize, isize)> {
    catch_panic(|| Ok(win32::read_msg(ptr)))
}

#[cfg(not(windows))]
#[pyfunction]
fn read_win32_msg(_ptr: usize) -> PyResult<(u32, usize, isize)> {
    catch_panic(|| Ok((0, 0, 0)))
}

#[cfg(windows)]
#[pyfunction]
fn register_win32_hotkey(hotkey_id: i32, modifiers: u32, virtual_key: u32) -> PyResult<()> {
    catch_panic(|| win32::register_hotkey(hotkey_id, modifiers, virtual_key).map_err(PyErr::from))
}

#[cfg(not(windows))]
#[pyfunction]
fn register_win32_hotkey(_hotkey_id: i32, _modifiers: u32, _virtual_key: u32) -> PyResult<()> {
    catch_panic(|| {
        Err(pyo3::exceptions::PyOSError::new_err(
            "Win32 RegisterHotKey is only available on Windows",
        ))
    })
}

#[cfg(windows)]
#[pyfunction]
fn unregister_win32_hotkey(hotkey_id: i32) -> PyResult<bool> {
    catch_panic(|| Ok(win32::unregister_hotkey(hotkey_id)))
}

#[cfg(not(windows))]
#[pyfunction]
fn unregister_win32_hotkey(_hotkey_id: i32) -> PyResult<bool> {
    catch_panic(|| Ok(false))
}

#[cfg(windows)]
#[pyfunction]
fn win32_key_down(virtual_key: i32) -> PyResult<bool> {
    catch_panic(|| Ok(win32::key_down(virtual_key)))
}

#[cfg(not(windows))]
#[pyfunction]
fn win32_key_down(_virtual_key: i32) -> PyResult<bool> {
    catch_panic(|| Ok(false))
}

#[cfg(windows)]
#[pyfunction]
fn windows_startup_dir() -> PyResult<String> {
    catch_panic(|| win32::startup_dir().map_err(PyErr::from))
}

#[cfg(not(windows))]
#[pyfunction]
fn windows_startup_dir() -> PyResult<String> {
    catch_panic(|| {
        Err(pyo3::exceptions::PyOSError::new_err(
            "Windows Startup folder lookup is only available on Windows",
        ))
    })
}

#[cfg(windows)]
#[pyfunction]
fn read_windows_shortcut(path: &str) -> PyResult<(String, String, String)> {
    catch_panic(|| win32::read_shortcut(path).map_err(PyErr::from))
}

#[cfg(not(windows))]
#[pyfunction]
fn read_windows_shortcut(_path: &str) -> PyResult<(String, String, String)> {
    catch_panic(|| {
        Err(pyo3::exceptions::PyOSError::new_err(
            "Windows shortcut inspection is only available on Windows",
        ))
    })
}

#[cfg(windows)]
#[pyfunction]
fn write_windows_shortcut(
    path: &str,
    target: &str,
    arguments: &str,
    description: &str,
    working_directory: &str,
) -> PyResult<()> {
    catch_panic(|| {
        win32::write_shortcut(path, target, arguments, description, working_directory)
            .map_err(PyErr::from)
    })
}

#[cfg(not(windows))]
#[pyfunction]
fn write_windows_shortcut(
    _path: &str,
    _target: &str,
    _arguments: &str,
    _description: &str,
    _working_directory: &str,
) -> PyResult<()> {
    catch_panic(|| {
        Err(pyo3::exceptions::PyOSError::new_err(
            "Windows shortcut creation is only available on Windows",
        ))
    })
}

#[cfg(windows)]
#[pyfunction]
fn set_windows_app_user_model_id(app_id: &str) -> PyResult<()> {
    catch_panic(|| win32::set_app_user_model_id(app_id).map_err(PyErr::from))
}

#[cfg(not(windows))]
#[pyfunction]
fn set_windows_app_user_model_id(_app_id: &str) -> PyResult<()> {
    catch_panic(|| Ok(()))
}

#[cfg(windows)]
#[pyfunction]
fn extract_win32_icons(path: &str, index: i32) -> PyResult<Option<(usize, usize)>> {
    catch_panic(|| Ok(win32::extract_icons(path, index)))
}

#[cfg(not(windows))]
#[pyfunction]
fn extract_win32_icons(_path: &str, _index: i32) -> PyResult<Option<(usize, usize)>> {
    catch_panic(|| Ok(None))
}

#[cfg(windows)]
#[pyfunction]
fn destroy_win32_icon(hicon: usize) -> PyResult<bool> {
    catch_panic(|| Ok(win32::destroy_icon(hicon)))
}

#[cfg(not(windows))]
#[pyfunction]
fn destroy_win32_icon(_hicon: usize) -> PyResult<bool> {
    catch_panic(|| Ok(false))
}

#[cfg(windows)]
#[pyfunction]
fn set_win32_window_icon(hwnd: usize, icon_type: usize, hicon: usize) -> PyResult<isize> {
    catch_panic(|| Ok(win32::set_window_icon(hwnd, icon_type, hicon)))
}

#[cfg(not(windows))]
#[pyfunction]
fn set_win32_window_icon(_hwnd: usize, _icon_type: usize, _hicon: usize) -> PyResult<isize> {
    catch_panic(|| Ok(0))
}

#[cfg(windows)]
#[pyfunction]
fn set_windows_taskbar_properties(
    hwnd: usize,
    app_id: &str,
    relaunch_command: &str,
    display_name: &str,
    icon_resource: &str,
) -> PyResult<()> {
    catch_panic(|| {
        win32::set_taskbar_properties(hwnd, app_id, relaunch_command, display_name, icon_resource)
            .map_err(PyErr::from)
    })
}

#[cfg(not(windows))]
#[pyfunction]
fn set_windows_taskbar_properties(
    _hwnd: usize,
    _app_id: &str,
    _relaunch_command: &str,
    _display_name: &str,
    _icon_resource: &str,
) -> PyResult<()> {
    catch_panic(|| Ok(()))
}

#[cfg(windows)]
#[pyfunction]
fn windows_reduced_motion() -> PyResult<Option<bool>> {
    catch_panic(|| Ok(win32::reduced_motion()))
}

#[cfg(not(windows))]
#[pyfunction]
fn windows_reduced_motion() -> PyResult<Option<bool>> {
    catch_panic(|| Ok(None))
}

#[cfg(windows)]
#[pyfunction]
fn windows_transparency_enabled() -> PyResult<Option<bool>> {
    catch_panic(|| Ok(win32::transparency_enabled()))
}

#[cfg(not(windows))]
#[pyfunction]
fn windows_transparency_enabled() -> PyResult<Option<bool>> {
    catch_panic(|| Ok(None))
}

#[cfg(windows)]
#[pyfunction]
fn windows_contrast_colors() -> PyResult<Option<HashMap<String, String>>> {
    catch_panic(|| Ok(win32::contrast_colors()))
}

#[cfg(not(windows))]
#[pyfunction]
fn windows_contrast_colors() -> PyResult<Option<HashMap<String, String>>> {
    catch_panic(|| Ok(None))
}

#[pyfunction]
#[pyo3(signature = (endpoint_name_substring = None))]
fn list_capture_endpoint_consumers(
    endpoint_name_substring: Option<&str>,
) -> PyResult<Vec<(u32, String, String)>> {
    catch_panic(|| {
        let apps = win32_sessions::list_capture_endpoint_consumers(endpoint_name_substring)
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
        Ok(apps
            .into_iter()
            .map(|app| (app.process_id, app.exe_name, app.display_name))
            .collect())
    })
}

#[pyfunction]
#[pyo3(signature = (extra_exes = None, ignore_exes = None))]
fn detect_foreground_game(
    extra_exes: Option<Vec<String>>,
    ignore_exes: Option<Vec<String>>,
) -> PyResult<Option<(u32, String, String, bool)>> {
    catch_panic(|| {
        let extra = extra_exes.unwrap_or_default();
        let ignore = ignore_exes.unwrap_or_default();
        Ok(
            win32_game_mode::detect_foreground_game(&extra, &ignore).map(|info| {
                (
                    info.process_id,
                    info.exe_name,
                    info.matched_reason,
                    info.is_fullscreen,
                )
            }),
        )
    })
}

fn parse_pill_corner(corner: &str) -> Result<win32_status_pill::PillCorner, PyErr> {
    match corner.trim().to_ascii_lowercase().as_str() {
        "top_left" | "topleft" | "top-left" => Ok(win32_status_pill::PillCorner::TopLeft),
        "top_right" | "topright" | "top-right" => Ok(win32_status_pill::PillCorner::TopRight),
        "bottom_left" | "bottomleft" | "bottom-left" => {
            Ok(win32_status_pill::PillCorner::BottomLeft)
        }
        "bottom_right" | "bottomright" | "bottom-right" => {
            Ok(win32_status_pill::PillCorner::BottomRight)
        }
        _ => Err(PyValueError::new_err(format!(
            "unsupported status pill corner: {corner}"
        ))),
    }
}

fn parse_pill_tone(tone: &str) -> Result<win32_status_pill::PillTone, PyErr> {
    match tone.trim().to_ascii_lowercase().as_str() {
        "active" => Ok(win32_status_pill::PillTone::Active),
        "muted" => Ok(win32_status_pill::PillTone::Muted),
        "bypassed" => Ok(win32_status_pill::PillTone::Bypassed),
        "warning" => Ok(win32_status_pill::PillTone::Warning),
        "stopped" => Ok(win32_status_pill::PillTone::Stopped),
        _ => Err(PyValueError::new_err(format!(
            "unsupported status pill tone: {tone}"
        ))),
    }
}

#[pyclass(name = "NativeStatusPill")]
pub struct PyNativeStatusPill {
    inner: win32_status_pill::NativeStatusPill,
}

#[pymethods]
impl PyNativeStatusPill {
    #[new]
    fn new() -> PyResult<Self> {
        catch_panic(|| {
            Ok(Self {
                inner: win32_status_pill::NativeStatusPill::new(),
            })
        })
    }

    #[pyo3(signature = (visible, corner, tone, label, consumer_app = None))]
    fn update(
        &self,
        visible: bool,
        corner: &str,
        tone: &str,
        label: &str,
        consumer_app: Option<String>,
    ) -> PyResult<()> {
        catch_panic(|| {
            let state = win32_status_pill::StatusPillState {
                visible,
                corner: parse_pill_corner(corner)?,
                tone: parse_pill_tone(tone)?,
                label: label.to_string(),
                consumer_app,
            };
            self.inner.update(state);
            Ok(())
        })
    }

    fn hide(&self) -> PyResult<()> {
        catch_panic(|| {
            self.inner.hide();
            Ok(())
        })
    }

    fn close(&self) -> PyResult<()> {
        catch_panic(|| {
            self.inner.close();
            Ok(())
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(parse_global_hotkey, m)?)?;
    m.add_function(wrap_pyfunction!(portal_trigger, m)?)?;
    m.add_function(wrap_pyfunction!(dbus_object_path, m)?)?;
    m.add_function(wrap_pyfunction!(escape_dbus_address_value, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_dbus_session_bus_address, m)?)?;
    m.add_function(wrap_pyfunction!(autostart_dir, m)?)?;
    m.add_function(wrap_pyfunction!(desktop_exec_argument, m)?)?;
    m.add_function(wrap_pyfunction!(parse_desktop_entry_keys, m)?)?;
    m.add_function(wrap_pyfunction!(parse_gtk_animations_ini, m)?)?;
    m.add_function(wrap_pyfunction!(gtk_animations_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(windows_user_sid, m)?)?;
    m.add_function(wrap_pyfunction!(read_win32_msg, m)?)?;
    m.add_function(wrap_pyfunction!(register_win32_hotkey, m)?)?;
    m.add_function(wrap_pyfunction!(unregister_win32_hotkey, m)?)?;
    m.add_function(wrap_pyfunction!(win32_key_down, m)?)?;
    m.add_function(wrap_pyfunction!(windows_startup_dir, m)?)?;
    m.add_function(wrap_pyfunction!(read_windows_shortcut, m)?)?;
    m.add_function(wrap_pyfunction!(write_windows_shortcut, m)?)?;
    m.add_function(wrap_pyfunction!(set_windows_app_user_model_id, m)?)?;
    m.add_function(wrap_pyfunction!(extract_win32_icons, m)?)?;
    m.add_function(wrap_pyfunction!(destroy_win32_icon, m)?)?;
    m.add_function(wrap_pyfunction!(set_win32_window_icon, m)?)?;
    m.add_function(wrap_pyfunction!(set_windows_taskbar_properties, m)?)?;
    m.add_function(wrap_pyfunction!(windows_reduced_motion, m)?)?;
    m.add_function(wrap_pyfunction!(windows_transparency_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(windows_contrast_colors, m)?)?;
    m.add_function(wrap_pyfunction!(list_capture_endpoint_consumers, m)?)?;
    m.add_function(wrap_pyfunction!(detect_foreground_game, m)?)?;
    m.add_class::<PyNativeStatusPill>()?;
    win32_volume_lock::register(m)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_global_hotkey_matches_python_contract() {
        assert_eq!(
            parse_global_hotkey_impl("Ctrl+Alt+M").unwrap(),
            (MOD_CONTROL | MOD_ALT, u32::from(b'M'))
        );
        assert_eq!(
            parse_global_hotkey_impl("Shift+F12").unwrap(),
            (MOD_SHIFT, 0x7B)
        );
        assert_eq!(
            parse_global_hotkey_impl("Control+Space").unwrap(),
            (MOD_CONTROL, 0x20)
        );
        assert_eq!(
            parse_global_hotkey_impl("win+shift+1").unwrap(),
            (MOD_WIN | MOD_SHIFT, u32::from(b'1'))
        );
        assert_eq!(
            parse_global_hotkey_impl("Meta+Return").unwrap(),
            (MOD_WIN, 0x0D)
        );
        assert!(parse_global_hotkey_impl("M")
            .unwrap_err()
            .contains("modifier"));
        assert!(parse_global_hotkey_impl("Ctrl+F25")
            .unwrap_err()
            .contains("function key"));
        assert!(parse_global_hotkey_impl("Ctrl+")
            .unwrap_err()
            .contains("modifier"));
        assert!(parse_global_hotkey_impl("Hyper+M")
            .unwrap_err()
            .contains("modifier"));
        assert!(parse_global_hotkey_impl("Ctrl+F0")
            .unwrap_err()
            .contains("function key"));
        assert!(parse_global_hotkey_impl("Ctrl+Unknown")
            .unwrap_err()
            .contains("key"));
        assert!(parse_global_hotkey_impl("Ctrl+é").is_err());
    }

    #[test]
    fn portal_trigger_matches_xdg_xkb_contract() {
        assert_eq!(portal_trigger_impl("Ctrl+Alt+M").unwrap(), "CTRL+ALT+m");
        assert_eq!(
            portal_trigger_impl("win+shift+f9").unwrap(),
            "LOGO+SHIFT+F9"
        );
        assert_eq!(portal_trigger_impl("Ctrl+PageUp").unwrap(), "CTRL+Page_Up");
        assert_eq!(portal_trigger_impl("Alt+Space").unwrap(), "ALT+space");
        assert_eq!(portal_trigger_impl("Ctrl+Esc").unwrap(), "CTRL+Escape");
        assert!(portal_trigger_impl("M").is_err());
        assert!(portal_trigger_impl("Ctrl+F25").is_err());
        assert!(portal_trigger_impl("Ctrl+F0").is_err());
    }
}

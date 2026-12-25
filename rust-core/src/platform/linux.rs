//! Linux and XDG desktop platform helpers.
//!
//! Pure string/INI/path helpers are compiled on every OS so their unit tests
//! run everywhere and Windows hosts can verify parity directly.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Convert an application ID to the Desktop Entry D-Bus object path.
pub(crate) fn dbus_object_path_impl(app_id: &str) -> String {
    let mut out = String::with_capacity(app_id.len() + 1);
    out.push('/');
    for ch in app_id.chars() {
        match ch {
            '.' => out.push('/'),
            '-' => out.push('_'),
            other => out.push(other),
        }
    }
    out
}

/// Percent-escape a D-Bus address value so `,`, `;`, `=`, and `%` survive.
///
/// Only ASCII bytes outside `[A-Za-z0-9-_/.\\*]` are escaped, matching the
/// Python helper (which avoids splitting multi-byte UTF-8 characters because
/// `jeepney` decodes each `%XX` back into a single character).
pub(crate) fn escape_dbus_address_value_impl(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if !ch.is_ascii()
            || ch.is_ascii_alphanumeric()
            || matches!(ch, '-' | '_' | '/' | '.' | '\\' | '*')
        {
            out.push(ch);
        } else {
            out.push_str(&format!("%{:02x}", ch as u8));
        }
    }
    out
}

/// Resolve the D-Bus session bus address from `DBUS_SESSION_BUS_ADDRESS` or
/// `$XDG_RUNTIME_DIR/bus`.
pub(crate) fn resolve_dbus_session_bus_address_impl() -> Option<String> {
    if let Ok(addr) = env::var("DBUS_SESSION_BUS_ADDRESS") {
        if !addr.is_empty() {
            return Some(addr);
        }
    }
    let runtime = env::var("XDG_RUNTIME_DIR").unwrap_or_default();
    if is_posix_absolute(&runtime) {
        return Some(format!(
            "unix:path={}/bus",
            escape_dbus_address_value_impl(&runtime)
        ));
    }
    None
}

fn is_posix_absolute(path: &str) -> bool {
    path.starts_with('/')
}

fn xdg_config_home(
    xdg_config_home_env: Option<&str>,
    home_env: Option<&str>,
    require_abs_xdg: bool,
) -> Result<PathBuf, String> {
    if let Some(config) = xdg_config_home_env {
        if !config.is_empty() && (!require_abs_xdg || Path::new(config).is_absolute()) {
            return Ok(PathBuf::from(config));
        }
    }
    let home = home_env
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "HOME is not set".to_string())?;
    Ok(PathBuf::from(home).join(".config"))
}

/// Return the XDG autostart directory (`$XDG_CONFIG_HOME/autostart` or `~/.config/autostart`).
/// Per the XDG Base Directory spec, a relative `XDG_CONFIG_HOME` is ignored.
pub(crate) fn autostart_dir_impl() -> Result<PathBuf, String> {
    let xdg = env::var("XDG_CONFIG_HOME").ok();
    let home = env::var("HOME").or_else(|_| env::var("USERPROFILE")).ok();
    Ok(xdg_config_home(xdg.as_deref(), home.as_deref(), true)?.join("autostart"))
}

/// Quote one `Exec=` argument as the Desktop Entry specification requires.
///
/// The quoting escapes (`"`, `` ` ``, `$`, `\`) come first; the string escape
/// then doubles every backslash, and `%` is doubled so it is not read as a
/// field code.
pub(crate) fn desktop_exec_argument_impl(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len() + 8);
    for ch in value.chars() {
        if matches!(ch, '"' | '`' | '$' | '\\') {
            quoted.push('\\');
        }
        quoted.push(ch);
    }
    let mut escaped = String::with_capacity(quoted.len() + 2);
    escaped.push('"');
    for ch in quoted.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '%' => escaped.push_str("%%"),
            other => escaped.push(other),
        }
    }
    escaped.push('"');
    escaped
}

/// Parse key/value pairs inside `[Desktop Entry]`, keeping the first occurrence
/// of each key (matching Python's `keys.setdefault(key, value)`).
pub(crate) fn parse_desktop_entry_keys_impl(text: &str) -> HashMap<String, String> {
    let mut keys = HashMap::new();
    let mut in_entry = false;
    for line in text.lines() {
        let stripped = line.trim();
        if stripped.starts_with('[') {
            in_entry = stripped == "[Desktop Entry]";
        } else if in_entry {
            if let Some((key, value)) = stripped.split_once('=') {
                keys.entry(key.trim().to_string())
                    .or_insert_with(|| value.trim().to_string());
            }
        }
    }
    keys
}

/// Parse `gtk-enable-animations` from a GTK `settings.ini` file.
///
/// Returns `None` if the file is malformed INI, lacks `[Settings]`, or lacks
/// `gtk-enable-animations`.
pub(crate) fn parse_gtk_animations_ini_impl(text: &str) -> Option<bool> {
    let mut in_settings = false;
    let mut seen_section = false;
    let mut found: Option<bool> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if let Some(rest) = line.strip_prefix('[') {
            let section = rest.strip_suffix(']')?.trim();
            if section.is_empty() {
                return None;
            }
            seen_section = true;
            in_settings = section == "Settings";
            continue;
        }
        if !seen_section {
            // Bare text before any section header is invalid INI.
            return None;
        }
        if let Some((key, value)) = line.split_once('=') {
            if in_settings && key.trim().eq_ignore_ascii_case("gtk-enable-animations") {
                let normalized = value.trim().to_ascii_lowercase();
                found = Some(matches!(normalized.as_str(), "1" | "true" | "yes" | "on"));
            }
        } else if let Some((key, value)) = line.split_once(':') {
            if in_settings && key.trim().eq_ignore_ascii_case("gtk-enable-animations") {
                let normalized = value.trim().to_ascii_lowercase();
                found = Some(matches!(normalized.as_str(), "1" | "true" | "yes" | "on"));
            }
        } else {
            return None;
        }
    }

    found
}

/// Read `gtk-enable-animations` from GTK 4, then GTK 3 `settings.ini`.
pub(crate) fn gtk_animations_enabled_impl() -> Option<bool> {
    let xdg = env::var("XDG_CONFIG_HOME").ok();
    let home = env::var("HOME").or_else(|_| env::var("USERPROFILE")).ok();
    let config_home = xdg_config_home(xdg.as_deref(), home.as_deref(), false).ok()?;
    for version in ["gtk-4.0", "gtk-3.0"] {
        let path = config_home.join(version).join("settings.ini");
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        if let Some(enabled) = parse_gtk_animations_ini_impl(&text) {
            return Some(enabled);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dbus_object_path_follows_desktop_entry_spec() {
        assert_eq!(
            dbus_object_path_impl("io.github.FueledByRedBull.AudioForge"),
            "/io/github/FueledByRedBull/AudioForge"
        );
        assert_eq!(
            dbus_object_path_impl("org.example.my-app"),
            "/org/example/my_app"
        );
    }

    #[test]
    fn escape_dbus_address_value_preserves_safe_and_non_ascii_chars() {
        assert_eq!(
            escape_dbus_address_value_impl("/run/run,time;=100%"),
            "/run/run%2ctime%3b%3d100%25"
        );
        assert_eq!(
            escape_dbus_address_value_impl("/tmp/café-1.0_a\\b*"),
            "/tmp/café-1.0_a\\b*"
        );
    }

    #[test]
    fn desktop_exec_argument_matches_spec_escaping() {
        assert_eq!(
            desktop_exec_argument_impl(r#"/opt/A "b"/$c%d\e"#),
            r#""/opt/A \\"b\\"/\\$c%%d\\\\e""#
        );
        assert_eq!(
            desktop_exec_argument_impl("/usr/bin/AudioForge"),
            r#""/usr/bin/AudioForge""#
        );
    }

    #[test]
    fn parse_desktop_entry_keys_reads_only_desktop_entry_section_first_value() {
        let text = "\
[Other]
Exec=wrong
[Desktop Entry]
Comment=AudioForge login startup
Exec=\"/bin/af\" --login-startup
Exec=duplicate
[Desktop Action toggle]
Exec=ignored
";
        let keys = parse_desktop_entry_keys_impl(text);
        assert_eq!(
            keys.get("Comment").map(String::as_str),
            Some("AudioForge login startup")
        );
        assert_eq!(
            keys.get("Exec").map(String::as_str),
            Some("\"/bin/af\" --login-startup")
        );
    }

    #[test]
    fn parse_gtk_animations_ini_handles_valid_and_invalid_inputs() {
        assert_eq!(
            parse_gtk_animations_ini_impl("[Settings]\ngtk-enable-animations=true\n"),
            Some(true)
        );
        assert_eq!(
            parse_gtk_animations_ini_impl("[Settings]\ngtk-enable-animations = 0\n"),
            Some(false)
        );
        assert_eq!(
            parse_gtk_animations_ini_impl("[Settings]\ngtk-enable-animations=yes\n"),
            Some(true)
        );
        assert_eq!(
            parse_gtk_animations_ini_impl("[Settings]\ngtk-theme-name=Adwaita\n"),
            None
        );
        assert_eq!(parse_gtk_animations_ini_impl(""), None);
        assert_eq!(parse_gtk_animations_ini_impl("not an ini file"), None);
        assert_eq!(parse_gtk_animations_ini_impl("[Settings\nbroken"), None);
    }
}

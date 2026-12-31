//! Per-app automatic preset matcher with debounce hysteresis and manual-override protection.
//!
//! Maps active microphone consumer applications (from `win32_sessions`) and
//! fullscreen game state (from `win32_game_mode`) to user-configured preset
//! names. Uses caller-provided monotonic timestamps (`now_secs: f64`) so all
//! state transitions are deterministic and free of wall-clock flakiness.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use crate::catch_panic;

/// Default continuous match/exit duration before switching or restoring presets.
pub const DEFAULT_DEBOUNCE_SECS: f64 = 2.0;
/// Minimum allowed debounce duration in seconds.
pub const MIN_DEBOUNCE_SECS: f64 = 0.0;
/// Maximum allowed debounce duration in seconds.
pub const MAX_DEBOUNCE_SECS: f64 = 30.0;

/// User-configured rule mapping an active app or fullscreen game to a preset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppPresetRule {
    pub pattern: String,
    pub preset_name: String,
    pub match_fullscreen_game: bool,
    pub priority: i32,
    pub enabled: bool,
}

/// Action emitted by [`AppPresetMatcher::evaluate_core`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppPresetAction {
    None,
    SwitchTo {
        preset_name: String,
        matched_label: String,
    },
    RestoreBaseline {
        preset_name: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RuleKey {
    normalized_pattern: String,
    preset_name: String,
    match_fullscreen_game: bool,
}

fn clamp_debounce(debounce_secs: f64) -> f64 {
    if debounce_secs.is_finite() {
        debounce_secs.clamp(MIN_DEBOUNCE_SECS, MAX_DEBOUNCE_SECS)
    } else {
        DEFAULT_DEBOUNCE_SECS
    }
}

/// Strip any Windows or POSIX directory prefix and surrounding whitespace.
fn strip_path_prefix(value: &str) -> &str {
    value.rsplit(['\\', '/']).next().unwrap_or(value).trim()
}

/// Normalize an app executable or display name for case-insensitive matching.
///
/// Strips directory prefixes, lowercases ASCII, and drops a trailing `.exe`.
pub(crate) fn normalize_app_token(value: &str) -> String {
    let base = strip_path_prefix(value);
    let lower = base.to_ascii_lowercase();
    if let Some(stem) = lower.strip_suffix(".exe") {
        if !stem.is_empty() {
            return stem.trim().to_string();
        }
    }
    lower
}

fn rule_matches(
    rule: &AppPresetRule,
    normalized_pattern: &str,
    active_consumers: &[(String, String)],
    fullscreen_game_active: bool,
    fullscreen_game_exe: Option<&str>,
) -> Option<String> {
    if !rule.enabled || rule.preset_name.trim().is_empty() {
        return None;
    }

    if rule.match_fullscreen_game {
        if !fullscreen_game_active {
            return None;
        }
        let is_wildcard = normalized_pattern.is_empty() || normalized_pattern == "*";
        if is_wildcard {
            let label = fullscreen_game_exe
                .map(strip_path_prefix)
                .filter(|s| !s.is_empty())
                .unwrap_or("Fullscreen Game");
            return Some(label.to_string());
        }
        let game_exe = fullscreen_game_exe?;
        if normalize_app_token(game_exe) == normalized_pattern {
            let label = strip_path_prefix(game_exe);
            return Some(if label.is_empty() {
                "Fullscreen Game".to_string()
            } else {
                label.to_string()
            });
        }
        return None;
    }

    if normalized_pattern.is_empty() || normalized_pattern == "*" {
        return None;
    }

    for (exe_name, display_name) in active_consumers {
        let exe_norm = normalize_app_token(exe_name);
        let disp_norm = normalize_app_token(display_name);
        if (!exe_norm.is_empty() && exe_norm == normalized_pattern)
            || (!disp_norm.is_empty() && disp_norm == normalized_pattern)
        {
            let trimmed_display = display_name.trim();
            let label = if !trimmed_display.is_empty() {
                trimmed_display
            } else {
                strip_path_prefix(exe_name)
            };
            return Some(label.to_string());
        }
    }

    None
}

/// Deterministic, debounce-protected per-app preset rule engine.
#[pyclass(name = "AppPresetMatcher")]
#[derive(Debug, Clone)]
pub struct AppPresetMatcher {
    rules: Vec<AppPresetRule>,
    debounce_secs: f64,
    restore_on_exit: bool,
    active_rule_key: Option<RuleKey>,
    active_rule_preset: Option<String>,
    pending_rule_key: Option<RuleKey>,
    pending_since_secs: Option<f64>,
    pending_none_since_secs: Option<f64>,
    manual_baseline_preset: Option<String>,
    user_overrode_current_rule: bool,
}

impl AppPresetMatcher {
    /// Construct an empty matcher with validated, clamped debounce settings.
    pub fn new_core(debounce_secs: f64, restore_on_exit: bool) -> Self {
        Self {
            rules: Vec::new(),
            debounce_secs: clamp_debounce(debounce_secs),
            restore_on_exit,
            active_rule_key: None,
            active_rule_preset: None,
            pending_rule_key: None,
            pending_since_secs: None,
            pending_none_since_secs: None,
            manual_baseline_preset: None,
            user_overrode_current_rule: false,
        }
    }

    /// Replace the configured rule list.
    pub fn set_rules_core(&mut self, rules: Vec<AppPresetRule>) {
        self.rules = rules;
        self.pending_rule_key = None;
        self.pending_since_secs = None;
        self.pending_none_since_secs = None;
    }

    /// Update the continuous debounce threshold in seconds (`[0.0, 30.0]`).
    pub fn set_debounce_secs_core(&mut self, debounce_secs: f64) {
        self.debounce_secs = clamp_debounce(debounce_secs);
    }

    /// Toggle whether exiting all matching rules restores the baseline preset.
    pub fn set_restore_on_exit_core(&mut self, restore_on_exit: bool) {
        self.restore_on_exit = restore_on_exit;
    }

    /// Record a manual preset selection made by the user.
    ///
    /// While a rule is active, latches `user_overrode_current_rule` so the
    /// matcher does not fight the user until the active rule changes or all
    /// matching apps exit.
    pub fn notify_manual_preset_change_core(&mut self, preset_name: &str) {
        let trimmed = preset_name.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.active_rule_key.is_some() {
            self.user_overrode_current_rule = true;
        } else if self.manual_baseline_preset.is_some() {
            self.manual_baseline_preset = Some(trimmed.to_string());
        }
    }

    /// Clear all active rule, debounce, baseline, and override state.
    pub fn reset_core(&mut self) {
        self.active_rule_key = None;
        self.active_rule_preset = None;
        self.pending_rule_key = None;
        self.pending_since_secs = None;
        self.pending_none_since_secs = None;
        self.manual_baseline_preset = None;
        self.user_overrode_current_rule = false;
    }

    /// Return the currently active rule's target preset name, if any.
    pub fn active_rule_preset(&self) -> Option<&str> {
        self.active_rule_preset.as_deref()
    }

    /// Return the saved manual baseline preset name, if any.
    pub fn manual_baseline_preset(&self) -> Option<&str> {
        self.manual_baseline_preset.as_deref()
    }

    /// Return whether the user manually overrode the currently active rule.
    pub fn user_overridden(&self) -> bool {
        self.user_overrode_current_rule
    }

    fn find_best_match(
        &self,
        active_consumers: &[(String, String)],
        fullscreen_game_active: bool,
        fullscreen_game_exe: Option<&str>,
    ) -> Option<(RuleKey, String, String)> {
        let mut best: Option<(i32, RuleKey, String, String)> = None;
        for rule in &self.rules {
            let norm_pat = normalize_app_token(&rule.pattern);
            let Some(label) = rule_matches(
                rule,
                &norm_pat,
                active_consumers,
                fullscreen_game_active,
                fullscreen_game_exe,
            ) else {
                continue;
            };
            let preset_name = rule.preset_name.trim().to_string();
            let replace = match &best {
                None => true,
                // Strict `>` preserves earlier rule order deterministically on priority ties.
                Some((best_priority, _, _, _)) => rule.priority > *best_priority,
            };
            if replace {
                let key = RuleKey {
                    normalized_pattern: norm_pat,
                    preset_name: preset_name.clone(),
                    match_fullscreen_game: rule.match_fullscreen_game,
                };
                best = Some((rule.priority, key, preset_name, label));
            }
        }
        best.map(|(_, key, preset, label)| (key, preset, label))
    }

    /// Evaluate active consumers and fullscreen game state at monotonic `now_secs`.
    ///
    /// Non-finite timestamps return [`AppPresetAction::None`] without mutating state.
    pub fn evaluate_core(
        &mut self,
        now_secs: f64,
        current_preset: &str,
        active_consumers: &[(String, String)],
        fullscreen_game_active: bool,
        fullscreen_game_exe: Option<&str>,
    ) -> AppPresetAction {
        if !now_secs.is_finite() {
            return AppPresetAction::None;
        }

        // Guard against backward timestamp jumps.
        if let Some(since) = self.pending_since_secs {
            if now_secs < since {
                self.pending_since_secs = Some(now_secs);
            }
        }
        if let Some(since) = self.pending_none_since_secs {
            if now_secs < since {
                self.pending_none_since_secs = Some(now_secs);
            }
        }

        let candidate = self.find_best_match(
            active_consumers,
            fullscreen_game_active,
            fullscreen_game_exe,
        );

        match candidate {
            Some((cand_key, cand_preset, matched_label)) => {
                self.pending_none_since_secs = None;

                if self.active_rule_key.as_ref() == Some(&cand_key) {
                    // Same winning rule remains active; respect any manual override.
                    self.pending_rule_key = None;
                    self.pending_since_secs = None;
                    return AppPresetAction::None;
                }

                if self.pending_rule_key.as_ref() != Some(&cand_key) {
                    self.pending_rule_key = Some(cand_key);
                    self.pending_since_secs = Some(now_secs);
                }

                let elapsed = now_secs - self.pending_since_secs.unwrap_or(now_secs);
                if elapsed < self.debounce_secs {
                    return AppPresetAction::None;
                }

                // Debounce satisfied: commit the new winning rule.
                if self.manual_baseline_preset.is_none() {
                    self.manual_baseline_preset = Some(current_preset.to_string());
                }
                self.active_rule_key = self.pending_rule_key.take();
                self.active_rule_preset = Some(cand_preset.clone());
                self.pending_since_secs = None;
                self.user_overrode_current_rule = false;

                if current_preset != cand_preset {
                    AppPresetAction::SwitchTo {
                        preset_name: cand_preset,
                        matched_label,
                    }
                } else {
                    AppPresetAction::None
                }
            }
            None => {
                self.pending_rule_key = None;
                self.pending_since_secs = None;

                if self.active_rule_key.is_none()
                    && self.manual_baseline_preset.is_none()
                    && !self.user_overrode_current_rule
                {
                    self.pending_none_since_secs = None;
                    return AppPresetAction::None;
                }

                let since = *self.pending_none_since_secs.get_or_insert(now_secs);
                let elapsed = now_secs - since;
                if elapsed < self.debounce_secs {
                    return AppPresetAction::None;
                }

                self.active_rule_key = None;
                self.active_rule_preset = None;
                self.pending_none_since_secs = None;
                self.user_overrode_current_rule = false;

                let baseline = self.manual_baseline_preset.take();
                if self.restore_on_exit {
                    if let Some(preset_name) = baseline {
                        if preset_name != current_preset {
                            return AppPresetAction::RestoreBaseline { preset_name };
                        }
                    }
                }
                AppPresetAction::None
            }
        }
    }
}

#[pymethods]
impl AppPresetMatcher {
    #[new]
    #[pyo3(signature = (debounce_secs = 2.0, restore_on_exit = true))]
    pub fn new(debounce_secs: f64, restore_on_exit: bool) -> PyResult<Self> {
        catch_panic(|| Ok(Self::new_core(debounce_secs, restore_on_exit)))
    }

    pub fn set_rules(&mut self, rules: Vec<(String, String, bool, i32, bool)>) -> PyResult<()> {
        catch_panic(|| {
            let parsed = rules
                .into_iter()
                .map(
                    |(pattern, preset_name, match_fullscreen_game, priority, enabled)| {
                        AppPresetRule {
                            pattern,
                            preset_name,
                            match_fullscreen_game,
                            priority,
                            enabled,
                        }
                    },
                )
                .collect();
            self.set_rules_core(parsed);
            Ok(())
        })
    }

    pub fn set_debounce_secs(&mut self, debounce_secs: f64) -> PyResult<()> {
        catch_panic(|| {
            self.set_debounce_secs_core(debounce_secs);
            Ok(())
        })
    }

    pub fn set_restore_on_exit(&mut self, restore_on_exit: bool) -> PyResult<()> {
        catch_panic(|| {
            self.set_restore_on_exit_core(restore_on_exit);
            Ok(())
        })
    }

    pub fn notify_manual_preset_change(&mut self, preset_name: String) -> PyResult<()> {
        catch_panic(|| {
            self.notify_manual_preset_change_core(&preset_name);
            Ok(())
        })
    }

    pub fn reset(&mut self) -> PyResult<()> {
        catch_panic(|| {
            self.reset_core();
            Ok(())
        })
    }

    pub fn evaluate<'py>(
        &mut self,
        py: Python<'py>,
        now_secs: f64,
        current_preset: &str,
        active_consumers: Vec<(String, String)>,
        fullscreen_game_active: bool,
        fullscreen_game_exe: Option<&str>,
    ) -> PyResult<Bound<'py, PyDict>> {
        catch_panic(|| {
            let action = self.evaluate_core(
                now_secs,
                current_preset,
                &active_consumers,
                fullscreen_game_active,
                fullscreen_game_exe,
            );
            let dict = PyDict::new(py);
            match action {
                AppPresetAction::None => {
                    dict.set_item("action", "none")?;
                    dict.set_item("preset_name", py.None())?;
                    dict.set_item("matched_label", py.None())?;
                }
                AppPresetAction::SwitchTo {
                    preset_name,
                    matched_label,
                } => {
                    dict.set_item("action", "switch")?;
                    dict.set_item("preset_name", preset_name)?;
                    dict.set_item("matched_label", matched_label)?;
                }
                AppPresetAction::RestoreBaseline { preset_name } => {
                    dict.set_item("action", "restore")?;
                    dict.set_item("preset_name", preset_name)?;
                    dict.set_item("matched_label", py.None())?;
                }
            }
            dict.set_item("active_rule_preset", self.active_rule_preset())?;
            dict.set_item("manual_baseline_preset", self.manual_baseline_preset())?;
            dict.set_item("user_overridden", self.user_overridden())?;
            Ok(dict)
        })
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AppPresetMatcher>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(
        pattern: &str,
        preset_name: &str,
        match_fullscreen_game: bool,
        priority: i32,
        enabled: bool,
    ) -> AppPresetRule {
        AppPresetRule {
            pattern: pattern.to_string(),
            preset_name: preset_name.to_string(),
            match_fullscreen_game,
            priority,
            enabled,
        }
    }

    fn consumers(items: &[(&str, &str)]) -> Vec<(String, String)> {
        items
            .iter()
            .map(|(exe, disp)| ((*exe).to_string(), (*disp).to_string()))
            .collect()
    }

    #[test]
    fn case_insensitive_exe_and_display_matching() {
        assert_eq!(normalize_app_token("C:\\Apps\\Discord.exe"), "discord");
        assert_eq!(normalize_app_token("/usr/bin/discord"), "discord");
        assert_eq!(normalize_app_token("OBS Studio"), "obs studio");

        let mut matcher = AppPresetMatcher::new_core(0.0, true);
        matcher.set_rules_core(vec![
            rule("discord", "Voice Chat", false, 10, true),
            rule("obs studio", "Streaming", false, 10, true),
        ]);

        let act = matcher.evaluate_core(
            1.0,
            "Default",
            &consumers(&[("Discord.exe", "Discord")]),
            false,
            None,
        );
        assert_eq!(
            act,
            AppPresetAction::SwitchTo {
                preset_name: "Voice Chat".to_string(),
                matched_label: "Discord".to_string(),
            }
        );

        let act = matcher.evaluate_core(
            2.0,
            "Voice Chat",
            &consumers(&[("obs64.exe", "OBS Studio")]),
            false,
            None,
        );
        assert_eq!(
            act,
            AppPresetAction::SwitchTo {
                preset_name: "Streaming".to_string(),
                matched_label: "OBS Studio".to_string(),
            }
        );
    }

    #[test]
    fn priority_resolution_and_deterministic_tie_breaking() {
        let mut matcher = AppPresetMatcher::new_core(0.0, true);
        matcher.set_rules_core(vec![
            rule("discord", "DiscordLow", false, 10, true),
            rule("obs64.exe", "ObsHigh", false, 20, true),
            rule("zoom.exe", "ZoomTieFirst", false, 20, true),
            rule("slack.exe", "DisabledRule", false, 100, false),
        ]);

        let active = consumers(&[
            ("discord.exe", "Discord"),
            ("obs64.exe", "OBS Studio"),
            ("zoom.exe", "Zoom"),
            ("slack.exe", "Slack"),
        ]);
        let act = matcher.evaluate_core(0.0, "Default", &active, false, None);
        assert_eq!(
            act,
            AppPresetAction::SwitchTo {
                preset_name: "ObsHigh".to_string(),
                matched_label: "OBS Studio".to_string(),
            }
        );
    }

    #[test]
    fn fullscreen_game_wildcard_and_specific_exe_rules() {
        let mut matcher = AppPresetMatcher::new_core(0.0, true);
        matcher.set_rules_core(vec![
            rule("*", "AnyGame", true, 5, true),
            rule("Valorant.exe", "ValorantComms", true, 15, true),
        ]);

        // Not fullscreen -> no match.
        assert_eq!(
            matcher.evaluate_core(0.0, "Default", &[], false, Some("Valorant.exe")),
            AppPresetAction::None
        );

        // Fullscreen unknown game -> matches wildcard.
        assert_eq!(
            matcher.evaluate_core(1.0, "Default", &[], true, Some("C:\\Games\\cs2.exe")),
            AppPresetAction::SwitchTo {
                preset_name: "AnyGame".to_string(),
                matched_label: "cs2.exe".to_string(),
            }
        );

        // Fullscreen Valorant -> higher-priority specific rule wins.
        assert_eq!(
            matcher.evaluate_core(2.0, "AnyGame", &[], true, Some("valorant.exe")),
            AppPresetAction::SwitchTo {
                preset_name: "ValorantComms".to_string(),
                matched_label: "valorant.exe".to_string(),
            }
        );
    }

    #[test]
    fn debounce_hysteresis_blocks_transient_probe() {
        let mut matcher = AppPresetMatcher::new_core(2.0, true);
        matcher.set_rules_core(vec![rule("discord", "Voice", false, 10, true)]);
        let discord = consumers(&[("Discord.exe", "Discord")]);

        // Opens for 1s (< 2s debounce) then closes -> never switches.
        assert_eq!(
            matcher.evaluate_core(10.0, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(11.0, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(11.5, "Default", &[], false, None),
            AppPresetAction::None
        );

        // Sustained >= 2s triggers switch.
        assert_eq!(
            matcher.evaluate_core(20.0, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(21.9, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(22.0, "Default", &discord, false, None),
            AppPresetAction::SwitchTo {
                preset_name: "Voice".to_string(),
                matched_label: "Discord".to_string(),
            }
        );
    }

    #[test]
    fn manual_override_prevents_fighting_until_exit_and_reentry() {
        let mut matcher = AppPresetMatcher::new_core(2.0, true);
        matcher.set_rules_core(vec![rule("discord", "Voice", false, 10, true)]);
        let discord = consumers(&[("Discord.exe", "Discord")]);

        assert_eq!(
            matcher.evaluate_core(0.0, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(2.0, "Default", &discord, false, None),
            AppPresetAction::SwitchTo {
                preset_name: "Voice".to_string(),
                matched_label: "Discord".to_string(),
            }
        );

        // User manually selects a different preset while Discord stays open.
        matcher.notify_manual_preset_change_core("Podcast");
        assert!(matcher.user_overridden());
        assert_eq!(
            matcher.evaluate_core(5.0, "Podcast", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(20.0, "Podcast", &discord, false, None),
            AppPresetAction::None
        );

        // Discord exits continuously for >= 2s -> clears override and restores baseline.
        assert_eq!(
            matcher.evaluate_core(21.0, "Podcast", &[], false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(23.0, "Podcast", &[], false, None),
            AppPresetAction::RestoreBaseline {
                preset_name: "Default".to_string(),
            }
        );
        assert!(!matcher.user_overridden());
        assert!(matcher.manual_baseline_preset().is_none());

        // Discord re-enters later -> rule applies again.
        assert_eq!(
            matcher.evaluate_core(30.0, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(32.0, "Default", &discord, false, None),
            AppPresetAction::SwitchTo {
                preset_name: "Voice".to_string(),
                matched_label: "Discord".to_string(),
            }
        );
    }

    #[test]
    fn restore_on_exit_false_leaves_preset_alone() {
        let mut matcher = AppPresetMatcher::new_core(0.0, false);
        matcher.set_rules_core(vec![rule("discord", "Voice", false, 10, true)]);
        let discord = consumers(&[("Discord.exe", "Discord")]);

        assert_eq!(
            matcher.evaluate_core(0.0, "Default", &discord, false, None),
            AppPresetAction::SwitchTo {
                preset_name: "Voice".to_string(),
                matched_label: "Discord".to_string(),
            }
        );
        assert_eq!(
            matcher.evaluate_core(5.0, "Voice", &[], false, None),
            AppPresetAction::None
        );
        assert!(matcher.manual_baseline_preset().is_none());
        assert!(matcher.active_rule_preset().is_none());
    }

    #[test]
    fn non_finite_timestamps_and_empty_inputs_never_panic() {
        let mut matcher = AppPresetMatcher::new_core(f64::NAN, true);
        matcher.set_rules_core(vec![
            rule("", "IgnoredEmpty", false, 10, true),
            rule("*", "IgnoredWildcardApp", false, 10, true),
            rule("discord", "   ", false, 10, true),
            rule("discord", "Voice", false, 10, true),
        ]);
        let discord = consumers(&[("Discord.exe", "Discord")]);

        assert_eq!(
            matcher.evaluate_core(f64::NAN, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(f64::INFINITY, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(f64::NEG_INFINITY, "Default", &[], false, None),
            AppPresetAction::None
        );
        assert!(matcher.active_rule_preset().is_none());

        // Default debounce (2.0s) was applied when NaN was passed.
        assert_eq!(
            matcher.evaluate_core(1.0, "Default", &discord, false, None),
            AppPresetAction::None
        );
        assert_eq!(
            matcher.evaluate_core(3.0, "Default", &discord, false, None),
            AppPresetAction::SwitchTo {
                preset_name: "Voice".to_string(),
                matched_label: "Discord".to_string(),
            }
        );
    }
}

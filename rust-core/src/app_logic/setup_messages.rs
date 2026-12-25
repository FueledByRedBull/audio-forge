//! Plain-language wording for Voice Setup and Auto-EQ diagnostics, errors, and capture issues.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};

use crate::app_logic::auto_eq_explanation::reason_message_core;
use crate::app_logic::{
    default_sound_settings, floor_decimal, floor_decimal_scaleb, strict_number_or_none,
};
use crate::catch_panic;

/// Exact original regex pattern strings for rule-reachability auditing in tests.
const REASON_RULE_PATTERNS: [&str; 71] = [
    r"too little VAD-active speech",
    r"speech-to-noise ratio is weak",
    r"too few voiced frames for a stable spectrum",
    r"overall capture quality is low",
    r"full-chain validation failed: typed candidate EQ settings are unavailable.*",
    r"full-chain validation failed: .*",
    r"full-chain gate/suppressor silenced active speech",
    r"raw full-chain capture is unavailable for input validation",
    r"the microphone level leaves too little headroom; lower the input gain by about (?P<db>[\d.]+) dB",
    r"final full-chain headroom validation did not pass",
    r"offline DSP validation did not pass",
    r"offline DSP validation could not run, so these settings are advisory",
    r"Auto-EQ abstained from this capture",
    r"compressor p95 gain reduction target is unavailable",
    r"compressor p95 gain reduction target missed: measured (?P<m>[\d.]+) dB, target (?P<t>[\d.]+) dB.*",
    r"room-noise capture is silent",
    r"room-noise capture is too short",
    r"room-noise capture has too few analysis windows",
    r"room-noise capture contains non-finite samples",
    r"room-noise capture is clipped",
    r"room-noise capture contains isolated clipped samples",
    r"room-noise capture is dominated by changing events",
    r"room-noise capture is not stationary",
    r"room-noise capture contains dominant transient events",
    r"room-noise capture contains strong transients",
    r"speech is present in the room-noise capture",
    r"possible speech contamination in room-noise capture",
    r"sample rate changed between noise and voice captures",
    r"(?P<what>.+) changed between noise and voice captures",
    r"(?P<which>.+) capture sample rate does not match analysis",
    r"room-noise capture timestamp is after voice capture",
    r"room-noise reference is stale",
    r"room-noise reference may be stale",
    r"room noise does not match conditions during the voice capture",
    r"room-noise reference only partly matches the voice capture",
    r"room-noise level changed substantially before the voice capture",
    r"room-noise reference is much louder than in-capture quiet frames",
    r"incumbent retained unless a bounded candidate clearly improves all gates",
    r"bounded candidate passed speech, noise, safety, and runtime gates with compression bypassed",
    r"no candidate passed every predefined gate",
    r"noise capture has no complete frame after the 600 ms settling interval",
    r"(?P<n>[\d.]+) candidate evaluations were unavailable",
    r".+ unavailable: .*",
    r"holdout skipped because detector evidence was unavailable",
    r"noise suppression is disabled in the incumbent settings",
    r"joint tuning captures were empty or non-finite",
    r"joint tuning captures are too short for a held-out split",
    r"speech/noise VAD availability differs; continuous evidence is unavailable",
    r"native gate/suppressor simulator is unavailable",
    r"joint candidate evaluation failed",
    r"verification passage was too short; repeat for at least 3 seconds",
    r"(?:verification passage|raw .+ capture) was non-finite or clipped.*",
    r"candidate (?:EQ settings are missing|EQ bands are incomplete|limiter settings are missing)",
    r"native verification renderer is unavailable",
    r"full-chain gate/suppressor reduced active speech by (?P<db>[\d.]+) dB",
    r"verification delivery differs too much from the setup passage \((?P<detail>.*)\)\. Repeat the same passage.*",
    r"delivery level delta was (?P<db>[\d.]+) dB",
    r"delivery shape delta was (?P<db>[\d.]+) dB",
    r"target error worsened from (?P<a>[\d.]+) to (?P<b>[\d.]+) dB",
    r"relative noise floor increased by (?P<db>[\d.]+) dB",
    r"candidate increased relative noise floor by (?P<db>[\d.]+) dB",
    r"SNR fell by (?P<db>[\d.]+) dB",
    r"compressor peak reduction reached (?P<a>[\d.]+) dB \(cap (?P<b>[\d.]+) dB\)",
    r"output true peak reached (?P<a>-?[\d.]+) dBTP \(ceiling (?P<b>-?[\d.]+) dBTP\)",
    r"compressor p95 reduction exceeded target by (?P<db>[\d.]+) dB",
    r"(?P<stage>.*) pressure reached (?P<db>[\d.]+) dB.*",
    r"de-esser p95 reduction reached (?P<db>[\d.]+) dB",
    r"repeatability and .+ DSP constraints passed",
    r"Recording too unclear: (?P<hints>.+)\. Please try again\.",
    r"Recording too unclear\. Please try again\.",
    r"The microphone level is too high for a safe result\. ?(?P<rest>.*)",
];

const CAPTURE_REASONS: [&str; 4] = [
    "too little VAD-active speech",
    "speech-to-noise ratio is weak",
    "too few voiced frames for a stable spectrum",
    "overall capture quality is low",
];

fn is_num_token(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'.')
}

fn is_signed_num_token(s: &str) -> bool {
    let rest = s.strip_prefix('-').unwrap_or(s);
    is_num_token(rest)
}

fn replace_delivery_subphrases(detail: &str, prefix: &str, replacement_prefix: &str) -> String {
    let mut out = String::with_capacity(detail.len());
    let mut rest = detail;
    while let Some(pos) = rest.find(prefix) {
        out.push_str(&rest[..pos]);
        let after_prefix = &rest[pos + prefix.len()..];
        let num_end = after_prefix
            .bytes()
            .take_while(|b| b.is_ascii_digit() || *b == b'.')
            .count();
        let num = &after_prefix[..num_end];
        let after_num = &after_prefix[num_end..];
        if !num.is_empty() && after_num.starts_with(" dB") {
            out.push_str(replacement_prefix);
            out.push_str(num);
            out.push_str(" dB");
            rest = &after_num[3..];
        } else {
            out.push_str(prefix);
            rest = after_prefix;
        }
    }
    out.push_str(rest);
    out
}

fn match_between<'a>(text: &'a str, prefix: &str, suffix: &str) -> Option<&'a str> {
    let inner = text.strip_prefix(prefix)?.strip_suffix(suffix)?;
    Some(inner)
}

fn match_two<'a>(
    text: &'a str,
    prefix: &str,
    mid: &str,
    suffix: &str,
) -> Option<(&'a str, &'a str)> {
    let rest = text.strip_prefix(prefix)?;
    let rest = rest.strip_suffix(suffix)?;
    let pos = rest.find(mid)?;
    Some((&rest[..pos], &rest[pos + mid.len()..]))
}

fn match_reason_rule(raw: &str, sound_settings: &str) -> Option<(usize, String)> {
    let s = raw.trim();
    let exact = |idx: usize, msg: &str| Some((idx, msg.trim().to_string()));
    match s {
        "too little VAD-active speech" => {
            return exact(0, "Setup heard less than 2 seconds of speech. Read the whole passage without long pauses.");
        }
        "speech-to-noise ratio is weak" => {
            return exact(1, "Your voice is not much louder than the room. Move closer to the microphone or record in a quieter room.");
        }
        "too few voiced frames for a stable spectrum" => {
            return exact(2, "There were too few clear voiced sounds to measure the shape of your voice. Read the whole passage at a steady volume.");
        }
        "overall capture quality is low" => {
            return exact(3, "The recording was unclear overall. Record again in a quieter room, closer to the microphone.");
        }
        "full-chain gate/suppressor silenced active speech" => {
            return exact(6, "With these settings the noise gate or noise suppression would cut off your voice, so they are not recommended.");
        }
        "raw full-chain capture is unavailable for input validation" => {
            return exact(7, "The unprocessed recording was not available for the final safety check.");
        }
        "final full-chain headroom validation did not pass" => {
            return exact(9, "At this microphone level loud peaks would overload the limiter. Lower the microphone level and record again.");
        }
        "offline DSP validation did not pass" => {
            return exact(10, "The final safety check on your recording did not pass, so these settings are suggestions only.");
        }
        "offline DSP validation could not run, so these settings are advisory" => {
            return exact(11, "The final safety check could not run on this computer, so treat these settings as suggestions.");
        }
        "Auto-EQ abstained from this capture" => {
            return exact(12, "The tone step found nothing it could safely change with this recording.");
        }
        "compressor p95 gain reduction target is unavailable" => {
            return exact(13, "The compressor could not be tuned on your recording, so its settings are a rough guess.");
        }
        "room-noise capture is silent" => {
            return exact(15, "No background noise came through. That is normal when a headset or its software mutes the microphone between words; otherwise check the microphone.");
        }
        "room-noise capture is too short" => {
            return exact(16, "The room-noise recording was too short. Record at least 1.5 seconds of room tone.");
        }
        "room-noise capture has too few analysis windows" => {
            return exact(17, "The room-noise recording was too short to measure. Record at least 1.5 seconds of room tone.");
        }
        "room-noise capture contains non-finite samples" => {
            return exact(18, "The room-noise recording contained invalid data. Restart processing and record the room noise again.");
        }
        "room-noise capture is clipped" => {
            return exact(19, "The room-noise recording hit full scale. Lower the microphone level or avoid loud sounds, then record it again.");
        }
        "room-noise capture contains isolated clipped samples" => {
            return exact(20, "A few moments of the room-noise recording hit full scale, as a tap would. Record it again without touching the microphone.");
        }
        "room-noise capture is dominated by changing events" => {
            return exact(21, "The room noise changed a lot during the recording. Wait for the room to settle and record it again.");
        }
        "room-noise capture is not stationary" => {
            return exact(22, "The room noise was not steady (movement, voices or sounds that come and go). Record it again while the room is still.");
        }
        "room-noise capture contains dominant transient events" => {
            return exact(23, "Knocks or clicks dominated the room-noise recording. Record it again without keyboard, handling or impact sounds.");
        }
        "room-noise capture contains strong transients" => {
            return exact(24, "The room-noise recording contained sharp sounds such as keys or knocks. Record it again without them.");
        }
        "speech is present in the room-noise capture" => {
            return exact(25, "Speech was heard in the room-noise recording. Stay silent and record the room noise again.");
        }
        "possible speech contamination in room-noise capture" => {
            return exact(26, "There may have been voices in the room-noise recording. Record it again without voices.");
        }
        "sample rate changed between noise and voice captures" => {
            return exact(27, "The sample rate changed between the room-noise and voice recordings. Restart processing and record both again.");
        }
        "room-noise capture timestamp is after voice capture" => {
            return exact(30, "The recordings are out of order. Record the room noise first, then your voice.");
        }
        "room-noise reference is stale" => {
            return exact(31, "The room-noise recording is more than 10 minutes old. Record it again just before your voice.");
        }
        "room-noise reference may be stale" => {
            return exact(32, "The room-noise recording is more than 2 minutes old. Record it again just before your voice.");
        }
        "room noise does not match conditions during the voice capture" => {
            return exact(33, "The room sounded different while you spoke than during the room-noise recording, for example a fan or air conditioner changed. Record both again in the same conditions.");
        }
        "room-noise reference only partly matches the voice capture" => {
            return exact(34, "The room sounded a little different while you spoke. Record both again for a more reliable result.");
        }
        "room-noise level changed substantially before the voice capture" => {
            return exact(35, "The room was much quieter while you spoke than when the room noise was recorded. Record both again in the same conditions.");
        }
        "room-noise reference is much louder than in-capture quiet frames" => {
            return exact(36, "The room was quieter while you spoke than when the room noise was recorded. Check whether a noise source was switched off, then record both again.");
        }
        "incumbent retained unless a bounded candidate clearly improves all gates" => {
            return exact(37, "Nothing tested clearly beat your current noise suppression and gate, so they were left alone.");
        }
        "bounded candidate passed speech, noise, safety, and runtime gates with compression bypassed" => {
            return exact(38, "New noise suppression and gate settings kept your voice intact and removed more noise.");
        }
        "no candidate passed every predefined gate" => {
            return exact(39, "None of the noise suppression and gate settings tested passed every check, so yours were left alone.");
        }
        "noise capture has no complete frame after the 600 ms settling interval" => {
            return exact(40, "The room-noise recording was too short once its first 0.6 seconds were skipped. Record about 2 seconds of room tone.");
        }
        "holdout skipped because detector evidence was unavailable" => {
            return exact(43, "The check on the second half of your recording was skipped because speech detection was not available.");
        }
        "noise suppression is disabled in the incumbent settings" => {
            return exact(44, "Noise suppression is switched off, so it was not tuned.");
        }
        "joint tuning captures were empty or non-finite" => {
            return exact(45, "The recordings were empty or unreadable, so noise suppression and the gate were not tuned.");
        }
        "joint tuning captures are too short for a held-out split" => {
            return exact(46, "The recordings were too short to test noise suppression on a second half. Record a longer passage.");
        }
        "speech/noise VAD availability differs; continuous evidence is unavailable" => {
            return exact(47, "Speech detection worked on only one of the two recordings, so noise suppression and the gate were not tuned. Record both again.");
        }
        "native gate/suppressor simulator is unavailable" => {
            return exact(48, "This computer could not test noise suppression and the gate, so they were not tuned.");
        }
        "joint candidate evaluation failed" => {
            return exact(49, "Noise suppression and the gate could not be tested, so they were left alone.");
        }
        "verification passage was too short; repeat for at least 3 seconds" => {
            return exact(50, "The second recording was too short. Read the passage for at least 3 seconds.");
        }
        "candidate EQ settings are missing"
        | "candidate EQ bands are incomplete"
        | "candidate limiter settings are missing" => {
            return exact(52, "The settings to check are incomplete. They were taken off again; record the voice again to start over.");
        }
        "native verification renderer is unavailable" => {
            return exact(53, "This computer could not check the settings on your second recording, so they were taken off again.");
        }
        "Recording too unclear. Please try again." => {
            return exact(69, "Setup could not find a steady voice in this recording, because too few clear speech sounds stood out from the noise. Record again closer to the microphone and read the whole passage.");
        }
        _ => {}
    }

    if s.starts_with("full-chain validation failed: typed candidate EQ settings are unavailable") {
        return exact(4, "The tone step gave no usable result, so the final safety check could not run. Record the voice again to retry.");
    }
    if s.starts_with("full-chain validation failed: ") {
        return exact(5, "The final safety check could not run on this recording. Record the voice again; if it keeps happening, restart AudioForge.");
    }
    if let Some(db) = match_between(
        s,
        "the microphone level leaves too little headroom; lower the input gain by about ",
        " dB",
    ) {
        if is_num_token(db) {
            return Some((
                8,
                format!(
                    "Your microphone level is too high for safe loudness. Lower it by about {db} dB, in {sound_settings} or on the microphone, then record again."
                ),
            ));
        }
    }
    if let Some(rest) = s.strip_prefix("compressor p95 gain reduction target missed: measured ") {
        if let Some(pos) = rest.find(" dB, target ") {
            let m = &rest[..pos];
            let after_target = &rest[pos + " dB, target ".len()..];
            if let Some(db_pos) = after_target.find(" dB") {
                let t = &after_target[..db_pos];
                if is_num_token(m) && is_num_token(t) {
                    return Some((
                        14,
                        format!(
                            "The compressor evens out your voice by {m} dB; the chosen style aims for {t} dB. Pick another compression style, or record again."
                        ),
                    ));
                }
            }
        }
    }
    if let Some(what) = s.strip_suffix(" changed between noise and voice captures") {
        if !what.is_empty() {
            return Some((
                28,
                format!(
                    "The {what} changed between the room-noise and voice recordings. Record both again without changing the microphone."
                ),
            ));
        }
    }
    if let Some(which) = s.strip_suffix(" capture sample rate does not match analysis") {
        if !which.is_empty() {
            return Some((
                29,
                format!(
                    "The {which} recording used a different sample rate than the audio engine. Restart processing and record again."
                ),
            ));
        }
    }
    if let Some(n) = s.strip_suffix(" candidate evaluations were unavailable") {
        if is_num_token(n) {
            return Some((
                41,
                format!("{n} noise suppression options could not be tested on this computer."),
            ));
        }
    }
    if let Some(pos) = s.find(" unavailable: ") {
        if pos > 0 {
            return exact(42, "One noise suppressor could not be tested on this computer, so it was not considered.");
        }
    }
    if s.starts_with("verification passage was non-finite or clipped") {
        return exact(51, "The second recording was clipped or unreadable. Lower the microphone level and record it again.");
    }
    if let Some(rest) = s.strip_prefix("raw ") {
        if let Some(cap_pos) = rest.find(" capture was non-finite or clipped") {
            if cap_pos > 0 {
                return exact(51, "The second recording was clipped or unreadable. Lower the microphone level and record it again.");
            }
        }
    }
    if let Some(db) = match_between(
        s,
        "full-chain gate/suppressor reduced active speech by ",
        " dB",
    ) {
        if is_num_token(db) {
            return Some((
                54,
                format!("With these settings the noise gate or noise suppression cut your voice by {db} dB. Lower the noise suppression strength."),
            ));
        }
    }
    if let Some(rest) =
        s.strip_prefix("verification delivery differs too much from the setup passage (")
    {
        if let Some(pos) = rest.rfind("). Repeat the same passage") {
            let detail = &rest[..pos];
            let d1 = replace_delivery_subphrases(
                detail,
                "delivery level delta was ",
                "the volume differed by ",
            );
            let d2 = replace_delivery_subphrases(
                &d1,
                "delivery shape delta was ",
                "the tone differed by ",
            );
            return Some((
                55,
                format!("The second recording did not sound like the first ({d2}). Read the same passage again at the same distance and volume."),
            ));
        }
    }
    if let Some(db) = match_between(s, "delivery level delta was ", " dB") {
        if is_num_token(db) {
            return Some((
                56,
                format!("The volume of the second recording differed by {db} dB. Read the same passage again at the same distance and volume."),
            ));
        }
    }
    if let Some(db) = match_between(s, "delivery shape delta was ", " dB") {
        if is_num_token(db) {
            return Some((
                57,
                format!("The tone of the second recording differed by {db} dB. Read the same passage again at the same distance and volume."),
            ));
        }
    }
    if let Some((a, b)) = match_two(s, "target error worsened from ", " to ", " dB") {
        if is_num_token(a) && is_num_token(b) {
            return Some((
                58,
                format!("The tone got further from the preset: {a} dB away before, {b} dB after."),
            ));
        }
    }
    if let Some(db) = match_between(s, "relative noise floor increased by ", " dB") {
        if is_num_token(db) {
            return Some((
                59,
                format!("Background noise grew by {db} dB compared with your voice."),
            ));
        }
    }
    if let Some(db) = match_between(s, "candidate increased relative noise floor by ", " dB") {
        if is_num_token(db) {
            return Some((
                60,
                format!("Background noise grew by {db} dB compared with your voice."),
            ));
        }
    }
    if let Some(db) = match_between(s, "SNR fell by ", " dB") {
        if is_num_token(db) {
            return Some((
                61,
                format!(
                    "Your voice stood out from the background noise by {db} dB less than before."
                ),
            ));
        }
    }
    if let Some((a, b)) = match_two(s, "compressor peak reduction reached ", " dB (cap ", " dB)") {
        if is_num_token(a) && is_num_token(b) {
            return Some((62, format!("The compressor squeezed the loudest sounds by {a} dB, more than the {b} dB allowed.")));
        }
    }
    if let Some((a, b)) = match_two(s, "output true peak reached ", " dBTP (ceiling ", " dBTP)") {
        if is_signed_num_token(a) && is_signed_num_token(b) {
            return Some((
                63,
                format!("The loudest peak reached {a} dB, above the {b} dB limit."),
            ));
        }
    }
    if let Some(db) = match_between(s, "compressor p95 reduction exceeded target by ", " dB") {
        if is_num_token(db) {
            return Some((
                64,
                format!("The compressor evened out your voice {db} dB more than planned."),
            ));
        }
    }
    if let Some(pos) = s.find(" pressure reached ") {
        let after = &s[pos + " pressure reached ".len()..];
        if let Some(db_pos) = after.find(" dB") {
            let db = &after[..db_pos];
            if is_num_token(db) {
                return Some((
                    65,
                    format!("The limiter had to turn peaks down by {db} dB."),
                ));
            }
        }
    }
    if let Some(db) = match_between(s, "de-esser p95 reduction reached ", " dB") {
        if is_num_token(db) {
            return Some((
                66,
                format!("The de-esser turned your S sounds down by {db} dB."),
            ));
        }
    }
    if let Some(mid) = match_between(s, "repeatability and ", " DSP constraints passed") {
        if !mid.is_empty() {
            return exact(67, "The second recording sounded like the first and the new settings passed every check.");
        }
    }
    if let Some(hints) = match_between(s, "Recording too unclear: ", ". Please try again.") {
        if !hints.is_empty() {
            return Some((
                68,
                format!("Setup could not find a steady voice in this recording: {hints}. Record again closer to the microphone and read the whole passage."),
            ));
        }
    }
    if let Some(rest) = s.strip_prefix("The microphone level is too high for a safe result.") {
        let rest = rest.strip_prefix(' ').unwrap_or(rest);
        return Some((
            70,
            format!("The microphone level is too high for a safe result. {rest}")
                .trim()
                .to_string(),
        ));
    }
    None
}

fn match_error_rule(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.starts_with("Audio capture exceeded its ")
        || s == "No audio capture progress was received."
        || s == "Recording failed - no audio data"
    {
        return Some(
            "The microphone stopped sending sound. Check that it is plugged in and not used by another app, then record again."
                .to_string(),
        );
    }
    if s == "Could not find processor" || s == "Could not find audio processor" {
        return Some(
            "AudioForge lost its audio engine. Close this window and open it again.".to_string(),
        );
    }
    if s == "Room-noise capture was too short for setup." {
        return Some(
            "The room-noise recording was too short. Record at least 2 seconds of room tone."
                .to_string(),
        );
    }
    if s == "Voice capture was too short for setup." {
        return Some("The voice recording was too short. Read the whole passage.".to_string());
    }
    if s.starts_with("Audio too short for FFT") {
        return Some(
            "The recording was too short to analyse. Record again and read the whole passage."
                .to_string(),
        );
    }
    if s == "Missing room-noise or speech capture." {
        return Some("A recording is missing. Start the setup again.".to_string());
    }
    if matches!(
        s,
        "raw setup captures are non-finite"
            | "filtered setup captures are non-finite"
            | "raw setup captures are non-finite or clipped"
            | "filtered setup captures are non-finite or clipped"
    ) {
        return Some("The recording hit full scale or held invalid data. Lower the microphone level and record again.".to_string());
    }
    if s.starts_with("chain setting is not a finite number: ")
        || s.starts_with("chain setting is not a boolean: ")
        || s.starts_with("chain setting is not an integer: ")
    {
        return Some("The settings being checked hold an invalid value. Reset the affected controls and try again.".to_string());
    }
    if let Some(e) = s.strip_prefix("Recording error: ") {
        return Some(format!(
            "The recording stopped unexpectedly ({e}). Check that the microphone is connected and not used by another app, then try again."
        ));
    }
    None
}

pub fn is_mapped_core(reason: &str, sound_settings: &str) -> bool {
    match_reason_rule(reason, sound_settings).is_some() || reason_message_core(reason).is_some()
}

pub fn plain_reason_core(reason: &str, sound_settings: &str) -> String {
    if let Some((_, sentence)) = match_reason_rule(reason, sound_settings) {
        return sentence;
    }
    if let Some((_, msg)) = reason_message_core(reason) {
        return msg.to_string();
    }
    reason.to_string()
}

#[pyfunction]
pub fn setup_reason_rule_patterns() -> PyResult<Vec<String>> {
    catch_panic(|| {
        Ok(REASON_RULE_PATTERNS
            .iter()
            .map(|s| (*s).to_string())
            .collect())
    })
}

#[pyfunction]
#[pyo3(signature = (reason, sound_settings=None))]
pub fn setup_reason_match_index(
    reason: &str,
    sound_settings: Option<&str>,
) -> PyResult<Option<usize>> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        Ok(match_reason_rule(reason, settings).map(|(idx, _)| idx))
    })
}

#[pyfunction]
#[pyo3(signature = (reason, sound_settings=None))]
pub fn setup_is_mapped(reason: &str, sound_settings: Option<&str>) -> PyResult<bool> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        Ok(is_mapped_core(reason, settings))
    })
}

#[pyfunction]
#[pyo3(signature = (reason, sound_settings=None))]
pub fn setup_plain_reason(reason: &str, sound_settings: Option<&str>) -> PyResult<String> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        Ok(plain_reason_core(reason, settings))
    })
}

#[pyfunction]
#[pyo3(signature = (reasons, sound_settings=None))]
pub fn setup_plain_reasons(
    reasons: Vec<String>,
    sound_settings: Option<&str>,
) -> PyResult<Vec<String>> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        let mut sentences = Vec::new();
        for reason in reasons {
            let sentence = plain_reason_core(&reason, settings);
            if !sentences.iter().any(|s| s == &sentence) {
                sentences.push(sentence);
            }
        }
        Ok(sentences)
    })
}

#[pyfunction]
#[pyo3(signature = (text, sound_settings=None))]
pub fn setup_plain_error(text: &str, sound_settings: Option<&str>) -> PyResult<String> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        if let Some(sentence) = match_error_rule(text) {
            return Ok(sentence);
        }
        if is_mapped_core(text, settings) {
            return Ok(plain_reason_core(text, settings));
        }
        Ok(format!(
            "The analysis could not finish: {}. Record again; if it keeps happening, restart AudioForge.",
            text.trim_end_matches('.')
        ))
    })
}

#[pyfunction]
pub fn setup_plain_stale(error: &str) -> PyResult<String> {
    catch_panic(|| {
        let lower = error.to_lowercase();
        if lower.contains("route")
            || lower.contains("input settings")
            || lower.contains("sample rate")
        {
            Ok(
                "The microphone or its settings changed after you recorded. \
Record again so the settings match your microphone."
                    .to_string(),
            )
        } else {
            Ok("These settings no longer match your recordings. Record again.".to_string())
        }
    })
}

fn diagnostic_state(score: f64) -> &'static str {
    if score >= 0.72 {
        "ok"
    } else if score >= 0.45 {
        "warn"
    } else {
        "bad"
    }
}

#[pyfunction]
#[pyo3(signature = (score, weak=false))]
pub fn setup_quality_word(score: f64, weak: bool) -> PyResult<(String, String)> {
    catch_panic(|| {
        let state = diagnostic_state(score);
        if weak {
            return Ok((
                "Weak capture".to_string(),
                if state == "bad" { "bad" } else { "warn" }.to_string(),
            ));
        }
        let word = match state {
            "ok" => "Good capture",
            "warn" => "Usable capture",
            _ => "Weak capture",
        };
        Ok((word.to_string(), state.to_string()))
    })
}

#[pyfunction]
#[pyo3(signature = (score, detail=""))]
pub fn setup_quality_tooltip(score: f64, detail: &str) -> PyResult<String> {
    catch_panic(|| {
        let pct = format!("{:.0}%", score * 100.0);
        let extra = if detail.is_empty() {
            String::new()
        } else {
            format!(" {detail}")
        };
        Ok(format!(
            "Capture quality score {pct}. It rates how clean and complete the \
recording was; it is not the chance that the settings are right.{extra}"
        ))
    })
}

#[pyfunction]
#[pyo3(signature = (diagnostics, compressor=None, silent_reference_reason="room-noise capture is silent", sound_settings=None))]
pub fn setup_capture_issues(
    py: Python<'_>,
    diagnostics: &Bound<'_, PyAny>,
    compressor: Option<&Bound<'_, PyAny>>,
    silent_reference_reason: &str,
    sound_settings: Option<&str>,
) -> PyResult<Vec<(String, String)>> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        let makeup = match compressor {
            Some(c) if !c.is_none() => {
                strict_number_or_none(&c.call_method1("get", ("makeup_gain_db",))?)
            }
            _ => None,
        };
        let fixed = makeup
            .map(|m| format!(" (makeup is fixed at {m:.1} dB)"))
            .unwrap_or_default();
        let withheld = format!(
            "Automatic loudness was not switched on{fixed} and the settings are suggestions only."
        );
        let suggestions = "The settings are suggestions only.";
        let mut lines: Vec<(String, String)> = Vec::new();

        let snr =
            strict_number_or_none(&diagnostics.call_method1("get", ("noise_referenced_snr_db",))?);
        if let Some(s) = snr {
            if s < 6.0 {
                lines.push((
                    "snr_under_6_db".to_string(),
                    format!(
                        "Your voice was only {} dB louder than the room noise; \
setup needs at least 6 dB. {withheld} Record again closer to the microphone, or in a quieter room.",
                        floor_decimal(s, 1)
                    ),
                ));
            } else if s < 8.0 {
                lines.push((
                    "snr_under_8_db".to_string(),
                    format!(
                        "Your voice was {} dB louder than the room noise; setup is happiest with 8 dB or more. \
{suggestions} Record again closer to the microphone, or in a quieter room.",
                        floor_decimal(s, 1)
                    ),
                ));
            }
        }

        let active =
            strict_number_or_none(&diagnostics.call_method1("get", ("vad_active_duration_s",))?);
        if let Some(a) = active {
            if a < 2.0 {
                lines.push((
                    "speech_under_2_s".to_string(),
                    format!(
                        "Setup heard {} seconds of speech; it needs at least 2. \
{withheld} Record again and speak for the whole take, without long pauses.",
                        floor_decimal(a, 1)
                    ),
                ));
            }
        }

        let reasons_obj = diagnostics.call_method1("get", ("uncertainty_reasons",))?;
        let mut reasons: Vec<String> = Vec::new();
        if !reasons_obj.is_none() {
            for item in reasons_obj.try_iter()? {
                reasons.push(item?.str()?.extract::<String>()?);
            }
        }
        let fallback = reasons
            .iter()
            .any(|r| r == "too few voiced frames for a stable spectrum");
        if fallback {
            lines.push((
                "spectrum_fallback".to_string(),
                format!(
                    "There were too few clear voiced sounds to measure the shape of your voice. \
{withheld} Record again and speak for the whole take at a steady volume."
                ),
            ));
        }

        let quality = diagnostics.call_method1("get", ("noise_reference_quality",))?;
        let is_mapping = quality.is_instance_of::<PyDict>()
            || py
                .import("collections.abc")?
                .getattr("Mapping")
                .and_then(|cls| quality.is_instance(&cls))
                .unwrap_or(false);
        let weak_capture = diagnostics
            .call_method1("get", ("weak_capture",))?
            .is_truthy()?;
        if is_mapping {
            let status = quality
                .call_method1("get", ("status", "usable"))?
                .str()?
                .extract::<String>()?;
            if status != "usable" {
                let q_reasons_obj = quality.call_method1("get", ("reasons",))?;
                let mut q_reasons: Vec<String> = Vec::new();
                if !q_reasons_obj.is_none() {
                    for item in q_reasons_obj.try_iter()? {
                        q_reasons.push(item?.str()?.extract::<String>()?);
                    }
                }
                let first_found = q_reasons
                    .first()
                    .map(|r| plain_reason_core(r, settings))
                    .unwrap_or_else(|| {
                        "The room-noise recording was not clean enough to rely on.".to_string()
                    });
                let again = if q_reasons.iter().any(|r| r == silent_reference_reason) {
                    "Check that the microphone is not muted, then record the room noise again."
                } else {
                    "Record the room noise again without talking."
                };
                let held = if status != "questionable" {
                    withheld.clone()
                } else {
                    let mut h = format!(
                        "Your noise suppression and gate were left as they are, and automatic loudness was not switched on{fixed}."
                    );
                    if weak_capture {
                        h.push(' ');
                        h.push_str(suggestions);
                    }
                    h
                };
                lines.push((
                    "noise_reference_not_usable".to_string(),
                    format!("{first_found} {held} {again}"),
                ));
            }
        }

        let capture =
            strict_number_or_none(&diagnostics.call_method1("get", ("capture_confidence",))?);
        if let Some(c) = capture {
            if c < 0.50 && !fallback {
                lines.push((
                    "capture_quality_low".to_string(),
                    format!(
                        "The recording was unclear overall (capture quality {}%). \
{suggestions} Record again in a quieter room, closer to the microphone.",
                        floor_decimal_scaleb(c, 2, 0)
                    ),
                ));
            }
        }

        if weak_capture && lines.is_empty() {
            lines.push((
                "weak_capture".to_string(),
                "The recording did not pass setup's quality checks, so the settings are suggestions only. \
Record again in a quiet room, closer to the microphone."
                    .to_string(),
            ));
        }

        Ok(lines)
    })
}

#[pyfunction]
#[pyo3(signature = (uncertainty_reasons, quality_status=None, first_quality_reason=None))]
pub fn setup_other_reasons(
    uncertainty_reasons: Vec<String>,
    quality_status: Option<&str>,
    first_quality_reason: Option<&str>,
) -> PyResult<Vec<String>> {
    catch_panic(|| {
        let mut told: Vec<&str> = CAPTURE_REASONS.to_vec();
        if let Some(status) = quality_status {
            if status != "usable" {
                if let Some(first) = first_quality_reason {
                    told.push(first);
                }
            }
        }
        Ok(uncertainty_reasons
            .into_iter()
            .filter(|r| !told.iter().any(|t| t == r))
            .collect())
    })
}

#[pyfunction]
pub fn setup_verification_summary(
    before_db: f64,
    after_db: f64,
    compressor_p95_db: f64,
    true_peak_db: f64,
    snr_change_db: f64,
) -> PyResult<String> {
    catch_panic(|| {
        Ok(format!(
            "Tone: {before_db:.1} dB from the preset before, {after_db:.1} dB after. \
The compressor evened out your voice by {compressor_p95_db:.1} dB. \
The loudest peak is {true_peak_db:.1} dB. \
Your voice against the background noise changed by {snr_change_db:+.1} dB."
        ))
    })
}

#[pyfunction]
pub fn setup_plain_advice(advice: &str) -> PyResult<String> {
    catch_panic(|| {
        let text = advice.trim().trim_end_matches('.');
        if let Some(rest) = text.strip_prefix("noise suppression is dulling consonants by about ") {
            if let Some(pos) = rest.find(" dB; lower its strength") {
                let db = &rest[..pos];
                let tail = &rest[pos + " dB; lower its strength".len()..];
                if !db.is_empty() && db.bytes().all(|b| b.is_ascii_digit()) {
                    if tail.is_empty() {
                        return Ok(format!(
                            "Noise suppression is dulling your S and T sounds by about {db} dB. Lower its strength."
                        ));
                    }
                    if tail == " or use DeepFilterNet LL" {
                        return Ok(format!(
                            "Noise suppression is dulling your S and T sounds by about {db} dB. Lower its strength or try DeepFilterNet LL."
                        ));
                    }
                }
            }
        }
        let mut chars = text.chars();
        let cap = match chars.next() {
            Some(c) => format!("{}{}", c.to_uppercase(), chars.as_str()),
            None => String::new(),
        };
        Ok(format!("{cap}."))
    })
}

#[pyfunction]
#[pyo3(signature = (error, sound_settings=None))]
pub fn setup_plain_incomplete(error: &str, sound_settings: Option<&str>) -> PyResult<String> {
    catch_panic(|| {
        if error.starts_with("candidate")
            || error.starts_with("voice setup result")
            || error.starts_with("Validated")
        {
            return Ok("Part of the result is missing.".to_string());
        }
        setup_plain_error(error, sound_settings)
    })
}

#[pyfunction]
#[pyo3(signature = (reason, sound_settings=None))]
pub fn setup_reason_code(reason: &str, sound_settings: Option<&str>) -> PyResult<String> {
    catch_panic(|| {
        let settings = sound_settings.unwrap_or(default_sound_settings());
        if !is_mapped_core(reason, settings) {
            return Ok("other".to_string());
        }
        let lower = reason.to_lowercase();
        let joined = lower
            .split(|c: char| !c.is_ascii_lowercase())
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
            .join("_");
        let truncated: String = joined.chars().take(64).collect();
        Ok(truncated.trim_end_matches('_').to_string())
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(setup_reason_rule_patterns, m)?)?;
    m.add_function(wrap_pyfunction!(setup_reason_match_index, m)?)?;
    m.add_function(wrap_pyfunction!(setup_is_mapped, m)?)?;
    m.add_function(wrap_pyfunction!(setup_plain_reason, m)?)?;
    m.add_function(wrap_pyfunction!(setup_plain_reasons, m)?)?;
    m.add_function(wrap_pyfunction!(setup_plain_error, m)?)?;
    m.add_function(wrap_pyfunction!(setup_plain_stale, m)?)?;
    m.add_function(wrap_pyfunction!(setup_quality_word, m)?)?;
    m.add_function(wrap_pyfunction!(setup_quality_tooltip, m)?)?;
    m.add_function(wrap_pyfunction!(setup_capture_issues, m)?)?;
    m.add_function(wrap_pyfunction!(setup_other_reasons, m)?)?;
    m.add_function(wrap_pyfunction!(setup_verification_summary, m)?)?;
    m.add_function(wrap_pyfunction!(setup_plain_advice, m)?)?;
    m.add_function(wrap_pyfunction!(setup_plain_incomplete, m)?)?;
    m.add_function(wrap_pyfunction!(setup_reason_code, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reason_and_error_rules_match_accurately() {
        assert_eq!(
            match_reason_rule("too little VAD-active speech", "Windows").map(|(i, _)| i),
            Some(0)
        );
        let (_, missed) = match_reason_rule(
            "compressor p95 gain reduction target missed: measured 2.70 dB, target 3.50 dB (±0.75 dB)",
            "Windows",
        )
        .unwrap();
        assert!(missed.starts_with(
            "The compressor evens out your voice by 2.70 dB; the chosen style aims for 3.50 dB."
        ));
        assert!(match_reason_rule(
            "verification delivery differs too much from the setup passage (delivery level delta was 4.2 dB). Repeat the same passage.",
            "Windows",
        )
        .unwrap()
        .1
        .contains("the volume differed by 4.2 dB"));
        assert!(
            match_error_rule("chain setting is not a finite number: nan")
                .unwrap()
                .contains("Reset the affected controls")
        );
    }
}

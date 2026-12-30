//! AudioForge APO CLSIDs, Windows `FxProperties`/`Properties` registry value
//! names, signal processing mode GUIDs, and COM interface IIDs.
//!
//! All Windows property keys and GUIDs are verified against Windows SDK
//! `10.0.26100.0` (`um/audioenginebaseapo.h`, `um/audioengineextensionapo.h`,
//! and `shared/ksmedia.h`).

use std::fmt;
use std::str::FromStr;

/// AudioForge standard capture APO CLSID (EFX / SFX / MFX non-AEC processing).
///
/// Freshly generated UUIDv4 dedicated to AudioForge's capture APO COM class.
pub const AUDIOFORGE_CAPTURE_APO_CLSID: &str = "{6C197249-50BC-455B-8911-61A2138AAF52}";

/// AudioForge Win11 MFX Acoustic Echo Cancellation APO CLSID.
///
/// Exposes `IApoAcousticEchoCancellation` + `IApoAuxiliaryInputRT` when
/// installed in the MFX slot without a hardware-adjacent vendor AEC conflict.
pub const AUDIOFORGE_AEC_MFX_APO_CLSID: &str = "{2FEED7EF-22F4-4656-9008-41FE00A00499}";

/// Windows null CLSID placeholder commonly written to `PKEY_FX_Association`.
pub const NULL_CLSID: &str = "{00000000-0000-0000-0000-000000000000}";

// ---- PKEY_FX_* / PKEY_CompositeFX_* (`audioenginebaseapo.h`) ----

/// `PKEY_FX_Association`
pub const PKEY_FX_ASSOCIATION: &str = "{D04E05A6-594B-4FB6-A80D-01AF5EED7D1D},0";
/// `PKEY_FX_StreamEffectClsid` (SFX single-string)
pub const PKEY_FX_STREAM_EFFECT_CLSID: &str = "{D04E05A6-594B-4FB6-A80D-01AF5EED7D1D},5";
/// `PKEY_FX_ModeEffectClsid` (MFX single-string)
pub const PKEY_FX_MODE_EFFECT_CLSID: &str = "{D04E05A6-594B-4FB6-A80D-01AF5EED7D1D},6";
/// `PKEY_FX_EndpointEffectClsid` (EFX single-string)
pub const PKEY_FX_ENDPOINT_EFFECT_CLSID: &str = "{D04E05A6-594B-4FB6-A80D-01AF5EED7D1D},7";
/// `PKEY_CompositeFX_StreamEffectClsid` (SFX multi-string)
pub const PKEY_COMPOSITE_FX_STREAM_EFFECT_CLSID: &str = "{D04E05A6-594B-4FB6-A80D-01AF5EED7D1D},13";
/// `PKEY_CompositeFX_ModeEffectClsid` (MFX multi-string)
pub const PKEY_COMPOSITE_FX_MODE_EFFECT_CLSID: &str = "{D04E05A6-594B-4FB6-A80D-01AF5EED7D1D},14";
/// `PKEY_CompositeFX_EndpointEffectClsid` (EFX multi-string)
pub const PKEY_COMPOSITE_FX_ENDPOINT_EFFECT_CLSID: &str =
    "{D04E05A6-594B-4FB6-A80D-01AF5EED7D1D},15";

// ---- PKEY_*_ProcessingModes_Supported_For_Streaming (`audioenginebaseapo.h`) ----

/// `PKEY_SFX_ProcessingModes_Supported_For_Streaming`
pub const PKEY_SFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING: &str =
    "{D3993A3F-99C2-4402-B5EC-A92A0367664B},5";
/// `PKEY_MFX_ProcessingModes_Supported_For_Streaming`
pub const PKEY_MFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING: &str =
    "{D3993A3F-99C2-4402-B5EC-A92A0367664B},6";
/// `PKEY_EFX_ProcessingModes_Supported_For_Streaming`
pub const PKEY_EFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING: &str =
    "{D3993A3F-99C2-4402-B5EC-A92A0367664B},7";

// ---- AUDIO_SIGNALPROCESSINGMODE_* (`ksmedia.h`) ----

/// `AUDIO_SIGNALPROCESSINGMODE_DEFAULT`
pub const AUDIO_SIGNALPROCESSINGMODE_DEFAULT: &str = "{C18E2F7E-933D-4965-B7D1-1EEF228D2AF3}";
/// `AUDIO_SIGNALPROCESSINGMODE_SPEECH`
pub const AUDIO_SIGNALPROCESSINGMODE_SPEECH: &str = "{FC1CFC9B-B9D6-4CFA-B5E0-4BB2166878B2}";
/// `AUDIO_SIGNALPROCESSINGMODE_COMMUNICATIONS`
pub const AUDIO_SIGNALPROCESSINGMODE_COMMUNICATIONS: &str =
    "{98951333-B9CD-48B1-A0A3-FF40682D73F7}";
/// `AUDIO_SIGNALPROCESSINGMODE_RAW`
pub const AUDIO_SIGNALPROCESSINGMODE_RAW: &str = "{9E90EA20-B493-4FD1-A1A8-7E1361A956CF}";

/// Signal processing modes required for AudioForge capture processing.
pub const REQUIRED_STREAMING_MODES: [&str; 3] = [
    AUDIO_SIGNALPROCESSINGMODE_DEFAULT,
    AUDIO_SIGNALPROCESSINGMODE_SPEECH,
    AUDIO_SIGNALPROCESSINGMODE_COMMUNICATIONS,
];

// ---- Device RAW processing policy property ----

/// `PKEY_Devices_AudioDevice_RawProcessingSupported` (`REG_BINARY`, 12-byte
/// serialized `VT_BOOL` `PROPVARIANT` under `Properties`).
pub const PKEY_DEVICES_AUDIO_DEVICE_RAW_PROCESSING_SUPPORTED: &str =
    "{8943B373-388C-4395-B557-BC6DBAFFAFDB},2";

// ---- COM / APO interface IIDs (`audioenginebaseapo.h` & `audioengineextensionapo.h`) ----

/// `IAudioProcessingObject`
pub const IID_IAUDIO_PROCESSING_OBJECT: &str = "{FD7F2B29-24D0-4B5C-B177-592C39F9CA10}";
/// `IAudioProcessingObjectRT`
pub const IID_IAUDIO_PROCESSING_OBJECT_RT: &str = "{9E1D6A6D-DDBC-4E95-A4C7-AD64BA37846C}";
/// `IAudioProcessingObjectConfiguration`
pub const IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION: &str =
    "{0E5ED805-ABA6-49C3-8F9A-2B8C889C4FA8}";
/// `IAudioSystemEffects`
pub const IID_IAUDIO_SYSTEM_EFFECTS: &str = "{5FA00F27-ADD6-499A-8A9D-6B98521FA75B}";
/// `IAudioSystemEffects2`
pub const IID_IAUDIO_SYSTEM_EFFECTS2: &str = "{BAFE99D2-7436-44CE-9E0E-4D89AFBFFF56}";
/// `IAudioSystemEffects3`
pub const IID_IAUDIO_SYSTEM_EFFECTS3: &str = "{C58B31CD-FC6A-4255-BC1F-AD29BB0A4A17}";
/// `IApoAcousticEchoCancellation` (Win11 AEC3 MFX marker interface)
pub const IID_IAPO_ACOUSTIC_ECHO_CANCELLATION: &str = "{25385759-3236-4101-A943-25693DFB5D2D}";
/// `IApoAcousticEchoCancellation2`
pub const IID_IAPO_ACOUSTIC_ECHO_CANCELLATION2: &str = "{F235855F-F06D-45B3-A63F-EE4B71509DC2}";
/// `IApoAuxiliaryInputConfiguration`
pub const IID_IAPO_AUXILIARY_INPUT_CONFIGURATION: &str = "{4CEB0AAB-FA19-48ED-A857-87771AE1B768}";
/// `IApoAuxiliaryInputRT`
pub const IID_IAPO_AUXILIARY_INPUT_RT: &str = "{F851809C-C177-49A0-B1B2-B66F017943AB}";

/// `APO_FLAG_INPLACE | APO_FLAG_SAMPLESPERFRAME_MUST_MATCH |
/// APO_FLAG_FRAMESPERSECOND_MUST_MATCH | APO_FLAG_BITSPERSAMPLE_MUST_MATCH`
/// (`0x1 | 0x2 | 0x4 | 0x8 = 0xF`).
pub const APO_FLAG_DEFAULT_INPLACE: u32 = 0x0000_000F;

// ---- HKLM-relative registry paths ----

/// Capture endpoint root under `HKEY_LOCAL_MACHINE`.
pub const MMDEVICES_CAPTURE_ROOT: &str =
    r"SOFTWARE\Microsoft\Windows\CurrentVersion\MMDevices\Audio\Capture";
/// COM CLSID root under `HKEY_LOCAL_MACHINE`.
pub const CLASSES_CLSID_ROOT: &str = r"SOFTWARE\Classes\CLSID";
/// AudioEngine APO registration root under `HKEY_LOCAL_MACHINE`.
pub const CLASSES_APO_ROOT: &str = r"SOFTWARE\Classes\AudioEngine\AudioProcessingObjects";

/// Windows capture APO pipeline slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApoSlot {
    Efx,
    Sfx,
    Mfx,
}

impl ApoSlot {
    /// Canonical lowercase CLI/journal identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Efx => "efx",
            Self::Sfx => "sfx",
            Self::Mfx => "mfx",
        }
    }

    /// Single-string legacy/primary `PKEY_FX_*` value name.
    pub const fn single_value_name(self) -> &'static str {
        match self {
            Self::Efx => PKEY_FX_ENDPOINT_EFFECT_CLSID,
            Self::Sfx => PKEY_FX_STREAM_EFFECT_CLSID,
            Self::Mfx => PKEY_FX_MODE_EFFECT_CLSID,
        }
    }

    /// Multi-string composite `PKEY_CompositeFX_*` value name.
    pub const fn composite_value_name(self) -> &'static str {
        match self {
            Self::Efx => PKEY_COMPOSITE_FX_ENDPOINT_EFFECT_CLSID,
            Self::Sfx => PKEY_COMPOSITE_FX_STREAM_EFFECT_CLSID,
            Self::Mfx => PKEY_COMPOSITE_FX_MODE_EFFECT_CLSID,
        }
    }

    /// Multi-string streaming modes `PKEY_*_ProcessingModes_Supported_For_Streaming`.
    pub const fn processing_modes_value_name(self) -> &'static str {
        match self {
            Self::Efx => PKEY_EFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING,
            Self::Sfx => PKEY_SFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING,
            Self::Mfx => PKEY_MFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING,
        }
    }

    /// All slots in default non-AEC probe order: `EFX -> SFX -> MFX`.
    pub const ALL_PROBE_ORDER: [Self; 3] = [Self::Efx, Self::Sfx, Self::Mfx];
}

impl fmt::Display for ApoSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ApoSlot {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "efx" => Ok(Self::Efx),
            "sfx" => Ok(Self::Sfx),
            "mfx" => Ok(Self::Mfx),
            other => Err(format!(
                "unknown APO slot '{other}' (expected efx, sfx, or mfx)"
            )),
        }
    }
}

/// Exact 17-character MMDevice capture endpoint ID prefix.
const MMDEVICE_CAPTURE_PREFIX: &str = "{0.0.1.00000000}.";
/// Exact 17-character MMDevice render endpoint ID prefix.
const MMDEVICE_RENDER_PREFIX: &str = "{0.0.0.00000000}.";

/// Validate and normalize a braced GUID string (or full Windows MMDevice
/// endpoint ID `{0.0.1.00000000}.{GUID}` / `{0.0.0.00000000}.{GUID}`) to
/// uppercase `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}` format.
pub fn normalize_guid(value: &str) -> Result<String, String> {
    let trimmed = value.trim();
    let guid = if let Some(rest) = trimmed.strip_prefix(MMDEVICE_CAPTURE_PREFIX) {
        rest
    } else if let Some(rest) = trimmed.strip_prefix(MMDEVICE_RENDER_PREFIX) {
        rest
    } else {
        trimmed
    };
    let bytes = guid.as_bytes();
    if bytes.len() != 38 || bytes[0] != b'{' || bytes[37] != b'}' {
        return Err(format!("invalid braced GUID '{value}'"));
    }
    for (idx, &b) in bytes[1..37].iter().enumerate() {
        let is_hyphen = idx == 8 || idx == 13 || idx == 18 || idx == 23;
        if is_hyphen {
            if b != b'-' {
                return Err(format!("invalid GUID separator in '{value}'"));
            }
        } else if !b.is_ascii_hexdigit() {
            return Err(format!("invalid GUID hex digit in '{value}'"));
        }
    }
    Ok(guid.to_ascii_uppercase())
}

/// Returns true if `clsid` matches one of AudioForge's known APO CLSIDs.
pub fn is_audioforge_clsid(clsid: &str) -> bool {
    let trimmed = clsid.trim();
    trimmed.eq_ignore_ascii_case(AUDIOFORGE_CAPTURE_APO_CLSID)
        || trimmed.eq_ignore_ascii_case(AUDIOFORGE_AEC_MFX_APO_CLSID)
}

/// Returns true if `clsid` is the Windows null CLSID `{00000000-...}`.
pub fn is_null_clsid(clsid: &str) -> bool {
    clsid.trim().eq_ignore_ascii_case(NULL_CLSID)
}

/// Build the HKLM-relative key path for a capture endpoint root.
pub fn endpoint_root_key(endpoint_id: &str) -> Result<String, String> {
    let id = normalize_guid(endpoint_id)?;
    Ok(format!(r"{MMDEVICES_CAPTURE_ROOT}\{id}"))
}

/// Build the HKLM-relative key path for a capture endpoint's `FxProperties`.
pub fn endpoint_fx_properties_key(endpoint_id: &str) -> Result<String, String> {
    let root = endpoint_root_key(endpoint_id)?;
    Ok(format!(r"{root}\FxProperties"))
}

/// Build the HKLM-relative key path for a capture endpoint's `Properties`.
pub fn endpoint_properties_key(endpoint_id: &str) -> Result<String, String> {
    let root = endpoint_root_key(endpoint_id)?;
    Ok(format!(r"{root}\Properties"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audioforge_clsids_are_valid_distinct_uppercase_guids() {
        assert_eq!(
            normalize_guid(AUDIOFORGE_CAPTURE_APO_CLSID).unwrap(),
            AUDIOFORGE_CAPTURE_APO_CLSID
        );
        assert_eq!(
            normalize_guid(AUDIOFORGE_AEC_MFX_APO_CLSID).unwrap(),
            AUDIOFORGE_AEC_MFX_APO_CLSID
        );
        assert_ne!(AUDIOFORGE_CAPTURE_APO_CLSID, AUDIOFORGE_AEC_MFX_APO_CLSID);
        assert!(is_audioforge_clsid(
            &AUDIOFORGE_CAPTURE_APO_CLSID.to_ascii_lowercase()
        ));
        assert!(is_audioforge_clsid(AUDIOFORGE_AEC_MFX_APO_CLSID));
        assert!(!is_audioforge_clsid(NULL_CLSID));
    }

    #[test]
    fn normalize_guid_accepts_mmdevice_endpoint_ids_and_normalizes_case() {
        let lower = "{6c197249-50bc-455b-8911-61a2138aaf52}";
        assert_eq!(
            normalize_guid(&format!("{{0.0.1.00000000}}.{lower}")).unwrap(),
            AUDIOFORGE_CAPTURE_APO_CLSID
        );
        assert_eq!(
            normalize_guid(&format!("  {{0.0.0.00000000}}.{lower}  ")).unwrap(),
            AUDIOFORGE_CAPTURE_APO_CLSID
        );
        assert_eq!(normalize_guid(lower).unwrap(), AUDIOFORGE_CAPTURE_APO_CLSID);
    }

    #[test]
    fn normalize_guid_rejects_malformed_and_traversal_inputs() {
        assert!(normalize_guid("").is_err());
        assert!(normalize_guid("6C197249-50BC-455B-8911-61A2138AAF52").is_err());
        assert!(normalize_guid(r"{6C197249-50BC-455B-8911-61A2138AAF52}\..\foo").is_err());
        assert!(normalize_guid("{6C197249-50BC-455B-8911-61A2138AAF5G}").is_err());
        assert!(normalize_guid("{0.0.2.00000000}.{6C197249-50BC-455B-8911-61A2138AAF52}").is_err());
        assert!(normalize_guid("{0.0.1.00000001}.{6C197249-50BC-455B-8911-61A2138AAF52}").is_err());
        assert!(normalize_guid(
            "{0.0.1.00000000}.{0.0.1.00000000}.{6C197249-50BC-455B-8911-61A2138AAF52}"
        )
        .is_err());
        assert!(
            normalize_guid("{0.0.1.00000000}.{6C197249-50BC-455B-8911-61A2138AAF52}extra").is_err()
        );
        assert!(
            normalize_guid("{0.0.1.00000000}.{6C197249-50BC-455B-8911-61A2138AAF52}/../x").is_err()
        );
    }

    #[test]
    fn slot_mapping_matches_windows_sdk_pkeys() {
        assert_eq!(
            ApoSlot::Sfx.single_value_name(),
            PKEY_FX_STREAM_EFFECT_CLSID
        );
        assert_eq!(ApoSlot::Mfx.single_value_name(), PKEY_FX_MODE_EFFECT_CLSID);
        assert_eq!(
            ApoSlot::Efx.single_value_name(),
            PKEY_FX_ENDPOINT_EFFECT_CLSID
        );
        assert_eq!(
            ApoSlot::Sfx.composite_value_name(),
            PKEY_COMPOSITE_FX_STREAM_EFFECT_CLSID
        );
        assert_eq!(
            ApoSlot::Mfx.composite_value_name(),
            PKEY_COMPOSITE_FX_MODE_EFFECT_CLSID
        );
        assert_eq!(
            ApoSlot::Efx.composite_value_name(),
            PKEY_COMPOSITE_FX_ENDPOINT_EFFECT_CLSID
        );
        assert_eq!(
            ApoSlot::Sfx.processing_modes_value_name(),
            PKEY_SFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING
        );
        assert_eq!(
            ApoSlot::Mfx.processing_modes_value_name(),
            PKEY_MFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING
        );
        assert_eq!(
            ApoSlot::Efx.processing_modes_value_name(),
            PKEY_EFX_PROCESSING_MODES_SUPPORTED_FOR_STREAMING
        );
    }

    #[test]
    fn slot_round_trips_through_display_and_from_str() {
        for slot in ApoSlot::ALL_PROBE_ORDER {
            let text = slot.to_string();
            assert_eq!(text.parse::<ApoSlot>().unwrap(), slot);
            assert_eq!(text.to_ascii_uppercase().parse::<ApoSlot>().unwrap(), slot);
        }
        assert!("raw".parse::<ApoSlot>().is_err());
    }
}

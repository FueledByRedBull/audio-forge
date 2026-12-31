//! Direct Win32/COM ABI definitions, full COM aggregation, and Windows APO
//! interface implementations verified against Windows SDK `10.0.26100.0`
//! (`um/audioenginebaseapo.h`, `um/audioengineextensionapo.h`,
//! `um/AudioAPOTypes.h`, and `um/audiomediatype.h`).
//!
//! Zero dependency on `windows` / `windows-core` crates.

use crate::engine::{ApoEngine, AuxRenderRing};
use crate::neural_loader::{NeuralLoader, NeuralSharedState};
use crate::safety::{catch_abi_panic, MxcsrGuard};
use crate::DLL_LOCK_COUNT;
use audioforge_apo_ipc::abi::{APO_SLOT_EFX, APO_SLOT_MFX, APO_VERSION_MAJOR, APO_VERSION_MINOR};
use audioforge_apo_ipc::mapping::{default_state_path, MappedApoState};
use core::cell::UnsafeCell;
use core::ffi::c_void;
use core::mem::size_of;
use core::ptr::{null_mut, read_unaligned};
use core::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

/// COM `HRESULT` type.
pub type HRESULT = i32;

// ---- Standard COM HRESULT values ----
pub const S_OK: HRESULT = 0;
pub const S_FALSE: HRESULT = 1;
pub const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
pub const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
pub const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
pub const CLASS_E_NOAGGREGATION: HRESULT = 0x8004_0110_u32 as i32;
pub const CLASS_E_CLASSNOTAVAILABLE: HRESULT = 0x8004_0111_u32 as i32;

// ---- APO-specific HRESULT values (`audioenginebaseapo.h`) ----
pub const APOERR_ALREADY_INITIALIZED: HRESULT = 0x887D_0001_u32 as i32;
pub const APOERR_NOT_INITIALIZED: HRESULT = 0x887D_0002_u32 as i32;
pub const APOERR_FORMAT_NOT_SUPPORTED: HRESULT = 0x887D_0003_u32 as i32;
pub const APOERR_ALREADY_UNLOCKED: HRESULT = 0x887D_0006_u32 as i32;
pub const APOERR_NUM_CONNECTIONS_INVALID: HRESULT = 0x887D_0007_u32 as i32;
pub const APOERR_APO_LOCKED: HRESULT = 0x887D_000A_u32 as i32;
pub const APOERR_INVALID_INPUTID: HRESULT = 0x887D_000E_u32 as i32;

// ---- APO signatures (`audioenginebaseapo.h`) ----
pub const APO_CONNECTION_DESCRIPTOR_SIGNATURE: u32 = u32::from_be_bytes(*b"ACDS");
pub const APO_CONNECTION_PROPERTY_SIGNATURE: u32 = u32::from_be_bytes(*b"ACPS");
pub const APO_CONNECTION_PROPERTY_V2_SIGNATURE: u32 = u32::from_be_bytes(*b"ACP2");

// ---- APO buffer flags (`AudioAPOTypes.h`) ----
pub const BUFFER_INVALID: u32 = 0;
pub const BUFFER_VALID: u32 = 1;
pub const BUFFER_SILENT: u32 = 2;

// ---- APO flags (`audioenginebaseapo.h`) ----
pub const APO_FLAG_INPLACE: u32 = 0x1;
pub const APO_FLAG_SAMPLESPERFRAME_MUST_MATCH: u32 = 0x2;
pub const APO_FLAG_FRAMESPERSECOND_MUST_MATCH: u32 = 0x4;
pub const APO_FLAG_BITSPERSAMPLE_MUST_MATCH: u32 = 0x8;
pub const APO_FLAG_DEFAULT_INPLACE: u32 = APO_FLAG_INPLACE
    | APO_FLAG_SAMPLESPERFRAME_MUST_MATCH
    | APO_FLAG_FRAMESPERSECOND_MUST_MATCH
    | APO_FLAG_BITSPERSAMPLE_MUST_MATCH;

// ---- AUDIO_SYSTEMEFFECT_STATE (`audioengineextensionapo.h`) ----
pub const AUDIO_SYSTEMEFFECT_STATE_OFF: i32 = 0;
pub const AUDIO_SYSTEMEFFECT_STATE_ON: i32 = 1;

// ---- Engine bounds (`audioenginebaseapo.h`) ----
pub const AUDIO_MIN_FRAMERATE: f32 = 8_000.0;
pub const AUDIO_MAX_FRAMERATE: f32 = 192_000.0;
pub const AUDIO_MAX_SUPPORTED_CHANNELS: u32 = 8;

/// Standard Windows `GUID` / `CLSID` / `IID` layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

impl Guid {
    pub const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            data1,
            data2,
            data3,
            data4,
        }
    }
}

// ---- AudioForge CLSIDs (matched verbatim to `crates/audioforge-apo-ctl/src/clsid.rs`) ----

/// `{6C197249-50BC-455B-8911-61A2138AAF52}`
pub const AUDIOFORGE_CAPTURE_APO_CLSID: Guid = Guid::new(
    0x6C19_7249,
    0x50BC,
    0x455B,
    [0x89, 0x11, 0x61, 0xA2, 0x13, 0x8A, 0xAF, 0x52],
);

/// `{2FEED7EF-22F4-4656-9008-41FE00A00499}`
pub const AUDIOFORGE_AEC_MFX_APO_CLSID: Guid = Guid::new(
    0x2FEE_D7EF,
    0x22F4,
    0x4656,
    [0x90, 0x08, 0x41, 0xFE, 0x00, 0xA0, 0x04, 0x99],
);

// ---- Standard COM & APO IIDs (Windows SDK `10.0.26100.0`) ----

/// `{00000000-0000-0000-C000-000000000046}`
pub const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
/// `{00000001-0000-0000-C000-000000000046}`
pub const IID_ICLASS_FACTORY: Guid = Guid::new(
    0x0000_0001,
    0x0000,
    0x0000,
    [0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
/// `{FD7F2B29-24D0-4B5C-B177-592C39F9CA10}`
pub const IID_IAUDIO_PROCESSING_OBJECT: Guid = Guid::new(
    0xFD7F_2B29,
    0x24D0,
    0x4B5C,
    [0xB1, 0x77, 0x59, 0x2C, 0x39, 0xF9, 0xCA, 0x10],
);
/// `{9E1D6A6D-DDBC-4E95-A4C7-AD64BA37846C}`
pub const IID_IAUDIO_PROCESSING_OBJECT_RT: Guid = Guid::new(
    0x9E1D_6A6D,
    0xDDBC,
    0x4E95,
    [0xA4, 0xC7, 0xAD, 0x64, 0xBA, 0x37, 0x84, 0x6C],
);
/// `{0E5ED805-ABA6-49C3-8F9A-2B8C889C4FA8}`
pub const IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION: Guid = Guid::new(
    0x0E5E_D805,
    0xABA6,
    0x49C3,
    [0x8F, 0x9A, 0x2B, 0x8C, 0x88, 0x9C, 0x4F, 0xA8],
);
/// `{5FA00F27-ADD6-499A-8A9D-6B98521FA75B}`
pub const IID_IAUDIO_SYSTEM_EFFECTS: Guid = Guid::new(
    0x5FA0_0F27,
    0xADD6,
    0x499A,
    [0x8A, 0x9D, 0x6B, 0x98, 0x52, 0x1F, 0xA7, 0x5B],
);
/// `{BAFE99D2-7436-44CE-9E0E-4D89AFBFFF56}`
pub const IID_IAUDIO_SYSTEM_EFFECTS2: Guid = Guid::new(
    0xBAFE_99D2,
    0x7436,
    0x44CE,
    [0x9E, 0x0E, 0x4D, 0x89, 0xAF, 0xBF, 0xFF, 0x56],
);
/// `{C58B31CD-FC6A-4255-BC1F-AD29BB0A4A17}`
pub const IID_IAUDIO_SYSTEM_EFFECTS3: Guid = Guid::new(
    0xC58B_31CD,
    0xFC6A,
    0x4255,
    [0xBC, 0x1F, 0xAD, 0x29, 0xBB, 0x0A, 0x4A, 0x17],
);
/// `{25385759-3236-4101-A943-25693DFB5D2D}`
pub const IID_IAPO_ACOUSTIC_ECHO_CANCELLATION: Guid = Guid::new(
    0x2538_5759,
    0x3236,
    0x4101,
    [0xA9, 0x43, 0x25, 0x69, 0x3D, 0xFB, 0x5D, 0x2D],
);
/// `{4CEB0AAB-FA19-48ED-A857-87771AE1B768}`
pub const IID_IAPO_AUXILIARY_INPUT_CONFIGURATION: Guid = Guid::new(
    0x4CEB_0AAB,
    0xFA19,
    0x48ED,
    [0xA8, 0x57, 0x87, 0x77, 0x1A, 0xE1, 0xB7, 0x68],
);
/// `{F851809C-C177-49A0-B1B2-B66F017943AB}`
pub const IID_IAPO_AUXILIARY_INPUT_RT: Guid = Guid::new(
    0xF851_809C,
    0xC177,
    0x49A0,
    [0xB1, 0xB2, 0xB6, 0x6F, 0x01, 0x79, 0x43, 0xAB],
);
/// `AUDIO_EFFECT_TYPE_ACOUSTIC_ECHO_CANCELLATION`
/// `{6F64ADBE-8211-11E2-8C70-2C27D7F001FA}` (Windows SDK `10.0.26100.0` `shared/ksmedia.h`).
pub const AUDIO_EFFECT_TYPE_ACOUSTIC_ECHO_CANCELLATION: Guid = Guid::new(
    0x6F64_ADBE,
    0x8211,
    0x11E2,
    [0x8C, 0x70, 0x2C, 0x27, 0xD7, 0xF0, 0x01, 0xFA],
);

/// `AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION`
/// `{6F64ADBF-8211-11E2-8C70-2C27D7F001FA}` (Windows SDK `10.0.26100.0` `shared/ksmedia.h`).
/// Note: `{E07F903F-62FD-4E60-8CDD-DEA7236665B5}` is `KSNODETYPE_NOISE_SUPPRESS`.
pub const AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION: Guid = Guid::new(
    0x6F64_ADBF,
    0x8211,
    0x11E2,
    [0x8C, 0x70, 0x2C, 0x27, 0xD7, 0xF0, 0x01, 0xFA],
);

/// `AUDIO_EFFECT_TYPE_OTHER` `{9B40C97E-3B60-4763-B7A1-0D388D964B4A}`.
/// Note: not defined in Windows SDK `10.0.26100.0` `shared/ksmedia.h`.
pub const AUDIO_EFFECT_TYPE_OTHER: Guid = Guid::new(
    0x9B40_C97E,
    0x3B60,
    0x4763,
    [0xB7, 0xA1, 0x0D, 0x38, 0x8D, 0x96, 0x4B, 0x4A],
);

/// `KSDATAFORMAT_SUBTYPE_IEEE_FLOAT` `{00000003-0000-0010-8000-00AA00389B71}`
pub const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::new(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71],
);

// ---- SDK-verified `#[repr(C)]` ABI structs ----

/// `APOInitBaseStruct` (`um/audioenginebaseapo.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ApoInitBaseStruct {
    pub cb_size: u32,
    pub clsid: Guid,
}

/// `APOInitSystemEffects` (`um/audioenginebaseapo.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApoInitSystemEffects {
    pub apo_init: ApoInitBaseStruct,
    pub p_apo_endpoint_properties: *mut c_void,
    pub p_apo_system_effects_properties: *mut c_void,
    pub p_reserved: *mut c_void,
    pub p_device_collection: *mut c_void,
}

/// `APOInitSystemEffects2` (`um/audioenginebaseapo.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApoInitSystemEffects2 {
    pub apo_init: ApoInitBaseStruct,
    pub p_apo_endpoint_properties: *mut c_void,
    pub p_apo_system_effects_properties: *mut c_void,
    pub p_reserved: *mut c_void,
    pub p_device_collection: *mut c_void,
    pub n_software_io_device_in_collection: u32,
    pub n_software_io_connector_index: u32,
    pub audio_processing_mode: Guid,
    pub initialize_for_discovery_only: i32,
}

/// `APOInitSystemEffects3` (`um/audioengineextensionapo.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApoInitSystemEffects3 {
    pub apo_init: ApoInitBaseStruct,
    pub p_apo_endpoint_properties: *mut c_void,
    pub p_service_provider: *mut c_void,
    pub p_device_collection: *mut c_void,
    pub n_software_io_device_in_collection: u32,
    pub n_software_io_connector_index: u32,
    pub audio_processing_mode: Guid,
    pub initialize_for_discovery_only: i32,
}

/// `UNCOMPRESSEDAUDIOFORMAT` (`um/audiomediatype.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UncompressedAudioFormat {
    pub guid_format_type: Guid,
    pub dw_samples_per_frame: u32,
    pub dw_bytes_per_sample_container: u32,
    pub dw_valid_bits_per_sample: u32,
    pub f_frames_per_second: f32,
    pub dw_channel_mask: u32,
}

/// `APO_CONNECTION_DESCRIPTOR` (`um/audioenginebaseapo.h`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ApoConnectionDescriptor {
    pub buffer_type: u32,
    pub p_buffer: usize,
    pub u32_max_frame_count: u32,
    pub p_format: *mut IAudioMediaType,
    pub u32_signature: u32,
}

/// `APO_CONNECTION_PROPERTY` (`um/AudioAPOTypes.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ApoConnectionProperty {
    pub p_buffer: usize,
    pub u32_valid_frame_count: u32,
    pub u32_buffer_flags: u32,
    pub u32_signature: u32,
}

/// `APO_CONNECTION_PROPERTY_V2` (`um/AudioAPOTypes.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ApoConnectionPropertyV2 {
    pub property: ApoConnectionProperty,
    pub u64_qpc_time: u64,
}

/// `APO_REG_PROPERTIES` (`um/audioenginebaseapo.h`).
#[repr(C)]
pub struct ApoRegProperties {
    pub clsid: Guid,
    pub flags: u32,
    pub sz_friendly_name: [u16; 256],
    pub sz_copyright_info: [u16; 256],
    pub u32_major_version: u32,
    pub u32_minor_version: u32,
    pub u32_min_input_connections: u32,
    pub u32_max_input_connections: u32,
    pub u32_min_output_connections: u32,
    pub u32_max_output_connections: u32,
    pub u32_max_instances: u32,
    pub u32_num_apo_interfaces: u32,
    pub iid_apo_interface_list: [Guid; 1],
}

/// `AUDIO_SYSTEMEFFECT` (`um/audioengineextensionapo.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AudioSystemEffect {
    pub id: Guid,
    pub can_set_state: i32,
    pub state: i32,
}

// ---- SDK-verified COM interface headers & vtables ----

#[repr(C)]
pub struct IUnknown {
    pub lp_vtbl: *const IUnknownVtbl,
}

#[repr(C)]
pub struct IUnknownVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut IUnknown, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut IUnknown) -> u32,
    pub release: unsafe extern "system" fn(*mut IUnknown) -> u32,
}

#[repr(C)]
pub struct IClassFactoryVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub create_instance: unsafe extern "system" fn(
        *mut c_void,
        *mut IUnknown,
        *const Guid,
        *mut *mut c_void,
    ) -> HRESULT,
    pub lock_server: unsafe extern "system" fn(*mut c_void, i32) -> HRESULT,
}

#[repr(C)]
pub struct IAudioMediaType {
    pub lp_vtbl: *const IAudioMediaTypeVtbl,
}

#[repr(C)]
pub struct IAudioMediaTypeVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut IAudioMediaType, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut IAudioMediaType) -> u32,
    pub release: unsafe extern "system" fn(*mut IAudioMediaType) -> u32,
    pub is_compressed_format: unsafe extern "system" fn(*mut IAudioMediaType, *mut i32) -> HRESULT,
    pub is_equal:
        unsafe extern "system" fn(*mut IAudioMediaType, *mut IAudioMediaType, *mut u32) -> HRESULT,
    pub get_audio_format: unsafe extern "system" fn(*mut IAudioMediaType) -> *const c_void,
    pub get_uncompressed_audio_format:
        unsafe extern "system" fn(*mut IAudioMediaType, *mut UncompressedAudioFormat) -> HRESULT,
}

#[repr(C)]
pub struct IAudioProcessingObjectVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub reset: unsafe extern "system" fn(*mut c_void) -> HRESULT,
    pub get_latency: unsafe extern "system" fn(*mut c_void, *mut i64) -> HRESULT,
    pub get_registration_properties:
        unsafe extern "system" fn(*mut c_void, *mut *mut ApoRegProperties) -> HRESULT,
    pub initialize: unsafe extern "system" fn(*mut c_void, u32, *mut u8) -> HRESULT,
    pub is_input_format_supported: unsafe extern "system" fn(
        *mut c_void,
        *mut IAudioMediaType,
        *mut IAudioMediaType,
        *mut *mut IAudioMediaType,
    ) -> HRESULT,
    pub is_output_format_supported: unsafe extern "system" fn(
        *mut c_void,
        *mut IAudioMediaType,
        *mut IAudioMediaType,
        *mut *mut IAudioMediaType,
    ) -> HRESULT,
    pub get_input_channel_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT,
}

#[repr(C)]
pub struct IAudioProcessingObjectRTVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub apo_process: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *mut *mut ApoConnectionProperty,
        u32,
        *mut *mut ApoConnectionProperty,
    ),
    pub calc_input_frames: unsafe extern "system" fn(*mut c_void, u32) -> u32,
    pub calc_output_frames: unsafe extern "system" fn(*mut c_void, u32) -> u32,
}

#[repr(C)]
pub struct IAudioProcessingObjectConfigurationVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub lock_for_process: unsafe extern "system" fn(
        *mut c_void,
        u32,
        *mut *mut ApoConnectionDescriptor,
        u32,
        *mut *mut ApoConnectionDescriptor,
    ) -> HRESULT,
    pub unlock_for_process: unsafe extern "system" fn(*mut c_void) -> HRESULT,
}

#[repr(C)]
pub struct IAudioSystemEffects2Vtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub get_effects_list:
        unsafe extern "system" fn(*mut c_void, *mut *mut Guid, *mut u32, *mut c_void) -> HRESULT,
}

#[repr(C)]
pub struct IAudioSystemEffects3Vtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub get_effects_list:
        unsafe extern "system" fn(*mut c_void, *mut *mut Guid, *mut u32, *mut c_void) -> HRESULT,
    pub get_controllable_system_effects_list: unsafe extern "system" fn(
        *mut c_void,
        *mut *mut AudioSystemEffect,
        *mut u32,
        *mut c_void,
    ) -> HRESULT,
    pub set_audio_system_effect_state: unsafe extern "system" fn(*mut c_void, Guid, i32) -> HRESULT,
}

#[repr(C)]
pub struct IApoAuxiliaryInputConfigurationVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub add_auxiliary_input: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        *mut u8,
        *mut ApoConnectionDescriptor,
    ) -> HRESULT,
    pub remove_auxiliary_input: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT,
    pub is_input_format_supported: unsafe extern "system" fn(
        *mut c_void,
        *mut IAudioMediaType,
        *mut *mut IAudioMediaType,
    ) -> HRESULT,
}

#[repr(C)]
pub struct IApoAuxiliaryInputRTVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HRESULT,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub accept_input: unsafe extern "system" fn(*mut c_void, u32, *const ApoConnectionProperty),
}

// ---- `CoTaskMemAlloc` / `CoTaskMemFree` helpers ----

#[cfg(windows)]
#[link(name = "ole32")]
unsafe extern "system" {
    fn CoTaskMemAlloc(cb: usize) -> *mut c_void;
    fn CoTaskMemFree(pv: *mut c_void);
}

#[inline]
pub(crate) unsafe fn com_task_alloc(bytes: usize) -> *mut c_void {
    #[cfg(windows)]
    {
        CoTaskMemAlloc(bytes)
    }
    #[cfg(not(windows))]
    {
        let total = bytes.saturating_add(size_of::<usize>());
        let layout = match core::alloc::Layout::from_size_align(total, align_of_usize()) {
            Ok(l) => l,
            Err(_) => return null_mut(),
        };
        let raw = std::alloc::alloc(layout);
        if raw.is_null() {
            return null_mut();
        }
        raw.cast::<usize>().write(bytes);
        raw.add(size_of::<usize>()).cast::<c_void>()
    }
}

#[cfg(not(windows))]
#[inline]
const fn align_of_usize() -> usize {
    core::mem::align_of::<usize>()
}

/// Free a buffer previously allocated by [`com_task_alloc`].
///
/// # Safety
/// `ptr` must be null or a pointer returned by [`com_task_alloc`] /
/// `CoTaskMemAlloc` that has not yet been freed.
#[inline]
pub unsafe fn com_task_free(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    #[cfg(windows)]
    {
        CoTaskMemFree(ptr);
    }
    #[cfg(not(windows))]
    {
        let base = ptr.cast::<u8>().sub(size_of::<usize>());
        let bytes = base.cast::<usize>().read();
        let total = bytes.saturating_add(size_of::<usize>());
        if let Ok(layout) = core::alloc::Layout::from_size_align(total, align_of_usize()) {
            std::alloc::dealloc(base, layout);
        }
    }
}

// ---- Interface subobject wrapper ----

#[repr(C)]
struct InterfaceSlot<Vtbl> {
    lp_vtbl: *const Vtbl,
    owner: *mut ApoObject,
}

/// Core capture/control state accessed only by serialized Windows audio engine
/// control and capture calls (never by `AcceptInput`).
struct ApoCore {
    engine: ApoEngine,
    neural_loader: NeuralLoader,
    initialized: bool,
}

/// Aggregatable AudioForge capture / MFX AEC3 COM object.
#[repr(C)]
pub struct ApoObject {
    // Non-delegating inner IUnknown (returned to outer aggregate on CreateInstance).
    inner_unknown: InterfaceSlot<IUnknownVtbl>,
    // Delegating tearoff interface slots (all forward IUnknown to `punk_outer`).
    apo: InterfaceSlot<IAudioProcessingObjectVtbl>,
    apo_rt: InterfaceSlot<IAudioProcessingObjectRTVtbl>,
    apo_config: InterfaceSlot<IAudioProcessingObjectConfigurationVtbl>,
    effects: InterfaceSlot<IUnknownVtbl>,
    effects2: InterfaceSlot<IAudioSystemEffects2Vtbl>,
    effects3: InterfaceSlot<IAudioSystemEffects3Vtbl>,
    aec: InterfaceSlot<IUnknownVtbl>,
    aux_config: InterfaceSlot<IApoAuxiliaryInputConfigurationVtbl>,
    aux_rt: InterfaceSlot<IApoAuxiliaryInputRTVtbl>,

    ref_count: AtomicU32,
    is_aec_mfx: bool,
    /// Lock-free mirrored control state read/written by COM control queries
    /// without ever dereferencing `core.get()` concurrently with `APOProcess`.
    locked: AtomicBool,
    latency_hns: AtomicI64,
    channels: AtomicU32,
    in_max_frames: AtomicU32,
    out_max_frames: AtomicU32,
    is_bypassed: AtomicBool,
    reset_pending: AtomicBool,
    active_slot: AtomicU8,
    /// Non-RT mutex serializing `Initialize`, `LockForProcess`,
    /// `UnlockForProcess`, and unlocked `Reset`. NEVER touched by `APOProcess`
    /// or `AcceptInput`.
    control_lock: Mutex<()>,
    /// Un-AddRef'd outer `IUnknown` (self's `inner_unknown` when non-aggregated).
    punk_outer: *mut IUnknown,
    /// Lock-free auxiliary render reference ring shared between `AcceptInput` and `APOProcess`.
    aux_ring: Arc<AuxRenderRing>,
    /// Serialized capture & configuration state.
    core: UnsafeCell<ApoCore>,
}

impl ApoObject {
    /// Construct a new unaggregated object (caller sets `punk_outer` before exposing).
    pub(crate) fn new(is_aec_mfx: bool, shared_state: Option<Arc<MappedApoState>>) -> Box<Self> {
        let neural_shared = Arc::new(NeuralSharedState::new());
        let aux_ring = Arc::new(AuxRenderRing::default());
        let engine = ApoEngine::new(
            is_aec_mfx,
            Arc::clone(&neural_shared),
            Arc::clone(&aux_ring),
            shared_state,
        );
        let initial_latency = engine.latency_hns();
        let initial_channels = engine.channels();
        let initial_bypassed = engine.is_bypassed();
        let initial_slot = if is_aec_mfx {
            APO_SLOT_MFX as u8
        } else {
            APO_SLOT_EFX as u8
        };
        let neural_loader = NeuralLoader::new(neural_shared);

        let mut boxed = Box::new(Self {
            inner_unknown: InterfaceSlot {
                lp_vtbl: &INNER_UNKNOWN_VTBL,
                owner: null_mut(),
            },
            apo: InterfaceSlot {
                lp_vtbl: &APO_VTBL,
                owner: null_mut(),
            },
            apo_rt: InterfaceSlot {
                lp_vtbl: &APO_RT_VTBL,
                owner: null_mut(),
            },
            apo_config: InterfaceSlot {
                lp_vtbl: &APO_CONFIG_VTBL,
                owner: null_mut(),
            },
            effects: InterfaceSlot {
                lp_vtbl: &EFFECTS_VTBL,
                owner: null_mut(),
            },
            effects2: InterfaceSlot {
                lp_vtbl: &EFFECTS2_VTBL,
                owner: null_mut(),
            },
            effects3: InterfaceSlot {
                lp_vtbl: &EFFECTS3_VTBL,
                owner: null_mut(),
            },
            aec: InterfaceSlot {
                lp_vtbl: &AEC_VTBL,
                owner: null_mut(),
            },
            aux_config: InterfaceSlot {
                lp_vtbl: &AUX_CONFIG_VTBL,
                owner: null_mut(),
            },
            aux_rt: InterfaceSlot {
                lp_vtbl: &AUX_RT_VTBL,
                owner: null_mut(),
            },
            ref_count: AtomicU32::new(1),
            is_aec_mfx,
            locked: AtomicBool::new(false),
            latency_hns: AtomicI64::new(initial_latency),
            channels: AtomicU32::new(initial_channels),
            in_max_frames: AtomicU32::new(0),
            out_max_frames: AtomicU32::new(0),
            is_bypassed: AtomicBool::new(initial_bypassed),
            reset_pending: AtomicBool::new(false),
            active_slot: AtomicU8::new(initial_slot),
            control_lock: Mutex::new(()),
            punk_outer: null_mut(),
            aux_ring,
            core: UnsafeCell::new(ApoCore {
                engine,
                neural_loader,
                initialized: false,
            }),
        });

        let raw: *mut ApoObject = &mut *boxed;
        boxed.inner_unknown.owner = raw;
        boxed.apo.owner = raw;
        boxed.apo_rt.owner = raw;
        boxed.apo_config.owner = raw;
        boxed.effects.owner = raw;
        boxed.effects2.owner = raw;
        boxed.effects3.owner = raw;
        boxed.aec.owner = raw;
        boxed.aux_config.owner = raw;
        boxed.aux_rt.owner = raw;
        boxed.punk_outer = (&mut boxed.inner_unknown as *mut InterfaceSlot<IUnknownVtbl>).cast();
        boxed
    }

    #[inline]
    fn effect_type_ids(&self) -> &'static [Guid] {
        if self.is_aec_mfx {
            &[
                AUDIO_EFFECT_TYPE_ACOUSTIC_ECHO_CANCELLATION,
                AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION,
            ]
        } else {
            &[AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION]
        }
    }

    #[inline]
    fn supports_effect_id(&self, effect_id: Guid) -> bool {
        self.effect_type_ids().contains(&effect_id)
    }

    #[inline]
    fn clsid(&self) -> Guid {
        if self.is_aec_mfx {
            AUDIOFORGE_AEC_MFX_APO_CLSID
        } else {
            AUDIOFORGE_CAPTURE_APO_CLSID
        }
    }
}

/// Helper to create an APO object instance directly with an injected
/// `MappedApoState` (used by unit tests without touching `%ProgramData%`).
#[cfg(test)]
pub(crate) fn create_apo_instance_for_test(
    is_aec_mfx: bool,
    shared_state: Option<Arc<MappedApoState>>,
    punk_outer: *mut IUnknown,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    create_apo_instance_inner(is_aec_mfx, shared_state, punk_outer, riid, ppv)
}

fn create_apo_instance_inner(
    is_aec_mfx: bool,
    shared_state: Option<Arc<MappedApoState>>,
    punk_outer: *mut IUnknown,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    unsafe {
        *ppv = null_mut();
    }
    if riid.is_null() {
        return E_INVALIDARG;
    }
    let iid = unsafe { *riid };

    // Standard COM aggregation rule: outer unknown MUST request IID_IUnknown.
    if !punk_outer.is_null() && iid != IID_IUNKNOWN {
        return CLASS_E_NOAGGREGATION;
    }

    let mut obj = ApoObject::new(is_aec_mfx, shared_state);
    DLL_LOCK_COUNT.fetch_add(1, Ordering::AcqRel);
    if !punk_outer.is_null() {
        obj.punk_outer = punk_outer;
    }
    let raw = Box::into_raw(obj);

    if !punk_outer.is_null() {
        unsafe {
            *ppv = (&mut (*raw).inner_unknown as *mut InterfaceSlot<IUnknownVtbl>).cast();
        }
        return S_OK;
    }

    let hr = unsafe { inner_query_interface_raw(raw, &iid, ppv) };
    unsafe {
        inner_release_raw(raw);
    }
    hr
}

#[inline]
unsafe fn owner_from_slot<Vtbl>(this: *mut c_void) -> *mut ApoObject {
    (*(this.cast::<InterfaceSlot<Vtbl>>())).owner
}

#[inline]
unsafe fn inner_add_ref_raw(obj: *mut ApoObject) -> u32 {
    (*obj).ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

#[inline]
unsafe fn inner_release_raw(obj: *mut ApoObject) -> u32 {
    let prev = (*obj).ref_count.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        drop(Box::from_raw(obj));
        DLL_LOCK_COUNT.fetch_sub(1, Ordering::AcqRel);
        0
    } else {
        prev - 1
    }
}

unsafe fn inner_query_interface_raw(
    obj: *mut ApoObject,
    iid: &Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    *ppv = null_mut();
    let ptr: *mut c_void = if *iid == IID_IUNKNOWN {
        (&mut (*obj).inner_unknown as *mut InterfaceSlot<IUnknownVtbl>).cast()
    } else if *iid == IID_IAUDIO_PROCESSING_OBJECT {
        (&mut (*obj).apo as *mut InterfaceSlot<IAudioProcessingObjectVtbl>).cast()
    } else if *iid == IID_IAUDIO_PROCESSING_OBJECT_RT {
        (&mut (*obj).apo_rt as *mut InterfaceSlot<IAudioProcessingObjectRTVtbl>).cast()
    } else if *iid == IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION {
        (&mut (*obj).apo_config as *mut InterfaceSlot<IAudioProcessingObjectConfigurationVtbl>)
            .cast()
    } else if *iid == IID_IAUDIO_SYSTEM_EFFECTS {
        (&mut (*obj).effects as *mut InterfaceSlot<IUnknownVtbl>).cast()
    } else if *iid == IID_IAUDIO_SYSTEM_EFFECTS2 {
        (&mut (*obj).effects2 as *mut InterfaceSlot<IAudioSystemEffects2Vtbl>).cast()
    } else if *iid == IID_IAUDIO_SYSTEM_EFFECTS3 {
        (&mut (*obj).effects3 as *mut InterfaceSlot<IAudioSystemEffects3Vtbl>).cast()
    } else if (*obj).is_aec_mfx && *iid == IID_IAPO_ACOUSTIC_ECHO_CANCELLATION {
        (&mut (*obj).aec as *mut InterfaceSlot<IUnknownVtbl>).cast()
    } else if (*obj).is_aec_mfx && *iid == IID_IAPO_AUXILIARY_INPUT_CONFIGURATION {
        (&mut (*obj).aux_config as *mut InterfaceSlot<IApoAuxiliaryInputConfigurationVtbl>).cast()
    } else if (*obj).is_aec_mfx && *iid == IID_IAPO_AUXILIARY_INPUT_RT {
        (&mut (*obj).aux_rt as *mut InterfaceSlot<IApoAuxiliaryInputRTVtbl>).cast()
    } else {
        return E_NOINTERFACE;
    };

    if *iid == IID_IUNKNOWN {
        inner_add_ref_raw(obj);
    } else {
        // Delegating tearoffs forward Release() to `punk_outer`, so QI must
        // delegate AddRef() to `punk_outer` as well (when non-aggregated,
        // `punk_outer` points to `inner_unknown`).
        let outer = (*obj).punk_outer;
        ((*(*outer).lp_vtbl).add_ref)(outer);
    }
    *ppv = ptr;
    S_OK
}

// ---- Non-delegating inner IUnknown methods ----

unsafe extern "system" fn inner_qi(
    this: *mut IUnknown,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if ppv.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        if this.is_null() || riid.is_null() {
            return E_INVALIDARG;
        }
        let obj = owner_from_slot::<IUnknownVtbl>(this.cast());
        inner_query_interface_raw(obj, &*riid, ppv)
    })
}

unsafe extern "system" fn inner_add_ref(this: *mut IUnknown) -> u32 {
    catch_abi_panic(1, || {
        if this.is_null() {
            return 0;
        }
        let obj = owner_from_slot::<IUnknownVtbl>(this.cast());
        inner_add_ref_raw(obj)
    })
}

unsafe extern "system" fn inner_release(this: *mut IUnknown) -> u32 {
    catch_abi_panic(0, || {
        if this.is_null() {
            return 0;
        }
        let obj = owner_from_slot::<IUnknownVtbl>(this.cast());
        inner_release_raw(obj)
    })
}

// ---- Delegating IUnknown methods used by every exposed interface ----

unsafe extern "system" fn delegating_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if ppv.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        if this.is_null() || riid.is_null() {
            return E_INVALIDARG;
        }
        let obj = owner_from_slot::<IUnknownVtbl>(this);
        let outer = (*obj).punk_outer;
        ((*(*outer).lp_vtbl).query_interface)(outer, riid, ppv)
    })
}

unsafe extern "system" fn delegating_add_ref(this: *mut c_void) -> u32 {
    catch_abi_panic(1, || {
        if this.is_null() {
            return 0;
        }
        let obj = owner_from_slot::<IUnknownVtbl>(this);
        let outer = (*obj).punk_outer;
        ((*(*outer).lp_vtbl).add_ref)(outer)
    })
}

unsafe extern "system" fn delegating_release(this: *mut c_void) -> u32 {
    catch_abi_panic(0, || {
        if this.is_null() {
            return 0;
        }
        let obj = owner_from_slot::<IUnknownVtbl>(this);
        let outer = (*obj).punk_outer;
        ((*(*outer).lp_vtbl).release)(outer)
    })
}

// ---- Format inspection helper ----

unsafe fn read_uncompressed_format(
    media_type: *mut IAudioMediaType,
) -> Option<UncompressedAudioFormat> {
    if media_type.is_null() {
        return None;
    }
    let mut fmt = UncompressedAudioFormat {
        guid_format_type: Guid::new(0, 0, 0, [0; 8]),
        dw_samples_per_frame: 0,
        dw_bytes_per_sample_container: 0,
        dw_valid_bits_per_sample: 0,
        f_frames_per_second: 0.0,
        dw_channel_mask: 0,
    };
    let hr = ((*(*media_type).lp_vtbl).get_uncompressed_audio_format)(media_type, &mut fmt);
    if hr != S_OK {
        return None;
    }
    Some(fmt)
}

fn is_supported_float_format(fmt: &UncompressedAudioFormat) -> bool {
    fmt.guid_format_type == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        && fmt.dw_bytes_per_sample_container == 4
        && fmt.dw_valid_bits_per_sample == 32
        && (1..=AUDIO_MAX_SUPPORTED_CHANNELS).contains(&fmt.dw_samples_per_frame)
        && fmt.f_frames_per_second.is_finite()
        && (AUDIO_MIN_FRAMERATE..=AUDIO_MAX_FRAMERATE).contains(&fmt.f_frames_per_second)
}

unsafe fn check_format_supported(
    opposite: *mut IAudioMediaType,
    requested: *mut IAudioMediaType,
    supported_out: *mut *mut IAudioMediaType,
) -> HRESULT {
    if requested.is_null() {
        return E_POINTER;
    }
    if !supported_out.is_null() {
        *supported_out = null_mut();
    }
    let Some(req) = read_uncompressed_format(requested) else {
        return APOERR_FORMAT_NOT_SUPPORTED;
    };
    if !is_supported_float_format(&req) {
        return APOERR_FORMAT_NOT_SUPPORTED;
    }
    if let Some(opp) = read_uncompressed_format(opposite) {
        if opp.guid_format_type != req.guid_format_type
            || opp.dw_samples_per_frame != req.dw_samples_per_frame
            || opp.dw_bytes_per_sample_container != req.dw_bytes_per_sample_container
            || (opp.f_frames_per_second - req.f_frames_per_second).abs() > 0.5
        {
            if !supported_out.is_null() && is_supported_float_format(&opp) {
                ((*(*opposite).lp_vtbl).add_ref)(opposite);
                *supported_out = opposite;
                return S_FALSE;
            }
            return APOERR_FORMAT_NOT_SUPPORTED;
        }
    }
    if !supported_out.is_null() {
        ((*(*requested).lp_vtbl).add_ref)(requested);
        *supported_out = requested;
    }
    S_OK
}

// ---- `IAudioProcessingObject` methods ----

unsafe extern "system" fn apo_reset(this: *mut c_void) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        let obj = owner_from_slot::<IAudioProcessingObjectVtbl>(this);
        if (*obj).locked.load(Ordering::Acquire) {
            (*obj).reset_pending.store(true, Ordering::Release);
            return S_OK;
        }
        let _guard = (*obj)
            .control_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if (*obj).locked.load(Ordering::Acquire) {
            (*obj).reset_pending.store(true, Ordering::Release);
            return S_OK;
        }
        let core = &mut *(*obj).core.get();
        core.engine.reset();
        S_OK
    })
}

unsafe extern "system" fn apo_get_latency(this: *mut c_void, p_time: *mut i64) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if p_time.is_null() {
            return E_POINTER;
        }
        let obj = owner_from_slot::<IAudioProcessingObjectVtbl>(this);
        *p_time = (*obj).latency_hns.load(Ordering::Acquire);
        S_OK
    })
}

fn write_wide_fixed(dst: &mut [u16; 256], text: &str) {
    dst.fill(0);
    for (i, ch) in text.encode_utf16().take(255).enumerate() {
        dst[i] = ch;
    }
}

unsafe extern "system" fn apo_get_registration_properties(
    this: *mut c_void,
    pp_reg_props: *mut *mut ApoRegProperties,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if pp_reg_props.is_null() {
            return E_POINTER;
        }
        *pp_reg_props = null_mut();
        let obj = owner_from_slot::<IAudioProcessingObjectVtbl>(this);
        let is_aec_mfx = (*obj).is_aec_mfx;

        let capture_iids: [Guid; 6] = [
            IID_IAUDIO_PROCESSING_OBJECT,
            IID_IAUDIO_PROCESSING_OBJECT_RT,
            IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
            IID_IAUDIO_SYSTEM_EFFECTS,
            IID_IAUDIO_SYSTEM_EFFECTS2,
            IID_IAUDIO_SYSTEM_EFFECTS3,
        ];
        let aec_iids: [Guid; 9] = [
            IID_IAUDIO_PROCESSING_OBJECT,
            IID_IAUDIO_PROCESSING_OBJECT_RT,
            IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
            IID_IAUDIO_SYSTEM_EFFECTS,
            IID_IAUDIO_SYSTEM_EFFECTS2,
            IID_IAUDIO_SYSTEM_EFFECTS3,
            IID_IAPO_ACOUSTIC_ECHO_CANCELLATION,
            IID_IAPO_AUXILIARY_INPUT_CONFIGURATION,
            IID_IAPO_AUXILIARY_INPUT_RT,
        ];
        let iids: &[Guid] = if is_aec_mfx { &aec_iids } else { &capture_iids };

        let extra_guids = iids.len().saturating_sub(1);
        let total_bytes = size_of::<ApoRegProperties>() + extra_guids * size_of::<Guid>();
        let raw = com_task_alloc(total_bytes);
        if raw.is_null() {
            return E_OUTOFMEMORY;
        }
        core::ptr::write_bytes(raw.cast::<u8>(), 0, total_bytes);
        let props = raw.cast::<ApoRegProperties>();
        (*props).clsid = (*obj).clsid();
        (*props).flags = APO_FLAG_DEFAULT_INPLACE;
        let friendly = if is_aec_mfx {
            "AudioForge Capture AEC3 MFX APO"
        } else {
            "AudioForge Capture APO"
        };
        write_wide_fixed(&mut (*props).sz_friendly_name, friendly);
        write_wide_fixed(&mut (*props).sz_copyright_info, "Copyright (c) AudioForge");
        (*props).u32_major_version = APO_VERSION_MAJOR;
        (*props).u32_minor_version = APO_VERSION_MINOR;
        (*props).u32_min_input_connections = 1;
        (*props).u32_max_input_connections = 1;
        (*props).u32_min_output_connections = 1;
        (*props).u32_max_output_connections = 1;
        (*props).u32_max_instances = u32::MAX;
        (*props).u32_num_apo_interfaces = iids.len() as u32;
        let list_ptr = (*props).iid_apo_interface_list.as_mut_ptr();
        for (idx, iid) in iids.iter().enumerate() {
            list_ptr.add(idx).write(*iid);
        }
        *pp_reg_props = props;
        S_OK
    })
}

unsafe fn detect_apo_slot(is_aec_mfx: bool, cb_data_size: u32, pby_data: *mut u8) -> u32 {
    let default_slot = if is_aec_mfx {
        APO_SLOT_MFX
    } else {
        APO_SLOT_EFX
    };
    let size = cb_data_size as usize;
    if pby_data.is_null() || size < size_of::<ApoInitBaseStruct>() {
        return default_slot;
    }
    // SAFETY: Caller verified `pby_data` is non-null and at least `ApoInitBaseStruct` bytes.
    let base = read_unaligned(pby_data.cast::<ApoInitBaseStruct>());
    if (base.cb_size as usize) > size || (base.cb_size as usize) < size_of::<ApoInitBaseStruct>() {
        return default_slot;
    }
    let recognized_size = size >= size_of::<ApoInitSystemEffects>()
        || size >= size_of::<ApoInitSystemEffects3>()
        || size >= size_of::<ApoInitSystemEffects2>();
    if !recognized_size {
        return default_slot;
    }
    if base.clsid == AUDIOFORGE_AEC_MFX_APO_CLSID {
        APO_SLOT_MFX
    } else if base.clsid == AUDIOFORGE_CAPTURE_APO_CLSID {
        APO_SLOT_EFX
    } else {
        default_slot
    }
}

unsafe extern "system" fn apo_initialize(
    this: *mut c_void,
    cb_data_size: u32,
    pby_data: *mut u8,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        let obj = owner_from_slot::<IAudioProcessingObjectVtbl>(this);
        let _guard = (*obj)
            .control_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let core = &mut *(*obj).core.get();
        if core.initialized {
            return APOERR_ALREADY_INITIALIZED;
        }
        let slot = detect_apo_slot((*obj).is_aec_mfx, cb_data_size, pby_data);
        (*obj).active_slot.store(slot as u8, Ordering::Release);
        core.engine.set_active_slot(slot);
        if core.engine.shared_state().is_none() {
            let path = default_state_path();
            if let Ok(mapped) = MappedApoState::open_existing(&path) {
                core.engine.set_shared_state(Some(Arc::new(mapped)));
            }
        }
        // Start ORT/DeepFilter loading immediately; Silero VAD waits until
        // `LockForProcess` supplies the real negotiated stream sample rate.
        core.neural_loader.start(None);
        core.initialized = true;
        S_OK
    })
}

unsafe extern "system" fn apo_is_input_format_supported(
    _this: *mut c_void,
    p_opposite: *mut IAudioMediaType,
    p_requested: *mut IAudioMediaType,
    pp_supported: *mut *mut IAudioMediaType,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        check_format_supported(p_opposite, p_requested, pp_supported)
    })
}

unsafe extern "system" fn apo_is_output_format_supported(
    _this: *mut c_void,
    p_opposite: *mut IAudioMediaType,
    p_requested: *mut IAudioMediaType,
    pp_supported: *mut *mut IAudioMediaType,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        check_format_supported(p_opposite, p_requested, pp_supported)
    })
}

unsafe extern "system" fn apo_get_input_channel_count(
    this: *mut c_void,
    pu32_channel_count: *mut u32,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if pu32_channel_count.is_null() {
            return E_POINTER;
        }
        let obj = owner_from_slot::<IAudioProcessingObjectVtbl>(this);
        *pu32_channel_count = (*obj).channels.load(Ordering::Acquire);
        S_OK
    })
}

// ---- `IAudioProcessingObjectRT` methods (strict zero-alloc, zero-lock) ----

unsafe extern "system" fn apo_rt_process(
    this: *mut c_void,
    num_in: u32,
    pp_in: *mut *mut ApoConnectionProperty,
    num_out: u32,
    pp_out: *mut *mut ApoConnectionProperty,
) {
    let _mxcsr = MxcsrGuard::enter();
    catch_abi_panic((), || {
        if num_in != 1 || num_out != 1 || pp_in.is_null() || pp_out.is_null() {
            return;
        }
        let in_prop = *pp_in;
        let out_prop = *pp_out;
        if in_prop.is_null() || out_prop.is_null() {
            return;
        }
        let obj = owner_from_slot::<IAudioProcessingObjectRTVtbl>(this);
        if !(*obj).locked.load(Ordering::Acquire) {
            return;
        }
        let core = &mut *(*obj).core.get();
        if (*obj).reset_pending.swap(false, Ordering::AcqRel) {
            core.engine.reset();
        }
        core.engine
            .set_host_bypass((*obj).is_bypassed.load(Ordering::Relaxed));

        let capture_qpc = if (*in_prop).u32_signature == APO_CONNECTION_PROPERTY_V2_SIGNATURE {
            let v2 = in_prop.cast::<ApoConnectionPropertyV2>();
            let qpc = (*v2).u64_qpc_time;
            (qpc != 0).then_some(qpc)
        } else {
            None
        };

        let in_max = (*obj).in_max_frames.load(Ordering::Acquire) as usize;
        let out_max = (*obj).out_max_frames.load(Ordering::Acquire) as usize;
        let frames = (*in_prop).u32_valid_frame_count as usize;
        let clamped = frames
            .min(in_max)
            .min(out_max)
            .min(core.engine.max_frames());
        let out_clear_frames = frames.min(out_max);
        let channels = (*obj).channels.load(Ordering::Acquire).max(1) as usize;
        let out_total = out_clear_frames.saturating_mul(channels);
        let clamped_total = clamped.saturating_mul(channels);
        let out_buf_ptr = (*out_prop).p_buffer as *mut f32;
        if out_buf_ptr.is_null() || out_total == 0 {
            (*out_prop).u32_valid_frame_count = clamped as u32;
            (*out_prop).u32_buffer_flags = (*in_prop).u32_buffer_flags;
            return;
        }
        // SAFETY: `out_clear_frames <= out_max`, bounded by the output capacity
        // committed in `LockForProcess`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let out_slice = core::slice::from_raw_parts_mut(out_buf_ptr, out_total);
        let flags = (*in_prop).u32_buffer_flags;
        if flags == BUFFER_SILENT || (*in_prop).p_buffer == 0 {
            if clamped_total > 0 {
                out_slice[..clamped_total].fill(0.0);
                core.engine.process_block_inplace_with_qpc(
                    &mut out_slice[..clamped_total],
                    clamped,
                    capture_qpc,
                );
            }
        } else if flags == BUFFER_VALID {
            if (*in_prop).p_buffer == (*out_prop).p_buffer {
                if clamped_total > 0 {
                    core.engine.process_block_inplace_with_qpc(
                        &mut out_slice[..clamped_total],
                        clamped,
                        capture_qpc,
                    );
                }
            } else if clamped_total > 0 {
                // SAFETY: `clamped <= in_max`, bounded by the input capacity
                // committed in `LockForProcess`.
                // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
                let in_slice =
                    core::slice::from_raw_parts((*in_prop).p_buffer as *const f32, clamped_total);
                core.engine.process_block_with_qpc(
                    in_slice,
                    &mut out_slice[..clamped_total],
                    clamped,
                    capture_qpc,
                );
            }
        } else {
            out_slice.fill(0.0);
            (*out_prop).u32_valid_frame_count = 0;
            (*out_prop).u32_buffer_flags = BUFFER_INVALID;
            return;
        }
        if out_clear_frames > clamped {
            out_slice[clamped_total..out_total].fill(0.0);
        }
        (*obj)
            .latency_hns
            .store(core.engine.latency_hns(), Ordering::Release);
        (*out_prop).u32_valid_frame_count = clamped as u32;
        (*out_prop).u32_buffer_flags = BUFFER_VALID;
    });
}

unsafe extern "system" fn apo_rt_calc_input_frames(
    _this: *mut c_void,
    output_frame_count: u32,
) -> u32 {
    catch_abi_panic(output_frame_count, || output_frame_count)
}

unsafe extern "system" fn apo_rt_calc_output_frames(
    _this: *mut c_void,
    input_frame_count: u32,
) -> u32 {
    catch_abi_panic(input_frame_count, || input_frame_count)
}

// ---- `IAudioProcessingObjectConfiguration` methods ----

unsafe extern "system" fn apo_lock_for_process(
    this: *mut c_void,
    num_in: u32,
    pp_in: *mut *mut ApoConnectionDescriptor,
    num_out: u32,
    pp_out: *mut *mut ApoConnectionDescriptor,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        let obj = owner_from_slot::<IAudioProcessingObjectConfigurationVtbl>(this);
        let _guard = (*obj)
            .control_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if (*obj).locked.load(Ordering::Acquire) {
            return APOERR_APO_LOCKED;
        }
        let core = &mut *(*obj).core.get();
        if num_in != 1 || num_out != 1 || pp_in.is_null() || pp_out.is_null() {
            return APOERR_NUM_CONNECTIONS_INVALID;
        }
        let in_desc = *pp_in;
        let out_desc = *pp_out;
        if in_desc.is_null() || out_desc.is_null() {
            return E_POINTER;
        }
        if (*in_desc).u32_signature != APO_CONNECTION_DESCRIPTOR_SIGNATURE
            || (*out_desc).u32_signature != APO_CONNECTION_DESCRIPTOR_SIGNATURE
        {
            return E_INVALIDARG;
        }
        let Some(in_fmt) = read_uncompressed_format((*in_desc).p_format) else {
            return APOERR_FORMAT_NOT_SUPPORTED;
        };
        if !is_supported_float_format(&in_fmt) {
            return APOERR_FORMAT_NOT_SUPPORTED;
        }
        let Some(out_fmt) = read_uncompressed_format((*out_desc).p_format) else {
            return APOERR_FORMAT_NOT_SUPPORTED;
        };
        if !is_supported_float_format(&out_fmt)
            || out_fmt.dw_samples_per_frame != in_fmt.dw_samples_per_frame
            || (out_fmt.f_frames_per_second - in_fmt.f_frames_per_second).abs() > 0.5
        {
            return APOERR_FORMAT_NOT_SUPPORTED;
        }
        let sample_rate = in_fmt.f_frames_per_second.round() as u32;
        let channels = in_fmt.dw_samples_per_frame;
        let in_max = (*in_desc).u32_max_frame_count;
        let out_max = (*out_desc).u32_max_frame_count;
        if in_max == 0 || out_max == 0 {
            return E_INVALIDARG;
        }
        let max_frames = in_max.min(out_max) as usize;
        core.engine
            .lock_for_process(sample_rate, channels, max_frames);
        core.neural_loader.start(Some(sample_rate));
        (*obj).in_max_frames.store(in_max, Ordering::Release);
        (*obj).out_max_frames.store(out_max, Ordering::Release);
        (*obj).channels.store(channels, Ordering::Release);
        (*obj)
            .latency_hns
            .store(core.engine.latency_hns(), Ordering::Release);
        (*obj)
            .active_slot
            .store(core.engine.active_slot() as u8, Ordering::Release);
        (*obj).reset_pending.store(false, Ordering::Release);
        (*obj).locked.store(true, Ordering::Release);
        S_OK
    })
}

unsafe extern "system" fn apo_unlock_for_process(this: *mut c_void) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        let obj = owner_from_slot::<IAudioProcessingObjectConfigurationVtbl>(this);
        let _guard = (*obj)
            .control_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !(*obj).locked.load(Ordering::Acquire) {
            return APOERR_ALREADY_UNLOCKED;
        }
        let core = &mut *(*obj).core.get();
        core.engine.unlock_for_process();
        (*obj)
            .latency_hns
            .store(core.engine.latency_hns(), Ordering::Release);
        (*obj).in_max_frames.store(0, Ordering::Release);
        (*obj).out_max_frames.store(0, Ordering::Release);
        (*obj).reset_pending.store(false, Ordering::Release);
        (*obj).locked.store(false, Ordering::Release);
        S_OK
    })
}

// ---- `IAudioSystemEffects2` / `IAudioSystemEffects3` methods ----

unsafe extern "system" fn effects2_get_effects_list(
    this: *mut c_void,
    pp_effects_ids: *mut *mut Guid,
    pc_effects: *mut u32,
    _event: *mut c_void,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if pp_effects_ids.is_null() || pc_effects.is_null() {
            return E_POINTER;
        }
        *pp_effects_ids = null_mut();
        *pc_effects = 0;
        let obj = owner_from_slot::<IAudioSystemEffects2Vtbl>(this);
        let ids = (*obj).effect_type_ids();
        let bytes = core::mem::size_of_val(ids);
        let raw = com_task_alloc(bytes);
        if raw.is_null() {
            return E_OUTOFMEMORY;
        }
        let dst = raw.cast::<Guid>();
        for (i, id) in ids.iter().enumerate() {
            dst.add(i).write(*id);
        }
        *pp_effects_ids = dst;
        *pc_effects = ids.len() as u32;
        S_OK
    })
}

unsafe extern "system" fn effects3_get_effects_list(
    this: *mut c_void,
    pp_effects_ids: *mut *mut Guid,
    pc_effects: *mut u32,
    event: *mut c_void,
) -> HRESULT {
    effects2_get_effects_list(this, pp_effects_ids, pc_effects, event)
}

unsafe extern "system" fn effects3_get_controllable_list(
    this: *mut c_void,
    effects: *mut *mut AudioSystemEffect,
    num_effects: *mut u32,
    _event: *mut c_void,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if effects.is_null() || num_effects.is_null() {
            return E_POINTER;
        }
        *effects = null_mut();
        *num_effects = 0;
        let obj = owner_from_slot::<IAudioSystemEffects3Vtbl>(this);
        let ids = (*obj).effect_type_ids();
        let bytes = ids.len() * size_of::<AudioSystemEffect>();
        let raw = com_task_alloc(bytes);
        if raw.is_null() {
            return E_OUTOFMEMORY;
        }
        let state = if (*obj).is_bypassed.load(Ordering::Acquire) {
            AUDIO_SYSTEMEFFECT_STATE_OFF
        } else {
            AUDIO_SYSTEMEFFECT_STATE_ON
        };
        let dst = raw.cast::<AudioSystemEffect>();
        for (i, id) in ids.iter().enumerate() {
            dst.add(i).write(AudioSystemEffect {
                id: *id,
                can_set_state: 1,
                state,
            });
        }
        *effects = dst;
        *num_effects = ids.len() as u32;
        S_OK
    })
}

unsafe extern "system" fn effects3_set_effect_state(
    this: *mut c_void,
    effect_id: Guid,
    state: i32,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        let obj = owner_from_slot::<IAudioSystemEffects3Vtbl>(this);
        if !(*obj).supports_effect_id(effect_id) {
            return E_INVALIDARG;
        }
        (*obj)
            .is_bypassed
            .store(state == AUDIO_SYSTEMEFFECT_STATE_OFF, Ordering::Release);
        S_OK
    })
}

// ---- `IApoAuxiliaryInputConfiguration` / `IApoAuxiliaryInputRT` (MFX AEC3 only) ----

unsafe extern "system" fn aux_add_input(
    this: *mut c_void,
    dw_input_id: u32,
    _cb_data_size: u32,
    _pby_data: *mut u8,
    p_input_connection: *mut ApoConnectionDescriptor,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if p_input_connection.is_null() {
            return E_POINTER;
        }
        if (*p_input_connection).u32_signature != APO_CONNECTION_DESCRIPTOR_SIGNATURE {
            return E_INVALIDARG;
        }
        let Some(fmt) = read_uncompressed_format((*p_input_connection).p_format) else {
            return APOERR_FORMAT_NOT_SUPPORTED;
        };
        if !is_supported_float_format(&fmt) {
            return APOERR_FORMAT_NOT_SUPPORTED;
        }
        let obj = owner_from_slot::<IApoAuxiliaryInputConfigurationVtbl>(this);
        (*obj).aux_ring.configure(
            dw_input_id,
            fmt.f_frames_per_second.round() as u32,
            fmt.dw_samples_per_frame,
        );
        S_OK
    })
}

unsafe extern "system" fn aux_remove_input(this: *mut c_void, dw_input_id: u32) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        let obj = owner_from_slot::<IApoAuxiliaryInputConfigurationVtbl>(this);
        if (*obj).aux_ring.input_id() != dw_input_id {
            return APOERR_INVALID_INPUTID;
        }
        (*obj).aux_ring.deactivate(dw_input_id);
        S_OK
    })
}

unsafe extern "system" fn aux_is_input_format_supported(
    _this: *mut c_void,
    p_requested: *mut IAudioMediaType,
    pp_supported: *mut *mut IAudioMediaType,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        check_format_supported(null_mut(), p_requested, pp_supported)
    })
}

unsafe extern "system" fn aux_rt_accept_input(
    this: *mut c_void,
    dw_input_id: u32,
    p_input_connection: *const ApoConnectionProperty,
) {
    let _mxcsr = MxcsrGuard::enter();
    catch_abi_panic((), || {
        if p_input_connection.is_null() {
            return;
        }
        let prop = *p_input_connection;
        if prop.u32_buffer_flags != BUFFER_VALID && prop.u32_buffer_flags != BUFFER_SILENT {
            return;
        }
        let qpc_time = if prop.u32_signature == APO_CONNECTION_PROPERTY_V2_SIGNATURE {
            let v2 = p_input_connection.cast::<ApoConnectionPropertyV2>();
            Some((*v2).u64_qpc_time)
        } else {
            None
        };
        let obj = owner_from_slot::<IApoAuxiliaryInputRTVtbl>(this);
        let frames = prop.u32_valid_frame_count as usize;
        if prop.u32_buffer_flags == BUFFER_SILENT || prop.p_buffer == 0 {
            (*obj)
                .aux_ring
                .push_interleaved(dw_input_id, &[], frames, true, qpc_time);
        } else {
            let channels = (*obj).aux_ring.channels() as usize;
            let total_samples = frames.saturating_mul(channels);
            if total_samples == 0 {
                return;
            }
            let slice = core::slice::from_raw_parts(prop.p_buffer as *const f32, total_samples);
            (*obj)
                .aux_ring
                .push_interleaved(dw_input_id, slice, frames, false, qpc_time);
        }
    });
}

// ---- Static vtables ----

static INNER_UNKNOWN_VTBL: IUnknownVtbl = IUnknownVtbl {
    query_interface: inner_qi,
    add_ref: inner_add_ref,
    release: inner_release,
};

static APO_VTBL: IAudioProcessingObjectVtbl = IAudioProcessingObjectVtbl {
    query_interface: delegating_qi,
    add_ref: delegating_add_ref,
    release: delegating_release,
    reset: apo_reset,
    get_latency: apo_get_latency,
    get_registration_properties: apo_get_registration_properties,
    initialize: apo_initialize,
    is_input_format_supported: apo_is_input_format_supported,
    is_output_format_supported: apo_is_output_format_supported,
    get_input_channel_count: apo_get_input_channel_count,
};

static APO_RT_VTBL: IAudioProcessingObjectRTVtbl = IAudioProcessingObjectRTVtbl {
    query_interface: delegating_qi,
    add_ref: delegating_add_ref,
    release: delegating_release,
    apo_process: apo_rt_process,
    calc_input_frames: apo_rt_calc_input_frames,
    calc_output_frames: apo_rt_calc_output_frames,
};

static APO_CONFIG_VTBL: IAudioProcessingObjectConfigurationVtbl =
    IAudioProcessingObjectConfigurationVtbl {
        query_interface: delegating_qi,
        add_ref: delegating_add_ref,
        release: delegating_release,
        lock_for_process: apo_lock_for_process,
        unlock_for_process: apo_unlock_for_process,
    };

static EFFECTS_VTBL: IUnknownVtbl = IUnknownVtbl {
    query_interface: delegating_qi_unknown,
    add_ref: delegating_add_ref_unknown,
    release: delegating_release_unknown,
};

static EFFECTS2_VTBL: IAudioSystemEffects2Vtbl = IAudioSystemEffects2Vtbl {
    query_interface: delegating_qi,
    add_ref: delegating_add_ref,
    release: delegating_release,
    get_effects_list: effects2_get_effects_list,
};

static EFFECTS3_VTBL: IAudioSystemEffects3Vtbl = IAudioSystemEffects3Vtbl {
    query_interface: delegating_qi,
    add_ref: delegating_add_ref,
    release: delegating_release,
    get_effects_list: effects3_get_effects_list,
    get_controllable_system_effects_list: effects3_get_controllable_list,
    set_audio_system_effect_state: effects3_set_effect_state,
};

static AEC_VTBL: IUnknownVtbl = IUnknownVtbl {
    query_interface: delegating_qi_unknown,
    add_ref: delegating_add_ref_unknown,
    release: delegating_release_unknown,
};

static AUX_CONFIG_VTBL: IApoAuxiliaryInputConfigurationVtbl = IApoAuxiliaryInputConfigurationVtbl {
    query_interface: delegating_qi,
    add_ref: delegating_add_ref,
    release: delegating_release,
    add_auxiliary_input: aux_add_input,
    remove_auxiliary_input: aux_remove_input,
    is_input_format_supported: aux_is_input_format_supported,
};

static AUX_RT_VTBL: IApoAuxiliaryInputRTVtbl = IApoAuxiliaryInputRTVtbl {
    query_interface: delegating_qi,
    add_ref: delegating_add_ref,
    release: delegating_release,
    accept_input: aux_rt_accept_input,
};

unsafe extern "system" fn delegating_qi_unknown(
    this: *mut IUnknown,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    delegating_qi(this.cast(), riid, ppv)
}

unsafe extern "system" fn delegating_add_ref_unknown(this: *mut IUnknown) -> u32 {
    delegating_add_ref(this.cast())
}

unsafe extern "system" fn delegating_release_unknown(this: *mut IUnknown) -> u32 {
    delegating_release(this.cast())
}

// ---- `IClassFactory` implementation ----

#[repr(C)]
struct ClassFactoryObject {
    lp_vtbl: *const IClassFactoryVtbl,
    ref_count: AtomicU32,
    is_aec_mfx: bool,
}

static CLASS_FACTORY_VTBL: IClassFactoryVtbl = IClassFactoryVtbl {
    query_interface: cf_qi,
    add_ref: cf_add_ref,
    release: cf_release,
    create_instance: cf_create_instance,
    lock_server: cf_lock_server,
};

/// Create and return an `IClassFactory` for either capture or MFX AEC3 CLSID.
///
/// # Safety
/// `riid` must be valid if non-null; `ppv` must be writable if non-null.
pub unsafe fn create_class_factory(
    is_aec_mfx: bool,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() {
        return E_POINTER;
    }
    *ppv = null_mut();
    if riid.is_null() {
        return E_INVALIDARG;
    }
    let iid = *riid;
    if iid != IID_IUNKNOWN && iid != IID_ICLASS_FACTORY {
        return E_NOINTERFACE;
    }
    let factory = Box::new(ClassFactoryObject {
        lp_vtbl: &CLASS_FACTORY_VTBL,
        ref_count: AtomicU32::new(1),
        is_aec_mfx,
    });
    DLL_LOCK_COUNT.fetch_add(1, Ordering::AcqRel);
    *ppv = Box::into_raw(factory).cast();
    S_OK
}

unsafe extern "system" fn cf_qi(
    this: *mut c_void,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if ppv.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        if this.is_null() || riid.is_null() {
            return E_INVALIDARG;
        }
        let iid = *riid;
        if iid == IID_IUNKNOWN || iid == IID_ICLASS_FACTORY {
            cf_add_ref(this);
            *ppv = this;
            S_OK
        } else {
            E_NOINTERFACE
        }
    })
}

unsafe extern "system" fn cf_add_ref(this: *mut c_void) -> u32 {
    catch_abi_panic(1, || {
        let cf = &*(this.cast::<ClassFactoryObject>());
        cf.ref_count.fetch_add(1, Ordering::Relaxed) + 1
    })
}

unsafe extern "system" fn cf_release(this: *mut c_void) -> u32 {
    catch_abi_panic(0, || {
        let raw = this.cast::<ClassFactoryObject>();
        let prev = (*raw).ref_count.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            drop(Box::from_raw(raw));
            DLL_LOCK_COUNT.fetch_sub(1, Ordering::AcqRel);
            0
        } else {
            prev - 1
        }
    })
}

unsafe extern "system" fn cf_create_instance(
    this: *mut c_void,
    punk_outer: *mut IUnknown,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if this.is_null() {
            return E_INVALIDARG;
        }
        let cf = &*(this.cast::<ClassFactoryObject>());
        create_apo_instance_inner(cf.is_aec_mfx, None, punk_outer, riid, ppv)
    })
}

unsafe extern "system" fn cf_lock_server(_this: *mut c_void, f_lock: i32) -> HRESULT {
    catch_abi_panic(E_FAIL, || {
        if f_lock != 0 {
            DLL_LOCK_COUNT.fetch_add(1, Ordering::AcqRel);
        } else {
            DLL_LOCK_COUNT.fetch_sub(1, Ordering::AcqRel);
        }
        S_OK
    })
}

// Sanity check: confirm `IApoAcousticEchoCancellation` and `IAudioSystemEffects`
// have identical vtable slot counts (IUnknown = 3 pointers).
const _: () = {
    assert!(size_of::<IUnknownVtbl>() == 3 * size_of::<usize>());
    assert!(size_of::<IAudioProcessingObjectVtbl>() == 10 * size_of::<usize>());
    assert!(size_of::<IAudioProcessingObjectRTVtbl>() == 6 * size_of::<usize>());
    assert!(size_of::<IAudioProcessingObjectConfigurationVtbl>() == 5 * size_of::<usize>());
    assert!(size_of::<IAudioSystemEffects2Vtbl>() == 4 * size_of::<usize>());
    assert!(size_of::<IAudioSystemEffects3Vtbl>() == 6 * size_of::<usize>());
    assert!(size_of::<IApoAuxiliaryInputConfigurationVtbl>() == 6 * size_of::<usize>());
    assert!(size_of::<IApoAuxiliaryInputRTVtbl>() == 4 * size_of::<usize>());
};

// Keep `null` used across cfg variations without warnings.
#[allow(dead_code)]
const _UNUSED_NULL_CHECK: *const c_void = core::ptr::null();

#[cfg(test)]
mod remediation_tests {
    use super::*;

    #[repr(C)]
    struct TrackingOuterUnknown {
        lp_vtbl: *const IUnknownVtbl,
        ref_count: AtomicU32,
        destroyed: AtomicBool,
    }

    static TRACKING_OUTER_VTBL: IUnknownVtbl = IUnknownVtbl {
        query_interface: tracking_outer_qi,
        add_ref: tracking_outer_add_ref,
        release: tracking_outer_release,
    };

    unsafe extern "system" fn tracking_outer_qi(
        _this: *mut IUnknown,
        _riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if !ppv.is_null() {
            *ppv = null_mut();
        }
        E_NOINTERFACE
    }

    unsafe extern "system" fn tracking_outer_add_ref(this: *mut IUnknown) -> u32 {
        let outer = &*(this.cast::<TrackingOuterUnknown>());
        outer.ref_count.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn tracking_outer_release(this: *mut IUnknown) -> u32 {
        let outer = &*(this.cast::<TrackingOuterUnknown>());
        let prev = outer.ref_count.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            outer.destroyed.store(true, Ordering::Release);
        }
        prev - 1
    }

    #[repr(C)]
    struct MockFmt {
        lp_vtbl: *const IAudioMediaTypeVtbl,
        format: UncompressedAudioFormat,
    }

    static MOCK_FMT_VTBL: IAudioMediaTypeVtbl = IAudioMediaTypeVtbl {
        query_interface: mock_fmt_qi,
        add_ref: mock_fmt_add_ref,
        release: mock_fmt_release,
        is_compressed_format: mock_fmt_compressed,
        is_equal: mock_fmt_equal,
        get_audio_format: mock_fmt_audio_format,
        get_uncompressed_audio_format: mock_fmt_uncompressed,
    };

    unsafe extern "system" fn mock_fmt_qi(
        _this: *mut IAudioMediaType,
        _riid: *const Guid,
        ppv: *mut *mut c_void,
    ) -> HRESULT {
        if !ppv.is_null() {
            *ppv = null_mut();
        }
        E_NOINTERFACE
    }
    unsafe extern "system" fn mock_fmt_add_ref(_this: *mut IAudioMediaType) -> u32 {
        2
    }
    unsafe extern "system" fn mock_fmt_release(_this: *mut IAudioMediaType) -> u32 {
        1
    }
    unsafe extern "system" fn mock_fmt_compressed(
        _this: *mut IAudioMediaType,
        pf: *mut i32,
    ) -> HRESULT {
        *pf = 0;
        S_OK
    }
    unsafe extern "system" fn mock_fmt_equal(
        _this: *mut IAudioMediaType,
        _other: *mut IAudioMediaType,
        flags: *mut u32,
    ) -> HRESULT {
        *flags = 0;
        S_OK
    }
    unsafe extern "system" fn mock_fmt_audio_format(_this: *mut IAudioMediaType) -> *const c_void {
        core::ptr::null()
    }
    unsafe extern "system" fn mock_fmt_uncompressed(
        this: *mut IAudioMediaType,
        out: *mut UncompressedAudioFormat,
    ) -> HRESULT {
        *out = (*(this.cast::<MockFmt>())).format;
        S_OK
    }

    #[test]
    fn com_aggregation_qi_delegates_addref_to_outer() {
        let _guard = crate::tests::COM_LOCK_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut outer = TrackingOuterUnknown {
            lp_vtbl: &TRACKING_OUTER_VTBL,
            ref_count: AtomicU32::new(1),
            destroyed: AtomicBool::new(false),
        };
        let outer_ptr = (&mut outer as *mut TrackingOuterUnknown).cast::<IUnknown>();

        let mut inner_ptr: *mut c_void = null_mut();
        let hr =
            create_apo_instance_for_test(false, None, outer_ptr, &IID_IUNKNOWN, &mut inner_ptr);
        assert_eq!(hr, S_OK);
        assert!(!inner_ptr.is_null());

        let inner_unk = inner_ptr.cast::<IUnknown>();
        let owner = unsafe { owner_from_slot::<IUnknownVtbl>(inner_ptr) };
        assert_eq!(outer.ref_count.load(Ordering::Acquire), 1);
        assert_eq!(unsafe { (*owner).ref_count.load(Ordering::Acquire) }, 1);

        // QI for delegating tearoff MUST increment outer refcount and keep inner at 1.
        let mut apo_ptr: *mut c_void = null_mut();
        let hr_qi = unsafe {
            ((*(*inner_unk).lp_vtbl).query_interface)(
                inner_unk,
                &IID_IAUDIO_PROCESSING_OBJECT,
                &mut apo_ptr,
            )
        };
        assert_eq!(hr_qi, S_OK);
        assert!(!apo_ptr.is_null());
        assert_eq!(outer.ref_count.load(Ordering::Acquire), 2);
        assert_eq!(unsafe { (*owner).ref_count.load(Ordering::Acquire) }, 1);

        // Releasing pApo decrements outer back to 1 without destroying outer or inner.
        let apo_vtbl = unsafe { &*(*apo_ptr.cast::<*const IAudioProcessingObjectVtbl>()) };
        let outer_after = unsafe { (apo_vtbl.release)(apo_ptr) };
        assert_eq!(outer_after, 1);
        assert_eq!(outer.ref_count.load(Ordering::Acquire), 1);
        assert!(!outer.destroyed.load(Ordering::Acquire));
        assert_eq!(unsafe { (*owner).ref_count.load(Ordering::Acquire) }, 1);

        // Releasing inner destroys inner (0) while leaving outer untouched at 1.
        let inner_after = unsafe { ((*(*inner_unk).lp_vtbl).release)(inner_unk) };
        assert_eq!(inner_after, 0);
        assert_eq!(outer.ref_count.load(Ordering::Acquire), 1);
        assert!(!outer.destroyed.load(Ordering::Acquire));
    }

    #[test]
    fn apo_process_clamps_valid_frame_count_and_zero_fills_tail() {
        let _guard = crate::tests::COM_LOCK_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut unk_ptr: *mut c_void = null_mut();
        assert_eq!(
            create_apo_instance_for_test(false, None, null_mut(), &IID_IUNKNOWN, &mut unk_ptr),
            S_OK
        );
        let unk = unk_ptr.cast::<IUnknown>();
        let mut cfg_ptr: *mut c_void = null_mut();
        let mut rt_ptr: *mut c_void = null_mut();
        let mut apo_ptr: *mut c_void = null_mut();
        unsafe {
            assert_eq!(
                ((*(*unk).lp_vtbl).query_interface)(
                    unk,
                    &IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
                    &mut cfg_ptr
                ),
                S_OK
            );
            assert_eq!(
                ((*(*unk).lp_vtbl).query_interface)(
                    unk,
                    &IID_IAUDIO_PROCESSING_OBJECT_RT,
                    &mut rt_ptr
                ),
                S_OK
            );
            assert_eq!(
                ((*(*unk).lp_vtbl).query_interface)(
                    unk,
                    &IID_IAUDIO_PROCESSING_OBJECT,
                    &mut apo_ptr
                ),
                S_OK
            );
        }

        let mut fmt = MockFmt {
            lp_vtbl: &MOCK_FMT_VTBL,
            format: UncompressedAudioFormat {
                guid_format_type: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
                dw_samples_per_frame: 2,
                dw_bytes_per_sample_container: 4,
                dw_valid_bits_per_sample: 32,
                f_frames_per_second: 48_000.0,
                dw_channel_mask: 0x3,
            },
        };
        let fmt_ptr = (&mut fmt as *mut MockFmt).cast::<IAudioMediaType>();

        let max_frames = 128_u32;
        let requested_frames = 256_u32;
        let channels = 2_usize;
        let mut in_buf = vec![0.25_f32; requested_frames as usize * channels];
        let mut out_buf = vec![9.0_f32; requested_frames as usize * channels];

        let mut in_desc = ApoConnectionDescriptor {
            buffer_type: 0,
            p_buffer: in_buf.as_mut_ptr() as usize,
            u32_max_frame_count: max_frames,
            p_format: fmt_ptr,
            u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
        };
        let mut out_desc = ApoConnectionDescriptor {
            buffer_type: 0,
            p_buffer: out_buf.as_mut_ptr() as usize,
            u32_max_frame_count: max_frames,
            p_format: fmt_ptr,
            u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
        };
        let mut in_descs = [&mut in_desc as *mut ApoConnectionDescriptor];
        let mut out_descs = [&mut out_desc as *mut ApoConnectionDescriptor];

        let cfg_vtbl =
            unsafe { &*(*cfg_ptr.cast::<*const IAudioProcessingObjectConfigurationVtbl>()) };
        let rt_vtbl = unsafe { &*(*rt_ptr.cast::<*const IAudioProcessingObjectRTVtbl>()) };
        let apo_vtbl = unsafe { &*(*apo_ptr.cast::<*const IAudioProcessingObjectVtbl>()) };

        assert_eq!(
            unsafe {
                (cfg_vtbl.lock_for_process)(
                    cfg_ptr,
                    1,
                    in_descs.as_mut_ptr(),
                    1,
                    out_descs.as_mut_ptr(),
                )
            },
            S_OK
        );

        // Calling Reset while locked sets atomic `reset_pending` without blocking.
        let owner = unsafe { owner_from_slot::<IAudioProcessingObjectVtbl>(apo_ptr) };
        assert_eq!(unsafe { (apo_vtbl.reset)(apo_ptr) }, S_OK);
        assert!(unsafe { (*owner).reset_pending.load(Ordering::Acquire) });

        let mut in_prop = ApoConnectionProperty {
            p_buffer: in_buf.as_mut_ptr() as usize,
            u32_valid_frame_count: requested_frames,
            u32_buffer_flags: BUFFER_VALID,
            u32_signature: APO_CONNECTION_PROPERTY_SIGNATURE,
        };
        let mut out_prop = ApoConnectionProperty {
            p_buffer: out_buf.as_mut_ptr() as usize,
            u32_valid_frame_count: 0,
            u32_buffer_flags: BUFFER_INVALID,
            u32_signature: APO_CONNECTION_PROPERTY_SIGNATURE,
        };
        let mut in_props = [&mut in_prop as *mut ApoConnectionProperty];
        let mut out_props = [&mut out_prop as *mut ApoConnectionProperty];

        unsafe {
            (rt_vtbl.apo_process)(rt_ptr, 1, in_props.as_mut_ptr(), 1, out_props.as_mut_ptr());
        }

        // `reset_pending` consumed by `apo_rt_process`, output clamped to `out_max`,
        // and memory past `out_max` is never written out-of-bounds.
        assert!(!unsafe { (*owner).reset_pending.load(Ordering::Acquire) });
        assert_eq!(out_prop.u32_valid_frame_count, max_frames);
        assert_eq!(out_prop.u32_buffer_flags, BUFFER_VALID);
        let beyond_out_max = &out_buf[max_frames as usize * channels..];
        assert!(beyond_out_max.iter().all(|&s| s == 9.0));

        // Channel count & latency queries read atomics cleanly.
        let mut ch_count = 0_u32;
        assert_eq!(
            unsafe { (apo_vtbl.get_input_channel_count)(apo_ptr, &mut ch_count) },
            S_OK
        );
        assert_eq!(ch_count, 2);
        let mut latency = -1_i64;
        assert_eq!(
            unsafe { (apo_vtbl.get_latency)(apo_ptr, &mut latency) },
            S_OK
        );
        assert!(latency >= 0);

        unsafe {
            assert_eq!((cfg_vtbl.unlock_for_process)(cfg_ptr), S_OK);
            (apo_vtbl.release)(apo_ptr);
            (rt_vtbl.release)(rt_ptr);
            (cfg_vtbl.release)(cfg_ptr);
            ((*(*unk).lp_vtbl).release)(unk);
        }
    }

    #[test]
    fn effects_lists_return_sdk_effect_type_guids_and_detect_slot() {
        let _guard = crate::tests::COM_LOCK_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Capture APO returns AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION (not CLSID).
        let mut std_unk: *mut c_void = null_mut();
        assert_eq!(
            create_apo_instance_for_test(false, None, null_mut(), &IID_IUNKNOWN, &mut std_unk),
            S_OK
        );
        let u = std_unk.cast::<IUnknown>();
        let mut fx3_ptr: *mut c_void = null_mut();
        assert_eq!(
            unsafe {
                ((*(*u).lp_vtbl).query_interface)(u, &IID_IAUDIO_SYSTEM_EFFECTS3, &mut fx3_ptr)
            },
            S_OK
        );
        let fx3 = unsafe { &*(*fx3_ptr.cast::<*const IAudioSystemEffects3Vtbl>()) };

        let mut ids: *mut Guid = null_mut();
        let mut count = 0_u32;
        assert_eq!(
            unsafe { (fx3.get_effects_list)(fx3_ptr, &mut ids, &mut count, null_mut()) },
            S_OK
        );
        assert_eq!(count, 1);
        assert_eq!(unsafe { *ids }, AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION);
        assert_ne!(unsafe { *ids }, AUDIOFORGE_CAPTURE_APO_CLSID);
        unsafe { com_task_free(ids.cast()) };

        // Reject CLSID in SetAudioSystemEffectState; accept real effect GUID.
        assert_eq!(
            unsafe {
                (fx3.set_audio_system_effect_state)(
                    fx3_ptr,
                    AUDIOFORGE_CAPTURE_APO_CLSID,
                    AUDIO_SYSTEMEFFECT_STATE_OFF,
                )
            },
            E_INVALIDARG
        );
        assert_eq!(
            unsafe {
                (fx3.set_audio_system_effect_state)(
                    fx3_ptr,
                    AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION,
                    AUDIO_SYSTEMEFFECT_STATE_OFF,
                )
            },
            S_OK
        );

        let mut ctrl: *mut AudioSystemEffect = null_mut();
        let mut ctrl_count = 0_u32;
        assert_eq!(
            unsafe {
                (fx3.get_controllable_system_effects_list)(
                    fx3_ptr,
                    &mut ctrl,
                    &mut ctrl_count,
                    null_mut(),
                )
            },
            S_OK
        );
        assert_eq!(ctrl_count, 1);
        unsafe {
            assert_eq!((*ctrl).id, AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION);
            assert_eq!((*ctrl).state, AUDIO_SYSTEMEFFECT_STATE_OFF);
            com_task_free(ctrl.cast());
            (fx3.release)(fx3_ptr);
            ((*(*u).lp_vtbl).release)(u);
        }

        // MFX AEC3 APO returns AEC + NS GUIDs.
        let mut mfx_unk: *mut c_void = null_mut();
        assert_eq!(
            create_apo_instance_for_test(true, None, null_mut(), &IID_IUNKNOWN, &mut mfx_unk),
            S_OK
        );
        let mu = mfx_unk.cast::<IUnknown>();
        let mut mfx_fx2_ptr: *mut c_void = null_mut();
        assert_eq!(
            unsafe {
                ((*(*mu).lp_vtbl).query_interface)(
                    mu,
                    &IID_IAUDIO_SYSTEM_EFFECTS2,
                    &mut mfx_fx2_ptr,
                )
            },
            S_OK
        );
        let mfx_fx2 = unsafe { &*(*mfx_fx2_ptr.cast::<*const IAudioSystemEffects2Vtbl>()) };
        let mut mfx_ids: *mut Guid = null_mut();
        let mut mfx_count = 0_u32;
        assert_eq!(
            unsafe {
                (mfx_fx2.get_effects_list)(mfx_fx2_ptr, &mut mfx_ids, &mut mfx_count, null_mut())
            },
            S_OK
        );
        assert_eq!(mfx_count, 2);
        unsafe {
            assert_eq!(
                *mfx_ids.add(0),
                AUDIO_EFFECT_TYPE_ACOUSTIC_ECHO_CANCELLATION
            );
            assert_eq!(*mfx_ids.add(1), AUDIO_EFFECT_TYPE_NOISE_SUPPRESSION);
            com_task_free(mfx_ids.cast());
            (mfx_fx2.release)(mfx_fx2_ptr);
            ((*(*mu).lp_vtbl).release)(mu);
        }

        // Slot detection from APOInitSystemEffects2/3 structs.
        let mut init_mfx = ApoInitSystemEffects3 {
            apo_init: ApoInitBaseStruct {
                cb_size: size_of::<ApoInitSystemEffects3>() as u32,
                clsid: AUDIOFORGE_AEC_MFX_APO_CLSID,
            },
            p_apo_endpoint_properties: null_mut(),
            p_service_provider: null_mut(),
            p_device_collection: null_mut(),
            n_software_io_device_in_collection: 0,
            n_software_io_connector_index: 0,
            audio_processing_mode: Guid::new(0, 0, 0, [0; 8]),
            initialize_for_discovery_only: 0,
        };
        let detected = unsafe {
            detect_apo_slot(
                false,
                size_of::<ApoInitSystemEffects3>() as u32,
                (&mut init_mfx as *mut ApoInitSystemEffects3).cast::<u8>(),
            )
        };
        assert_eq!(detected, APO_SLOT_MFX);
    }

    static FAILING_FMT_VTBL: IAudioMediaTypeVtbl = IAudioMediaTypeVtbl {
        query_interface: mock_fmt_qi,
        add_ref: mock_fmt_add_ref,
        release: mock_fmt_release,
        is_compressed_format: mock_fmt_compressed,
        is_equal: mock_fmt_equal,
        get_audio_format: mock_fmt_audio_format,
        get_uncompressed_audio_format: failing_fmt_uncompressed,
    };

    unsafe extern "system" fn failing_fmt_uncompressed(
        _this: *mut IAudioMediaType,
        _out: *mut UncompressedAudioFormat,
    ) -> HRESULT {
        E_FAIL
    }

    fn make_float_fmt(sample_rate: f32, channels: u32) -> MockFmt {
        MockFmt {
            lp_vtbl: &MOCK_FMT_VTBL,
            format: UncompressedAudioFormat {
                guid_format_type: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
                dw_samples_per_frame: channels,
                dw_bytes_per_sample_container: 4,
                dw_valid_bits_per_sample: 32,
                f_frames_per_second: sample_rate,
                dw_channel_mask: if channels == 2 { 0x3 } else { 0x4 },
            },
        }
    }

    #[test]
    fn lock_for_process_rejects_bad_output_format_and_zero_capacity() {
        let _guard = crate::tests::COM_LOCK_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut unk_ptr: *mut c_void = null_mut();
        assert_eq!(
            create_apo_instance_for_test(false, None, null_mut(), &IID_IUNKNOWN, &mut unk_ptr),
            S_OK
        );
        let unk = unk_ptr.cast::<IUnknown>();
        let mut cfg_ptr: *mut c_void = null_mut();
        // SAFETY: `unk` is a valid non-null `IUnknown` returned by `create_apo_instance_for_test`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let cfg_vtbl = unsafe {
            assert_eq!(
                ((*(*unk).lp_vtbl).query_interface)(
                    unk,
                    &IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
                    &mut cfg_ptr
                ),
                S_OK
            );
            &*(*cfg_ptr.cast::<*const IAudioProcessingObjectConfigurationVtbl>())
        };

        let mut in_fmt = make_float_fmt(48_000.0, 2);
        let mut failing_out_fmt = MockFmt {
            lp_vtbl: &FAILING_FMT_VTBL,
            format: in_fmt.format,
        };
        let mut int16_out_fmt = MockFmt {
            lp_vtbl: &MOCK_FMT_VTBL,
            format: UncompressedAudioFormat {
                guid_format_type: Guid::new(1, 0, 0x10, [0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]),
                dw_samples_per_frame: 2,
                dw_bytes_per_sample_container: 2,
                dw_valid_bits_per_sample: 16,
                f_frames_per_second: 48_000.0,
                dw_channel_mask: 0x3,
            },
        };
        let mut wrong_ch_fmt = make_float_fmt(48_000.0, 1);
        let mut wrong_sr_fmt = make_float_fmt(44_100.0, 2);
        let mut good_out_fmt = make_float_fmt(48_000.0, 2);

        let mut in_buf = vec![0.0_f32; 256];
        let mut out_buf = vec![0.0_f32; 256];

        let mut lock_with = |in_max: u32, out_max: u32, out_fmt: *mut IAudioMediaType| -> HRESULT {
            let mut in_desc = ApoConnectionDescriptor {
                buffer_type: 0,
                p_buffer: in_buf.as_mut_ptr() as usize,
                u32_max_frame_count: in_max,
                p_format: (&mut in_fmt as *mut MockFmt).cast::<IAudioMediaType>(),
                u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
            };
            let mut out_desc = ApoConnectionDescriptor {
                buffer_type: 0,
                p_buffer: out_buf.as_mut_ptr() as usize,
                u32_max_frame_count: out_max,
                p_format: out_fmt,
                u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
            };
            let mut in_descs = [&mut in_desc as *mut ApoConnectionDescriptor];
            let mut out_descs = [&mut out_desc as *mut ApoConnectionDescriptor];
            // SAFETY: Valid descriptors referencing stack buffers for this call.
            // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
            unsafe {
                (cfg_vtbl.lock_for_process)(
                    cfg_ptr,
                    1,
                    in_descs.as_mut_ptr(),
                    1,
                    out_descs.as_mut_ptr(),
                )
            }
        };

        assert_eq!(lock_with(128, 128, null_mut()), APOERR_FORMAT_NOT_SUPPORTED);
        assert_eq!(
            lock_with(
                128,
                128,
                (&mut failing_out_fmt as *mut MockFmt).cast::<IAudioMediaType>()
            ),
            APOERR_FORMAT_NOT_SUPPORTED
        );
        assert_eq!(
            lock_with(
                128,
                128,
                (&mut int16_out_fmt as *mut MockFmt).cast::<IAudioMediaType>()
            ),
            APOERR_FORMAT_NOT_SUPPORTED
        );
        assert_eq!(
            lock_with(
                128,
                128,
                (&mut wrong_ch_fmt as *mut MockFmt).cast::<IAudioMediaType>()
            ),
            APOERR_FORMAT_NOT_SUPPORTED
        );
        assert_eq!(
            lock_with(
                128,
                128,
                (&mut wrong_sr_fmt as *mut MockFmt).cast::<IAudioMediaType>()
            ),
            APOERR_FORMAT_NOT_SUPPORTED
        );
        let good_out_ptr = (&mut good_out_fmt as *mut MockFmt).cast::<IAudioMediaType>();
        assert_eq!(lock_with(0, 128, good_out_ptr), E_INVALIDARG);
        assert_eq!(lock_with(128, 0, good_out_ptr), E_INVALIDARG);

        // SAFETY: Releases the two live COM references acquired in this test.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            (cfg_vtbl.release)(cfg_ptr);
            ((*(*unk).lp_vtbl).release)(unk);
        }
    }

    #[test]
    fn apo_process_clamps_safely_when_out_max_less_than_in_max_and_vice_versa() {
        let _guard = crate::tests::COM_LOCK_TEST_GUARD
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut unk_ptr: *mut c_void = null_mut();
        assert_eq!(
            create_apo_instance_for_test(false, None, null_mut(), &IID_IUNKNOWN, &mut unk_ptr),
            S_OK
        );
        let unk = unk_ptr.cast::<IUnknown>();
        let mut cfg_ptr: *mut c_void = null_mut();
        let mut rt_ptr: *mut c_void = null_mut();
        // SAFETY: `unk` is a valid non-null `IUnknown` returned by `create_apo_instance_for_test`.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        let (cfg_vtbl, rt_vtbl) = unsafe {
            assert_eq!(
                ((*(*unk).lp_vtbl).query_interface)(
                    unk,
                    &IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
                    &mut cfg_ptr
                ),
                S_OK
            );
            assert_eq!(
                ((*(*unk).lp_vtbl).query_interface)(
                    unk,
                    &IID_IAUDIO_PROCESSING_OBJECT_RT,
                    &mut rt_ptr
                ),
                S_OK
            );
            (
                &*(*cfg_ptr.cast::<*const IAudioProcessingObjectConfigurationVtbl>()),
                &*(*rt_ptr.cast::<*const IAudioProcessingObjectRTVtbl>()),
            )
        };
        let mut fmt = make_float_fmt(48_000.0, 2);
        let fmt_ptr = (&mut fmt as *mut MockFmt).cast::<IAudioMediaType>();
        let channels = 2_usize;

        // Case 1: out_max (128) < in_max (256), valid_frames = 256.
        let mut in_buf = vec![0.25_f32; 256 * channels];
        let mut out_buf = vec![9.0_f32; 256 * channels];
        let mut in_desc = ApoConnectionDescriptor {
            buffer_type: 0,
            p_buffer: in_buf.as_mut_ptr() as usize,
            u32_max_frame_count: 256,
            p_format: fmt_ptr,
            u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
        };
        let mut out_desc = ApoConnectionDescriptor {
            buffer_type: 0,
            p_buffer: out_buf.as_mut_ptr() as usize,
            u32_max_frame_count: 128,
            p_format: fmt_ptr,
            u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
        };
        let mut in_descs = [&mut in_desc as *mut ApoConnectionDescriptor];
        let mut out_descs = [&mut out_desc as *mut ApoConnectionDescriptor];
        let mut in_prop = ApoConnectionProperty {
            p_buffer: in_buf.as_mut_ptr() as usize,
            u32_valid_frame_count: 256,
            u32_buffer_flags: BUFFER_VALID,
            u32_signature: APO_CONNECTION_PROPERTY_SIGNATURE,
        };
        let mut out_prop = ApoConnectionProperty {
            p_buffer: out_buf.as_mut_ptr() as usize,
            u32_valid_frame_count: 0,
            u32_buffer_flags: BUFFER_INVALID,
            u32_signature: APO_CONNECTION_PROPERTY_SIGNATURE,
        };
        let mut in_props = [&mut in_prop as *mut ApoConnectionProperty];
        let mut out_props = [&mut out_prop as *mut ApoConnectionProperty];
        // SAFETY: All descriptors, properties, and COM interface pointers remain
        // valid and exclusively accessed on this test thread.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            assert_eq!(
                (cfg_vtbl.lock_for_process)(
                    cfg_ptr,
                    1,
                    in_descs.as_mut_ptr(),
                    1,
                    out_descs.as_mut_ptr(),
                ),
                S_OK
            );
            let owner = owner_from_slot::<IAudioProcessingObjectRTVtbl>(rt_ptr);
            assert_eq!((*(*owner).core.get()).engine.max_frames(), 128);
            (rt_vtbl.apo_process)(rt_ptr, 1, in_props.as_mut_ptr(), 1, out_props.as_mut_ptr());
            assert_eq!((cfg_vtbl.unlock_for_process)(cfg_ptr), S_OK);
        }
        assert_eq!(out_prop.u32_valid_frame_count, 128);
        assert_eq!(out_prop.u32_buffer_flags, BUFFER_VALID);
        assert!(out_buf[128 * channels..].iter().all(|&s| s == 9.0));

        // Case 2: in_max (64) < out_max (128), valid_frames = 256.
        out_buf.fill(9.0);
        in_desc.u32_max_frame_count = 64;
        out_desc.u32_max_frame_count = 128;
        let mut in_descs = [&mut in_desc as *mut ApoConnectionDescriptor];
        let mut out_descs = [&mut out_desc as *mut ApoConnectionDescriptor];
        // SAFETY: All descriptors, properties, and COM interface pointers remain
        // valid and exclusively accessed on this test thread.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            assert_eq!(
                (cfg_vtbl.lock_for_process)(
                    cfg_ptr,
                    1,
                    in_descs.as_mut_ptr(),
                    1,
                    out_descs.as_mut_ptr(),
                ),
                S_OK
            );
            let owner = owner_from_slot::<IAudioProcessingObjectRTVtbl>(rt_ptr);
            assert_eq!((*(*owner).core.get()).engine.max_frames(), 64);
            (rt_vtbl.apo_process)(rt_ptr, 1, in_props.as_mut_ptr(), 1, out_props.as_mut_ptr());
            assert_eq!((cfg_vtbl.unlock_for_process)(cfg_ptr), S_OK);
        }
        assert_eq!(out_prop.u32_valid_frame_count, 64);
        assert_eq!(out_prop.u32_buffer_flags, BUFFER_VALID);
        assert!(out_buf[64 * channels..128 * channels]
            .iter()
            .all(|&s| s == 0.0));
        assert!(out_buf[128 * channels..].iter().all(|&s| s == 9.0));

        // SAFETY: Releases the three live COM references acquired in this test.
        // nosemgrep: rust.lang.security.unsafe-usage.unsafe-usage
        unsafe {
            (rt_vtbl.release)(rt_ptr);
            (cfg_vtbl.release)(cfg_ptr);
            ((*(*unk).lp_vtbl).release)(unk);
        }
    }
}

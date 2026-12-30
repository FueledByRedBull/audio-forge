//! Standard COM in-process server DLL exports for `audioforge_apo.dll`.
//!
//! All four entry points run inside [`crate::safety::catch_abi_panic`] so no
//! Rust panic can ever unwind across the Windows loader or COM boundary.
//! Registry mutations are intentionally owned by `audioforge-apo-ctl.exe`;
//! `DllRegisterServer` and `DllUnregisterServer` return `S_OK`.

use crate::com::{
    create_class_factory, Guid, AUDIOFORGE_AEC_MFX_APO_CLSID, AUDIOFORGE_CAPTURE_APO_CLSID,
    CLASS_E_CLASSNOTAVAILABLE, E_INVALIDARG, E_POINTER, HRESULT, S_FALSE, S_OK,
};
use crate::dll_lock_count;
use crate::safety::catch_abi_panic;
use core::ffi::c_void;
use core::ptr::null_mut;

/// COM `DllGetClassObject` entry point supporting both AudioForge capture APO
/// CLSIDs (`AUDIOFORGE_CAPTURE_APO_CLSID` and `AUDIOFORGE_AEC_MFX_APO_CLSID`).
///
/// # Safety
/// `rclsid` and `riid` must point to valid `Guid` values when non-null, and
/// `ppv` must be a valid writable pointer slot when non-null.
#[no_mangle]
pub unsafe extern "system" fn DllGetClassObject(
    rclsid: *const Guid,
    riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    catch_abi_panic(CLASS_E_CLASSNOTAVAILABLE, || {
        if ppv.is_null() {
            return E_POINTER;
        }
        *ppv = null_mut();
        if rclsid.is_null() || riid.is_null() {
            return E_INVALIDARG;
        }

        let clsid = *rclsid;
        let is_aec_mfx = if clsid == AUDIOFORGE_CAPTURE_APO_CLSID {
            false
        } else if clsid == AUDIOFORGE_AEC_MFX_APO_CLSID {
            true
        } else {
            return CLASS_E_CLASSNOTAVAILABLE;
        };

        create_class_factory(is_aec_mfx, riid, ppv)
    })
}

/// COM `DllCanUnloadNow` entry point. Returns `S_OK` when no APO objects or
/// `IClassFactory::LockServer` locks remain alive, otherwise `S_FALSE`.
#[no_mangle]
pub extern "system" fn DllCanUnloadNow() -> HRESULT {
    catch_abi_panic(
        S_FALSE,
        || {
            if dll_lock_count() == 0 {
                S_OK
            } else {
                S_FALSE
            }
        },
    )
}

/// COM `DllRegisterServer` no-op entry point.
///
/// All privileged HKLM COM/AudioEngine/MMDevices registration is owned by
/// `audioforge-apo-ctl.exe` with write-ahead rollback journaling.
#[no_mangle]
pub extern "system" fn DllRegisterServer() -> HRESULT {
    catch_abi_panic(S_OK, || S_OK)
}

/// COM `DllUnregisterServer` no-op entry point.
///
/// All privileged HKLM cleanup is owned by `audioforge-apo-ctl.exe`.
#[no_mangle]
pub extern "system" fn DllUnregisterServer() -> HRESULT {
    catch_abi_panic(S_OK, || S_OK)
}

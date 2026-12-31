//! Unit tests for `audioforge-apo`:
//! - COM aggregation contract & interface gating (`capture` vs `MFX AEC3` CLSID)
//! - Refcount cleanup & `DLL_LOCK_COUNT` / `DllCanUnloadNow`
//! - `APOProcess` end-to-end: normal, `bypass == 1`, `output_muted == 1`,
//!   injected panic -> bit-exact `input_backup` passthrough +
//!   `APO_STATUS_FAULT_PASSTHROUGH` + `fault_count == 1`, and `reset_epoch`
//!   clearing the latch cleanly
//! - `MxcsrGuard`: FTZ/DAZ enabled inside guard and restored after normal drop
//!   AND after `catch_unwind` panic
//! - Zero-allocation counting-allocator test verifying `APOProcess` and
//!   `AcceptInput` perform 0 heap allocations after `LockForProcess`

use crate::com::*;
use crate::dll_lock_count;
use crate::engine::{ApoEngine, AuxRenderRing};
use crate::exports::{DllCanUnloadNow, DllGetClassObject, DllRegisterServer, DllUnregisterServer};
use crate::neural_loader::NeuralSharedState;
use crate::safety::{current_mxcsr, MxcsrGuard, MXCSR_FTZ_DAZ_MASK};
use audioforge_apo_ipc::abi::{
    ApoParams, APO_STATUS_ACTIVE, APO_STATUS_BYPASS, APO_STATUS_FAULT_PASSTHROUGH,
};
use audioforge_apo_ipc::mapping::MappedApoState;
use core::ffi::c_void;
use core::ptr::null_mut;
use core::sync::atomic::{AtomicU32, Ordering};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

/// Serializes tests that observe process-global `DLL_LOCK_COUNT`.
pub(crate) static COM_LOCK_TEST_GUARD: Mutex<()> = Mutex::new(());

// ---- Thread-local counting allocator for zero-alloc RT verification ----

struct CountingAllocator;

thread_local! {
    static COUNTING_ENABLED: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.with(Cell::get) {
            ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNTING_ENABLED.with(Cell::get) {
            ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING_ENABLED.with(Cell::get) {
            ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING_ENABLED.with(Cell::get) {
            ALLOC_COUNT.with(|c| c.set(c.get().saturating_add(1)));
        }
        System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

fn count_allocations<F: FnOnce()>(f: F) -> usize {
    let prev_enabled = COUNTING_ENABLED.with(|e| {
        let p = e.get();
        e.set(true);
        p
    });
    let prev_count = ALLOC_COUNT.with(|c| {
        let p = c.get();
        c.set(0);
        p
    });
    let result = catch_unwind(AssertUnwindSafe(f));
    let count = ALLOC_COUNT.with(Cell::get);
    COUNTING_ENABLED.with(|e| e.set(prev_enabled));
    ALLOC_COUNT.with(|c| c.set(prev_count));
    if let Err(payload) = result {
        std::panic::resume_unwind(payload);
    }
    count
}

// ---- Minimal mock `IAudioMediaType` for COM tests ----

#[repr(C)]
struct MockMediaType {
    lp_vtbl: *const IAudioMediaTypeVtbl,
    ref_count: AtomicU32,
    format: UncompressedAudioFormat,
}

static MOCK_MEDIA_TYPE_VTBL: IAudioMediaTypeVtbl = IAudioMediaTypeVtbl {
    query_interface: mock_mt_qi,
    add_ref: mock_mt_add_ref,
    release: mock_mt_release,
    is_compressed_format: mock_mt_is_compressed,
    is_equal: mock_mt_is_equal,
    get_audio_format: mock_mt_get_audio_format,
    get_uncompressed_audio_format: mock_mt_get_uncompressed,
};

unsafe extern "system" fn mock_mt_qi(
    _this: *mut IAudioMediaType,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if !ppv.is_null() {
        *ppv = null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn mock_mt_add_ref(this: *mut IAudioMediaType) -> u32 {
    let mt = &*(this.cast::<MockMediaType>());
    mt.ref_count.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn mock_mt_release(this: *mut IAudioMediaType) -> u32 {
    let mt = &*(this.cast::<MockMediaType>());
    mt.ref_count.fetch_sub(1, Ordering::AcqRel) - 1
}

unsafe extern "system" fn mock_mt_is_compressed(
    _this: *mut IAudioMediaType,
    pf_compressed: *mut i32,
) -> HRESULT {
    *pf_compressed = 0;
    S_OK
}

unsafe extern "system" fn mock_mt_is_equal(
    _this: *mut IAudioMediaType,
    _other: *mut IAudioMediaType,
    pdw_flags: *mut u32,
) -> HRESULT {
    *pdw_flags = 0;
    S_OK
}

unsafe extern "system" fn mock_mt_get_audio_format(_this: *mut IAudioMediaType) -> *const c_void {
    null_mut()
}

unsafe extern "system" fn mock_mt_get_uncompressed(
    this: *mut IAudioMediaType,
    out: *mut UncompressedAudioFormat,
) -> HRESULT {
    let mt = &*(this.cast::<MockMediaType>());
    *out = mt.format;
    S_OK
}

impl MockMediaType {
    fn f32_pcm(sample_rate: u32, channels: u32) -> Self {
        Self {
            lp_vtbl: &MOCK_MEDIA_TYPE_VTBL,
            ref_count: AtomicU32::new(1),
            format: UncompressedAudioFormat {
                guid_format_type: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
                dw_samples_per_frame: channels,
                dw_bytes_per_sample_container: 4,
                dw_valid_bits_per_sample: 32,
                f_frames_per_second: sample_rate as f32,
                dw_channel_mask: if channels == 2 { 0x3 } else { 0x4 },
            },
        }
    }

    fn as_ptr(&mut self) -> *mut IAudioMediaType {
        (self as *mut Self).cast()
    }
}

// ---- Minimal mock outer `IUnknown` verifying COM delegation ----

#[repr(C)]
struct MockOuterUnknown {
    lp_vtbl: *const IUnknownVtbl,
    qi_calls: AtomicU32,
    add_ref_calls: AtomicU32,
    release_calls: AtomicU32,
}

static MOCK_OUTER_VTBL: IUnknownVtbl = IUnknownVtbl {
    query_interface: mock_outer_qi,
    add_ref: mock_outer_add_ref,
    release: mock_outer_release,
};

unsafe extern "system" fn mock_outer_qi(
    this: *mut IUnknown,
    _riid: *const Guid,
    ppv: *mut *mut c_void,
) -> HRESULT {
    let outer = &*(this.cast::<MockOuterUnknown>());
    outer.qi_calls.fetch_add(1, Ordering::Relaxed);
    if !ppv.is_null() {
        *ppv = null_mut();
    }
    E_NOINTERFACE
}

unsafe extern "system" fn mock_outer_add_ref(this: *mut IUnknown) -> u32 {
    let outer = &*(this.cast::<MockOuterUnknown>());
    outer.add_ref_calls.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn mock_outer_release(this: *mut IUnknown) -> u32 {
    let outer = &*(this.cast::<MockOuterUnknown>());
    outer.release_calls.fetch_add(1, Ordering::Relaxed) + 1
}

impl MockOuterUnknown {
    fn new() -> Self {
        Self {
            lp_vtbl: &MOCK_OUTER_VTBL,
            qi_calls: AtomicU32::new(0),
            add_ref_calls: AtomicU32::new(0),
            release_calls: AtomicU32::new(0),
        }
    }

    fn as_ptr(&mut self) -> *mut IUnknown {
        (self as *mut Self).cast()
    }
}

#[repr(C)]
struct RawInterfaceHeader {
    lp_vtbl: *const IUnknownVtbl,
}

unsafe fn qi_interface(obj: *mut IUnknown, iid: &Guid) -> (HRESULT, *mut c_void) {
    let mut out: *mut c_void = null_mut();
    let hr = ((*(*obj).lp_vtbl).query_interface)(obj, iid, &mut out);
    (hr, out)
}

unsafe fn release_raw(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let header = ptr.cast::<RawInterfaceHeader>();
    ((*(*header).lp_vtbl).release)(ptr.cast());
}

#[test]
fn register_and_unregister_return_s_ok() {
    assert_eq!(DllRegisterServer(), S_OK);
    assert_eq!(DllUnregisterServer(), S_OK);
}

#[test]
fn class_factory_rejects_unknown_clsid() {
    let bogus = Guid::new(1, 2, 3, [4; 8]);
    let mut cf: *mut c_void = null_mut();
    let hr = unsafe { DllGetClassObject(&bogus, &IID_ICLASS_FACTORY, &mut cf) };
    assert_eq!(hr, CLASS_E_CLASSNOTAVAILABLE);
    assert!(cf.is_null());
}

#[test]
fn com_aggregation_contract_and_delegation() {
    let _guard = COM_LOCK_TEST_GUARD
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let locks_before = dll_lock_count();
    let mut cf: *mut c_void = null_mut();
    let hr =
        unsafe { DllGetClassObject(&AUDIOFORGE_CAPTURE_APO_CLSID, &IID_ICLASS_FACTORY, &mut cf) };
    assert_eq!(hr, S_OK);
    assert!(!cf.is_null());
    assert_eq!(DllCanUnloadNow(), S_FALSE);

    let cf_vtbl = unsafe { &*(*cf.cast::<*const IClassFactoryVtbl>()) };
    let mut outer = MockOuterUnknown::new();

    // Non-IID_IUnknown with punkOuter != null MUST return CLASS_E_NOAGGREGATION.
    let mut rejected: *mut c_void = null_mut();
    let hr_reject = unsafe {
        (cf_vtbl.create_instance)(
            cf,
            outer.as_ptr(),
            &IID_IAUDIO_PROCESSING_OBJECT,
            &mut rejected,
        )
    };
    assert_eq!(hr_reject, CLASS_E_NOAGGREGATION);
    assert!(rejected.is_null());

    // IID_IUnknown with punkOuter != null succeeds and returns non-delegating inner unknown.
    let mut inner_ptr: *mut c_void = null_mut();
    let hr_ok =
        unsafe { (cf_vtbl.create_instance)(cf, outer.as_ptr(), &IID_IUNKNOWN, &mut inner_ptr) };
    assert_eq!(hr_ok, S_OK);
    assert!(!inner_ptr.is_null());

    // Querying IAudioProcessingObject on inner succeeds; calling AddRef/Release/QI
    // on that delegating tearoff forwards straight to `outer`.
    let inner_unk = inner_ptr.cast::<IUnknown>();
    let (hr_apo, apo_ptr) = unsafe { qi_interface(inner_unk, &IID_IAUDIO_PROCESSING_OBJECT) };
    assert_eq!(hr_apo, S_OK);
    assert!(!apo_ptr.is_null());

    let apo_hdr = apo_ptr.cast::<RawInterfaceHeader>();
    unsafe {
        ((*(*apo_hdr).lp_vtbl).add_ref)(apo_ptr.cast());
        let _ = ((*(*apo_hdr).lp_vtbl).release)(apo_ptr.cast());
        let mut ignored: *mut c_void = null_mut();
        let _ = ((*(*apo_hdr).lp_vtbl).query_interface)(
            apo_ptr.cast(),
            &IID_IAUDIO_SYSTEM_EFFECTS,
            &mut ignored,
        );
    }
    // Inner QI for a delegating tearoff delegates its AddRef to `outer` (+1),
    // plus the explicit `apo->AddRef()` above (+1) = 2 total outer AddRefs.
    assert_eq!(outer.add_ref_calls.load(Ordering::Relaxed), 2);
    assert_eq!(outer.release_calls.load(Ordering::Relaxed), 1);
    assert_eq!(outer.qi_calls.load(Ordering::Relaxed), 1);

    // Release the delegating `apo_ptr` (balances outer AddRef from inner QI),
    // then release the single non-delegating `inner_unk` reference and factory.
    unsafe {
        let _ = ((*(*apo_hdr).lp_vtbl).release)(apo_ptr.cast());
        assert_eq!(outer.release_calls.load(Ordering::Relaxed), 2);
        let inner_remaining = ((*(*inner_unk).lp_vtbl).release)(inner_unk);
        assert_eq!(inner_remaining, 0);
        release_raw(cf);
    }
    assert_eq!(dll_lock_count(), locks_before);
}

#[test]
fn capture_apo_gates_aec_interfaces_strictly_to_mfx_clsid() {
    let _guard = COM_LOCK_TEST_GUARD
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let locks_before = dll_lock_count();

    // Standard capture APO MUST NOT expose AEC or AuxiliaryInput interfaces.
    let mut std_unk: *mut c_void = null_mut();
    assert_eq!(
        create_apo_instance_for_test(false, None, null_mut(), &IID_IUNKNOWN, &mut std_unk),
        S_OK
    );
    let std_u = std_unk.cast::<IUnknown>();

    for required in [
        &IID_IAUDIO_PROCESSING_OBJECT,
        &IID_IAUDIO_PROCESSING_OBJECT_RT,
        &IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
        &IID_IAUDIO_SYSTEM_EFFECTS,
        &IID_IAUDIO_SYSTEM_EFFECTS2,
        &IID_IAUDIO_SYSTEM_EFFECTS3,
    ] {
        let (hr, ptr) = unsafe { qi_interface(std_u, required) };
        assert_eq!(hr, S_OK, "capture APO must expose {required:?}");
        assert!(!ptr.is_null());
        unsafe { release_raw(ptr) };
    }
    for forbidden in [
        &IID_IAPO_ACOUSTIC_ECHO_CANCELLATION,
        &IID_IAPO_AUXILIARY_INPUT_CONFIGURATION,
        &IID_IAPO_AUXILIARY_INPUT_RT,
    ] {
        let (hr, ptr) = unsafe { qi_interface(std_u, forbidden) };
        assert_eq!(
            hr, E_NOINTERFACE,
            "capture APO must NOT expose {forbidden:?}"
        );
        assert!(ptr.is_null());
    }
    unsafe { release_raw(std_unk) };

    // Win11 MFX AEC3 APO exposes ALL standard + AEC + AuxInput interfaces.
    let mut mfx_unk: *mut c_void = null_mut();
    assert_eq!(
        create_apo_instance_for_test(true, None, null_mut(), &IID_IUNKNOWN, &mut mfx_unk),
        S_OK
    );
    let mfx_u = mfx_unk.cast::<IUnknown>();
    for required in [
        &IID_IAUDIO_PROCESSING_OBJECT,
        &IID_IAUDIO_PROCESSING_OBJECT_RT,
        &IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION,
        &IID_IAUDIO_SYSTEM_EFFECTS,
        &IID_IAUDIO_SYSTEM_EFFECTS2,
        &IID_IAUDIO_SYSTEM_EFFECTS3,
        &IID_IAPO_ACOUSTIC_ECHO_CANCELLATION,
        &IID_IAPO_AUXILIARY_INPUT_CONFIGURATION,
        &IID_IAPO_AUXILIARY_INPUT_RT,
    ] {
        let (hr, ptr) = unsafe { qi_interface(mfx_u, required) };
        assert_eq!(hr, S_OK, "MFX AEC3 APO must expose {required:?}");
        assert!(!ptr.is_null());
        unsafe { release_raw(ptr) };
    }

    // Verify GetRegistrationProperties allocates valid struct via com_task_alloc.
    let (hr_apo, apo_ptr) = unsafe { qi_interface(mfx_u, &IID_IAUDIO_PROCESSING_OBJECT) };
    assert_eq!(hr_apo, S_OK);
    let apo_vtbl = unsafe { &*(*apo_ptr.cast::<*const IAudioProcessingObjectVtbl>()) };
    let mut reg_props: *mut ApoRegProperties = null_mut();
    assert_eq!(
        unsafe { (apo_vtbl.get_registration_properties)(apo_ptr, &mut reg_props) },
        S_OK
    );
    assert!(!reg_props.is_null());
    unsafe {
        assert_eq!((*reg_props).clsid, AUDIOFORGE_AEC_MFX_APO_CLSID);
        assert_eq!(
            (*reg_props).u32_major_version,
            audioforge_apo_ipc::abi::APO_VERSION_MAJOR
        );
        assert_eq!(
            (*reg_props).u32_minor_version,
            audioforge_apo_ipc::abi::APO_VERSION_MINOR
        );
        assert_eq!((*reg_props).u32_num_apo_interfaces, 9);
        assert_eq!((*reg_props).flags, APO_FLAG_DEFAULT_INPLACE);
        com_task_free(reg_props.cast());
        release_raw(apo_ptr);
        release_raw(mfx_unk);
    }

    assert_eq!(dll_lock_count(), locks_before);
}

#[test]
fn mxcsr_guard_sets_and_restores_on_drop_and_panic() {
    let initial = current_mxcsr();
    {
        let _guard = MxcsrGuard::enter();
        #[cfg(target_arch = "x86_64")]
        assert_eq!(current_mxcsr() & MXCSR_FTZ_DAZ_MASK, MXCSR_FTZ_DAZ_MASK);
    }
    assert_eq!(current_mxcsr(), initial);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _guard = MxcsrGuard::enter();
        #[cfg(target_arch = "x86_64")]
        assert_eq!(current_mxcsr() & MXCSR_FTZ_DAZ_MASK, MXCSR_FTZ_DAZ_MASK);
        panic!("simulated DSP panic");
    }));
    assert!(panicked.is_err());
    assert_eq!(current_mxcsr(), initial);
}

#[test]
fn engine_normal_bypass_mute_panic_latch_and_reset_epoch() {
    let shared = Arc::new(MappedApoState::new_in_memory());
    let neural = Arc::new(NeuralSharedState::new());
    let aux_ring = Arc::new(AuxRenderRing::default());
    let mut engine = ApoEngine::new(true, neural, aux_ring, Some(Arc::clone(&shared)));
    engine.lock_for_process(48_000, 1, 480);

    let input: Vec<f32> = (0..480).map(|i| (i as f32 * 0.05).sin() * 0.25).collect();
    let mut output = vec![0.0_f32; 480];

    // Normal active processing.
    let mut params = ApoParams::default();
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    let tel = shared.try_read_telemetry().unwrap();
    assert_eq!(tel.apo_status, APO_STATUS_ACTIVE);
    assert_eq!(tel.fault_count, 0);
    assert_eq!(tel.processed_blocks, 1);
    assert!(output.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

    // Bypass == 1 emits bit-exact passthrough.
    params.bypass = 1;
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert_eq!(output, input);
    assert_eq!(
        shared.try_read_telemetry().unwrap().apo_status,
        APO_STATUS_BYPASS
    );

    // Output muted == 1 fades smoothly over 1.5 ms (72 samples) then emits exact zeros.
    params.bypass = 0;
    params.output_muted = 1;
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert!(output[72..].iter().all(|&s| s == 0.0));
    engine.process_block(&input, &mut output, 480);
    assert!(output.iter().all(|&s| s == 0.0));

    // Inject panic -> input_backup bit-exact passthrough + fault latch + fault_count == 1.
    params.output_muted = 0;
    shared.write_params(&params);
    engine.set_inject_panic_for_test(true);
    engine.process_block(&input, &mut output, 480);
    assert_eq!(output, input);
    let fault_tel = shared.try_read_telemetry().unwrap();
    assert_eq!(fault_tel.apo_status, APO_STATUS_FAULT_PASSTHROUGH);
    assert_eq!(fault_tel.fault_count, 1);

    // Fault remains latched even after clearing injection flag.
    engine.set_inject_panic_for_test(false);
    engine.process_block(&input, &mut output, 480);
    assert_eq!(output, input);
    assert_eq!(
        shared.try_read_telemetry().unwrap().apo_status,
        APO_STATUS_FAULT_PASSTHROUGH
    );

    // Advancing reset_epoch clears the fault latch cleanly.
    params.reset_epoch = params.reset_epoch.wrapping_add(1);
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert_eq!(
        shared.try_read_telemetry().unwrap().apo_status,
        APO_STATUS_ACTIVE
    );
    assert_eq!(shared.try_read_telemetry().unwrap().fault_count, 1);
}

#[test]
fn muted_faulted_apo_outputs_zeros_and_unmute_restores_passthrough_until_reset_epoch() {
    let shared = Arc::new(MappedApoState::new_in_memory());
    let neural = Arc::new(NeuralSharedState::new());
    let aux_ring = Arc::new(AuxRenderRing::default());
    let mut engine = ApoEngine::new(true, neural, aux_ring, Some(Arc::clone(&shared)));
    engine.lock_for_process(48_000, 1, 480);

    let input: Vec<f32> = (0..480).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
    let mut output = vec![0.5_f32; 480];

    // Trip the fault latch via injected panic while unmuted.
    let mut params = ApoParams::default();
    shared.write_params(&params);
    engine.set_inject_panic_for_test(true);
    engine.process_block(&input, &mut output, 480);
    engine.set_inject_panic_for_test(false);
    assert_eq!(output, input);
    assert_eq!(
        shared.try_read_telemetry().unwrap().apo_status,
        APO_STATUS_FAULT_PASSTHROUGH
    );

    // Muting a faulted APO MUST output exact zeros and report zero output peak/rms.
    params.output_muted = 1;
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert!(output.iter().all(|&s| s == 0.0));
    let muted_fault_tel = shared.try_read_telemetry().unwrap();
    assert_eq!(muted_fault_tel.apo_status, APO_STATUS_FAULT_PASSTHROUGH);
    assert_eq!(muted_fault_tel.output_peak, 0.0);
    assert_eq!(muted_fault_tel.output_rms, 0.0);

    // Unmuting while still faulted restores bit-exact passthrough until reset_epoch advances.
    params.output_muted = 0;
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert_eq!(output, input);
    assert_eq!(
        shared.try_read_telemetry().unwrap().apo_status,
        APO_STATUS_FAULT_PASSTHROUGH
    );

    // Advancing reset_epoch clears the fault latch cleanly.
    params.reset_epoch = params.reset_epoch.wrapping_add(1);
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert_eq!(
        shared.try_read_telemetry().unwrap().apo_status,
        APO_STATUS_ACTIVE
    );

    // Panic while muted must also emit exact zeros (never leak mic audio).
    params.output_muted = 1;
    shared.write_params(&params);
    engine.set_inject_panic_for_test(true);
    output.fill(0.5);
    engine.process_block(&input, &mut output, 480);
    assert!(output.iter().all(|&s| s == 0.0));
}

#[test]
fn apo_process_and_accept_input_perform_zero_heap_allocations() {
    let _guard = COM_LOCK_TEST_GUARD
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let shared = Arc::new(MappedApoState::new_in_memory());
    let params = ApoParams {
        aec_enabled: 1,
        deesser_enabled: 1,
        warmth_enabled: 1,
        vg_click_ducking_enabled: 1,
        vg_pop_guard_enabled: 1,
        vg_speech_protection_enabled: 1,
        ..ApoParams::default()
    };
    shared.write_params(&params);

    let mut unk_ptr: *mut c_void = null_mut();
    assert_eq!(
        create_apo_instance_for_test(
            true,
            Some(Arc::clone(&shared)),
            null_mut(),
            &IID_IUNKNOWN,
            &mut unk_ptr
        ),
        S_OK
    );
    let unk = unk_ptr.cast::<IUnknown>();

    let (hr_cfg, cfg_ptr) =
        unsafe { qi_interface(unk, &IID_IAUDIO_PROCESSING_OBJECT_CONFIGURATION) };
    let (hr_rt, rt_ptr) = unsafe { qi_interface(unk, &IID_IAUDIO_PROCESSING_OBJECT_RT) };
    let (hr_aux_cfg, aux_cfg_ptr) =
        unsafe { qi_interface(unk, &IID_IAPO_AUXILIARY_INPUT_CONFIGURATION) };
    let (hr_aux_rt, aux_rt_ptr) = unsafe { qi_interface(unk, &IID_IAPO_AUXILIARY_INPUT_RT) };
    assert_eq!(
        (hr_cfg, hr_rt, hr_aux_cfg, hr_aux_rt),
        (S_OK, S_OK, S_OK, S_OK)
    );

    let mut media_fmt = MockMediaType::f32_pcm(48_000, 1);
    let mut aux_fmt = MockMediaType::f32_pcm(48_000, 2);

    let mut in_buf = vec![0.1_f32; 480];
    let mut out_buf = vec![0.0_f32; 480];
    let render_buf: Vec<f32> = (0..960).map(|i| (i as f32 * 0.02).sin() * 0.2).collect();

    let mut in_desc = ApoConnectionDescriptor {
        buffer_type: 0,
        p_buffer: in_buf.as_mut_ptr() as usize,
        u32_max_frame_count: 480,
        p_format: media_fmt.as_ptr(),
        u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
    };
    let mut out_desc = ApoConnectionDescriptor {
        buffer_type: 0,
        p_buffer: out_buf.as_mut_ptr() as usize,
        u32_max_frame_count: 480,
        p_format: media_fmt.as_ptr(),
        u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
    };
    let mut aux_desc = ApoConnectionDescriptor {
        buffer_type: 0,
        p_buffer: render_buf.as_ptr() as usize,
        u32_max_frame_count: 480,
        p_format: aux_fmt.as_ptr(),
        u32_signature: APO_CONNECTION_DESCRIPTOR_SIGNATURE,
    };

    let cfg_vtbl = unsafe { &*(*cfg_ptr.cast::<*const IAudioProcessingObjectConfigurationVtbl>()) };
    let rt_vtbl = unsafe { &*(*rt_ptr.cast::<*const IAudioProcessingObjectRTVtbl>()) };
    let aux_cfg_vtbl =
        unsafe { &*(*aux_cfg_ptr.cast::<*const IApoAuxiliaryInputConfigurationVtbl>()) };
    let aux_rt_vtbl = unsafe { &*(*aux_rt_ptr.cast::<*const IApoAuxiliaryInputRTVtbl>()) };

    let mut in_descs = [&mut in_desc as *mut ApoConnectionDescriptor];
    let mut out_descs = [&mut out_desc as *mut ApoConnectionDescriptor];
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
    assert_eq!(
        unsafe { (aux_cfg_vtbl.add_auxiliary_input)(aux_cfg_ptr, 7, 0, null_mut(), &mut aux_desc) },
        S_OK
    );

    let aux_prop_v2 = ApoConnectionPropertyV2 {
        property: ApoConnectionProperty {
            p_buffer: render_buf.as_ptr() as usize,
            u32_valid_frame_count: 480,
            u32_buffer_flags: BUFFER_VALID,
            u32_signature: APO_CONNECTION_PROPERTY_V2_SIGNATURE,
        },
        u64_qpc_time: 123_456_789,
    };
    let mut in_prop = ApoConnectionProperty {
        p_buffer: in_buf.as_mut_ptr() as usize,
        u32_valid_frame_count: 480,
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

    // Warm one block outside the allocation scope to ensure lazy thread-local
    // state inside any foreign DSP code is already initialized.
    unsafe {
        (aux_rt_vtbl.accept_input)(aux_rt_ptr, 7, &aux_prop_v2.property);
        (rt_vtbl.apo_process)(rt_ptr, 1, in_props.as_mut_ptr(), 1, out_props.as_mut_ptr());
    }

    let accept_allocs = count_allocations(|| unsafe {
        (aux_rt_vtbl.accept_input)(aux_rt_ptr, 7, &aux_prop_v2.property);
    });
    assert_eq!(
        accept_allocs, 0,
        "AcceptInput allocated {accept_allocs} time(s)"
    );

    let process_allocs = count_allocations(|| unsafe {
        (rt_vtbl.apo_process)(rt_ptr, 1, in_props.as_mut_ptr(), 1, out_props.as_mut_ptr());
    });
    assert_eq!(
        process_allocs, 0,
        "APOProcess allocated {process_allocs} time(s)"
    );

    assert_eq!(out_prop.u32_buffer_flags, BUFFER_VALID);
    assert_eq!(out_prop.u32_valid_frame_count, 480);
    let tel = shared.try_read_telemetry().unwrap();
    assert_eq!(tel.apo_status, APO_STATUS_ACTIVE);
    assert!(tel.processed_blocks >= 2);

    unsafe {
        assert_eq!((aux_cfg_vtbl.remove_auxiliary_input)(aux_cfg_ptr, 7), S_OK);
        assert_eq!((cfg_vtbl.unlock_for_process)(cfg_ptr), S_OK);
        release_raw(aux_rt_ptr);
        release_raw(aux_cfg_ptr);
        release_raw(rt_ptr);
        release_raw(cfg_ptr);
        release_raw(unk_ptr);
    }
}

#[test]
fn apo_44100_hz_runs_rnnoise_and_aec3_without_allocs_or_bypass() {
    let shared = Arc::new(MappedApoState::new_in_memory());
    let neural = Arc::new(NeuralSharedState::new());
    let aux_ring = Arc::new(AuxRenderRing::default());
    let mut engine = ApoEngine::new(
        true,
        neural,
        Arc::clone(&aux_ring),
        Some(Arc::clone(&shared)),
    );
    let params = ApoParams {
        aec_enabled: 1,
        gate_enabled: 0,
        suppressor_enabled: 1,
        suppressor_model: 0, // RNNoise
        eq_enabled: 0,
        comp_enabled: 0,
        limiter_enabled: 1,
        limiter_careful_output_enabled: 0,
        ..ApoParams::default()
    };
    shared.write_params(&params);
    engine.lock_for_process(44_100, 1, 441);
    aux_ring.configure(1, 44_100, 1);

    // Low-passed stationary fan/hum noise at 44.1 kHz (must be suppressed, not bypassed).
    let mut state: u32 = 0x1234_5678;
    let mut lp = 0.0_f32;
    let mut next_noise = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((state >> 8) as f32 / ((1_u32 << 24) as f32)) * 2.0 - 1.0;
        lp = 0.85 * lp + 0.15 * u;
        lp * 0.04
    };

    let mut input = vec![0.0_f32; 441];
    let render = vec![0.0_f32; 441];
    let mut output = vec![0.0_f32; 441];
    let mut in_energy = 0.0_f64;
    let mut out_energy = 0.0_f64;

    // Warm up 10 blocks before zero-alloc measurement.
    for _ in 0..10 {
        for s in &mut input {
            *s = next_noise();
        }
        aux_ring.push_interleaved(1, &render, 441, false, None);
        engine.process_block(&input, &mut output, 441);
    }

    let allocs = count_allocations(|| {
        for block in 0..80 {
            for s in &mut input {
                *s = next_noise();
            }
            aux_ring.push_interleaved(1, &render, 441, false, None);
            engine.process_block(&input, &mut output, 441);
            if block >= 40 {
                for (&x, &y) in input.iter().zip(output.iter()) {
                    assert!(y.is_finite() && y.abs() <= 1.0);
                    in_energy += f64::from(x) * f64::from(x);
                    out_energy += f64::from(y) * f64::from(y);
                }
            }
        }
    });
    assert_eq!(allocs, 0, "44.1 kHz APOProcess allocated {allocs} time(s)");

    let tel = shared.try_read_telemetry().unwrap();
    assert_eq!(
        tel.suppressor_model_active, 0,
        "RNNoise must be active at 44.1 kHz"
    );
    assert_eq!(tel.aec_active, 1, "AEC3 must be active at 44.1 kHz");

    let atten_db = 10.0 * ((out_energy + 1.0e-12) / (in_energy + 1.0e-12)).log10();
    assert!(
        atten_db < -8.0,
        "44.1 kHz APO RNNoise must suppress stationary noise (got {atten_db:.2} dB)"
    );
    // Reported latency includes resampler cushion + AEC3 + RNNoise + cushion + Limiter.
    let latency_ms = engine.latency_hns() as f64 / 10_000.0;
    assert!(
        (35.0..=60.0).contains(&latency_ms),
        "expected realistic 44.1 kHz APO+AEC3 latency, got {latency_ms:.2} ms"
    );
}

#[test]
fn apo_mandatory_prefilter_blocks_dc_and_low_rumble_even_with_cleanup_off() {
    let shared = Arc::new(MappedApoState::new_in_memory());
    let neural = Arc::new(NeuralSharedState::new());
    let aux_ring = Arc::new(AuxRenderRing::default());
    let mut engine = ApoEngine::new(false, neural, aux_ring, Some(Arc::clone(&shared)));
    let params = ApoParams {
        input_cleanup_mode: 0, // Off — mandatory 38.3 Hz DC blocker + 80 Hz HPF still runs
        gate_enabled: 0,
        suppressor_enabled: 0,
        eq_enabled: 0,
        comp_enabled: 0,
        deesser_enabled: 0,
        warmth_enabled: 0,
        limiter_enabled: 0,
        ..ApoParams::default()
    };
    shared.write_params(&params);
    engine.lock_for_process(48_000, 1, 480);

    // Feed 30 Hz sub-bass rumble + DC offset.
    let mut out = vec![0.0_f32; 480];
    let mut tail_energy = 0.0_f64;
    for block in 0..30 {
        let input: Vec<f32> = (0..480)
            .map(|i| {
                let n = block * 480 + i;
                0.25 + 0.25 * (2.0 * core::f32::consts::PI * 30.0 * n as f32 / 48_000.0).sin()
            })
            .collect();
        engine.process_block(&input, &mut out, 480);
        if block >= 20 {
            tail_energy += out
                .iter()
                .map(|&s| f64::from(s) * f64::from(s))
                .sum::<f64>();
        }
    }
    let rms = (tail_energy / (10.0 * 480.0)).sqrt();
    assert!(
        rms < 0.03,
        "mandatory DC blocker + 80 Hz HPF must heavily attenuate DC + 30 Hz rumble (rms={rms:.4})"
    );
}

#[test]
fn apo_live_transitions_mute_unmute_suppressor_and_vg_are_click_free() {
    let shared = Arc::new(MappedApoState::new_in_memory());
    let neural = Arc::new(NeuralSharedState::new());
    let aux_ring = Arc::new(AuxRenderRing::default());
    let mut engine = ApoEngine::new(false, neural, aux_ring, Some(Arc::clone(&shared)));
    let mut params = ApoParams {
        gate_enabled: 0,
        suppressor_enabled: 1,
        suppressor_model: 0,
        eq_enabled: 0,
        comp_enabled: 0,
        deesser_enabled: 0,
        warmth_enabled: 0,
        limiter_enabled: 1,
        limiter_careful_output_enabled: 0,
        vg_click_ducking_enabled: 1,
        ..ApoParams::default()
    };
    shared.write_params(&params);
    engine.lock_for_process(48_000, 1, 480);

    let mut sample_idx = 0_usize;
    let mut last_sample = 0.0_f32;

    let mut run_blocks = |eng: &mut ApoEngine, count: usize, check_clicks: bool, label: &str| {
        let mut out = vec![0.0_f32; 480];
        let mut max_delta = 0.0_f32;
        for _ in 0..count {
            let input: Vec<f32> = (0..480)
                .map(|i| {
                    let n = sample_idx + i;
                    0.25 * (2.0 * core::f32::consts::PI * 440.0 * n as f32 / 48_000.0).sin()
                })
                .collect();
            sample_idx += 480;
            eng.process_block(&input, &mut out, 480);
            for &s in &out {
                let d = (s - last_sample).abs();
                if d > max_delta {
                    max_delta = d;
                }
                last_sample = s;
            }
        }
        if check_clicks {
            assert!(
                max_delta < 0.035,
                "{label} produced audible click (max_delta={max_delta:.4})"
            );
        }
        out
    };

    // Settle steady state.
    let _ = run_blocks(&mut engine, 20, false, "settle");

    // 1. Mute -> smooth 1.5 ms fade-out.
    params.output_muted = 1;
    shared.write_params(&params);
    let muted_out = run_blocks(&mut engine, 4, true, "mute");
    assert!(muted_out.iter().all(|&s| s == 0.0));

    // 2. Unmute -> smooth 1.5 ms fade-in.
    params.output_muted = 0;
    shared.write_params(&params);
    let _ = run_blocks(&mut engine, 6, true, "unmute");

    // 3. VoiceGuard click-ducking OFF -> smooth 6 ms crossfade (no 2 ms lookahead jump).
    params.vg_click_ducking_enabled = 0;
    shared.write_params(&params);
    let _ = run_blocks(&mut engine, 6, true, "vg_click_off");

    // 4. RNNoise OFF -> smooth 6 ms crossfade (no 10 ms latency jump).
    params.suppressor_enabled = 0;
    shared.write_params(&params);
    let _ = run_blocks(&mut engine, 6, true, "rnnoise_off");

    // 5. RNNoise ON -> smooth 6 ms crossfade.
    params.suppressor_enabled = 1;
    shared.write_params(&params);
    let _ = run_blocks(&mut engine, 6, true, "rnnoise_on");
}

#[test]
fn apo_latency_hns_reports_aec3_and_non_480_cushion_accurately() {
    let shared = Arc::new(MappedApoState::new_in_memory());
    let neural = Arc::new(NeuralSharedState::new());
    let aux_ring = Arc::new(AuxRenderRing::default());
    let mut engine = ApoEngine::new(true, neural, aux_ring, Some(Arc::clone(&shared)));

    // 480f: RNNoise (10 ms) + Limiter (0.5 ms) + TruePeakLimiter (2.0 ms) = 12.5 ms (125_000 hns).
    let mut params = ApoParams {
        aec_enabled: 0,
        suppressor_enabled: 1,
        suppressor_model: 0,
        limiter_enabled: 1,
        limiter_careful_output_enabled: 1,
        ..ApoParams::default()
    };
    shared.write_params(&params);
    engine.lock_for_process(48_000, 1, 480);
    assert_eq!(engine.latency_hns(), 125_000);

    // Without careful output (TruePeakLimiter off): 10.0 + 0.5 = 10.5 ms (105_000 hns).
    params.limiter_careful_output_enabled = 0;
    shared.write_params(&params);
    engine.lock_for_process(48_000, 1, 480);
    assert_eq!(engine.latency_hns(), 105_000);

    // 256f with careful output: RNNoise (10 ms) + 480 cushion (10 ms) + Limiter/TP (2.5 ms) = 22.5 ms.
    params.limiter_careful_output_enabled = 1;
    shared.write_params(&params);
    engine.lock_for_process(48_000, 1, 256);
    assert_eq!(engine.latency_hns(), 225_000);

    // AEC3 only @ 480f = 9.0 ms (90_000 hns).
    params.aec_enabled = 1;
    params.suppressor_enabled = 0;
    params.limiter_enabled = 0;
    shared.write_params(&params);
    engine.lock_for_process(48_000, 1, 480);
    assert_eq!(engine.latency_hns(), 90_000);

    // AEC3 only @ 256f = 9.0 ms + 10.0 ms FIFO cushion = 19.0 ms (190_000 hns).
    engine.lock_for_process(48_000, 1, 256);
    assert_eq!(engine.latency_hns(), 190_000);
}

#[test]
fn apo_lazy_neural_requests_only_selected_model_and_auto_makeup_feeds_vad() {
    let shared = Arc::new(MappedApoState::new_in_memory());
    let neural = Arc::new(NeuralSharedState::new());
    let aux_ring = Arc::new(AuxRenderRing::default());
    let mut engine = ApoEngine::new(
        false,
        Arc::clone(&neural),
        aux_ring,
        Some(Arc::clone(&shared)),
    );

    // Default RNNoise + ThresholdOnly gate + auto-makeup off: zero neural requests.
    let mut params = ApoParams {
        suppressor_enabled: 1,
        suppressor_model: 0,
        gate_enabled: 1,
        gate_mode: 0,
        comp_enabled: 1,
        comp_auto_makeup_enabled: 0,
        vg_speech_protection_enabled: 0,
        ..ApoParams::default()
    };
    shared.write_params(&params);
    engine.lock_for_process(48_000, 1, 480);
    assert!(!neural.is_df_ll_requested());
    assert!(!neural.is_df_std_requested());

    let input = vec![0.1_f32; 480];
    let mut output = vec![0.0_f32; 480];
    let mut drained = [0.0_f32; 512];
    engine.process_block(&input, &mut output, 480);
    assert_eq!(neural.vad_ring.pop_into(&mut drained), 0);

    // Enabling Compressor Auto-Makeup feeds VAD ring even with ThresholdOnly gate.
    params.comp_auto_makeup_enabled = 1;
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert_eq!(neural.vad_ring.pop_into(&mut drained), 480);

    // Selecting DeepFilter LL requests ONLY df_ll (not df_std).
    params.suppressor_model = 1;
    shared.write_params(&params);
    engine.process_block(&input, &mut output, 480);
    assert!(neural.is_df_ll_requested());
    assert!(!neural.is_df_std_requested());
}

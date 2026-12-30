//! Shared-memory IPC ABI and file-backed mapping for AudioForge Windows Direct APO.

pub mod abi;
pub mod heartbeat;
pub mod mapping;

pub use abi::{
    default_eq_bands, ApoEqBand, ApoParams, ApoTelemetry, SharedApoState, APO_HEARTBEAT_TIMEOUT_MS,
    APO_SLOT_EFX, APO_SLOT_MFX, APO_SLOT_NONE, APO_SLOT_SFX, APO_STATUS_ACTIVE, APO_STATUS_BYPASS,
    APO_STATUS_FAULT_PASSTHROUGH, APO_STATUS_UNLOADED, EQ_BANDS, MAX_SEQLOCK_READ_RETRIES,
    STATE_ABI_VERSION, STATE_MAGIC, STATE_SDDL,
};
pub use heartbeat::{
    compute_boot_id_hash, current_boot_id_hash, current_tick_ms, is_apo_alive,
    BOOT_EPOCH_TOLERANCE_MS,
};
pub use mapping::{default_state_path, ensure_state_sddl, MappedApoState};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn abi_layout_and_defaults() {
        assert_eq!(size_of::<ApoEqBand>(), 64);
        assert_eq!(align_of::<ApoEqBand>(), 8);
        assert_eq!(size_of::<ApoParams>(), 1600);
        assert_eq!(align_of::<ApoParams>(), 8);
        assert_eq!(size_of::<ApoTelemetry>(), 208);
        assert_eq!(align_of::<ApoTelemetry>(), 8);
        assert_eq!(size_of::<SharedApoState>(), 2352);
        assert!(align_of::<SharedApoState>() >= 8);

        let state = MappedApoState::new_in_memory();
        assert!(state.validate_header());
        assert_eq!(state.state().magic, STATE_MAGIC);
        assert_eq!(state.state().abi_version, STATE_ABI_VERSION);
        assert_eq!(
            state.state().struct_size,
            size_of::<SharedApoState>() as u32
        );

        let params = state.try_read_params().expect("default params read");
        assert_eq!(params.bypass, 0);
        assert_eq!(params.output_muted, 0);
        assert_eq!(params.eq_correction[0].frequency_hz, 80.0);
        assert_eq!(params.eq_correction[0].filter_type, 0);
        assert_eq!(params.eq_correction[9].frequency_hz, 16000.0);
        assert_eq!(params.eq_correction[9].filter_type, 2);
        // Wave 1 opt-in features default off with sane limits.
        assert_eq!(params.df_voice_hold_enabled, 0);
        assert_eq!(params.df_adaptive_ladder_enabled, 0);
        assert_eq!(params.vg_click_ducking_enabled, 0);
        assert_eq!(params.vg_pop_guard_enabled, 0);
        assert_eq!(params.vg_speech_protection_enabled, 0);
        assert_eq!(params.vg_click_max_attenuation_db, 12.0);
        assert_eq!(params.vg_pop_max_hpf_hz, 150.0);
        assert_eq!(params.vg_max_speech_attenuation_db, 15.0);
    }

    #[test]
    fn toggle_output_muted_round_trip() {
        let state = MappedApoState::new_in_memory();
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);
        assert_eq!(state.toggle_output_muted(), Some(true));
        assert_eq!(state.try_read_params().unwrap().output_muted, 1);
        assert_eq!(state.toggle_output_muted(), Some(false));
        assert_eq!(state.try_read_params().unwrap().output_muted, 0);
    }

    #[test]
    fn update_params_concurrent_distinct_fields_never_clobber() {
        const ITERS: u64 = 1_000;
        let state = Arc::new(MappedApoState::new_in_memory());

        let s1 = Arc::clone(&state);
        let t1 = thread::spawn(move || {
            for _ in 0..ITERS {
                s1.update_params(|p| {
                    p.reset_epoch = p.reset_epoch.wrapping_add(1);
                    p.eq_correction[0].gain_db += 1.0;
                });
            }
        });

        let s2 = Arc::clone(&state);
        let t2 = thread::spawn(move || {
            for _ in 0..ITERS {
                s2.update_params(|p| {
                    p.gate_threshold_db -= 0.5;
                    p.eq_correction[1].gain_db += 1.0;
                });
            }
        });

        t1.join().expect("thread 1 panicked");
        t2.join().expect("thread 2 panicked");

        let final_params = state.try_read_params().expect("final params");
        assert_eq!(final_params.reset_epoch, ITERS);
        assert_eq!(final_params.eq_correction[0].gain_db, ITERS as f64);
        assert_eq!(
            final_params.gate_threshold_db,
            ApoParams::default().gate_threshold_db - (ITERS as f64) * 0.5
        );
        assert_eq!(final_params.eq_correction[1].gain_db, ITERS as f64);
    }

    #[test]
    fn seqlock_concurrent_params_and_telemetry_are_consistent() {
        let state = Arc::new(MappedApoState::new_in_memory());
        let done = Arc::new(AtomicBool::new(false));

        let writer_state = Arc::clone(&state);
        let writer_done = Arc::clone(&done);
        let writer = thread::spawn(move || {
            for i in 1_u64..=2_000 {
                let params = ApoParams {
                    reset_epoch: i,
                    gate_threshold_db: -(i as f64),
                    comp_makeup_gain_db: i as f64,
                    ..Default::default()
                };
                writer_state.write_params(&params);

                let telemetry = ApoTelemetry {
                    processed_blocks: i,
                    fault_count: i.wrapping_mul(3),
                    df_voice_hold_restores: i,
                    df_adaptive_stepdowns: i.wrapping_mul(2),
                    ..Default::default()
                };
                writer_state.write_telemetry(&telemetry);
            }
            writer_done.store(true, Ordering::Release);
        });

        let mut observed_params = 0_u64;
        let mut observed_telemetry = 0_u64;
        while !done.load(Ordering::Acquire) {
            if let Some(p) = state.try_read_params() {
                if p.reset_epoch > 0 {
                    assert_eq!(p.gate_threshold_db, -(p.reset_epoch as f64));
                    assert_eq!(p.comp_makeup_gain_db, p.reset_epoch as f64);
                    observed_params += 1;
                }
            }
            if let Some(t) = state.try_read_telemetry() {
                if t.processed_blocks > 0 {
                    assert_eq!(t.fault_count, t.processed_blocks.wrapping_mul(3));
                    assert_eq!(t.df_voice_hold_restores, t.processed_blocks);
                    assert_eq!(t.df_adaptive_stepdowns, t.processed_blocks.wrapping_mul(2));
                    observed_telemetry += 1;
                }
            }
        }
        writer.join().expect("writer thread panicked");

        let final_params = state.try_read_params().expect("final params");
        assert_eq!(final_params.reset_epoch, 2_000);
        let final_telemetry = state.try_read_telemetry().expect("final telemetry");
        assert_eq!(final_telemetry.processed_blocks, 2_000);
        assert!(observed_params > 0 || observed_telemetry > 0 || final_params.reset_epoch == 2_000);
    }

    #[test]
    fn heartbeat_detects_stale_and_rebooted_sessions() {
        let boot_a = compute_boot_id_hash(1_700_000_100_000, 100_000);
        let boot_a_later = compute_boot_id_hash(1_700_000_250_000, 250_000);
        let boot_b = compute_boot_id_hash(1_700_000_250_000, 10_000);
        assert_eq!(boot_a, boot_a_later);
        assert_ne!(boot_a, boot_b);
        assert_ne!(boot_a, 0);

        let mut tel = ApoTelemetry::default();
        assert!(!is_apo_alive(
            &tel,
            10_000,
            boot_a,
            APO_HEARTBEAT_TIMEOUT_MS
        ));

        tel.apo_heartbeat_ms = 10_000;
        tel.boot_id_hash = boot_a;
        // Status still UNLOADED -> inactive.
        assert!(!is_apo_alive(
            &tel,
            10_500,
            boot_a,
            APO_HEARTBEAT_TIMEOUT_MS
        ));

        tel.apo_status = APO_STATUS_ACTIVE;
        assert!(is_apo_alive(&tel, 10_500, boot_a, APO_HEARTBEAT_TIMEOUT_MS));
        assert!(is_apo_alive(&tel, 12_000, boot_a, APO_HEARTBEAT_TIMEOUT_MS));
        // Past max_age_ms -> stale.
        assert!(!is_apo_alive(
            &tel,
            12_001,
            boot_a,
            APO_HEARTBEAT_TIMEOUT_MS
        ));
        // Clock reset after fast reboot -> inactive even if delta would be small.
        assert!(!is_apo_alive(&tel, 500, boot_a, APO_HEARTBEAT_TIMEOUT_MS));
        // Boot epoch difference beyond tolerance -> inactive.
        assert!(!is_apo_alive(
            &tel,
            10_500,
            boot_b,
            APO_HEARTBEAT_TIMEOUT_MS
        ));
        // Uninitialized boot epoch (0) -> inactive.
        assert!(!is_apo_alive(&tel, 10_500, 0, APO_HEARTBEAT_TIMEOUT_MS));
        tel.boot_id_hash = 0;
        assert!(!is_apo_alive(
            &tel,
            10_500,
            boot_a,
            APO_HEARTBEAT_TIMEOUT_MS
        ));
    }

    #[test]
    fn heartbeat_boot_epoch_is_continuous_across_30s_midpoint() {
        // Straddle the old 30s bucket rounding midpoint (15_000 ms).
        let boot_before_midpoint = compute_boot_id_hash(1_700_000_014_999, 0);
        let boot_after_midpoint = compute_boot_id_hash(1_700_000_015_001, 0);
        assert_eq!(boot_before_midpoint, 1_700_000_014_999);
        assert_eq!(boot_after_midpoint, 1_700_000_015_001);

        let tel = ApoTelemetry {
            apo_heartbeat_ms: 10_000,
            boot_id_hash: boot_before_midpoint,
            apo_status: APO_STATUS_ACTIVE,
            ..Default::default()
        };
        assert!(is_apo_alive(
            &tel,
            10_500,
            boot_after_midpoint,
            APO_HEARTBEAT_TIMEOUT_MS
        ));
        // Exact tolerance boundary is accepted; +1 ms beyond is rejected.
        assert!(is_apo_alive(
            &tel,
            10_500,
            boot_before_midpoint + BOOT_EPOCH_TOLERANCE_MS,
            APO_HEARTBEAT_TIMEOUT_MS
        ));
        assert!(!is_apo_alive(
            &tel,
            10_500,
            boot_before_midpoint + BOOT_EPOCH_TOLERANCE_MS + 1,
            APO_HEARTBEAT_TIMEOUT_MS
        ));
        // Underflow clamps to 1 rather than reserved 0.
        assert_eq!(compute_boot_id_hash(100, 500), 1);
    }

    #[test]
    fn temp_file_mapping_round_trips_params_and_telemetry() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "audioforge-apo-ipc-test-{}-{nonce}",
            std::process::id()
        ));
        let path = dir.join("state.bin");

        {
            let writer = MappedApoState::open_or_create(&path, false).expect("open_or_create");
            assert!(writer.validate_header());
            let params = ApoParams {
                aec_enabled: 1,
                aec_suppression_mode: 2,
                df_voice_hold_enabled: 1,
                vg_click_ducking_enabled: 1,
                vg_pop_max_hpf_hz: 175.0,
                reset_epoch: 42,
                ..Default::default()
            };
            writer.write_params(&params);

            let tel = ApoTelemetry {
                apo_status: APO_STATUS_ACTIVE,
                active_slot: APO_SLOT_MFX,
                sample_rate: 48_000,
                channels: 1,
                df_adaptive_tier: 2,
                vg_click_reduction_db: 4.5,
                vg_speech_blend_ratio: 0.25,
                ..Default::default()
            };
            writer.write_telemetry(&tel);
        }

        let reader = MappedApoState::open_existing(&path).expect("open_existing");
        assert!(reader.validate_header());
        let params = reader.try_read_params().expect("read params");
        assert_eq!(params.aec_enabled, 1);
        assert_eq!(params.aec_suppression_mode, 2);
        assert_eq!(params.df_voice_hold_enabled, 1);
        assert_eq!(params.vg_click_ducking_enabled, 1);
        assert_eq!(params.vg_pop_max_hpf_hz, 175.0);
        assert_eq!(params.reset_epoch, 42);

        let tel = reader.try_read_telemetry().expect("read telemetry");
        assert_eq!(tel.apo_status, APO_STATUS_ACTIVE);
        assert_eq!(tel.active_slot, APO_SLOT_MFX);
        assert_eq!(tel.sample_rate, 48_000);
        assert_eq!(tel.df_adaptive_tier, 2);
        assert_eq!(tel.vg_click_reduction_db, 4.5);
        assert_eq!(tel.vg_speech_blend_ratio, 0.25);

        assert_eq!(reader.toggle_output_muted(), Some(true));
        drop(reader);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

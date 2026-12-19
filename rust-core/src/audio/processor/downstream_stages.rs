//! Shared downstream DSP stage sequence (`de-esser -> correction EQ -> tone EQ -> compressor -> warmth -> limiter`).
//!
//! Both the live loop (`DownstreamChain`) and the offline simulator
//! (`OfflineDspBlockProcessor`) run this sequence verbatim so stage order,
//! limiter feedback wiring, and activity-aware compressor entry never drift.

use crate::dsp::{
    AutoMakeupActivityInput, Compressor, DeEsser, Limiter, ParametricEQ, WarmthProcessor,
};

// RT_REGION_START: downstream_stages
pub(super) struct DownstreamStages<'a> {
    pub(super) deesser: &'a mut DeEsser,
    pub(super) correction_eq: &'a mut ParametricEQ,
    pub(super) tone_eq: &'a mut ParametricEQ,
    pub(super) compressor: &'a mut Compressor,
    pub(super) warmth: &'a mut WarmthProcessor,
    pub(super) limiter: &'a mut Limiter,
}

pub(super) struct DownstreamStageConfig {
    pub(super) deesser_active: bool,
    pub(super) compressor_active: bool,
    pub(super) limiter_enabled: bool,
    pub(super) limiter_feedback_db: Option<f64>,
    pub(super) compressor_activity: Option<AutoMakeupActivityInput>,
}

fn process_pre_compressor_stages(
    deesser: &mut DeEsser,
    correction_eq: &mut ParametricEQ,
    tone_eq: &mut ParametricEQ,
    deesser_active: bool,
    buffer: &mut [f32],
) {
    if deesser_active {
        deesser.process_block_inplace(buffer);
    }
    correction_eq.process_block_inplace(buffer);
    tone_eq.process_block_inplace(buffer);
}

fn process_compressor_stage(
    compressor: &mut Compressor,
    active: bool,
    limiter_feedback_db: Option<f64>,
    activity: Option<AutoMakeupActivityInput>,
    buffer: &mut [f32],
) {
    if !active {
        return;
    }
    if let Some(feedback_db) = limiter_feedback_db {
        compressor.set_limiter_feedback_gain_reduction_db(feedback_db);
    }
    match activity {
        Some(input) => compressor.process_block_inplace_with_activity_control(buffer, Some(input)),
        None => compressor.process_block_inplace(buffer),
    }
}

/// Process a block through the canonical downstream stage order, invoking
/// `before_limiter` immediately before the lookahead limiter runs.
pub(super) fn process_downstream_stages<F>(
    stages: DownstreamStages<'_>,
    config: DownstreamStageConfig,
    buffer: &mut [f32],
    mut before_limiter: F,
) where
    F: FnMut(&[f32]),
{
    process_pre_compressor_stages(
        stages.deesser,
        stages.correction_eq,
        stages.tone_eq,
        config.deesser_active,
        buffer,
    );
    process_compressor_stage(
        stages.compressor,
        config.compressor_active,
        config.limiter_feedback_db,
        config.compressor_activity,
        buffer,
    );
    stages.warmth.process_block_inplace(buffer);
    before_limiter(buffer);
    if config.limiter_enabled {
        stages.limiter.process_block_inplace(buffer);
    }
}
// RT_REGION_END: downstream_stages

//! Standalone transactional Windows APO registration, `AUDCLNT_STREAMOPTIONS_RAW`
//! bypass defense, and self-healing controller for AudioForge.

pub mod canary;
pub mod clsid;
pub mod journal;
pub mod raw_policy;
pub mod registry;
pub mod tasks;

pub use tasks::stage_apo_binaries;

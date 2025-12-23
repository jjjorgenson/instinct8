//! Salience extraction and scoring for SFHM.
//!
//! Uses Agent-as-Judge approach with GPT-4o to answer the key question:
//! "Would removing this information prevent completing the task?"

mod judge;

pub use judge::{ExtractionResult, SalienceJudge};

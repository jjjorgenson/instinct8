//! Data models for the H-MEM hierarchy.
//!
//! This module defines the four memory layers:
//! - [`TaskIntent`] - Layer 1: Protected Core (goal, constraints, success criteria)
//! - [`WorkStream`] - Layer 2: Subdomains of work
//! - [`Milestone`] - Layer 3: Completed work summaries
//! - [`Episode`] - Layer 4: Individual actions

mod common;
mod task_intent;
mod work_stream;
mod milestone;
mod episode;

pub use common::*;
pub use task_intent::*;
pub use work_stream::*;
pub use milestone::*;
pub use episode::*;

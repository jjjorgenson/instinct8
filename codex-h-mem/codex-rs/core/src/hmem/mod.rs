//! H-MEM Integration Module
//!
//! This module provides the bridge between Codex's core systems
//! and the H-MEM hierarchical memory storage.
//!
//! ## Integration Points
//!
//! 1. **Episode Capture** - Hooks into `ContextManager::record_items()` to capture
//!    episodes as they are recorded.
//!
//! 2. **Context Injection** - Hooks into `get_history_for_prompt()` to inject
//!    the Protected Core and milestone summaries into prompts.
//!
//! 3. **Compaction Enhancement** - Hooks into `compact.rs` to promote episodes
//!    to milestones during compaction.
//!
//! 4. **Offboarding** - Post-turn hook to evaluate offboarding triggers.

mod manager;
mod traits;
mod config;

pub use manager::HMemManager;
pub use traits::{EpisodeCapture, ContextInjector};
pub use config::HMemConfig;

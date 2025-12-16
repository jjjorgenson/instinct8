//! Traits for H-MEM integration.
//!
//! These traits define the interfaces for hooking H-MEM into
//! the existing Codex infrastructure.
//!
//! Note: These traits use `Send` only (not `Sync`) because the underlying
//! SQLite connection pool is not Sync-safe. The actual async operations
//! are performed through direct method calls on HMemManager.

use codex_protocol::models::ResponseItem;

/// Trait for capturing episodes from ResponseItems.
///
/// Implementations of this trait are called when items are recorded
/// in the ContextManager. The trait methods are synchronous and queue
/// episodes for later async processing.
pub trait EpisodeCapture: Send {
    /// Called when a ResponseItem is recorded.
    ///
    /// # Arguments
    /// * `item` - The ResponseItem being recorded
    /// * `turn_id` - The current turn identifier
    fn on_item_recorded(&self, item: &ResponseItem, turn_id: &str);

    /// Check if there are episodes ready for promotion to a milestone.
    fn has_promotable_episodes(&self) -> bool;

    /// Get the number of unpromoted episodes.
    fn unpromoted_episode_count(&self) -> usize;
}

/// Trait for injecting H-MEM context into prompts.
///
/// Implementations generate the Protected Core and relevant
/// milestone summaries to prepend to the conversation history.
pub trait ContextInjector: Send {
    /// Generate the context prefix from H-MEM layers.
    ///
    /// This should include:
    /// - Protected Core (goal, constraints, success criteria)
    /// - Active work streams summary
    /// - Recent milestone summaries
    ///
    /// # Arguments
    /// * `history` - The current conversation history (for reference)
    ///
    /// # Returns
    /// A string to prepend to the prompt, or empty if nothing to inject.
    fn generate_context_prefix(&self, history: &[ResponseItem]) -> String;

    /// Get the estimated token count of the injected context.
    fn estimate_injection_tokens(&self) -> i64;
}

/// Trait for milestone promotion during compaction.
pub trait MilestonePromoter: Send {
    /// Promote accumulated episodes to a new milestone.
    ///
    /// This is called during compaction to create a milestone
    /// summarizing the episodes since the last milestone.
    ///
    /// # Arguments
    /// * `summary` - The LLM-generated summary from compaction
    ///
    /// # Returns
    /// The ID of the created milestone, if any.
    fn promote_to_milestone(&self, summary: &str) -> Option<String>;

    /// Get episodes that should be included in the next milestone.
    fn get_promotable_episode_ids(&self) -> Vec<String>;
}

/// Trait for offboarding decisions.
pub trait OffboardEvaluator: Send {
    /// Evaluate whether offboarding should occur.
    ///
    /// Checks the three hybrid triggers:
    /// - Token threshold
    /// - Time decay
    /// - Milestone completion
    ///
    /// # Returns
    /// True if offboarding should be triggered.
    fn should_offboard(&self) -> bool;

    /// Execute the offboarding operation.
    ///
    /// # Returns
    /// The number of items offboarded and tokens freed.
    fn execute_offboard(&self) -> (usize, i64);
}

/// Combined trait for full H-MEM functionality.
pub trait HMemIntegration: EpisodeCapture + ContextInjector + MilestonePromoter + OffboardEvaluator {
    /// Initialize H-MEM for a new session.
    fn initialize_session(&self, session_id: &str, initial_goal: Option<&str>);

    /// Update the task intent goal.
    fn update_goal(&self, new_goal: &str, rationale: &str);

    /// Mark the current work stream as completed.
    fn complete_current_work_stream(&self);

    /// Start a new work stream.
    fn start_work_stream(&self, name: &str);
}

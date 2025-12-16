//! Hybrid memory offboarding engine.
//!
//! Uses three triggers to determine when to offboard memory:
//! 1. Token threshold (default: 80% of context window)
//! 2. Time-based decay (default: 30 minutes)
//! 3. Milestone completion

use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

use crate::budget::{LayerBudgetManager, LayerUsage};
use crate::models::{Episode, HMemId, MemoryLayer, Milestone, NodeStatus, WorkStream};

/// Configuration for the offboarding engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OffboardConfig {
    /// Token threshold as percentage of context window (default: 0.80).
    pub token_threshold_percent: f64,

    /// Time window for decay-based offboarding in minutes (default: 30).
    pub decay_window_minutes: u64,

    /// Check interval for decay in milliseconds (default: 5000).
    pub decay_check_interval_ms: u64,

    /// Auto-archive completed milestones (default: true).
    pub auto_archive_milestones: bool,

    /// Delay before archiving completed milestones in minutes (default: 5).
    pub milestone_archive_delay_minutes: u64,

    /// Target percentage after offboarding (default: 0.70).
    pub target_after_offboard_percent: f64,
}

impl Default for OffboardConfig {
    fn default() -> Self {
        Self {
            token_threshold_percent: 0.80,
            decay_window_minutes: 30,
            decay_check_interval_ms: 5000,
            auto_archive_milestones: true,
            milestone_archive_delay_minutes: 5,
            target_after_offboard_percent: 0.70,
        }
    }
}

/// Priority for offboarding candidates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffboardPriority {
    /// Triggered by token pressure.
    TokenPressure,
    /// Triggered by time decay.
    TimeBased,
    /// Triggered by milestone completion.
    MilestoneComplete,
}

/// A candidate for offboarding.
#[derive(Debug, Clone)]
pub struct OffboardCandidate {
    /// ID of the item to offboard.
    pub id: HMemId,
    /// Memory layer of the item.
    pub layer: MemoryLayer,
    /// Token count of the item.
    pub token_count: usize,
    /// Why this item was selected.
    pub priority: OffboardPriority,
}

/// Type of trigger that initiated offboarding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffboardTrigger {
    TokenThreshold,
    TimeDecay,
    MilestoneComplete,
}

/// Decision from the offboarding engine.
#[derive(Debug, Clone, Default)]
pub struct OffboardDecision {
    /// Candidates to offboard.
    pub candidates: Vec<OffboardCandidate>,
    /// Whether token threshold was triggered.
    pub token_triggered: bool,
    /// Whether time decay was triggered.
    pub decay_triggered: bool,
    /// Whether milestone completion was triggered.
    pub milestone_triggered: bool,
}

impl OffboardDecision {
    /// Get the primary trigger type.
    pub fn primary_trigger(&self) -> Option<OffboardTrigger> {
        if self.token_triggered {
            Some(OffboardTrigger::TokenThreshold)
        } else if self.milestone_triggered {
            Some(OffboardTrigger::MilestoneComplete)
        } else if self.decay_triggered {
            Some(OffboardTrigger::TimeDecay)
        } else {
            None
        }
    }

    /// Get total tokens that would be freed.
    pub fn total_tokens(&self) -> usize {
        self.candidates.iter().map(|c| c.token_count).sum()
    }

    /// Remove duplicates and sort by priority.
    pub fn finalize(&mut self) {
        // Remove duplicates by ID
        let mut seen = std::collections::HashSet::new();
        self.candidates.retain(|c| seen.insert(c.id));

        // Sort by layer priority (episodes first), then by token count (largest first)
        self.candidates.sort_by(|a, b| {
            a.layer
                .offboard_priority()
                .cmp(&b.layer.offboard_priority())
                .then_with(|| b.token_count.cmp(&a.token_count))
        });
    }
}

/// Context for offboarding decisions.
pub struct HierarchicalContext<'a> {
    pub work_streams: &'a [WorkStream],
    pub milestones: &'a [Milestone],
    pub episodes: &'a [Episode],
    pub current_usage: LayerUsage,
}

impl<'a> HierarchicalContext<'a> {
    /// Get all episodes.
    pub fn episodes(&self) -> impl Iterator<Item = &Episode> {
        self.episodes.iter()
    }

    /// Get all milestones.
    pub fn milestones(&self) -> impl Iterator<Item = &Milestone> {
        self.milestones.iter()
    }

    /// Get all work streams.
    pub fn work_streams(&self) -> impl Iterator<Item = &WorkStream> {
        self.work_streams.iter()
    }

    /// Get episodes for a specific milestone.
    pub fn episodes_for_milestone(&self, milestone_id: &HMemId) -> impl Iterator<Item = &Episode> {
        self.episodes
            .iter()
            .filter(move |e| e.milestone_id.as_ref() == Some(milestone_id))
    }
}

/// Engine for making offboarding decisions.
pub struct OffboardDecisionEngine {
    config: OffboardConfig,
    budget_manager: LayerBudgetManager,
    last_decay_check: Instant,
}

impl OffboardDecisionEngine {
    /// Create a new offboarding engine.
    pub fn new(config: OffboardConfig, budget_manager: LayerBudgetManager) -> Self {
        Self {
            config,
            budget_manager,
            last_decay_check: Instant::now(),
        }
    }

    /// Check all three hybrid triggers and return offboard candidates.
    pub fn evaluate_triggers(&mut self, context: &HierarchicalContext) -> OffboardDecision {
        let mut decision = OffboardDecision::default();

        // 1. Token threshold check
        if let Some(token_candidates) = self.check_token_threshold(context) {
            decision.token_triggered = true;
            decision.candidates.extend(token_candidates);
        }

        // 2. Time-based decay check
        if self.should_check_decay() {
            if let Some(decay_candidates) = self.check_time_decay(context) {
                decision.decay_triggered = true;
                decision.candidates.extend(decay_candidates);
            }
            self.last_decay_check = Instant::now();
        }

        // 3. Milestone completion check
        if let Some(milestone_candidates) = self.check_completed_milestones(context) {
            decision.milestone_triggered = true;
            decision.candidates.extend(milestone_candidates);
        }

        // Deduplicate and prioritize
        decision.finalize();
        decision
    }

    /// Check if we should run the decay check.
    fn should_check_decay(&self) -> bool {
        self.last_decay_check.elapsed()
            >= Duration::from_millis(self.config.decay_check_interval_ms)
    }

    /// Check token threshold trigger.
    fn check_token_threshold(&self, context: &HierarchicalContext) -> Option<Vec<OffboardCandidate>> {
        let current_tokens = context.current_usage.total();

        if !self
            .budget_manager
            .is_over_threshold(current_tokens, self.config.token_threshold_percent)
        {
            return None;
        }

        // Calculate how many tokens to free (target: 70% capacity after offboard)
        let tokens_to_free = self
            .budget_manager
            .tokens_to_free(current_tokens, self.config.target_after_offboard_percent);

        Some(self.select_candidates_by_priority(context, tokens_to_free))
    }

    /// Check time-based decay trigger.
    fn check_time_decay(&self, context: &HierarchicalContext) -> Option<Vec<OffboardCandidate>> {
        let threshold_minutes = self.config.decay_window_minutes as i64;

        let stale_episodes: Vec<_> = context
            .episodes()
            .filter(|e| e.is_stale(threshold_minutes))
            .filter(|e| !e.is_compacted)
            .map(|e| OffboardCandidate {
                id: e.id,
                layer: MemoryLayer::Episode,
                token_count: e.token_budget.total_tokens as usize,
                priority: OffboardPriority::TimeBased,
            })
            .collect();

        if stale_episodes.is_empty() {
            None
        } else {
            Some(stale_episodes)
        }
    }

    /// Check completed milestones trigger.
    fn check_completed_milestones(
        &self,
        context: &HierarchicalContext,
    ) -> Option<Vec<OffboardCandidate>> {
        if !self.config.auto_archive_milestones {
            return None;
        }

        let archive_threshold_minutes = self.config.milestone_archive_delay_minutes as i64;

        let mut candidates = Vec::new();

        for milestone in context.milestones() {
            // Skip already archived
            if milestone.is_archived {
                continue;
            }

            // Check if milestone is from a completed work stream
            let is_completed = context
                .work_streams()
                .any(|ws| ws.id == milestone.work_stream_id && ws.status == NodeStatus::Completed);

            if !is_completed {
                continue;
            }

            // Check if enough time has passed since completion
            if let Some(ref completed_at) = milestone.archived_at {
                if let Ok(completed) = chrono::DateTime::parse_from_rfc3339(completed_at) {
                    let elapsed = chrono::Utc::now().signed_duration_since(completed);
                    if elapsed.num_minutes() < archive_threshold_minutes {
                        continue;
                    }
                }
            }

            // Add the milestone
            candidates.push(OffboardCandidate {
                id: milestone.id,
                layer: MemoryLayer::Milestone,
                token_count: milestone.token_budget.total_tokens as usize,
                priority: OffboardPriority::MilestoneComplete,
            });

            // Add all its episodes
            for episode in context.episodes_for_milestone(&milestone.id) {
                candidates.push(OffboardCandidate {
                    id: episode.id,
                    layer: MemoryLayer::Episode,
                    token_count: episode.token_budget.total_tokens as usize,
                    priority: OffboardPriority::MilestoneComplete,
                });
            }
        }

        if candidates.is_empty() {
            None
        } else {
            Some(candidates)
        }
    }

    /// Select candidates by priority: Episodes first (oldest), then Milestones.
    fn select_candidates_by_priority(
        &self,
        context: &HierarchicalContext,
        tokens_needed: usize,
    ) -> Vec<OffboardCandidate> {
        let mut candidates = Vec::new();
        let mut tokens_collected = 0;

        // Priority 1: Oldest non-compacted episodes first
        let mut episodes: Vec<_> = context
            .episodes()
            .filter(|e| !e.is_compacted)
            .collect();
        episodes.sort_by(|a, b| a.created_at.cmp(&b.created_at));

        for episode in episodes {
            if tokens_collected >= tokens_needed {
                break;
            }
            let token_count = episode.token_budget.total_tokens as usize;
            candidates.push(OffboardCandidate {
                id: episode.id,
                layer: MemoryLayer::Episode,
                token_count,
                priority: OffboardPriority::TokenPressure,
            });
            tokens_collected += token_count;
        }

        // Priority 2: Old milestones (if still need tokens)
        if tokens_collected < tokens_needed {
            let mut milestones: Vec<_> = context
                .milestones()
                .filter(|m| !m.is_archived)
                .collect();
            milestones.sort_by(|a, b| a.created_at.cmp(&b.created_at));

            for milestone in milestones {
                if tokens_collected >= tokens_needed {
                    break;
                }
                let token_count = milestone.token_budget.total_tokens as usize;
                candidates.push(OffboardCandidate {
                    id: milestone.id,
                    layer: MemoryLayer::Milestone,
                    token_count,
                    priority: OffboardPriority::TokenPressure,
                });
                tokens_collected += token_count;
            }
        }

        // Priority 3: Inactive work stream summaries (if still need tokens)
        if tokens_collected < tokens_needed {
            let inactive_threshold = self.config.decay_window_minutes as i64;
            let mut streams: Vec<_> = context
                .work_streams()
                .filter(|s| s.is_inactive(inactive_threshold))
                .filter(|s| s.status != NodeStatus::InProgress)
                .collect();
            streams.sort_by(|a, b| a.last_activity.cmp(&b.last_activity));

            for stream in streams {
                if tokens_collected >= tokens_needed {
                    break;
                }
                let token_count = stream.token_budget.total_tokens as usize;
                candidates.push(OffboardCandidate {
                    id: stream.id,
                    layer: MemoryLayer::WorkStream,
                    token_count,
                    priority: OffboardPriority::TokenPressure,
                });
                tokens_collected += token_count;
            }
        }

        // NEVER offboard Task Intent

        candidates
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::LayerTokenBudgets;

    #[test]
    fn test_offboard_decision_finalize() {
        let mut decision = OffboardDecision {
            candidates: vec![
                OffboardCandidate {
                    id: HMemId::new(),
                    layer: MemoryLayer::Milestone,
                    token_count: 100,
                    priority: OffboardPriority::TokenPressure,
                },
                OffboardCandidate {
                    id: HMemId::new(),
                    layer: MemoryLayer::Episode,
                    token_count: 50,
                    priority: OffboardPriority::TimeBased,
                },
            ],
            token_triggered: true,
            decay_triggered: false,
            milestone_triggered: false,
        };

        decision.finalize();

        // Episodes should come before Milestones
        assert_eq!(decision.candidates[0].layer, MemoryLayer::Episode);
        assert_eq!(decision.candidates[1].layer, MemoryLayer::Milestone);
    }

    #[test]
    fn test_token_threshold_not_triggered() {
        let config = OffboardConfig::default();
        let budget_manager = LayerBudgetManager::new(LayerTokenBudgets::default(), 100_000);
        let mut engine = OffboardDecisionEngine::new(config, budget_manager);

        let context = HierarchicalContext {
            work_streams: &[],
            milestones: &[],
            episodes: &[],
            current_usage: LayerUsage {
                task_intent: 5_000,
                work_streams: 10_000,
                milestones: 15_000,
                episodes: 30_000, // Total: 60,000 (60% - under 80% threshold)
            },
        };

        let decision = engine.evaluate_triggers(&context);

        assert!(!decision.token_triggered);
        assert!(decision.candidates.is_empty());
    }
}

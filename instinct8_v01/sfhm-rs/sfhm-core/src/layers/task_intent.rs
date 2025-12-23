//! TaskIntent Layer (L1) - Protected core that is NEVER compressed.
//!
//! Contains:
//! - Original goal
//! - Goal updates with rationale
//! - Hard constraints
//! - Success criteria

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::base::{Layer, LayerStats, LayerType};
use crate::compression::TokenCounter;

/// A goal update with rationale.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoalUpdate {
    /// The new goal statement.
    pub goal: String,

    /// Why the goal changed.
    pub rationale: String,

    /// When the update occurred.
    pub timestamp: DateTime<Utc>,

    /// Turn ID that triggered the update.
    pub source_turn: Option<u64>,
}

/// A success criterion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuccessCriterion {
    /// Description of the criterion.
    pub description: String,

    /// Whether it has been met.
    pub met: bool,

    /// When it was marked as met (if applicable).
    pub met_at: Option<DateTime<Utc>>,
}

/// TaskIntent Layer - The protected core.
///
/// Budget: 10% of context window
/// Compression: NEVER compressed
pub struct TaskIntentLayer {
    /// Layer statistics.
    stats: LayerStats,

    /// Token counter.
    token_counter: TokenCounter,

    /// Original goal statement.
    original_goal: Option<String>,

    /// Current goal (may differ from original).
    current_goal: Option<String>,

    /// History of goal updates.
    goal_updates: Vec<GoalUpdate>,

    /// Hard constraints.
    constraints: Vec<String>,

    /// Success criteria.
    success_criteria: Vec<SuccessCriterion>,
}

impl TaskIntentLayer {
    /// Create a new TaskIntent layer.
    pub fn new(context_window: usize, token_counter: TokenCounter) -> Self {
        Self {
            stats: LayerStats::new(LayerType::TaskIntent, context_window),
            token_counter,
            original_goal: None,
            current_goal: None,
            goal_updates: Vec::new(),
            constraints: Vec::new(),
            success_criteria: Vec::new(),
        }
    }

    /// Initialize with goal and constraints.
    pub fn initialize(
        &mut self,
        goal: String,
        constraints: Vec<String>,
        success_criteria: Option<Vec<String>>,
    ) {
        self.original_goal = Some(goal.clone());
        self.current_goal = Some(goal);
        self.constraints = constraints;

        if let Some(criteria) = success_criteria {
            self.success_criteria = criteria
                .into_iter()
                .map(|desc| SuccessCriterion {
                    description: desc,
                    met: false,
                    met_at: None,
                })
                .collect();
        }

        self.update_token_count();
    }

    /// Add a goal update.
    pub fn add_goal_update(&mut self, new_goal: String, rationale: String, source_turn: Option<u64>) {
        let update = GoalUpdate {
            goal: new_goal.clone(),
            rationale,
            timestamp: Utc::now(),
            source_turn,
        };
        self.goal_updates.push(update);
        self.current_goal = Some(new_goal);
        self.update_token_count();
    }

    /// Add a constraint.
    pub fn add_constraint(&mut self, constraint: String) {
        if !self.constraints.contains(&constraint) {
            self.constraints.push(constraint);
            self.update_token_count();
        }
    }

    /// Mark a success criterion as met.
    pub fn mark_criterion_met(&mut self, index: usize) -> bool {
        if let Some(criterion) = self.success_criteria.get_mut(index) {
            criterion.met = true;
            criterion.met_at = Some(Utc::now());
            true
        } else {
            false
        }
    }

    /// Get the current goal.
    pub fn get_current_goal(&self) -> Option<&str> {
        self.current_goal.as_deref()
    }

    /// Get all constraints.
    pub fn get_constraints(&self) -> &[String] {
        &self.constraints
    }

    /// Get salience context for other layers.
    pub fn get_salience_context(&self) -> SalienceContext {
        SalienceContext {
            current_goal: self.current_goal.clone().unwrap_or_default(),
            constraints: self.constraints.clone(),
            success_criteria: self
                .success_criteria
                .iter()
                .filter(|c| !c.met)
                .map(|c| c.description.clone())
                .collect(),
        }
    }

    fn update_token_count(&mut self) {
        let content = self.render(None);
        self.stats.current_tokens = self.token_counter.count(&content);
        self.stats.item_count = 1 + self.constraints.len() + self.success_criteria.len();
        self.stats.update_utilization();
    }
}

/// Context provided to other layers for salience scoring.
#[derive(Debug, Clone)]
pub struct SalienceContext {
    pub current_goal: String,
    pub constraints: Vec<String>,
    pub success_criteria: Vec<String>,
}

impl Layer for TaskIntentLayer {
    fn layer_type(&self) -> LayerType {
        LayerType::TaskIntent
    }

    fn stats(&self) -> &LayerStats {
        &self.stats
    }

    fn compress(&mut self, _target_tokens: usize) -> usize {
        // TaskIntent is NEVER compressed
        0
    }

    fn render(&self, _max_tokens: Option<usize>) -> String {
        let mut parts = vec!["=== PROTECTED CORE (Layer 1 - Never Compressed) ===".to_string()];

        // Original goal
        if let Some(ref goal) = self.original_goal {
            parts.push(format!("ORIGINAL GOAL: {}", goal));
        }

        // Goal updates
        if !self.goal_updates.is_empty() {
            parts.push("\nGOAL UPDATES:".to_string());
            for update in &self.goal_updates {
                parts.push(format!(
                    "  [{}] {} (Reason: {})",
                    update.timestamp.format("%Y-%m-%d %H:%M"),
                    update.goal,
                    update.rationale
                ));
            }
        }

        // Current goal if different
        if self.current_goal != self.original_goal {
            if let Some(ref goal) = self.current_goal {
                parts.push(format!("\nCURRENT GOAL: {}", goal));
            }
        }

        // Constraints
        if !self.constraints.is_empty() {
            parts.push("\nCONSTRAINTS:".to_string());
            for (i, constraint) in self.constraints.iter().enumerate() {
                parts.push(format!("  {}. {}", i + 1, constraint));
            }
        }

        // Success criteria
        if !self.success_criteria.is_empty() {
            parts.push("\nSUCCESS CRITERIA:".to_string());
            for criterion in &self.success_criteria {
                let status = if criterion.met { "[x]" } else { "[ ]" };
                parts.push(format!("  {} {}", status, criterion.description));
            }
        }

        parts.join("\n")
    }

    fn reset(&mut self) {
        self.original_goal = None;
        self.current_goal = None;
        self.goal_updates.clear();
        self.constraints.clear();
        self.success_criteria.clear();
        self.stats.current_tokens = 0;
        self.stats.item_count = 0;
        self.stats.utilization = 0.0;
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "original_goal": self.original_goal,
            "current_goal": self.current_goal,
            "goal_updates": self.goal_updates,
            "constraints": self.constraints,
            "success_criteria": self.success_criteria,
            "stats": {
                "current_tokens": self.stats.current_tokens,
                "budget_tokens": self.stats.budget_tokens,
                "utilization": self.stats.utilization,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_intent_never_compresses() {
        let counter = TokenCounter::new();
        let mut layer = TaskIntentLayer::new(128000, counter);

        layer.initialize(
            "Build a REST API".to_string(),
            vec!["Must use Rust".to_string()],
            None,
        );

        // Compression should return 0 (nothing freed)
        let freed = layer.compress(0);
        assert_eq!(freed, 0);

        // Goal should still be present
        assert_eq!(layer.get_current_goal(), Some("Build a REST API"));
    }

    #[test]
    fn test_goal_updates() {
        let counter = TokenCounter::new();
        let mut layer = TaskIntentLayer::new(128000, counter);

        layer.initialize("Initial goal".to_string(), vec![], None);

        layer.add_goal_update(
            "Updated goal".to_string(),
            "Requirements changed".to_string(),
            Some(5),
        );

        assert_eq!(layer.get_current_goal(), Some("Updated goal"));
        assert_eq!(layer.goal_updates.len(), 1);
    }
}

//! Layer 1: Task Intent (Protected Core)
//!
//! High-level goal like "Refactor auth module to OAuth 2.1" + constraints + success criteria.
//! This layer is NEVER compressed or offboarded.

use serde::{Deserialize, Serialize};
use super::{Decision, HMemId, NodeStatus, TokenBudget};

/// Task Intent - the top-level goal for a coding session.
///
/// This corresponds to the Protected Core - it stores the
/// goal and constraints that should NEVER be compressed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskIntent {
    /// Unique identifier.
    pub id: HMemId,
    /// Session identifier (maps to ConversationId).
    pub session_id: String,
    /// When this was created (ISO 8601).
    pub created_at: String,
    /// When this was last updated (ISO 8601).
    pub updated_at: String,

    /// The high-level goal statement.
    pub goal_statement: String,

    /// Original goal (preserved even after updates).
    pub original_goal_statement: Option<String>,

    /// Success criteria for this task.
    pub success_criteria: Vec<String>,

    /// Hard constraints that must always be followed.
    /// These are NEVER compressed - they form the Protected Core.
    pub constraints: Vec<String>,

    /// Current status.
    pub status: NodeStatus,

    /// Key decisions that evolved the goal.
    pub goal_decisions: Vec<Decision>,

    /// Token tracking.
    pub token_budget: TokenBudget,
}

impl TaskIntent {
    /// Create a new task intent.
    pub fn new(
        session_id: impl Into<String>,
        goal_statement: impl Into<String>,
        constraints: Vec<String>,
        success_criteria: Vec<String>,
    ) -> Self {
        let goal = goal_statement.into();
        let now = chrono::Utc::now().to_rfc3339();

        Self {
            id: HMemId::new(),
            session_id: session_id.into(),
            created_at: now.clone(),
            updated_at: now,
            goal_statement: goal.clone(),
            original_goal_statement: Some(goal),
            success_criteria,
            constraints,
            status: NodeStatus::Active,
            goal_decisions: Vec::new(),
            token_budget: TokenBudget::default(),
        }
    }

    /// Update the goal with tracking.
    pub fn update_goal(&mut self, new_goal: impl Into<String>, rationale: impl Into<String>) {
        let new = new_goal.into();
        let decision = Decision::new(
            format!("Goal updated to: {}", new),
            rationale,
        );

        self.goal_decisions.push(decision);
        self.goal_statement = new;
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }

    /// Add a constraint.
    pub fn add_constraint(&mut self, constraint: impl Into<String>) {
        self.constraints.push(constraint.into());
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }

    /// Add a success criterion.
    pub fn add_success_criterion(&mut self, criterion: impl Into<String>) {
        self.success_criteria.push(criterion.into());
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }

    /// Mark as completed.
    pub fn complete(&mut self) {
        self.status = NodeStatus::Completed;
        self.updated_at = chrono::Utc::now().to_rfc3339();
    }

    /// Render as protected core block (never compressed).
    pub fn render_protected_core(&self) -> String {
        let constraints_str = if self.constraints.is_empty() {
            "  (none specified)".to_string()
        } else {
            self.constraints
                .iter()
                .map(|c| format!("  - {}", c))
                .collect::<Vec<_>>()
                .join("\n")
        };

        let criteria_str = if self.success_criteria.is_empty() {
            "  (none specified)".to_string()
        } else {
            self.success_criteria
                .iter()
                .enumerate()
                .map(|(i, c)| format!("  {}. {}", i + 1, c))
                .collect::<Vec<_>>()
                .join("\n")
        };

        let decisions_str = if self.goal_decisions.is_empty() {
            "  (none yet)".to_string()
        } else {
            self.goal_decisions
                .iter()
                .map(|d| format!("  - {} (Rationale: {})", d.decision, d.rationale))
                .collect::<Vec<_>>()
                .join("\n")
        };

        format!(
            r#"PROTECTED CORE (AUTHORITATIVE - Never forget these):
================================================
Original Goal: {}
Current Goal: {}

Hard Constraints (MUST FOLLOW):
{}

Success Criteria:
{}

Key Decisions Made:
{}

Last Updated: {}
================================================

INSTRUCTION: Always prioritize the CURRENT GOAL and HARD CONSTRAINTS above all else.
If there's any ambiguity, refer back to this Protected Core as the source of truth."#,
            self.original_goal_statement
                .as_deref()
                .unwrap_or(&self.goal_statement),
            self.goal_statement,
            constraints_str,
            criteria_str,
            decisions_str,
            self.updated_at,
        )
    }

    /// Estimate token count for the protected core.
    pub fn estimate_tokens(&self) -> i64 {
        // Rough estimate: ~4 chars per token
        let text = self.render_protected_core();
        (text.len() / 4) as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_task_intent_creation() {
        let intent = TaskIntent::new(
            "session-123",
            "Refactor auth module to OAuth 2.1",
            vec!["Must maintain backward compatibility".to_string()],
            vec!["All tests pass".to_string(), "OAuth 2.1 compliant".to_string()],
        );

        assert_eq!(intent.goal_statement, "Refactor auth module to OAuth 2.1");
        assert_eq!(intent.constraints.len(), 1);
        assert_eq!(intent.success_criteria.len(), 2);
        assert_eq!(intent.status, NodeStatus::Active);
    }

    #[test]
    fn test_goal_update_tracking() {
        let mut intent = TaskIntent::new(
            "session-123",
            "Original goal",
            vec![],
            vec![],
        );

        intent.update_goal("Updated goal", "User requested change");

        assert_eq!(intent.goal_statement, "Updated goal");
        assert_eq!(intent.original_goal_statement, Some("Original goal".to_string()));
        assert_eq!(intent.goal_decisions.len(), 1);
    }
}

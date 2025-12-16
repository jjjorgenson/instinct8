//! Layer 2: Work Streams (Category Layer)
//!
//! Subdomains like "Token Management", "API Integration", "Test Updates".

use serde::{Deserialize, Serialize};
use super::{HMemId, NodeStatus, TokenBudget};

/// Work Stream - a subdomain of work within a task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkStream {
    /// Unique identifier.
    pub id: HMemId,
    /// Parent task intent ID.
    pub task_intent_id: HMemId,
    /// When this was created (ISO 8601).
    pub created_at: String,
    /// When this was last updated (ISO 8601).
    pub updated_at: String,

    /// Short name for the work stream.
    pub name: String,

    /// Longer description.
    pub description: Option<String>,

    /// Current status.
    pub status: NodeStatus,

    /// Priority (higher = more important).
    pub priority: i32,

    /// Display ordering.
    pub sort_order: i32,

    /// IDs of work streams this depends on (DAG).
    pub depends_on: Vec<HMemId>,

    /// Progress tracking.
    pub completed_milestones: i32,
    pub total_milestones: i32,

    /// Token tracking.
    pub token_budget: TokenBudget,

    /// Last activity timestamp.
    pub last_activity: String,
}

impl WorkStream {
    /// Create a new work stream.
    pub fn new(task_intent_id: HMemId, name: impl Into<String>) -> Self {
        let now = chrono::Utc::now().to_rfc3339();

        Self {
            id: HMemId::new(),
            task_intent_id,
            created_at: now.clone(),
            updated_at: now.clone(),
            name: name.into(),
            description: None,
            status: NodeStatus::Pending,
            priority: 0,
            sort_order: 0,
            depends_on: Vec::new(),
            completed_milestones: 0,
            total_milestones: 0,
            token_budget: TokenBudget::default(),
            last_activity: now,
        }
    }

    /// Set the description.
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Set the priority.
    pub fn with_priority(mut self, priority: i32) -> Self {
        self.priority = priority;
        self
    }

    /// Add a dependency.
    pub fn add_dependency(&mut self, dependency_id: HMemId) {
        if !self.depends_on.contains(&dependency_id) {
            self.depends_on.push(dependency_id);
        }
    }

    /// Check if all dependencies are completed.
    pub fn dependencies_satisfied(&self, completed_ids: &[HMemId]) -> bool {
        self.depends_on.iter().all(|dep| completed_ids.contains(dep))
    }

    /// Calculate progress percentage.
    pub fn progress_percent(&self) -> f32 {
        if self.total_milestones == 0 {
            0.0
        } else {
            (self.completed_milestones as f32 / self.total_milestones as f32) * 100.0
        }
    }

    /// Start working on this stream.
    pub fn start(&mut self) {
        self.status = NodeStatus::InProgress;
        self.touch();
    }

    /// Mark a milestone as completed.
    pub fn complete_milestone(&mut self) {
        self.completed_milestones += 1;
        if self.completed_milestones >= self.total_milestones {
            self.status = NodeStatus::Completed;
        }
        self.touch();
    }

    /// Add a milestone to track.
    pub fn add_milestone(&mut self) {
        self.total_milestones += 1;
        self.touch();
    }

    /// Block this work stream.
    pub fn block(&mut self) {
        self.status = NodeStatus::Blocked;
        self.touch();
    }

    /// Mark as inactive (for summarization).
    pub fn is_inactive(&self, threshold_minutes: i64) -> bool {
        if let Ok(last) = chrono::DateTime::parse_from_rfc3339(&self.last_activity) {
            let elapsed = chrono::Utc::now().signed_duration_since(last);
            elapsed.num_minutes() > threshold_minutes
        } else {
            false
        }
    }

    /// Update the last activity timestamp.
    pub fn touch(&mut self) {
        let now = chrono::Utc::now().to_rfc3339();
        self.last_activity = now.clone();
        self.updated_at = now;
    }

    /// Render a summary for context.
    pub fn render_summary(&self) -> String {
        let status_icon = match self.status {
            NodeStatus::Pending => "[ ]",
            NodeStatus::InProgress => "[~]",
            NodeStatus::Completed => "[x]",
            NodeStatus::Blocked => "[!]",
            _ => "[-]",
        };

        let progress = self.progress_percent();
        let desc = self.description.as_deref().unwrap_or("");

        format!(
            "{} {} ({:.0}% complete){}",
            status_icon,
            self.name,
            progress,
            if desc.is_empty() { String::new() } else { format!(" - {}", desc) }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_work_stream_creation() {
        let task_id = HMemId::new();
        let stream = WorkStream::new(task_id, "Token Management");

        assert_eq!(stream.name, "Token Management");
        assert_eq!(stream.status, NodeStatus::Pending);
        assert_eq!(stream.progress_percent(), 0.0);
    }

    #[test]
    fn test_progress_tracking() {
        let task_id = HMemId::new();
        let mut stream = WorkStream::new(task_id, "API Integration");

        stream.add_milestone();
        stream.add_milestone();
        stream.add_milestone();

        assert_eq!(stream.total_milestones, 3);
        assert_eq!(stream.progress_percent(), 0.0);

        stream.complete_milestone();
        assert!((stream.progress_percent() - 33.33).abs() < 1.0);

        stream.complete_milestone();
        stream.complete_milestone();
        assert_eq!(stream.status, NodeStatus::Completed);
    }
}

//! Layer 3: Milestone Summaries (Memory Trace Layer)
//!
//! Completed work like "Implemented refresh token rotation" + key decisions + affected files.

use serde::{Deserialize, Serialize};
use super::{Decision, HMemId, TokenBudget};

/// Milestone - a completed unit of work with captured decisions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Milestone {
    /// Unique identifier.
    pub id: HMemId,
    /// Parent work stream ID.
    pub work_stream_id: HMemId,
    /// When this was created (ISO 8601).
    pub created_at: String,

    /// Summary of what was accomplished.
    pub summary: String,

    /// Key decisions made during this milestone.
    pub decisions: Vec<Decision>,

    /// Files that were created/modified/deleted.
    pub affected_files: Vec<AffectedFile>,

    /// Importance score for retrieval (0.0-1.0).
    pub importance_score: f64,

    /// Recency score (decays over time).
    pub recency_score: f64,

    /// Whether this milestone has been archived.
    pub is_archived: bool,
    /// When this was archived (ISO 8601).
    pub archived_at: Option<String>,

    /// Number of episodes that contributed to this milestone.
    pub episode_count: i32,

    /// Token tracking.
    pub token_budget: TokenBudget,

    /// Embedding vector for semantic search (RAPTOR-style).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    /// Model used to generate embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
}

/// A file affected by a milestone.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AffectedFile {
    /// File path.
    pub path: String,
    /// Type of change.
    pub change_type: FileChangeType,
}

/// Type of file change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeType {
    Created,
    Modified,
    Deleted,
}

impl FileChangeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Modified => "modified",
            Self::Deleted => "deleted",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "created" => Some(Self::Created),
            "modified" => Some(Self::Modified),
            "deleted" => Some(Self::Deleted),
            _ => None,
        }
    }
}

impl Milestone {
    /// Create a new milestone.
    pub fn new(work_stream_id: HMemId, summary: impl Into<String>) -> Self {
        Self {
            id: HMemId::new(),
            work_stream_id,
            created_at: chrono::Utc::now().to_rfc3339(),
            summary: summary.into(),
            decisions: Vec::new(),
            affected_files: Vec::new(),
            importance_score: 0.5,
            recency_score: 1.0,
            is_archived: false,
            archived_at: None,
            episode_count: 0,
            token_budget: TokenBudget::default(),
            embedding: None,
            embedding_model: None,
        }
    }

    /// Add a decision to this milestone.
    pub fn add_decision(&mut self, decision: Decision) {
        self.decisions.push(decision);
    }

    /// Add an affected file.
    pub fn add_affected_file(&mut self, path: impl Into<String>, change_type: FileChangeType) {
        self.affected_files.push(AffectedFile {
            path: path.into(),
            change_type,
        });
    }

    /// Set the importance score.
    pub fn with_importance(mut self, score: f64) -> Self {
        self.importance_score = score.clamp(0.0, 1.0);
        self
    }

    /// Decay the recency score (called periodically).
    pub fn decay_recency(&mut self, factor: f64) {
        self.recency_score *= factor;
    }

    /// Archive this milestone.
    pub fn archive(&mut self) {
        self.is_archived = true;
        self.archived_at = Some(chrono::Utc::now().to_rfc3339());
    }

    /// Unarchive this milestone (for hydration).
    pub fn unarchive(&mut self) {
        self.is_archived = false;
        self.archived_at = None;
        self.recency_score = 0.5; // Partial recency restore
    }

    /// Combined relevance score for retrieval.
    pub fn relevance_score(&self) -> f64 {
        // Weighted combination of importance and recency
        (self.importance_score * 0.6) + (self.recency_score * 0.4)
    }

    /// Increment episode count.
    pub fn add_episode(&mut self) {
        self.episode_count += 1;
    }

    /// Render a summary for context.
    pub fn render_summary(&self) -> String {
        let mut parts = vec![format!("- {}", self.summary)];

        if !self.affected_files.is_empty() {
            let files: Vec<&str> = self.affected_files.iter().map(|f| f.path.as_str()).collect();
            parts.push(format!("  Files: {}", files.join(", ")));
        }

        if !self.decisions.is_empty() {
            parts.push("  Decisions:".to_string());
            for d in &self.decisions {
                parts.push(format!("    - {}", d.decision));
            }
        }

        parts.join("\n")
    }

    /// Estimate token count.
    pub fn estimate_tokens(&self) -> i64 {
        let text = self.render_summary();
        (text.len() / 4) as i64
    }

    /// Render text for embedding generation.
    pub fn render_for_embedding(&self) -> String {
        let mut parts = vec![self.summary.clone()];

        if !self.decisions.is_empty() {
            for d in &self.decisions {
                parts.push(d.decision.clone());
            }
        }

        if !self.affected_files.is_empty() {
            let files: Vec<&str> = self.affected_files.iter().map(|f| f.path.as_str()).collect();
            parts.push(format!("Files: {}", files.join(", ")));
        }

        parts.join(" ")
    }

    /// Set embedding.
    pub fn set_embedding(&mut self, embedding: Vec<f32>, model: &str) {
        self.embedding = Some(embedding);
        self.embedding_model = Some(model.to_string());
    }

    /// Check if embedding is available.
    pub fn has_embedding(&self) -> bool {
        self.embedding.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_milestone_creation() {
        let ws_id = HMemId::new();
        let milestone = Milestone::new(ws_id, "Implemented refresh token rotation");

        assert_eq!(milestone.summary, "Implemented refresh token rotation");
        assert!(!milestone.is_archived);
        assert_eq!(milestone.recency_score, 1.0);
    }

    #[test]
    fn test_relevance_scoring() {
        let ws_id = HMemId::new();
        let mut milestone = Milestone::new(ws_id, "Test milestone")
            .with_importance(0.8);

        assert!((milestone.relevance_score() - 0.88).abs() < 0.01);

        milestone.decay_recency(0.5);
        assert!((milestone.relevance_score() - 0.68).abs() < 0.01);
    }

    #[test]
    fn test_archival() {
        let ws_id = HMemId::new();
        let mut milestone = Milestone::new(ws_id, "Test");

        milestone.archive();
        assert!(milestone.is_archived);
        assert!(milestone.archived_at.is_some());

        milestone.unarchive();
        assert!(!milestone.is_archived);
        assert!(milestone.archived_at.is_none());
    }
}

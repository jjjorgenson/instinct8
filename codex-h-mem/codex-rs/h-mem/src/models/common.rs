//! Common types shared across H-MEM layers.

use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Unique identifier using UUIDv7 for time-ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct HMemId(Uuid);

impl HMemId {
    /// Create a new time-ordered ID.
    pub fn new() -> Self {
        Self(Uuid::now_v7())
    }

    /// Parse from string.
    pub fn from_string(s: &str) -> Result<Self, uuid::Error> {
        Ok(Self(Uuid::parse_str(s)?))
    }

    /// Get the underlying UUID.
    pub fn as_uuid(&self) -> Uuid {
        self.0
    }

    /// Convert to string representation.
    pub fn to_string(&self) -> String {
        self.0.to_string()
    }
}

impl Default for HMemId {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Display for HMemId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl From<Uuid> for HMemId {
    fn from(uuid: Uuid) -> Self {
        Self(uuid)
    }
}

/// Status for hierarchical nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    /// Not yet started.
    Pending,
    /// Currently being worked on.
    InProgress,
    /// Successfully completed.
    Completed,
    /// Blocked by dependencies or issues.
    Blocked,
    /// Abandoned or cancelled.
    Abandoned,
    /// Active (for Task Intent).
    Active,
}

impl Default for NodeStatus {
    fn default() -> Self {
        Self::Pending
    }
}

impl NodeStatus {
    /// Convert to string for storage.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Blocked => "blocked",
            Self::Abandoned => "abandoned",
            Self::Active => "active",
        }
    }

    /// Parse from string.
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "pending" => Some(Self::Pending),
            "in_progress" => Some(Self::InProgress),
            "completed" => Some(Self::Completed),
            "blocked" => Some(Self::Blocked),
            "abandoned" => Some(Self::Abandoned),
            "active" => Some(Self::Active),
            _ => None,
        }
    }
}

/// Token count summary for context budgeting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TokenBudget {
    /// Total tokens used at this layer.
    pub total_tokens: i64,
    /// Tokens in protected/non-compressible content.
    pub protected_tokens: i64,
    /// Tokens in compressible content.
    pub compressible_tokens: i64,
}

impl TokenBudget {
    /// Create a new token budget.
    pub fn new(total: i64, protected: i64, compressible: i64) -> Self {
        Self {
            total_tokens: total,
            protected_tokens: protected,
            compressible_tokens: compressible,
        }
    }

    /// Add another budget to this one.
    pub fn add(&mut self, other: &TokenBudget) {
        self.total_tokens += other.total_tokens;
        self.protected_tokens += other.protected_tokens;
        self.compressible_tokens += other.compressible_tokens;
    }

    /// Check if this budget exceeds a limit.
    pub fn exceeds(&self, limit: i64) -> bool {
        self.total_tokens > limit
    }
}

/// A key decision made during task execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Decision {
    /// The decision that was made.
    pub decision: String,
    /// Why this decision was made.
    pub rationale: String,
    /// When this decision was made (ISO 8601).
    pub timestamp: String,
    /// The episode ID that triggered this decision (if any).
    pub episode_id: Option<HMemId>,
}

impl Decision {
    /// Create a new decision.
    pub fn new(decision: impl Into<String>, rationale: impl Into<String>) -> Self {
        Self {
            decision: decision.into(),
            rationale: rationale.into(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            episode_id: None,
        }
    }

    /// Create a decision linked to an episode.
    pub fn with_episode(
        decision: impl Into<String>,
        rationale: impl Into<String>,
        episode_id: HMemId,
    ) -> Self {
        Self {
            decision: decision.into(),
            rationale: rationale.into(),
            timestamp: chrono::Utc::now().to_rfc3339(),
            episode_id: Some(episode_id),
        }
    }
}

/// Memory layer identifier for offboarding and budgeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryLayer {
    /// Layer 1: Task Intent (Protected Core).
    TaskIntent,
    /// Layer 2: Work Streams.
    WorkStream,
    /// Layer 3: Milestones.
    Milestone,
    /// Layer 4: Episodes.
    Episode,
}

impl MemoryLayer {
    /// Get the string representation.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TaskIntent => "task_intent",
            Self::WorkStream => "work_stream",
            Self::Milestone => "milestone",
            Self::Episode => "episode",
        }
    }

    /// Get the priority for offboarding (lower = offboard first).
    pub fn offboard_priority(&self) -> u8 {
        match self {
            Self::Episode => 1,     // Offboard first
            Self::Milestone => 2,   // Offboard second
            Self::WorkStream => 3,  // Offboard third
            Self::TaskIntent => 255, // Never offboard
        }
    }
}

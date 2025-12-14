//! Error types for H-MEM operations.

use thiserror::Error;

/// Result type for H-MEM operations.
pub type Result<T> = std::result::Result<T, HMemError>;

/// Errors that can occur in H-MEM operations.
#[derive(Error, Debug)]
pub enum HMemError {
    /// SQLite storage error.
    #[error("SQLite storage error: {0}")]
    Storage(#[from] rusqlite::Error),

    /// Serialization error.
    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// UUID parsing error.
    #[error("UUID parsing error: {0}")]
    UuidParse(#[from] uuid::Error),

    /// Budget exceeded for a memory layer.
    #[error("Budget exceeded for layer {layer}: needed {needed} tokens, available {available}")]
    BudgetExceeded {
        layer: String,
        needed: usize,
        available: usize,
    },

    /// Episode not found.
    #[error("Episode not found: {0}")]
    EpisodeNotFound(String),

    /// Milestone not found.
    #[error("Milestone not found: {0}")]
    MilestoneNotFound(String),

    /// Work stream not found.
    #[error("Work stream not found: {0}")]
    WorkStreamNotFound(String),

    /// Task intent not found.
    #[error("Task intent not found for session: {0}")]
    TaskIntentNotFound(String),

    /// Hydration failed.
    #[error("Hydration failed: {0}")]
    HydrationFailed(String),

    /// Summary generation failed.
    #[error("Summary generation failed: {0}")]
    SummarizationFailed(String),

    /// Invalid state transition.
    #[error("Invalid state transition from {from} to {to}")]
    InvalidStateTransition { from: String, to: String },

    /// Configuration error.
    #[error("Configuration error: {0}")]
    Configuration(String),

    /// IO error.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Embedding generation error.
    #[error("Embedding error: {0}")]
    Embedding(String),
}

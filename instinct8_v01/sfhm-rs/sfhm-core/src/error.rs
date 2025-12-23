//! Error types for SFHM.

use thiserror::Error;

/// SFHM error type.
#[derive(Error, Debug)]
pub enum Error {
    /// Memory manager not initialized.
    #[error("Memory manager not initialized. Call initialize() first.")]
    NotInitialized,

    /// Invalid layer operation.
    #[error("Invalid layer operation: {0}")]
    InvalidLayerOperation(String),

    /// Token budget exceeded.
    #[error("Token budget exceeded: {current} > {budget}")]
    BudgetExceeded { current: usize, budget: usize },

    /// Compression failed.
    #[error("Compression failed: {0}")]
    CompressionFailed(String),

    /// Salience extraction failed.
    #[error("Salience extraction failed: {0}")]
    SalienceExtractionFailed(String),

    /// OpenAI API error.
    #[error("OpenAI API error: {0}")]
    OpenAIError(String),

    /// Serialization error.
    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),

    /// HTTP error.
    #[error("HTTP error: {0}")]
    HttpError(#[from] reqwest::Error),

    /// IO error.
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    /// Generic error.
    #[error("{0}")]
    Other(String),
}

/// Result type alias for SFHM operations.
pub type Result<T> = std::result::Result<T, Error>;

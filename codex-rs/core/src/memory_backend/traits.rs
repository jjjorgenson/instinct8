//! Traits and types for memory backend abstraction.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// A single item retrieved from long-term memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedContext {
    /// The content of the retrieved memory
    pub content: String,
    /// Relevance score (0.0 to 1.0)
    pub score: f32,
    /// Tags associated with this memory
    pub tags: Vec<String>,
    /// Source project (if project-specific)
    pub project: Option<String>,
    /// Timestamp when this was stored
    pub timestamp: Option<String>,
}

/// An item to be stored in long-term memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryItem {
    /// The content to store
    pub content: String,
    /// Tags for categorization and filtering
    pub tags: Vec<String>,
    /// Optional metadata as JSON
    pub metadata: Option<serde_json::Value>,
}

/// Result type for memory operations
pub type MemoryResult<T> = Result<T, MemoryError>;

/// Errors that can occur during memory operations
#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    #[error("Failed to index item: {0}")]
    IndexError(String),

    #[error("Failed to retrieve context: {0}")]
    RetrievalError(String),

    #[error("Storage error: {0}")]
    StorageError(String),

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("GraphRAG not available")]
    NotAvailable,
}

/// Trait for long-term memory backends.
///
/// Implementations can use different storage systems (GraphRAG, vector DBs, etc.)
/// while presenting a unified interface to the rest of the system.
#[async_trait]
pub trait MemoryBackend: Send + Sync {
    /// Index a new item into long-term memory.
    ///
    /// # Arguments
    /// * `item` - The memory item to store
    /// * `project` - Optional project path for project-specific storage
    async fn index_item(
        &self,
        item: MemoryItem,
        project: Option<&Path>,
    ) -> MemoryResult<()>;

    /// Index content from a tool output.
    ///
    /// This is a convenience method for indexing tool call results.
    ///
    /// # Arguments
    /// * `tool_name` - Name of the tool that produced this output
    /// * `content` - The output content
    /// * `project` - Optional project path
    async fn index_tool_output(
        &self,
        tool_name: &str,
        content: &str,
        project: Option<&Path>,
    ) -> MemoryResult<()> {
        let item = MemoryItem {
            content: content.to_string(),
            tags: vec!["tool_output".to_string(), tool_name.to_string()],
            metadata: Some(serde_json::json!({
                "tool": tool_name,
                "type": "tool_output"
            })),
        };
        self.index_item(item, project).await
    }

    /// Retrieve relevant context for a query.
    ///
    /// # Arguments
    /// * `query` - The search query
    /// * `project` - Optional project path to filter results
    /// * `limit` - Maximum number of results to return
    ///
    /// # Returns
    /// A vector of retrieved contexts, sorted by relevance
    async fn retrieve(
        &self,
        query: &str,
        project: Option<&Path>,
        limit: usize,
    ) -> MemoryResult<Vec<RetrievedContext>>;

    /// List stored memories with optional filtering.
    ///
    /// # Arguments
    /// * `project` - Optional project path to filter
    /// * `tags` - Optional tags to filter by
    /// * `limit` - Maximum number of results
    async fn list(
        &self,
        project: Option<&Path>,
        tags: Option<&[String]>,
        limit: usize,
    ) -> MemoryResult<Vec<RetrievedContext>>;

    /// Persist any pending changes to storage.
    async fn persist(&self) -> MemoryResult<()>;

    /// Check if the backend is available and initialized.
    fn is_available(&self) -> bool;
}

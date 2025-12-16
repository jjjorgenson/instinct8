//! Embedding generation infrastructure for semantic retrieval.
//!
//! This module provides a pluggable interface for embedding generation,
//! inspired by RAPTOR's model-agnostic approach. Embeddings are used for
//! semantic similarity search across milestones and episodes.

mod openai;
mod cache;

pub use openai::OpenAIEmbeddings;
pub use cache::EmbeddingCache;

use crate::error::Result;
use async_trait::async_trait;

/// Trait for embedding generation (RAPTOR-style pluggable models).
///
/// Implementations can use any embedding model:
/// - OpenAI text-embedding-3-small/large
/// - Anthropic embeddings (future)
/// - Local models (future)
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Generate embedding for a single text.
    async fn embed(&self, text: &str) -> Result<Vec<f32>>;

    /// Batch embed multiple texts (more efficient for bulk operations).
    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>>;

    /// Embedding dimension (e.g., 1536 for OpenAI text-embedding-3-small).
    fn dimension(&self) -> usize;

    /// Model identifier for cache keying and provenance tracking.
    fn model_id(&self) -> &str;
}

/// Configuration for embedding providers.
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// Whether embeddings are enabled.
    pub enabled: bool,
    /// Provider to use ("openai", "anthropic", etc.)
    pub provider: String,
    /// Model name within the provider.
    pub model: String,
    /// Whether to cache embeddings to avoid re-computation.
    pub cache_embeddings: bool,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            cache_embeddings: true,
        }
    }
}

impl EmbeddingConfig {
    /// Create an enabled configuration with OpenAI defaults.
    pub fn openai() -> Self {
        Self {
            enabled: true,
            provider: "openai".to_string(),
            model: "text-embedding-3-small".to_string(),
            cache_embeddings: true,
        }
    }
}

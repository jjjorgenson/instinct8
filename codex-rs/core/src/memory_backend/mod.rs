//! Memory backend module for long-term storage.
//!
//! This module provides an abstraction for persistent memory storage that agents
//! can use across coding sessions. It supports:
//! - Indexing tool outputs and important decisions
//! - Retrieving relevant past context for current queries
//! - Hybrid storage with project-specific and global knowledge graphs
//! - OpenAI embeddings for semantic search

mod traits;
mod graphrag_client;

pub use traits::{MemoryBackend, MemoryError, MemoryItem, MemoryResult, RetrievedContext};
pub use graphrag_client::{GraphRAGClient, GraphRAGConfig};

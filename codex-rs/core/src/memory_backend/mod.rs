//! Memory backend module for long-term storage using GraphRAG.
//!
//! This module provides an abstraction for persistent memory storage that agents
//! can use across coding sessions. It supports:
//! - Indexing tool outputs and important decisions
//! - Retrieving relevant past context for current queries
//! - Hybrid storage with project-specific and global knowledge graphs

mod traits;

#[cfg(feature = "graphrag")]
mod graphrag_client;

pub use traits::{MemoryBackend, RetrievedContext, MemoryItem};

#[cfg(feature = "graphrag")]
pub use graphrag_client::GraphRAGClient;

//! H-MEM: Hierarchical Memory Storage for Coding Agents
//!
//! This crate provides a SQLite-backed storage layer for the H-MEM
//! (Hierarchical Memory) architecture, designed to prevent goal drift
//! in long-running LLM agent conversations.
//!
//! ## Memory Layers
//!
//! H-MEM organizes memory into 4 hierarchical layers:
//!
//! 1. **Task Intent** (Protected Core) - High-level goal, constraints, success criteria
//!    - Budget: 10% of context window
//!    - NEVER compressed or offboarded
//!
//! 2. **Work Streams** - Subdomains of work (e.g., "Token Management", "API Integration")
//!    - Budget: 15% of context window
//!    - Summarized when inactive
//!
//! 3. **Milestones** - Completed work summaries with key decisions and affected files
//!    - Budget: 25% of context window
//!    - Keep recent, archive old
//!
//! 4. **Episodes** - Individual actions (tool calls, reasoning, messages)
//!    - Budget: 50% of context window
//!    - Most transient, offboard first
//!
//! ## Hybrid Offboarding
//!
//! Memory is offboarded using three triggers:
//! - Token threshold (default: 80% of context window)
//! - Time-based decay (default: 30 minutes)
//! - Milestone completion

pub mod models;
pub mod store;
pub mod offboard;
pub mod budget;
pub mod retrieval;
pub mod error;
pub mod embeddings;
pub mod semantic;

pub use models::*;
pub use store::HMemStore;
pub use offboard::{OffboardConfig, OffboardDecisionEngine, OffboardDecision};
pub use budget::{LayerTokenBudgets, LayerBudgetManager};
pub use retrieval::{
    MemoryRetriever, HydrationManager,
    ScoredMilestone, ScoredEpisode, QueryContext, RelevantMemories,
    combined_relevance_score,
};
pub use error::{HMemError, Result};
pub use embeddings::{EmbeddingProvider, EmbeddingConfig, OpenAIEmbeddings, EmbeddingCache};
pub use semantic::{SemanticSearch, SemanticSearchConfig, cosine_similarity};

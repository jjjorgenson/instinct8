//! SFHM Core - Salience-First Hierarchical Memory
//!
//! A 5-layer hierarchical memory system for LLM context compression
//! with Agent-as-Judge salience scoring at its core.
//!
//! # Architecture
//!
//! The memory system consists of 5 layers with fixed budget allocations:
//!
//! - **L1 TaskIntent (10%)**: Goals, constraints - NEVER compressed
//! - **L2 SalienceCore (25%)**: Agent-as-Judge extracted salient info
//! - **L3 CodeGraph (15%)**: Structured code knowledge
//! - **L4 WorkStream (20%)**: Active context, recent turns
//! - **L5 Episodes (30%)**: Compressed history
//!
//! # Example
//!
//! ```rust,no_run
//! use sfhm_core::{MemoryManager, MemoryConfig};
//!
//! #[tokio::main]
//! async fn main() -> anyhow::Result<()> {
//!     let config = MemoryConfig::default();
//!     let mut manager = MemoryManager::new(config);
//!
//!     manager.initialize(
//!         "Build a REST API",
//!         vec!["Must use Rust".to_string()],
//!     );
//!
//!     manager.ingest_turn(Turn {
//!         id: 1,
//!         role: Role::User,
//!         content: "Help me create an endpoint".to_string(),
//!         ..Default::default()
//!     });
//!
//!     let context = manager.build_context(None)?;
//!     println!("{}", context);
//!
//!     Ok(())
//! }
//! ```

pub mod compression;
pub mod layers;
pub mod salience;

mod error;
mod manager;
mod types;

pub use error::{Error, Result};
pub use manager::{MemoryConfig, MemoryManager, MemoryStats};
pub use types::{Role, Turn};

// Re-export layer types
pub use layers::{
    CodeEntity, CodeGraphLayer, CodeRelation, Episode, EpisodesLayer, LayerStats, LayerType,
    SalientItem, SalienceCategory, SalienceCoreLayer, TaskIntentLayer, WorkStatus,
    WorkStreamLayer,
};

// Re-export compression types
pub use compression::{TokenBudgetManager, TokenCounter};

// Re-export salience types
pub use salience::{ExtractionResult, SalienceJudge};

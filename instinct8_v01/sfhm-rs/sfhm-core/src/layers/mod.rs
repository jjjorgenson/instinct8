//! Memory layers for SFHM.
//!
//! 5-layer hierarchical memory system:
//! - L1 TaskIntent (10%): Goals, constraints - NEVER compressed
//! - L2 SalienceCore (25%): Agent-as-Judge extracted salient info
//! - L3 CodeGraph (15%): Structured code knowledge
//! - L4 WorkStream (20%): Active context, recent turns
//! - L5 Episodes (30%): Compressed history

mod base;
mod code_graph;
mod episodes;
mod salience_core;
mod task_intent;
mod workstream;

pub use base::{Layer, LayerStats, LayerType};
pub use code_graph::{CodeEntity, CodeGraphLayer, CodeRelation, EntityType, RelationType};
pub use episodes::{Episode, EpisodesLayer};
pub use salience_core::{SalientItem, SalienceCategory, SalienceCoreLayer};
pub use task_intent::{GoalUpdate, SuccessCriterion, TaskIntentLayer};
pub use workstream::{ActiveFile, RecentTurn, WorkStatus, WorkStreamItem, WorkStreamLayer};

//! Base types for memory layers.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Layer types with their budget allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerType {
    /// L1: Task intent - goals, constraints. NEVER compressed.
    TaskIntent,
    /// L2: Salience core - Agent-as-Judge extracted info.
    SalienceCore,
    /// L3: Code graph - structured code knowledge.
    CodeGraph,
    /// L4: Work stream - active context, recent turns.
    WorkStream,
    /// L5: Episodes - compressed history.
    Episodes,
}

impl LayerType {
    /// Get the layer's priority level (1 = highest priority).
    pub fn level(&self) -> u8 {
        match self {
            LayerType::TaskIntent => 1,
            LayerType::SalienceCore => 2,
            LayerType::CodeGraph => 3,
            LayerType::WorkStream => 4,
            LayerType::Episodes => 5,
        }
    }

    /// Get the layer's budget percentage (0.0 to 1.0).
    pub fn budget_percentage(&self) -> f64 {
        match self {
            LayerType::TaskIntent => 0.10,   // 10%
            LayerType::SalienceCore => 0.25, // 25%
            LayerType::CodeGraph => 0.15,    // 15%
            LayerType::WorkStream => 0.20,   // 20%
            LayerType::Episodes => 0.30,     // 30%
        }
    }

    /// Whether this layer can be compressed.
    pub fn can_compress(&self) -> bool {
        !matches!(self, LayerType::TaskIntent)
    }

    /// Get all layer types in priority order.
    pub fn all() -> &'static [LayerType] {
        &[
            LayerType::TaskIntent,
            LayerType::SalienceCore,
            LayerType::CodeGraph,
            LayerType::WorkStream,
            LayerType::Episodes,
        ]
    }

    /// Get layers in compression order (compress first → last).
    pub fn compression_order() -> &'static [LayerType] {
        &[
            LayerType::Episodes,
            LayerType::WorkStream,
            LayerType::CodeGraph,
            LayerType::SalienceCore,
            // TaskIntent is never compressed
        ]
    }
}

impl std::fmt::Display for LayerType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LayerType::TaskIntent => write!(f, "TaskIntent"),
            LayerType::SalienceCore => write!(f, "SalienceCore"),
            LayerType::CodeGraph => write!(f, "CodeGraph"),
            LayerType::WorkStream => write!(f, "WorkStream"),
            LayerType::Episodes => write!(f, "Episodes"),
        }
    }
}

/// Statistics for a memory layer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerStats {
    /// Layer type.
    pub layer_type: LayerType,

    /// Current token usage.
    pub current_tokens: usize,

    /// Budget in tokens.
    pub budget_tokens: usize,

    /// Current utilization (0.0 to 1.0).
    pub utilization: f64,

    /// Number of items in the layer.
    pub item_count: usize,

    /// Last compression timestamp.
    pub last_compression: Option<DateTime<Utc>>,
}

impl LayerStats {
    /// Create new layer stats.
    pub fn new(layer_type: LayerType, context_window: usize) -> Self {
        let budget_tokens = (context_window as f64 * layer_type.budget_percentage()) as usize;
        Self {
            layer_type,
            current_tokens: 0,
            budget_tokens,
            utilization: 0.0,
            item_count: 0,
            last_compression: None,
        }
    }

    /// Update utilization based on current tokens.
    pub fn update_utilization(&mut self) {
        self.utilization = if self.budget_tokens > 0 {
            self.current_tokens as f64 / self.budget_tokens as f64
        } else {
            0.0
        };
    }
}

/// Trait for memory layers.
pub trait Layer: Send + Sync {
    /// Get the layer type.
    fn layer_type(&self) -> LayerType;

    /// Get current statistics.
    fn stats(&self) -> &LayerStats;

    /// Compress the layer to target token count.
    /// Returns the number of tokens freed.
    fn compress(&mut self, target_tokens: usize) -> usize;

    /// Render the layer content as a string.
    fn render(&self, max_tokens: Option<usize>) -> String;

    /// Reset the layer to initial state.
    fn reset(&mut self);

    /// Convert to JSON for serialization.
    fn to_json(&self) -> serde_json::Value;
}

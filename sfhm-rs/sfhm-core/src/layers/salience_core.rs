//! SalienceCore Layer (L2) - Agent-as-Judge extracted salient information.
//!
//! Budget: 25% of context window
//! Contains information extracted using the key question:
//! "Would removing this information prevent completing the task?"

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::base::{Layer, LayerStats, LayerType};
use crate::compression::TokenCounter;
use crate::salience::{ExtractionResult, SalienceJudge};

/// Category of salient information.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SalienceCategory {
    /// Hard constraint - highest priority.
    Constraint,
    /// Key decision made during task.
    Decision,
    /// Important factual information.
    Fact,
    /// Significant tool output.
    ToolOutput,
}

impl SalienceCategory {
    /// Get the priority weight for this category.
    pub fn priority_weight(&self) -> f64 {
        match self {
            SalienceCategory::Constraint => 1.0,
            SalienceCategory::Decision => 0.9,
            SalienceCategory::Fact => 0.7,
            SalienceCategory::ToolOutput => 0.5,
        }
    }
}

impl std::fmt::Display for SalienceCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SalienceCategory::Constraint => write!(f, "CONSTRAINT"),
            SalienceCategory::Decision => write!(f, "DECISION"),
            SalienceCategory::Fact => write!(f, "FACT"),
            SalienceCategory::ToolOutput => write!(f, "TOOL_OUTPUT"),
        }
    }
}

/// A salient item extracted from conversation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SalientItem {
    /// Unique identifier.
    pub id: String,

    /// The salient content.
    pub content: String,

    /// Category of the item.
    pub category: SalienceCategory,

    /// Salience score (0.0 to 1.0).
    pub score: f64,

    /// Why this is goal-critical.
    pub reasoning: String,

    /// Which turn this came from.
    pub source_turn: u64,

    /// When the item was created.
    pub created_at: DateTime<Utc>,

    /// Token count.
    pub tokens: usize,
}

impl SalientItem {
    /// Calculate effective priority (category weight * salience score).
    pub fn effective_priority(&self) -> f64 {
        self.category.priority_weight() * self.score
    }
}

/// SalienceCore Layer - Agent-as-Judge extracted information.
pub struct SalienceCoreLayer {
    /// Layer statistics.
    stats: LayerStats,

    /// Token counter.
    token_counter: TokenCounter,

    /// Salience judge for extraction.
    judge: Option<SalienceJudge>,

    /// Stored salient items.
    items: Vec<SalientItem>,

    /// Deduplication similarity threshold.
    dedup_threshold: f64,
}

impl SalienceCoreLayer {
    /// Default deduplication threshold.
    pub const DEFAULT_DEDUP_THRESHOLD: f64 = 0.85;

    /// Create a new SalienceCore layer.
    pub fn new(context_window: usize, token_counter: TokenCounter) -> Self {
        Self {
            stats: LayerStats::new(LayerType::SalienceCore, context_window),
            token_counter,
            judge: None,
            items: Vec::new(),
            dedup_threshold: Self::DEFAULT_DEDUP_THRESHOLD,
        }
    }

    /// Set the salience judge.
    pub fn with_judge(mut self, judge: SalienceJudge) -> Self {
        self.judge = Some(judge);
        self
    }

    /// Add a salient item.
    pub fn add_item(&mut self, item: SalientItem) -> bool {
        // Check for duplicates
        if self.is_duplicate(&item.content) {
            return false;
        }

        self.items.push(item);
        self.update_token_count();
        true
    }

    /// Add items from extraction results.
    pub fn add_from_results(&mut self, results: Vec<ExtractionResult>) -> usize {
        let mut added = 0;
        for result in results {
            let category = match result.category.to_lowercase().as_str() {
                "constraint" => SalienceCategory::Constraint,
                "decision" => SalienceCategory::Decision,
                "tool_output" => SalienceCategory::ToolOutput,
                _ => SalienceCategory::Fact,
            };

            let item = SalientItem {
                id: uuid::Uuid::new_v4().to_string(),
                content: result.content.clone(),
                category,
                score: result.score,
                reasoning: result.reasoning,
                source_turn: result.source_turn as u64,
                created_at: Utc::now(),
                tokens: self.token_counter.count(&result.content),
            };

            if self.add_item(item) {
                added += 1;
            }
        }
        added
    }

    /// Check if content is a duplicate.
    fn is_duplicate(&self, content: &str) -> bool {
        // Simple exact match check
        // Production would use semantic similarity
        let content_lower = content.to_lowercase();
        self.items.iter().any(|item| {
            let item_lower = item.content.to_lowercase();
            item_lower == content_lower || content_lower.contains(&item_lower) || item_lower.contains(&content_lower)
        })
    }

    /// Get items sorted by priority.
    pub fn items_by_priority(&self) -> Vec<&SalientItem> {
        let mut items: Vec<_> = self.items.iter().collect();
        items.sort_by(|a, b| {
            b.effective_priority()
                .partial_cmp(&a.effective_priority())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        items
    }

    fn update_token_count(&mut self) {
        self.stats.current_tokens = self.items.iter().map(|item| item.tokens).sum();
        self.stats.item_count = self.items.len();
        self.stats.update_utilization();
    }
}

impl Layer for SalienceCoreLayer {
    fn layer_type(&self) -> LayerType {
        LayerType::SalienceCore
    }

    fn stats(&self) -> &LayerStats {
        &self.stats
    }

    fn compress(&mut self, target_tokens: usize) -> usize {
        if self.stats.current_tokens <= target_tokens {
            return 0;
        }

        let mut tokens_freed = 0;

        // Sort by priority (lowest first for removal)
        self.items.sort_by(|a, b| {
            a.effective_priority()
                .partial_cmp(&b.effective_priority())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Remove lowest priority items until under budget
        while self.stats.current_tokens - tokens_freed > target_tokens && !self.items.is_empty() {
            if let Some(item) = self.items.first() {
                // Don't remove constraints
                if item.category == SalienceCategory::Constraint {
                    break;
                }
                tokens_freed += item.tokens;
                self.items.remove(0);
            }
        }

        self.update_token_count();
        self.stats.last_compression = Some(Utc::now());
        tokens_freed
    }

    fn render(&self, _max_tokens: Option<usize>) -> String {
        if self.items.is_empty() {
            return String::new();
        }

        let mut parts = vec!["=== SALIENT INFORMATION (Layer 2) ===".to_string()];

        // Group by category
        for category in [
            SalienceCategory::Constraint,
            SalienceCategory::Decision,
            SalienceCategory::Fact,
            SalienceCategory::ToolOutput,
        ] {
            let items: Vec<_> = self
                .items
                .iter()
                .filter(|i| i.category == category)
                .collect();

            if !items.is_empty() {
                parts.push(format!("\n[{}]", category));
                for item in items {
                    let score_indicator = if item.score > 0.8 {
                        "HIGH"
                    } else if item.score > 0.5 {
                        "MED"
                    } else {
                        "LOW"
                    };
                    parts.push(format!("  - [{}] {}", score_indicator, item.content));
                }
            }
        }

        parts.join("\n")
    }

    fn reset(&mut self) {
        self.items.clear();
        self.stats.current_tokens = 0;
        self.stats.item_count = 0;
        self.stats.utilization = 0.0;
        self.stats.last_compression = None;
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "items": self.items,
            "stats": {
                "current_tokens": self.stats.current_tokens,
                "budget_tokens": self.stats.budget_tokens,
                "utilization": self.stats.utilization,
                "item_count": self.stats.item_count,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_salience_priority() {
        let counter = TokenCounter::new();
        let mut layer = SalienceCoreLayer::new(128000, counter.clone());

        // Add items
        layer.add_item(SalientItem {
            id: "1".to_string(),
            content: "Must use Rust".to_string(),
            category: SalienceCategory::Constraint,
            score: 1.0,
            reasoning: "Hard requirement".to_string(),
            source_turn: 1,
            created_at: Utc::now(),
            tokens: counter.count("Must use Rust"),
        });

        layer.add_item(SalientItem {
            id: "2".to_string(),
            content: "User mentioned Python".to_string(),
            category: SalienceCategory::Fact,
            score: 0.3,
            reasoning: "Low relevance".to_string(),
            source_turn: 2,
            created_at: Utc::now(),
            tokens: counter.count("User mentioned Python"),
        });

        let sorted = layer.items_by_priority();
        assert_eq!(sorted[0].category, SalienceCategory::Constraint);
    }
}

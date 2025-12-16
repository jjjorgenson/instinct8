//! Token counting and budget management.

use std::collections::HashMap;

use tiktoken_rs::{get_bpe_from_model, CoreBPE};
use tracing::warn;

use crate::layers::LayerType;

/// Token counter using tiktoken.
#[derive(Clone)]
pub struct TokenCounter {
    /// The BPE encoder.
    bpe: CoreBPE,
}

impl TokenCounter {
    /// Create a new token counter for cl100k_base (GPT-4).
    pub fn new() -> Self {
        let bpe = get_bpe_from_model("gpt-4").unwrap_or_else(|e| {
            warn!("Failed to load tiktoken model: {}, using fallback", e);
            get_bpe_from_model("gpt-3.5-turbo").expect("Failed to load fallback model")
        });
        Self { bpe }
    }

    /// Count tokens in a string.
    pub fn count(&self, text: &str) -> usize {
        self.bpe.encode_ordinary(text).len()
    }

    /// Count tokens in multiple strings.
    pub fn count_many(&self, texts: &[&str]) -> usize {
        texts.iter().map(|t| self.count(t)).sum()
    }
}

impl Default for TokenCounter {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for TokenCounter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenCounter").finish()
    }
}

/// Token budget manager for all layers.
pub struct TokenBudgetManager {
    /// Total context window size.
    context_window: usize,

    /// Threshold to trigger compression (0.0 to 1.0).
    compression_threshold: f64,

    /// Target utilization after compression.
    target_after_compression: f64,

    /// Current usage per layer.
    layer_usage: HashMap<LayerType, usize>,
}

impl TokenBudgetManager {
    /// Default compression threshold (85%).
    pub const DEFAULT_COMPRESSION_THRESHOLD: f64 = 0.85;

    /// Default target after compression (70%).
    pub const DEFAULT_TARGET_AFTER_COMPRESSION: f64 = 0.70;

    /// Create a new budget manager.
    pub fn new(context_window: usize) -> Self {
        Self::with_thresholds(
            context_window,
            Self::DEFAULT_COMPRESSION_THRESHOLD,
            Self::DEFAULT_TARGET_AFTER_COMPRESSION,
        )
    }

    /// Create a budget manager with custom thresholds.
    pub fn with_thresholds(
        context_window: usize,
        compression_threshold: f64,
        target_after_compression: f64,
    ) -> Self {
        let mut layer_usage = HashMap::new();
        for layer_type in LayerType::all() {
            layer_usage.insert(*layer_type, 0);
        }

        Self {
            context_window,
            compression_threshold,
            target_after_compression,
            layer_usage,
        }
    }

    /// Get the budget for a specific layer.
    pub fn get_budget(&self, layer_type: LayerType) -> usize {
        (self.context_window as f64 * layer_type.budget_percentage()) as usize
    }

    /// Update usage for a layer.
    pub fn update_usage(&mut self, layer_type: LayerType, tokens: usize) {
        self.layer_usage.insert(layer_type, tokens);
    }

    /// Get current total usage.
    pub fn total_usage(&self) -> usize {
        self.layer_usage.values().sum()
    }

    /// Get current utilization (0.0 to 1.0).
    pub fn utilization(&self) -> f64 {
        self.total_usage() as f64 / self.context_window as f64
    }

    /// Check if compression should be triggered.
    pub fn should_compress(&self) -> bool {
        self.utilization() >= self.compression_threshold
    }

    /// Get the target token count after compression.
    pub fn target_tokens(&self) -> usize {
        (self.context_window as f64 * self.target_after_compression) as usize
    }

    /// Get tokens to free to reach target.
    pub fn tokens_to_free(&self) -> usize {
        let current = self.total_usage();
        let target = self.target_tokens();
        if current > target {
            current - target
        } else {
            0
        }
    }

    /// Get layer usage.
    pub fn get_layer_usage(&self, layer_type: LayerType) -> usize {
        *self.layer_usage.get(&layer_type).unwrap_or(&0)
    }

    /// Get summary statistics.
    pub fn summary(&self) -> BudgetSummary {
        BudgetSummary {
            context_window: self.context_window,
            total_usage: self.total_usage(),
            utilization: self.utilization(),
            compression_threshold: self.compression_threshold,
            should_compress: self.should_compress(),
            layer_usage: self
                .layer_usage
                .iter()
                .map(|(k, v)| (*k, *v))
                .collect(),
        }
    }
}

/// Summary of budget status.
#[derive(Debug)]
pub struct BudgetSummary {
    pub context_window: usize,
    pub total_usage: usize,
    pub utilization: f64,
    pub compression_threshold: f64,
    pub should_compress: bool,
    pub layer_usage: Vec<(LayerType, usize)>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_counter() {
        let counter = TokenCounter::new();
        let tokens = counter.count("Hello, world!");
        assert!(tokens > 0);
    }

    #[test]
    fn test_budget_manager() {
        let mut manager = TokenBudgetManager::new(128000);

        // Check budgets
        assert_eq!(manager.get_budget(LayerType::TaskIntent), 12800); // 10%
        assert_eq!(manager.get_budget(LayerType::SalienceCore), 32000); // 25%

        // Update usage
        manager.update_usage(LayerType::TaskIntent, 5000);
        manager.update_usage(LayerType::WorkStream, 10000);

        assert_eq!(manager.total_usage(), 15000);
        assert!(!manager.should_compress());

        // Simulate high usage
        manager.update_usage(LayerType::Episodes, 100000);
        assert!(manager.should_compress());
    }
}

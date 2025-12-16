//! Token budget management for H-MEM layers.
//!
//! Manages token allocation across the four memory layers to ensure
//! the context window is used efficiently.

use serde::{Deserialize, Serialize};
use crate::models::MemoryLayer;

/// Token budget allocation per layer (as percentage of context window).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerTokenBudgets {
    /// Budget for Task Intent (Protected Core) - default 10%.
    pub task_intent: f64,
    /// Budget for Work Streams - default 15%.
    pub work_streams: f64,
    /// Budget for Milestones - default 25%.
    pub milestones: f64,
    /// Budget for Episodes - default 50%.
    pub episodes: f64,
}

impl Default for LayerTokenBudgets {
    fn default() -> Self {
        Self {
            task_intent: 0.10,
            work_streams: 0.15,
            milestones: 0.25,
            episodes: 0.50,
        }
    }
}

impl LayerTokenBudgets {
    /// Create new budgets with custom percentages.
    ///
    /// # Panics
    /// Panics if the sum of percentages exceeds 1.0.
    pub fn new(task_intent: f64, work_streams: f64, milestones: f64, episodes: f64) -> Self {
        let sum = task_intent + work_streams + milestones + episodes;
        assert!(
            sum <= 1.0,
            "Total budget percentages ({}) cannot exceed 1.0",
            sum
        );

        Self {
            task_intent,
            work_streams,
            milestones,
            episodes,
        }
    }

    /// Get budget percentage for a layer.
    pub fn get_percentage(&self, layer: MemoryLayer) -> f64 {
        match layer {
            MemoryLayer::TaskIntent => self.task_intent,
            MemoryLayer::WorkStream => self.work_streams,
            MemoryLayer::Milestone => self.milestones,
            MemoryLayer::Episode => self.episodes,
        }
    }

    /// Get absolute token budget for a layer given the context window size.
    pub fn get_budget(&self, layer: MemoryLayer, context_window: usize) -> usize {
        (context_window as f64 * self.get_percentage(layer)) as usize
    }
}

/// Current token usage per layer.
#[derive(Debug, Clone, Default)]
pub struct LayerUsage {
    pub task_intent: usize,
    pub work_streams: usize,
    pub milestones: usize,
    pub episodes: usize,
}

impl LayerUsage {
    /// Get usage for a specific layer.
    pub fn for_layer(&self, layer: MemoryLayer) -> usize {
        match layer {
            MemoryLayer::TaskIntent => self.task_intent,
            MemoryLayer::WorkStream => self.work_streams,
            MemoryLayer::Milestone => self.milestones,
            MemoryLayer::Episode => self.episodes,
        }
    }

    /// Get total usage across all layers.
    pub fn total(&self) -> usize {
        self.task_intent + self.work_streams + self.milestones + self.episodes
    }

    /// Set usage for a specific layer.
    pub fn set(&mut self, layer: MemoryLayer, value: usize) {
        match layer {
            MemoryLayer::TaskIntent => self.task_intent = value,
            MemoryLayer::WorkStream => self.work_streams = value,
            MemoryLayer::Milestone => self.milestones = value,
            MemoryLayer::Episode => self.episodes = value,
        }
    }
}

/// A layer that is over its budget.
#[derive(Debug, Clone)]
pub struct LayerOverage {
    pub layer: MemoryLayer,
    pub budget: usize,
    pub current: usize,
    pub overage: usize,
}

/// Manages token budgets across layers.
pub struct LayerBudgetManager {
    config: LayerTokenBudgets,
    context_window: usize,
}

impl LayerBudgetManager {
    /// Create a new budget manager.
    pub fn new(config: LayerTokenBudgets, context_window: usize) -> Self {
        Self {
            config,
            context_window,
        }
    }

    /// Get the context window size.
    pub fn context_window(&self) -> usize {
        self.context_window
    }

    /// Get absolute budget for a layer.
    pub fn get_budget(&self, layer: MemoryLayer) -> usize {
        self.config.get_budget(layer, self.context_window)
    }

    /// Check if any layer is over budget.
    pub fn check_overages(&self, usage: &LayerUsage) -> Vec<LayerOverage> {
        let mut overages = Vec::new();

        for layer in [
            MemoryLayer::Episode,
            MemoryLayer::Milestone,
            MemoryLayer::WorkStream,
        ] {
            let budget = self.get_budget(layer);
            let current = usage.for_layer(layer);
            if current > budget {
                overages.push(LayerOverage {
                    layer,
                    budget,
                    current,
                    overage: current - budget,
                });
            }
        }

        overages
    }

    /// Redistribute unused budget from higher-priority layers to lower ones.
    ///
    /// Budget flows: TaskIntent → WorkStreams → Milestones → Episodes
    pub fn redistribute_budget(&self, usage: &LayerUsage) -> RedistributedBudgets {
        let mut available = RedistributedBudgets::default();

        // TaskIntent unused budget flows to WorkStreams
        let ti_budget = self.get_budget(MemoryLayer::TaskIntent);
        let ti_unused = ti_budget.saturating_sub(usage.task_intent);
        available.work_streams = self.get_budget(MemoryLayer::WorkStream) + ti_unused;

        // WorkStream unused flows to Milestones
        let ws_unused = available.work_streams.saturating_sub(usage.work_streams);
        available.milestones = self.get_budget(MemoryLayer::Milestone) + ws_unused;

        // Milestone unused flows to Episodes
        let ms_unused = available.milestones.saturating_sub(usage.milestones);
        available.episodes = self.get_budget(MemoryLayer::Episode) + ms_unused;

        // TaskIntent keeps its own budget (protected)
        available.task_intent = ti_budget;

        available
    }

    /// Calculate how many tokens need to be freed to reach the target.
    pub fn tokens_to_free(&self, current_total: usize, target_percent: f64) -> usize {
        let target = (self.context_window as f64 * target_percent) as usize;
        current_total.saturating_sub(target)
    }

    /// Check if we're over the threshold.
    pub fn is_over_threshold(&self, current_total: usize, threshold_percent: f64) -> bool {
        let threshold = (self.context_window as f64 * threshold_percent) as usize;
        current_total > threshold
    }
}

/// Budgets after redistribution.
#[derive(Debug, Clone, Default)]
pub struct RedistributedBudgets {
    pub task_intent: usize,
    pub work_streams: usize,
    pub milestones: usize,
    pub episodes: usize,
}

impl RedistributedBudgets {
    /// Get available budget for a layer.
    pub fn for_layer(&self, layer: MemoryLayer) -> usize {
        match layer {
            MemoryLayer::TaskIntent => self.task_intent,
            MemoryLayer::WorkStream => self.work_streams,
            MemoryLayer::Milestone => self.milestones,
            MemoryLayer::Episode => self.episodes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_budgets() {
        let budgets = LayerTokenBudgets::default();

        assert_eq!(budgets.task_intent, 0.10);
        assert_eq!(budgets.work_streams, 0.15);
        assert_eq!(budgets.milestones, 0.25);
        assert_eq!(budgets.episodes, 0.50);
    }

    #[test]
    fn test_budget_calculation() {
        let budgets = LayerTokenBudgets::default();
        let context_window = 100_000;

        assert_eq!(budgets.get_budget(MemoryLayer::TaskIntent, context_window), 10_000);
        assert_eq!(budgets.get_budget(MemoryLayer::Episode, context_window), 50_000);
    }

    #[test]
    fn test_overage_detection() {
        let manager = LayerBudgetManager::new(LayerTokenBudgets::default(), 100_000);

        let usage = LayerUsage {
            task_intent: 5_000,   // Under budget (10,000)
            work_streams: 20_000, // Over budget (15,000)
            milestones: 25_000,   // At budget
            episodes: 60_000,     // Over budget (50,000)
        };

        let overages = manager.check_overages(&usage);

        assert_eq!(overages.len(), 2);
        assert!(overages.iter().any(|o| o.layer == MemoryLayer::WorkStream));
        assert!(overages.iter().any(|o| o.layer == MemoryLayer::Episode));
    }

    #[test]
    fn test_budget_redistribution() {
        let manager = LayerBudgetManager::new(LayerTokenBudgets::default(), 100_000);

        let usage = LayerUsage {
            task_intent: 5_000,   // 5,000 unused → flows to work_streams
            work_streams: 10_000, // 10,000 unused → flows to milestones
            milestones: 20_000,   // 15,000 unused → flows to episodes
            episodes: 50_000,
        };

        let redistributed = manager.redistribute_budget(&usage);

        // WorkStreams gets 15,000 base + 5,000 from TaskIntent = 20,000
        assert_eq!(redistributed.work_streams, 20_000);

        // Milestones gets 25,000 base + 10,000 from WorkStreams = 35,000
        assert_eq!(redistributed.milestones, 35_000);

        // Episodes gets 50,000 base + 15,000 from Milestones = 65,000
        assert_eq!(redistributed.episodes, 65_000);
    }
}

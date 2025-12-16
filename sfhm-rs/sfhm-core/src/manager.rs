//! SFHM Memory Manager - Orchestrates all 5 layers.

use regex::Regex;
use serde::{Deserialize, Serialize};
use tracing::{debug, info};

use crate::compression::{TokenBudgetManager, TokenCounter};
use crate::error::Result;
use crate::layers::{
    CodeGraphLayer, EpisodesLayer, Layer, LayerType, SalienceCoreLayer, TaskIntentLayer,
    WorkStreamLayer,
};
use crate::salience::SalienceJudge;
use crate::types::Turn;

/// Configuration for the memory manager.
#[derive(Debug, Clone)]
pub struct MemoryConfig {
    /// Total context window size.
    pub context_window: usize,

    /// Auto-compress when over threshold.
    pub auto_compress: bool,

    /// Compression threshold (0.0 to 1.0).
    pub compression_threshold: f64,

    /// Target utilization after compression.
    pub target_after_compression: f64,

    /// Extract salience every N turns.
    pub salience_interval: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            context_window: 128000,
            auto_compress: true,
            compression_threshold: 0.85,
            target_after_compression: 0.70,
            salience_interval: 10,
        }
    }
}

/// Statistics about memory usage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryStats {
    /// Total token usage.
    pub total_tokens: usize,

    /// Budget tokens (context window).
    pub budget_tokens: usize,

    /// Current utilization.
    pub utilization: f64,

    /// Stats per layer.
    pub layer_stats: std::collections::HashMap<String, LayerStatsJson>,

    /// Number of compressions performed.
    pub compression_count: u32,

    /// Number of salience extractions.
    pub salience_extractions: u32,
}

/// JSON-friendly layer stats.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerStatsJson {
    pub tokens: usize,
    pub budget: usize,
    pub utilization: f64,
    pub items: usize,
}

/// SFHM Memory Manager.
pub struct MemoryManager {
    /// Configuration.
    config: MemoryConfig,

    /// Token counter.
    token_counter: TokenCounter,

    /// Budget manager.
    budget_manager: TokenBudgetManager,

    /// Salience judge.
    salience_judge: SalienceJudge,

    /// L1: Task Intent.
    task_intent: TaskIntentLayer,

    /// L2: Salience Core.
    salience_core: SalienceCoreLayer,

    /// L3: Code Graph.
    code_graph: CodeGraphLayer,

    /// L4: Work Stream.
    workstream: WorkStreamLayer,

    /// L5: Episodes.
    episodes: EpisodesLayer,

    /// Compression count.
    compression_count: u32,

    /// Salience extraction count.
    salience_extractions: u32,

    /// Turn count.
    turn_count: u64,

    /// Pending turns for batch salience extraction.
    pending_turns: Vec<Turn>,

    /// File path regex.
    file_pattern: Regex,
}

impl MemoryManager {
    /// Create a new memory manager.
    pub fn new(config: MemoryConfig) -> Self {
        let token_counter = TokenCounter::new();
        let context_window = config.context_window;

        Self {
            budget_manager: TokenBudgetManager::with_thresholds(
                context_window,
                config.compression_threshold,
                config.target_after_compression,
            ),
            salience_judge: SalienceJudge::new(),
            task_intent: TaskIntentLayer::new(context_window, token_counter.clone()),
            salience_core: SalienceCoreLayer::new(context_window, token_counter.clone()),
            code_graph: CodeGraphLayer::new(context_window, token_counter.clone()),
            workstream: WorkStreamLayer::new(context_window, token_counter.clone()),
            episodes: EpisodesLayer::new(context_window, token_counter.clone()),
            token_counter,
            config,
            compression_count: 0,
            salience_extractions: 0,
            turn_count: 0,
            pending_turns: Vec::new(),
            file_pattern: Regex::new(r"[\w/.-]+\.(?:rs|py|js|ts|tsx|go|java|cpp|c|h|hpp|rb|php)")
                .unwrap(),
        }
    }

    /// Initialize with goal and constraints.
    pub fn initialize(&mut self, goal: &str, constraints: Vec<String>) {
        self.task_intent
            .initialize(goal.to_string(), constraints, None);

        // Create initial work stream
        let desc = format!("Working on: {}...", &goal[..goal.len().min(50)]);
        self.workstream.create_work_stream("main", &desc);

        info!("SFHM initialized with goal: {}...", &goal[..goal.len().min(50)]);
    }

    /// Ingest a conversation turn.
    pub fn ingest_turn(&mut self, turn: Turn) {
        self.turn_count += 1;

        // L4: WorkStream - always add recent turns
        self.workstream.add_turn(&turn);

        // L3: CodeGraph - extract code entities
        self.code_graph
            .extract_from_content(&turn.content, &turn.id.to_string());

        // Track active files
        for cap in self.file_pattern.find_iter(&turn.content) {
            self.workstream.add_active_file(cap.as_str());
        }

        // Batch for salience extraction
        self.pending_turns.push(turn);

        // Periodic salience extraction
        if self.pending_turns.len() >= self.config.salience_interval {
            // Note: In async context, this would be awaited
            // For sync usage, use extract_salience_sync or call extract_salience in async context
        }

        // Update budget tracking
        self.update_budget_usage();

        // Check for auto-compression
        if self.config.auto_compress && self.budget_manager.should_compress() {
            self.compress(None);
        }
    }

    /// Extract salience from pending turns (async).
    pub async fn extract_salience(&mut self) -> Result<usize> {
        if self.pending_turns.is_empty() {
            return Ok(0);
        }

        let context = self.task_intent.get_salience_context();
        let results = self
            .salience_judge
            .extract(&self.pending_turns, &context.current_goal, &context.constraints)
            .await?;

        let added = self.salience_core.add_from_results(results);
        self.salience_extractions += 1;
        self.pending_turns.clear();

        debug!("Extracted {} salient items", added);
        Ok(added)
    }

    /// Create an episode from turns.
    pub fn create_episode(&mut self, turns: &[Turn], salience_scores: Option<&[f64]>) -> String {
        let episode = self.episodes.create_episode(turns, salience_scores);
        episode.id
    }

    /// Compress all layers to target utilization.
    pub fn compress(&mut self, target_utilization: Option<f64>) -> usize {
        let target = target_utilization.unwrap_or(self.config.target_after_compression);
        let target_tokens = (self.config.context_window as f64 * target) as usize;
        let current_tokens = self.get_total_tokens();

        if current_tokens <= target_tokens {
            return 0;
        }

        let tokens_to_free = current_tokens - target_tokens;
        let mut tokens_freed = 0;

        // Compression order: Episodes → WorkStream → CodeGraph → SalienceCore
        // TaskIntent is NEVER compressed

        // L5: Episodes
        if tokens_freed < tokens_to_free {
            let budget = self.budget_manager.get_budget(LayerType::Episodes);
            tokens_freed += self.episodes.compress(budget);
        }

        // L4: WorkStream
        if tokens_freed < tokens_to_free {
            let budget = self.budget_manager.get_budget(LayerType::WorkStream);
            tokens_freed += self.workstream.compress(budget);
        }

        // L3: CodeGraph
        if tokens_freed < tokens_to_free {
            let budget = self.budget_manager.get_budget(LayerType::CodeGraph);
            tokens_freed += self.code_graph.compress(budget);
        }

        // L2: SalienceCore
        if tokens_freed < tokens_to_free {
            let budget = self.budget_manager.get_budget(LayerType::SalienceCore);
            tokens_freed += self.salience_core.compress(budget);
        }

        self.compression_count += 1;
        self.update_budget_usage();

        info!(
            "Compression #{}: freed {} tokens",
            self.compression_count, tokens_freed
        );
        tokens_freed
    }

    /// Build context string for LLM calls.
    pub fn build_context(&self, _query: Option<&str>) -> Result<String> {
        let mut parts = Vec::new();

        // L1: TaskIntent (always full)
        let task_context = self.task_intent.render(None);
        if !task_context.is_empty() {
            parts.push(task_context);
        }

        // L2: SalienceCore
        let salience_context = self.salience_core.render(None);
        if !salience_context.is_empty() {
            parts.push(salience_context);
        }

        // L3: CodeGraph
        let code_context = self.code_graph.render(None);
        if !code_context.is_empty() {
            parts.push(code_context);
        }

        // L4: WorkStream
        let work_context = self.workstream.render(None);
        if !work_context.is_empty() {
            parts.push(work_context);
        }

        // L5: Episodes
        let episodes_context = self.episodes.render(None);
        if !episodes_context.is_empty() {
            parts.push(episodes_context);
        }

        Ok(parts.join("\n\n"))
    }

    /// Get total token usage across all layers.
    pub fn get_total_tokens(&self) -> usize {
        self.task_intent.stats().current_tokens
            + self.salience_core.stats().current_tokens
            + self.code_graph.stats().current_tokens
            + self.workstream.stats().current_tokens
            + self.episodes.stats().current_tokens
    }

    /// Get memory statistics.
    pub fn get_stats(&self) -> MemoryStats {
        let total = self.get_total_tokens();
        let mut layer_stats = std::collections::HashMap::new();

        let layers: Vec<(&dyn Layer, &str)> = vec![
            (&self.task_intent as &dyn Layer, "task_intent"),
            (&self.salience_core as &dyn Layer, "salience_core"),
            (&self.code_graph as &dyn Layer, "code_graph"),
            (&self.workstream as &dyn Layer, "workstream"),
            (&self.episodes as &dyn Layer, "episodes"),
        ];

        for (layer, name) in layers {
            let stats = layer.stats();
            layer_stats.insert(
                name.to_string(),
                LayerStatsJson {
                    tokens: stats.current_tokens,
                    budget: stats.budget_tokens,
                    utilization: stats.utilization,
                    items: stats.item_count,
                },
            );
        }

        MemoryStats {
            total_tokens: total,
            budget_tokens: self.config.context_window,
            utilization: total as f64 / self.config.context_window as f64,
            layer_stats,
            compression_count: self.compression_count,
            salience_extractions: self.salience_extractions,
        }
    }

    fn update_budget_usage(&mut self) {
        self.budget_manager
            .update_usage(LayerType::TaskIntent, self.task_intent.stats().current_tokens);
        self.budget_manager
            .update_usage(LayerType::SalienceCore, self.salience_core.stats().current_tokens);
        self.budget_manager
            .update_usage(LayerType::CodeGraph, self.code_graph.stats().current_tokens);
        self.budget_manager
            .update_usage(LayerType::WorkStream, self.workstream.stats().current_tokens);
        self.budget_manager
            .update_usage(LayerType::Episodes, self.episodes.stats().current_tokens);
    }

    /// Reset all layers.
    pub fn reset(&mut self) {
        self.task_intent.reset();
        self.salience_core.reset();
        self.code_graph.reset();
        self.workstream.reset();
        self.episodes.reset();

        self.compression_count = 0;
        self.salience_extractions = 0;
        self.turn_count = 0;
        self.pending_turns.clear();

        info!("SFHM Memory Manager reset");
    }

    /// Convert to JSON for serialization.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "context_window": self.config.context_window,
            "stats": self.get_stats(),
            "layers": {
                "task_intent": self.task_intent.to_json(),
                "salience_core": self.salience_core.to_json(),
                "code_graph": self.code_graph.to_json(),
                "workstream": self.workstream.to_json(),
                "episodes": self.episodes.to_json(),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Role;

    #[test]
    fn test_memory_manager_initialization() {
        let config = MemoryConfig::default();
        let mut manager = MemoryManager::new(config);

        manager.initialize("Build a REST API", vec!["Must use Rust".to_string()]);

        let stats = manager.get_stats();
        assert!(stats.total_tokens > 0);
        assert!(stats.utilization < 0.1);
    }

    #[test]
    fn test_turn_ingestion() {
        let config = MemoryConfig::default();
        let mut manager = MemoryManager::new(config);

        manager.initialize("Build a CLI", vec![]);

        manager.ingest_turn(Turn {
            id: 1,
            role: Role::User,
            content: "Help me create a command-line tool".to_string(),
            ..Default::default()
        });

        manager.ingest_turn(Turn {
            id: 2,
            role: Role::Assistant,
            content: "I'll create a CLI using clap for argument parsing".to_string(),
            ..Default::default()
        });

        let stats = manager.get_stats();
        assert!(stats.total_tokens > 0);
    }

    #[test]
    fn test_context_building() {
        let config = MemoryConfig::default();
        let mut manager = MemoryManager::new(config);

        manager.initialize("Test task", vec!["Constraint 1".to_string()]);

        let context = manager.build_context(None).unwrap();
        assert!(context.contains("PROTECTED CORE"));
        assert!(context.contains("Test task"));
        assert!(context.contains("Constraint 1"));
    }
}

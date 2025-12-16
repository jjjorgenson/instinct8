//! Episodes Layer (L5) - Compressed history.
//!
//! Budget: 30% of context window
//! Contains compressed summaries of conversation history.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::base::{Layer, LayerStats, LayerType};
use crate::compression::TokenCounter;
use crate::types::Turn;

/// A compressed episode from conversation history.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    /// Unique identifier.
    pub id: String,

    /// Compressed summary.
    pub summary: String,

    /// Original token count before compression.
    pub original_tokens: usize,

    /// Current token count.
    pub compressed_tokens: usize,

    /// Turn range (start, end).
    pub turn_range: (u64, u64),

    /// Key decisions in this episode.
    pub key_decisions: Vec<String>,

    /// Code entities affected.
    pub affected_entities: Vec<String>,

    /// Average salience score.
    pub salience_score: f64,

    /// When the episode was created.
    pub created_at: DateTime<Utc>,

    /// Whether the episode is archived.
    pub is_archived: bool,

    /// When archived (if applicable).
    pub archived_at: Option<DateTime<Utc>>,
}

/// Episodes Layer - Compressed history.
pub struct EpisodesLayer {
    /// Layer statistics.
    stats: LayerStats,

    /// Token counter.
    token_counter: TokenCounter,

    /// Active episodes.
    episodes: HashMap<String, Episode>,

    /// Archived episodes (cold storage).
    archived_episodes: HashMap<String, Episode>,

    /// Compression ratio target.
    compression_ratio: f64,

    /// Archive threshold (salience below this gets archived).
    archive_threshold: f64,
}

impl EpisodesLayer {
    /// Default compression ratio (30% of original).
    pub const DEFAULT_COMPRESSION_RATIO: f64 = 0.3;

    /// Default archive threshold (salience < 30%).
    pub const DEFAULT_ARCHIVE_THRESHOLD: f64 = 0.3;

    /// Create a new Episodes layer.
    pub fn new(context_window: usize, token_counter: TokenCounter) -> Self {
        Self {
            stats: LayerStats::new(LayerType::Episodes, context_window),
            token_counter,
            episodes: HashMap::new(),
            archived_episodes: HashMap::new(),
            compression_ratio: Self::DEFAULT_COMPRESSION_RATIO,
            archive_threshold: Self::DEFAULT_ARCHIVE_THRESHOLD,
        }
    }

    /// Add an episode.
    pub fn add_episode(&mut self, episode: Episode) {
        self.episodes.insert(episode.id.clone(), episode);
        self.update_token_count();
    }

    /// Create an episode from turns.
    pub fn create_episode(
        &mut self,
        turns: &[Turn],
        salience_scores: Option<&[f64]>,
    ) -> Episode {
        if turns.is_empty() {
            panic!("Cannot create episode from empty turns");
        }

        // Calculate average salience
        let avg_salience = salience_scores
            .map(|scores| scores.iter().sum::<f64>() / scores.len() as f64)
            .unwrap_or(0.5);

        // Calculate original tokens
        let original_content: String = turns.iter().map(|t| t.content.as_str()).collect();
        let original_tokens = self.token_counter.count(&original_content);

        // Create summary
        let summary = self.create_summary(turns);
        let compressed_tokens = self.token_counter.count(&summary);

        // Extract key decisions
        let key_decisions = self.extract_decisions(turns);

        // Extract affected entities
        let affected_entities = self.extract_entities(turns);

        let episode = Episode {
            id: format!(
                "ep_{}_{}",
                Utc::now().format("%Y%m%d%H%M%S"),
                self.episodes.len()
            ),
            summary,
            original_tokens,
            compressed_tokens,
            turn_range: (turns.first().unwrap().id, turns.last().unwrap().id),
            key_decisions,
            affected_entities,
            salience_score: avg_salience,
            created_at: Utc::now(),
            is_archived: false,
            archived_at: None,
        };

        self.add_episode(episode.clone());
        episode
    }

    /// Retrieve an archived episode.
    pub fn retrieve_archived(&mut self, episode_id: &str) -> Option<Episode> {
        if let Some(mut episode) = self.archived_episodes.remove(episode_id) {
            episode.is_archived = false;
            episode.archived_at = None;
            self.episodes.insert(episode_id.to_string(), episode.clone());
            self.update_token_count();
            Some(episode)
        } else {
            None
        }
    }

    fn archive_episode(&mut self, episode_id: &str) {
        if let Some(mut episode) = self.episodes.remove(episode_id) {
            episode.is_archived = true;
            episode.archived_at = Some(Utc::now());
            self.archived_episodes.insert(episode_id.to_string(), episode);
        }
    }

    fn create_summary(&self, turns: &[Turn]) -> String {
        // Simple extractive summary
        let mut parts = Vec::new();

        for turn in turns.iter().take(10) {
            let first_sentence = turn
                .content
                .split('.')
                .next()
                .unwrap_or(&turn.content[..turn.content.len().min(100)]);
            parts.push(format!("[{}] {}", turn.role, first_sentence.trim()));
        }

        let mut summary = parts.join(". ");
        if summary.len() > 500 {
            summary = format!("{}...", &summary[..500]);
        }
        summary
    }

    fn extract_decisions(&self, turns: &[Turn]) -> Vec<String> {
        let decision_keywords = ["chose", "decided", "selected", "will use", "going with", "using"];
        let mut decisions = Vec::new();

        for turn in turns {
            let content_lower = turn.content.to_lowercase();
            if decision_keywords.iter().any(|kw| content_lower.contains(kw)) {
                for sentence in turn.content.split('.') {
                    if decision_keywords
                        .iter()
                        .any(|kw| sentence.to_lowercase().contains(kw))
                    {
                        decisions.push(sentence.trim().to_string());
                    }
                }
            }
        }

        decisions.truncate(5);
        decisions
    }

    fn extract_entities(&self, turns: &[Turn]) -> Vec<String> {
        use regex::Regex;
        let file_pattern = Regex::new(r"[\w/.-]+\.(?:rs|py|js|ts|go|java)").unwrap();
        let fn_pattern = Regex::new(r"(?:fn|def|function)\s+(\w+)").unwrap();
        let class_pattern = Regex::new(r"(?:class|struct)\s+([A-Z]\w+)").unwrap();

        let mut entities = std::collections::HashSet::new();

        for turn in turns {
            for cap in file_pattern.find_iter(&turn.content) {
                entities.insert(cap.as_str().to_string());
            }
            for cap in fn_pattern.captures_iter(&turn.content) {
                if let Some(name) = cap.get(1) {
                    entities.insert(name.as_str().to_string());
                }
            }
            for cap in class_pattern.captures_iter(&turn.content) {
                if let Some(name) = cap.get(1) {
                    entities.insert(name.as_str().to_string());
                }
            }
        }

        let mut result: Vec<_> = entities.into_iter().collect();
        result.truncate(10);
        result
    }

    fn update_token_count(&mut self) {
        self.stats.current_tokens = self.episodes.values().map(|e| e.compressed_tokens).sum();
        self.stats.item_count = self.episodes.len();
        self.stats.update_utilization();
    }
}

impl Layer for EpisodesLayer {
    fn layer_type(&self) -> LayerType {
        LayerType::Episodes
    }

    fn stats(&self) -> &LayerStats {
        &self.stats
    }

    fn compress(&mut self, target_tokens: usize) -> usize {
        if self.stats.current_tokens <= target_tokens {
            return 0;
        }

        let mut tokens_freed = 0;

        // Sort by salience (lowest first)
        let mut episodes: Vec<_> = self.episodes.values().cloned().collect();
        episodes.sort_by(|a, b| {
            a.salience_score
                .partial_cmp(&b.salience_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Archive low-salience episodes
        for episode in episodes {
            if self.stats.current_tokens - tokens_freed <= target_tokens {
                break;
            }

            if episode.salience_score < self.archive_threshold {
                tokens_freed += episode.compressed_tokens;
                self.archive_episode(&episode.id);
            }
        }

        self.update_token_count();
        self.stats.last_compression = Some(Utc::now());
        tokens_freed
    }

    fn render(&self, _max_tokens: Option<usize>) -> String {
        if self.episodes.is_empty() {
            return String::new();
        }

        let mut parts = vec!["=== EPISODE HISTORY (Layer 5) ===".to_string()];

        // Sort by recency
        let mut episodes: Vec<_> = self.episodes.values().collect();
        episodes.sort_by(|a, b| b.created_at.cmp(&a.created_at));

        for episode in episodes {
            let salience_indicator = if episode.salience_score > 0.7 {
                "HIGH"
            } else if episode.salience_score > 0.4 {
                "MED"
            } else {
                "LOW"
            };

            parts.push(format!(
                "\n[Episode {}] (salience: {})",
                episode.id, salience_indicator
            ));
            parts.push(format!(
                "  Turns {}-{}",
                episode.turn_range.0, episode.turn_range.1
            ));

            let summary_preview = if episode.summary.len() > 200 {
                format!("{}...", &episode.summary[..200])
            } else {
                episode.summary.clone()
            };
            parts.push(format!("  Summary: {}", summary_preview));

            if !episode.key_decisions.is_empty() {
                parts.push("  Decisions:".to_string());
                for d in episode.key_decisions.iter().take(3) {
                    parts.push(format!("    - {}", d));
                }
            }
        }

        parts.join("\n")
    }

    fn reset(&mut self) {
        self.episodes.clear();
        self.archived_episodes.clear();
        self.stats.current_tokens = 0;
        self.stats.item_count = 0;
        self.stats.utilization = 0.0;
        self.stats.last_compression = None;
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "episodes": self.episodes.values().collect::<Vec<_>>(),
            "archived_count": self.archived_episodes.len(),
            "stats": {
                "current_tokens": self.stats.current_tokens,
                "budget_tokens": self.stats.budget_tokens,
                "utilization": self.stats.utilization,
            }
        })
    }
}

//! Memory retrieval and hydration for H-MEM.
//!
//! Provides fast retrieval by layer, recency, and relevance,
//! with the ability to "hydrate" archived episodes back into context.
//!
//! Enhanced with RAPTOR-style semantic retrieval for embedding-based
//! similarity search.

use crate::budget::{LayerBudgetManager, LayerUsage};
use crate::embeddings::EmbeddingProvider;
use crate::error::Result;
use crate::models::*;
use crate::semantic::SemanticSearch;
use crate::store::HMemStore;
use std::sync::Arc;
use tracing::debug;

/// Result of a memory retrieval query.
#[derive(Debug, Clone)]
pub struct ContextSnapshot {
    /// Task intent (protected core).
    pub task_intent: Option<TaskIntent>,
    /// Active work streams.
    pub work_streams: Vec<WorkStream>,
    /// Relevant milestones.
    pub milestones: Vec<Milestone>,
    /// Recent episodes.
    pub episodes: Vec<Episode>,
    /// Total token count.
    pub total_tokens: i64,
}

impl ContextSnapshot {
    /// Create an empty snapshot.
    pub fn empty() -> Self {
        Self {
            task_intent: None,
            work_streams: Vec::new(),
            milestones: Vec::new(),
            episodes: Vec::new(),
            total_tokens: 0,
        }
    }

    /// Render full context for LLM prompt.
    pub fn render(&self) -> String {
        let mut parts = Vec::new();

        // Layer 1: Protected Core (never compressed)
        if let Some(ref intent) = self.task_intent {
            parts.push(intent.render_protected_core());
        }

        // Layer 2: Active Work Streams
        if !self.work_streams.is_empty() {
            parts.push("\n--- Active Work Streams ---".to_string());
            for ws in &self.work_streams {
                parts.push(ws.render_summary());
            }
        }

        // Layer 3: Relevant Milestones
        if !self.milestones.is_empty() {
            parts.push("\n--- Milestone Summaries ---".to_string());
            for m in &self.milestones {
                parts.push(m.render_summary());
            }
        }

        // Layer 4: Recent Episodes (only non-compacted)
        let active_episodes: Vec<_> = self.episodes.iter().filter(|e| !e.is_compacted).collect();

        if !active_episodes.is_empty() {
            parts.push("\n--- Recent Actions ---".to_string());
            for ep in active_episodes.iter().take(10) {
                parts.push(format!("- {}", ep.render_summary()));
            }
        }

        parts.join("\n")
    }

    /// Calculate total tokens.
    pub fn calculate_tokens(&mut self) {
        let mut total = 0i64;

        if let Some(ref intent) = self.task_intent {
            total += intent.token_budget.total_tokens;
        }

        for ws in &self.work_streams {
            total += ws.token_budget.total_tokens;
        }

        for m in &self.milestones {
            if !m.is_archived {
                total += m.token_budget.total_tokens;
            }
        }

        for e in &self.episodes {
            if !e.is_compacted {
                total += e.token_budget.total_tokens;
            }
        }

        self.total_tokens = total;
    }
}

/// Retrieves memories from storage.
pub struct MemoryRetriever {
    store: Arc<HMemStore>,
    semantic: Option<SemanticSearch>,
}

impl MemoryRetriever {
    /// Create a new retriever.
    pub fn new(store: Arc<HMemStore>) -> Self {
        Self { store, semantic: None }
    }

    /// Create a retriever with semantic search capability.
    pub fn with_semantic(store: Arc<HMemStore>, provider: Arc<dyn EmbeddingProvider>) -> Self {
        let semantic = SemanticSearch::new(provider, store.clone());
        Self {
            store,
            semantic: Some(semantic),
        }
    }

    /// Get a full context snapshot for a session.
    pub async fn get_context_snapshot(&self, session_id: &str) -> Result<ContextSnapshot> {
        let mut snapshot = ContextSnapshot::empty();

        // Get task intent
        snapshot.task_intent = self.store.get_task_intent(session_id).await?;

        if let Some(ref intent) = snapshot.task_intent {
            // Get work streams
            snapshot.work_streams = self.store.get_work_streams(&intent.id).await?;

            // Get milestones for active work streams
            for ws in &snapshot.work_streams {
                let milestones = self.store.get_milestones(&ws.id).await?;
                snapshot.milestones.extend(milestones.into_iter().filter(|m| !m.is_archived));
            }

            // Get recent episodes for active work streams
            for ws in &snapshot.work_streams {
                let episodes = self.store.get_episodes_for_work_stream(&ws.id).await?;
                snapshot.episodes.extend(episodes.into_iter().filter(|e| !e.is_compacted));
            }
        }

        snapshot.calculate_tokens();
        Ok(snapshot)
    }

    /// Get milestones by relevance score.
    pub async fn get_milestones_by_relevance(
        &self,
        work_stream_id: Option<&HMemId>,
        limit: usize,
    ) -> Result<Vec<Milestone>> {
        self.store
            .get_milestones_by_relevance(work_stream_id, limit, false)
            .await
    }

    /// Get milestones by recency.
    pub async fn get_milestones_by_recency(
        &self,
        work_stream_id: Option<&HMemId>,
        limit: usize,
    ) -> Result<Vec<Milestone>> {
        self.store
            .get_milestones_by_recency(work_stream_id, limit, false)
            .await
    }

    /// Get orphan episodes (not yet assigned to a milestone).
    pub async fn get_orphan_episodes(
        &self,
        work_stream_id: &HMemId,
        limit: usize,
    ) -> Result<Vec<Episode>> {
        self.store.get_orphan_episodes(work_stream_id, limit).await
    }

    /// Get episodes for a specific milestone.
    pub async fn get_episodes_for_milestone(&self, milestone_id: &HMemId) -> Result<Vec<Episode>> {
        self.store.get_episodes_for_milestone(milestone_id).await
    }

    /// Get archived milestones (for hydration).
    pub async fn get_archived_milestones(
        &self,
        work_stream_id: Option<&HMemId>,
        limit: usize,
    ) -> Result<Vec<Milestone>> {
        self.store
            .get_milestones_by_recency(work_stream_id, limit, true)
            .await
            .map(|ms| ms.into_iter().filter(|m| m.is_archived).collect())
    }

    // ========== RAPTOR-style Semantic Retrieval ==========

    /// Query milestones by semantic similarity (RAPTOR-style).
    ///
    /// Uses embedding-based search when available, falls back to keyword matching.
    pub async fn query_milestones_semantic(
        &self,
        query: &str,
        limit: usize,
        include_archived: bool,
    ) -> Result<Vec<ScoredMilestone>> {
        if let Some(ref semantic) = self.semantic {
            // Use embedding-based search
            let results = semantic.search_milestones(query, limit, include_archived).await?;
            Ok(results.into_iter().map(|s| {
                let importance = s.item.importance_score;
                let recency = s.item.recency_score;
                ScoredMilestone {
                    milestone: s.item,
                    semantic_score: s.score,
                    combined_score: combined_relevance_score(s.score, importance, recency),
                }
            }).collect())
        } else {
            // Fallback to keyword-based search
            let milestones = self.store
                .get_milestones_by_relevance(None, limit, include_archived)
                .await?;

            Ok(milestones.into_iter().map(|m| {
                let keyword_score = keyword_similarity(query, &m.summary);
                ScoredMilestone {
                    semantic_score: keyword_score,
                    combined_score: combined_relevance_score(
                        keyword_score,
                        m.importance_score,
                        m.recency_score,
                    ),
                    milestone: m,
                }
            }).collect())
        }
    }

    /// Query episodes by semantic similarity.
    pub async fn query_episodes_semantic(
        &self,
        query: &str,
        work_stream_id: Option<&HMemId>,
        limit: usize,
    ) -> Result<Vec<ScoredEpisode>> {
        if let Some(ref semantic) = self.semantic {
            let results = semantic.search_episodes(query, work_stream_id, limit).await?;
            Ok(results.into_iter().map(|s| ScoredEpisode {
                episode: s.item,
                semantic_score: s.score,
            }).collect())
        } else {
            // Fallback: return recent episodes
            let episodes = if let Some(ws_id) = work_stream_id {
                self.store.get_episodes_for_work_stream(ws_id).await?
            } else {
                Vec::new()
            };

            Ok(episodes.into_iter().take(limit).map(|e| ScoredEpisode {
                episode: e,
                semantic_score: 0.0,
            }).collect())
        }
    }

    /// Get relevant memories for a query using combined scoring.
    ///
    /// This is the main entry point for RAPTOR-style semantic retrieval.
    pub async fn query_relevant(
        &self,
        query: &str,
        context: QueryContext,
    ) -> Result<RelevantMemories> {
        debug!("Querying relevant memories for: {}", &query[..query.len().min(50)]);

        // Get semantically relevant milestones
        let milestone_matches = self
            .query_milestones_semantic(query, context.milestone_limit, false)
            .await?;

        // For each milestone, get relevant episodes
        let mut results = Vec::new();
        for scored_milestone in milestone_matches {
            if scored_milestone.combined_score < context.min_score {
                continue;
            }

            let episode_matches = if let Some(ref semantic) = self.semantic {
                semantic
                    .search_episodes(query, Some(&scored_milestone.milestone.work_stream_id), context.episode_limit)
                    .await?
                    .into_iter()
                    .filter(|s| s.item.milestone_id == Some(scored_milestone.milestone.id))
                    .map(|s| ScoredEpisode {
                        episode: s.item,
                        semantic_score: s.score,
                    })
                    .collect()
            } else {
                Vec::new()
            };

            results.push(RelevantMilestone {
                milestone: scored_milestone,
                episodes: episode_matches,
            });
        }

        Ok(RelevantMemories { results })
    }
}

/// Milestone with relevance scores.
#[derive(Debug, Clone)]
pub struct ScoredMilestone {
    /// The milestone.
    pub milestone: Milestone,
    /// Semantic similarity score (0.0-1.0).
    pub semantic_score: f32,
    /// Combined relevance score.
    pub combined_score: f64,
}

/// Episode with relevance score.
#[derive(Debug, Clone)]
pub struct ScoredEpisode {
    /// The episode.
    pub episode: Episode,
    /// Semantic similarity score (0.0-1.0).
    pub semantic_score: f32,
}

/// Context for a relevance query.
#[derive(Debug, Clone)]
pub struct QueryContext {
    /// Maximum milestones to return.
    pub milestone_limit: usize,
    /// Maximum episodes per milestone.
    pub episode_limit: usize,
    /// Minimum combined score threshold.
    pub min_score: f64,
}

impl Default for QueryContext {
    fn default() -> Self {
        Self {
            milestone_limit: 10,
            episode_limit: 5,
            min_score: 0.3,
        }
    }
}

/// Result of a relevance query.
#[derive(Debug)]
pub struct RelevantMemories {
    /// Matched milestones with their episodes.
    pub results: Vec<RelevantMilestone>,
}

/// A milestone with its relevant episodes.
#[derive(Debug)]
pub struct RelevantMilestone {
    /// The scored milestone.
    pub milestone: ScoredMilestone,
    /// Relevant episodes within this milestone.
    pub episodes: Vec<ScoredEpisode>,
}

/// Calculate combined relevance score (RAPTOR-inspired).
///
/// Combines semantic similarity with importance and recency:
/// - 50% semantic similarity (embedding match)
/// - 30% recency (time decay)
/// - 20% importance (manual assignment)
pub fn combined_relevance_score(
    semantic_similarity: f32,
    importance_score: f64,
    recency_score: f64,
) -> f64 {
    (semantic_similarity as f64 * 0.5) +
    (recency_score * 0.3) +
    (importance_score * 0.2)
}

/// Simple keyword overlap similarity (fallback when no embeddings).
fn keyword_similarity(query: &str, text: &str) -> f32 {
    use std::collections::HashSet;

    let query_lower = query.to_lowercase();
    let text_lower = text.to_lowercase();

    let query_terms: HashSet<_> = query_lower.split_whitespace().collect();
    let text_terms: HashSet<_> = text_lower.split_whitespace().collect();

    if query_terms.is_empty() {
        return 0.0;
    }

    let overlap = query_terms.intersection(&text_terms).count();
    overlap as f32 / query_terms.len() as f32
}

/// Result of hydration operation.
#[derive(Debug)]
pub struct HydrationResult {
    /// Episodes that were hydrated.
    pub hydrated: Vec<Episode>,
    /// Episodes that were skipped due to budget.
    pub skipped: Vec<HMemId>,
    /// Total tokens used.
    pub tokens_used: usize,
    /// Remaining budget.
    pub budget_remaining: usize,
}

/// Manages hydration of archived memories back into context.
pub struct HydrationManager {
    store: Arc<HMemStore>,
    budget_manager: LayerBudgetManager,
    semantic: Option<SemanticSearch>,
}

impl HydrationManager {
    /// Create a new hydration manager.
    pub fn new(store: Arc<HMemStore>, budget_manager: LayerBudgetManager) -> Self {
        Self {
            store,
            budget_manager,
            semantic: None,
        }
    }

    /// Create a hydration manager with semantic search capability.
    pub fn with_semantic(
        store: Arc<HMemStore>,
        budget_manager: LayerBudgetManager,
        provider: Arc<dyn EmbeddingProvider>,
    ) -> Self {
        let semantic = SemanticSearch::new(provider, store.clone());
        Self {
            store,
            budget_manager,
            semantic: Some(semantic),
        }
    }

    /// Hydrate specific episodes back into context.
    pub async fn hydrate_episodes(
        &self,
        episode_ids: &[HMemId],
        current_usage: &LayerUsage,
    ) -> Result<HydrationResult> {
        let redistributed = self.budget_manager.redistribute_budget(current_usage);
        let available_budget = redistributed.for_layer(MemoryLayer::Episode);

        let mut hydrated = Vec::new();
        let mut skipped = Vec::new();
        let mut tokens_used = 0;

        for id in episode_ids {
            if let Some(mut episode) = self.store.get_episode(id).await? {
                let token_count = episode.token_budget.total_tokens as usize;

                if tokens_used + token_count > available_budget {
                    skipped.push(*id);
                    continue;
                }

                // Uncompact the episode
                episode.is_compacted = false;
                self.store.update_episode(&episode).await?;

                hydrated.push(episode);
                tokens_used += token_count;
            }
        }

        Ok(HydrationResult {
            hydrated,
            skipped,
            tokens_used,
            budget_remaining: available_budget.saturating_sub(tokens_used),
        })
    }

    /// Hydrate a milestone and its episodes.
    pub async fn hydrate_milestone(
        &self,
        milestone_id: &HMemId,
        current_usage: &LayerUsage,
    ) -> Result<HydrationResult> {
        let redistributed = self.budget_manager.redistribute_budget(current_usage);
        let milestone_budget = redistributed.for_layer(MemoryLayer::Milestone);
        let episode_budget = redistributed.for_layer(MemoryLayer::Episode);

        let mut hydrated = Vec::new();
        let mut skipped = Vec::new();
        let mut tokens_used = 0;

        // Hydrate the milestone
        if let Some(mut milestone) = self.store.get_milestone(milestone_id).await? {
            let milestone_tokens = milestone.token_budget.total_tokens as usize;

            if milestone_tokens <= milestone_budget {
                milestone.unarchive();
                self.store.update_milestone(&milestone).await?;
                tokens_used += milestone_tokens;

                // Hydrate its episodes
                let episodes = self.store.get_episodes_for_milestone(milestone_id).await?;
                let mut episode_tokens = 0;

                for mut episode in episodes {
                    let ep_tokens = episode.token_budget.total_tokens as usize;

                    if episode_tokens + ep_tokens > episode_budget {
                        skipped.push(episode.id);
                        continue;
                    }

                    episode.is_compacted = false;
                    self.store.update_episode(&episode).await?;

                    hydrated.push(episode);
                    episode_tokens += ep_tokens;
                }

                tokens_used += episode_tokens;
            }
        }

        Ok(HydrationResult {
            hydrated,
            skipped,
            tokens_used,
            budget_remaining: (milestone_budget + episode_budget).saturating_sub(tokens_used),
        })
    }

    /// Auto-hydrate based on relevance to current query.
    ///
    /// Enhanced with RAPTOR-style embedding-based matching when available.
    pub async fn auto_hydrate(
        &self,
        query: &str,
        current_usage: &LayerUsage,
        max_tokens: usize,
    ) -> Result<HydrationResult> {
        // Use semantic search if available
        if let Some(ref semantic) = self.semantic {
            return self.auto_hydrate_semantic(query, current_usage, max_tokens, semantic).await;
        }

        // Fallback to keyword-based matching
        self.auto_hydrate_keyword(query, current_usage, max_tokens).await
    }

    /// Semantic auto-hydration using embedding similarity (RAPTOR-style).
    async fn auto_hydrate_semantic(
        &self,
        query: &str,
        current_usage: &LayerUsage,
        max_tokens: usize,
        semantic: &SemanticSearch,
    ) -> Result<HydrationResult> {
        debug!("Using semantic auto-hydration for query: {}", &query[..query.len().min(50)]);

        // Search archived milestones by embedding similarity
        let archived_matches = semantic
            .search_milestones(query, 20, true)
            .await?
            .into_iter()
            .filter(|s| s.item.is_archived && s.score >= 0.5) // Similarity threshold
            .collect::<Vec<_>>();

        debug!("Found {} relevant archived milestones", archived_matches.len());

        // Select milestones within token budget, ordered by combined score
        let mut to_hydrate = Vec::new();
        let mut tokens = 0;

        for scored in archived_matches {
            let combined = combined_relevance_score(
                scored.score,
                scored.item.importance_score,
                scored.item.recency_score,
            );

            if combined < 0.3 {
                continue; // Below relevance threshold
            }

            if tokens + scored.item.token_budget.total_tokens as usize > max_tokens {
                continue; // Would exceed budget
            }

            to_hydrate.push(scored.item.id);
            tokens += scored.item.token_budget.total_tokens as usize;
        }

        // Hydrate selected milestones
        let mut all_hydrated = Vec::new();
        let mut all_skipped = Vec::new();
        let mut total_tokens = 0;

        for milestone_id in to_hydrate {
            let result = self.hydrate_milestone(&milestone_id, current_usage).await?;
            all_hydrated.extend(result.hydrated);
            all_skipped.extend(result.skipped);
            total_tokens += result.tokens_used;
        }

        Ok(HydrationResult {
            hydrated: all_hydrated,
            skipped: all_skipped,
            tokens_used: total_tokens,
            budget_remaining: max_tokens.saturating_sub(total_tokens),
        })
    }

    /// Keyword-based auto-hydration (fallback when no embeddings).
    async fn auto_hydrate_keyword(
        &self,
        query: &str,
        current_usage: &LayerUsage,
        max_tokens: usize,
    ) -> Result<HydrationResult> {
        // Get archived milestones that might be relevant
        let archived = self
            .store
            .get_milestones_by_relevance(None, 10, true)
            .await?;

        // Score by keyword overlap
        let query_lower = query.to_lowercase();
        let query_terms: std::collections::HashSet<String> =
            query_lower.split_whitespace().map(String::from).collect();

        let mut scored: Vec<_> = archived
            .iter()
            .filter(|m| m.is_archived)
            .map(|m| {
                let summary_lower = m.summary.to_lowercase();
                let summary_terms: std::collections::HashSet<String> =
                    summary_lower.split_whitespace().map(String::from).collect();
                let overlap = query_terms.intersection(&summary_terms).count();
                let score = overlap as f64 / query_terms.len().max(1) as f64;
                (score, m)
            })
            .collect();

        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        // Select milestones within token budget
        let mut to_hydrate = Vec::new();
        let mut tokens = 0;

        for (_, milestone) in scored {
            if tokens + milestone.token_budget.total_tokens as usize > max_tokens {
                break;
            }
            to_hydrate.push(milestone.id);
            tokens += milestone.token_budget.total_tokens as usize;
        }

        // Hydrate selected milestones
        let mut all_hydrated = Vec::new();
        let mut all_skipped = Vec::new();
        let mut total_tokens = 0;

        for milestone_id in to_hydrate {
            let result = self.hydrate_milestone(&milestone_id, current_usage).await?;
            all_hydrated.extend(result.hydrated);
            all_skipped.extend(result.skipped);
            total_tokens += result.tokens_used;
        }

        Ok(HydrationResult {
            hydrated: all_hydrated,
            skipped: all_skipped,
            tokens_used: total_tokens,
            budget_remaining: max_tokens.saturating_sub(total_tokens),
        })
    }
}

/// Trait for context injection into prompts.
pub trait ContextInjector: Send + Sync {
    /// Generate context prefix from H-MEM layers.
    fn generate_context_prefix(&self, session_id: &str) -> String;
}

/// Simple context injector that uses a pre-computed snapshot.
pub struct SnapshotContextInjector {
    snapshot: ContextSnapshot,
}

impl SnapshotContextInjector {
    pub fn new(snapshot: ContextSnapshot) -> Self {
        Self { snapshot }
    }
}

impl ContextInjector for SnapshotContextInjector {
    fn generate_context_prefix(&self, _session_id: &str) -> String {
        self.snapshot.render()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_context_snapshot_render() {
        let mut snapshot = ContextSnapshot::empty();

        snapshot.task_intent = Some(TaskIntent::new(
            "session-123",
            "Refactor auth module",
            vec!["Maintain backward compatibility".to_string()],
            vec!["All tests pass".to_string()],
        ));

        let rendered = snapshot.render();

        assert!(rendered.contains("PROTECTED CORE"));
        assert!(rendered.contains("Refactor auth module"));
        assert!(rendered.contains("Maintain backward compatibility"));
    }
}

//! Semantic search module for RAPTOR-style retrieval.
//!
//! This module provides embedding-based similarity search for H-MEM items,
//! enabling semantic matching of queries against milestones and episodes.

mod similarity;

pub use similarity::{cosine_similarity, top_k_similar, ScoredItem};

use crate::embeddings::EmbeddingProvider;
use crate::error::Result;
use crate::models::{Episode, HMemId, Milestone};
use crate::store::HMemStore;
use std::sync::Arc;
use tracing::debug;

/// Semantic search engine for H-MEM.
pub struct SemanticSearch {
    provider: Arc<dyn EmbeddingProvider>,
    store: Arc<HMemStore>,
}

impl SemanticSearch {
    /// Create a new semantic search engine.
    pub fn new(provider: Arc<dyn EmbeddingProvider>, store: Arc<HMemStore>) -> Self {
        Self { provider, store }
    }

    /// Search milestones by semantic similarity to query.
    pub async fn search_milestones(
        &self,
        query: &str,
        limit: usize,
        include_archived: bool,
    ) -> Result<Vec<ScoredItem<Milestone>>> {
        // Generate query embedding
        let query_embedding = self.provider.embed(query).await?;

        // Get all milestones with embeddings
        let milestones = self.store.get_milestones_with_embeddings(include_archived)?;

        debug!(
            "Searching {} milestones for query: {}",
            milestones.len(),
            &query[..query.len().min(50)]
        );

        // Score and rank by similarity
        let mut scored: Vec<_> = milestones
            .into_iter()
            .filter_map(|m| {
                m.embedding.as_ref().map(|e| {
                    let score = cosine_similarity(&query_embedding, e);
                    ScoredItem { item: m.clone(), score }
                })
            })
            .collect();

        // Sort by score descending
        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));

        // Take top-k
        scored.truncate(limit);

        Ok(scored)
    }

    /// Search episodes by semantic similarity.
    pub async fn search_episodes(
        &self,
        query: &str,
        work_stream_id: Option<&HMemId>,
        limit: usize,
    ) -> Result<Vec<ScoredItem<Episode>>> {
        // Generate query embedding
        let query_embedding = self.provider.embed(query).await?;

        // Get episodes with embeddings
        let episodes = self.store.get_episodes_with_embeddings(work_stream_id)?;

        debug!(
            "Searching {} episodes for query: {}",
            episodes.len(),
            &query[..query.len().min(50)]
        );

        // Score and rank
        let mut scored: Vec<_> = episodes
            .into_iter()
            .filter_map(|e| {
                e.embedding.as_ref().map(|emb| {
                    let score = cosine_similarity(&query_embedding, emb);
                    ScoredItem { item: e.clone(), score }
                })
            })
            .collect();

        scored.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);

        Ok(scored)
    }

    /// Multi-level hierarchical search (milestones first, then episodes within).
    pub async fn search_hierarchical(
        &self,
        query: &str,
        milestone_limit: usize,
        episode_limit_per_milestone: usize,
    ) -> Result<HierarchicalSearchResult> {
        // Search milestones first
        let milestone_matches = self.search_milestones(query, milestone_limit, false).await?;

        // For each matched milestone, search its episodes
        let mut results = Vec::new();
        for scored_milestone in milestone_matches {
            let milestone_episodes = self.store.get_episodes_by_milestone(&scored_milestone.item.id)?;

            // Score episodes within this milestone
            let query_embedding = self.provider.embed(query).await?;
            let mut scored_episodes: Vec<_> = milestone_episodes
                .into_iter()
                .filter_map(|e| {
                    e.embedding.as_ref().map(|emb| {
                        let score = cosine_similarity(&query_embedding, emb);
                        ScoredItem { item: e.clone(), score }
                    })
                })
                .collect();

            scored_episodes.sort_by(|a, b| {
                b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal)
            });
            scored_episodes.truncate(episode_limit_per_milestone);

            results.push(MilestoneWithEpisodes {
                milestone: scored_milestone,
                episodes: scored_episodes,
            });
        }

        Ok(HierarchicalSearchResult { results })
    }

    /// Get the underlying embedding provider.
    pub fn provider(&self) -> &Arc<dyn EmbeddingProvider> {
        &self.provider
    }
}

/// Result of hierarchical search.
#[derive(Debug)]
pub struct HierarchicalSearchResult {
    /// Matched milestones with their relevant episodes.
    pub results: Vec<MilestoneWithEpisodes>,
}

/// A milestone with its most relevant episodes.
#[derive(Debug)]
pub struct MilestoneWithEpisodes {
    /// The matched milestone with its score.
    pub milestone: ScoredItem<Milestone>,
    /// Top episodes within this milestone.
    pub episodes: Vec<ScoredItem<Episode>>,
}

/// Configuration for semantic search.
#[derive(Debug, Clone)]
pub struct SemanticSearchConfig {
    /// Minimum similarity threshold for matches.
    pub similarity_threshold: f32,
    /// Maximum milestones to return per search.
    pub milestone_search_limit: usize,
    /// Maximum episodes to return per search.
    pub episode_search_limit: usize,
}

impl Default for SemanticSearchConfig {
    fn default() -> Self {
        Self {
            similarity_threshold: 0.5,
            milestone_search_limit: 10,
            episode_search_limit: 50,
        }
    }
}

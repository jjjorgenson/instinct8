//! SQLite storage layer for H-MEM.
//!
//! Provides persistent storage for all memory layers with efficient
//! queries for retrieval, offboarding, and hydration.
//!
//! Note: Uses std::sync::Mutex instead of tokio::sync::RwLock to make
//! the store Send + Sync. SQLite operations are fast enough that
//! blocking briefly is acceptable.

mod connection;
mod migrations;
mod repos;

pub use connection::ConnectionPool;
pub use migrations::run_migrations;
pub use repos::*;

use crate::error::Result;
use crate::models::*;
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Main storage interface for H-MEM.
///
/// Thread-safe wrapper around SQLite connection pool.
/// Uses std::sync::Mutex to ensure Send + Sync.
pub struct HMemStore {
    pool: Arc<Mutex<ConnectionPool>>,
}

impl HMemStore {
    /// Create a new store with the given database path.
    pub fn new(db_path: impl AsRef<Path>) -> Result<Self> {
        let pool = ConnectionPool::new(db_path)?;
        run_migrations(&pool)?;

        Ok(Self {
            pool: Arc::new(Mutex::new(pool)),
        })
    }

    /// Create an in-memory store (for testing).
    pub fn in_memory() -> Result<Self> {
        let pool = ConnectionPool::in_memory()?;
        run_migrations(&pool)?;

        Ok(Self {
            pool: Arc::new(Mutex::new(pool)),
        })
    }

    // ========== Task Intent Operations ==========

    /// Create a new task intent.
    pub async fn create_task_intent(&self, intent: &TaskIntent) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::insert_task_intent(&pool, intent)
    }

    /// Get task intent by session ID.
    pub async fn get_task_intent(&self, session_id: &str) -> Result<Option<TaskIntent>> {
        let pool = self.pool.lock().unwrap();
        repos::get_task_intent_by_session(&pool, session_id)
    }

    /// Update task intent.
    pub async fn update_task_intent(&self, intent: &TaskIntent) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::update_task_intent(&pool, intent)
    }

    // ========== Work Stream Operations ==========

    /// Create a new work stream.
    pub async fn create_work_stream(&self, stream: &WorkStream) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::insert_work_stream(&pool, stream)
    }

    /// Get work streams for a task intent.
    pub async fn get_work_streams(&self, task_intent_id: &HMemId) -> Result<Vec<WorkStream>> {
        let pool = self.pool.lock().unwrap();
        repos::get_work_streams_by_task(&pool, task_intent_id)
    }

    /// Get work stream by ID.
    pub async fn get_work_stream(&self, id: &HMemId) -> Result<Option<WorkStream>> {
        let pool = self.pool.lock().unwrap();
        repos::get_work_stream_by_id(&pool, id)
    }

    /// Update work stream.
    pub async fn update_work_stream(&self, stream: &WorkStream) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::update_work_stream(&pool, stream)
    }

    /// Get active work stream (most recently touched with in_progress status).
    pub async fn get_active_work_stream(&self, task_intent_id: &HMemId) -> Result<Option<WorkStream>> {
        let pool = self.pool.lock().unwrap();
        repos::get_active_work_stream(&pool, task_intent_id)
    }

    // ========== Milestone Operations ==========

    /// Create a new milestone.
    pub async fn create_milestone(&self, milestone: &Milestone) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::insert_milestone(&pool, milestone)
    }

    /// Get milestones for a work stream.
    pub async fn get_milestones(&self, work_stream_id: &HMemId) -> Result<Vec<Milestone>> {
        let pool = self.pool.lock().unwrap();
        repos::get_milestones_by_work_stream(&pool, work_stream_id)
    }

    /// Get milestone by ID.
    pub async fn get_milestone(&self, id: &HMemId) -> Result<Option<Milestone>> {
        let pool = self.pool.lock().unwrap();
        repos::get_milestone_by_id(&pool, id)
    }

    /// Update milestone.
    pub async fn update_milestone(&self, milestone: &Milestone) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::update_milestone(&pool, milestone)
    }

    /// Get milestones by relevance score.
    pub async fn get_milestones_by_relevance(
        &self,
        work_stream_id: Option<&HMemId>,
        limit: usize,
        include_archived: bool,
    ) -> Result<Vec<Milestone>> {
        let pool = self.pool.lock().unwrap();
        repos::get_milestones_by_relevance(&pool, work_stream_id, limit, include_archived)
    }

    /// Get milestones by recency.
    pub async fn get_milestones_by_recency(
        &self,
        work_stream_id: Option<&HMemId>,
        limit: usize,
        include_archived: bool,
    ) -> Result<Vec<Milestone>> {
        let pool = self.pool.lock().unwrap();
        repos::get_milestones_by_recency(&pool, work_stream_id, limit, include_archived)
    }

    // ========== Episode Operations ==========

    /// Create a new episode.
    pub async fn create_episode(&self, episode: &Episode) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::insert_episode(&pool, episode)
    }

    /// Get episodes for a milestone.
    pub async fn get_episodes_for_milestone(&self, milestone_id: &HMemId) -> Result<Vec<Episode>> {
        let pool = self.pool.lock().unwrap();
        repos::get_episodes_by_milestone(&pool, milestone_id)
    }

    /// Get episodes for a work stream.
    pub async fn get_episodes_for_work_stream(&self, work_stream_id: &HMemId) -> Result<Vec<Episode>> {
        let pool = self.pool.lock().unwrap();
        repos::get_episodes_by_work_stream(&pool, work_stream_id)
    }

    /// Get orphan episodes (not yet assigned to a milestone).
    pub async fn get_orphan_episodes(&self, work_stream_id: &HMemId, limit: usize) -> Result<Vec<Episode>> {
        let pool = self.pool.lock().unwrap();
        repos::get_orphan_episodes(&pool, work_stream_id, limit)
    }

    /// Update episode.
    pub async fn update_episode(&self, episode: &Episode) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::update_episode(&pool, episode)
    }

    /// Get episode by ID.
    pub async fn get_episode(&self, id: &HMemId) -> Result<Option<Episode>> {
        let pool = self.pool.lock().unwrap();
        repos::get_episode_by_id(&pool, id)
    }

    /// Get stale episodes (older than threshold).
    pub async fn get_stale_episodes(&self, threshold_minutes: i64) -> Result<Vec<Episode>> {
        let pool = self.pool.lock().unwrap();
        repos::get_stale_episodes(&pool, threshold_minutes)
    }

    // ========== Batch Operations ==========

    /// Get total token count for all active layers.
    pub async fn get_total_token_count(&self, session_id: &str) -> Result<i64> {
        let pool = self.pool.lock().unwrap();
        repos::get_total_token_count(&pool, session_id)
    }

    /// Archive multiple episodes.
    pub async fn archive_episodes(&self, episode_ids: &[HMemId]) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::archive_episodes(&pool, episode_ids)
    }

    /// Archive milestone and its episodes.
    pub async fn archive_milestone(&self, milestone_id: &HMemId) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::archive_milestone(&pool, milestone_id)
    }

    // ========== Embedding Operations (RAPTOR-style) ==========

    /// Get milestones with their embeddings for semantic search.
    pub fn get_milestones_with_embeddings(&self, include_archived: bool) -> Result<Vec<Milestone>> {
        let pool = self.pool.lock().unwrap();
        repos::get_milestones_with_embeddings(&pool, include_archived)
    }

    /// Get episodes with their embeddings for semantic search.
    pub fn get_episodes_with_embeddings(&self, work_stream_id: Option<&HMemId>) -> Result<Vec<Episode>> {
        let pool = self.pool.lock().unwrap();
        repos::get_episodes_with_embeddings(&pool, work_stream_id)
    }

    /// Get episodes by milestone (synchronous for semantic search).
    pub fn get_episodes_by_milestone(&self, milestone_id: &HMemId) -> Result<Vec<Episode>> {
        let pool = self.pool.lock().unwrap();
        repos::get_episodes_by_milestone(&pool, milestone_id)
    }

    /// Update milestone embedding.
    pub fn update_milestone_embedding(
        &self,
        milestone_id: &HMemId,
        embedding: &[f32],
        model: &str,
    ) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::update_milestone_embedding(&pool, milestone_id, embedding, model)
    }

    /// Update episode embedding.
    pub fn update_episode_embedding(
        &self,
        episode_id: &HMemId,
        embedding: &[f32],
        model: &str,
    ) -> Result<()> {
        let pool = self.pool.lock().unwrap();
        repos::update_episode_embedding(&pool, episode_id, embedding, model)
    }
}

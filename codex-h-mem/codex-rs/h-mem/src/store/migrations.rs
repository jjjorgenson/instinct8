//! Database schema migrations.

use super::ConnectionPool;
use crate::error::Result;

/// Current schema version.
const CURRENT_VERSION: i32 = 2;

/// Run all pending migrations.
pub fn run_migrations(pool: &ConnectionPool) -> Result<()> {
    let conn = pool.conn();

    // Create schema_version table if it doesn't exist
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS schema_version (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        ",
    )?;

    // Get current version
    let current: i32 = conn
        .query_row(
            "SELECT COALESCE(MAX(version), 0) FROM schema_version",
            [],
            |row| row.get(0),
        )
        .unwrap_or(0);

    // Run migrations
    if current < 1 {
        migrate_v1(pool)?;
    }
    if current < 2 {
        migrate_v2(pool)?;
    }

    Ok(())
}

/// Version 1: Initial schema.
fn migrate_v1(pool: &ConnectionPool) -> Result<()> {
    let conn = pool.conn();

    conn.execute_batch(
        r#"
        -- ============================================================
        -- LAYER 1: Task Intent (Domain Layer)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS task_intents (
            id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),

            goal_statement TEXT NOT NULL,
            original_goal_statement TEXT,
            success_criteria TEXT NOT NULL DEFAULT '[]',
            constraints TEXT NOT NULL DEFAULT '[]',

            status TEXT NOT NULL DEFAULT 'active'
                CHECK (status IN ('active', 'completed', 'abandoned')),

            goal_decisions TEXT NOT NULL DEFAULT '[]',

            token_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_task_intents_session ON task_intents(session_id);

        -- ============================================================
        -- LAYER 2: Work Streams (Category Layer)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS work_streams (
            id TEXT PRIMARY KEY,
            task_intent_id TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            updated_at TEXT NOT NULL DEFAULT (datetime('now')),

            name TEXT NOT NULL,
            description TEXT,

            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'in_progress', 'completed', 'blocked', 'abandoned')),
            priority INTEGER NOT NULL DEFAULT 0,
            sort_order INTEGER NOT NULL DEFAULT 0,

            depends_on TEXT NOT NULL DEFAULT '[]',

            completed_milestones INTEGER NOT NULL DEFAULT 0,
            total_milestones INTEGER NOT NULL DEFAULT 0,

            token_count INTEGER NOT NULL DEFAULT 0,
            last_activity TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (task_intent_id) REFERENCES task_intents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_work_streams_task ON work_streams(task_intent_id);
        CREATE INDEX IF NOT EXISTS idx_work_streams_status ON work_streams(status);

        -- ============================================================
        -- LAYER 3: Milestones (Memory Trace Layer)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS milestones (
            id TEXT PRIMARY KEY,
            work_stream_id TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),

            summary TEXT NOT NULL,
            decisions TEXT NOT NULL DEFAULT '[]',
            affected_files TEXT NOT NULL DEFAULT '[]',

            importance_score REAL NOT NULL DEFAULT 0.5,
            recency_score REAL NOT NULL DEFAULT 1.0,

            is_archived INTEGER NOT NULL DEFAULT 0,
            archived_at TEXT,

            episode_count INTEGER NOT NULL DEFAULT 0,
            token_count INTEGER NOT NULL DEFAULT 0,

            FOREIGN KEY (work_stream_id) REFERENCES work_streams(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_milestones_work_stream ON milestones(work_stream_id);
        CREATE INDEX IF NOT EXISTS idx_milestones_archived ON milestones(is_archived);
        CREATE INDEX IF NOT EXISTS idx_milestones_relevance ON milestones(importance_score DESC, recency_score DESC);

        -- ============================================================
        -- LAYER 4: Episodes (Action Layer)
        -- ============================================================
        CREATE TABLE IF NOT EXISTS episodes (
            id TEXT PRIMARY KEY,
            milestone_id TEXT,
            work_stream_id TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now')),

            episode_type TEXT NOT NULL
                CHECK (episode_type IN ('tool_call', 'file_edit', 'reasoning', 'user_input', 'assistant_output', 'web_search')),

            content TEXT NOT NULL,
            tool_info TEXT,

            duration_ms INTEGER,
            sequence_number INTEGER NOT NULL,

            is_compacted INTEGER NOT NULL DEFAULT 0,
            compacted_summary TEXT,

            token_count INTEGER NOT NULL DEFAULT 0,

            FOREIGN KEY (milestone_id) REFERENCES milestones(id) ON DELETE SET NULL,
            FOREIGN KEY (work_stream_id) REFERENCES work_streams(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_episodes_milestone ON episodes(milestone_id);
        CREATE INDEX IF NOT EXISTS idx_episodes_work_stream ON episodes(work_stream_id);
        CREATE INDEX IF NOT EXISTS idx_episodes_created ON episodes(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_episodes_orphan ON episodes(work_stream_id, milestone_id) WHERE milestone_id IS NULL;

        -- ============================================================
        -- AUXILIARY: Affected Files Index
        -- ============================================================
        CREATE TABLE IF NOT EXISTS affected_files_index (
            id TEXT PRIMARY KEY,
            milestone_id TEXT NOT NULL,
            file_path TEXT NOT NULL,
            change_type TEXT NOT NULL
                CHECK (change_type IN ('created', 'modified', 'deleted')),
            created_at TEXT NOT NULL DEFAULT (datetime('now')),

            FOREIGN KEY (milestone_id) REFERENCES milestones(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_affected_files_path ON affected_files_index(file_path);
        CREATE INDEX IF NOT EXISTS idx_affected_files_milestone ON affected_files_index(milestone_id);

        -- Record migration
        INSERT INTO schema_version (version) VALUES (1);
        "#,
    )?;

    Ok(())
}

/// Version 2: Add embedding columns for RAPTOR-style semantic search.
fn migrate_v2(pool: &ConnectionPool) -> Result<()> {
    let conn = pool.conn();

    conn.execute_batch(
        r#"
        -- ============================================================
        -- MIGRATION V2: Embedding support for semantic retrieval
        -- ============================================================

        -- Add embedding columns to milestones
        ALTER TABLE milestones ADD COLUMN embedding BLOB;
        ALTER TABLE milestones ADD COLUMN embedding_model TEXT;

        -- Add embedding columns to episodes
        ALTER TABLE episodes ADD COLUMN embedding BLOB;
        ALTER TABLE episodes ADD COLUMN embedding_model TEXT;

        -- Index for efficient queries on items with embeddings
        CREATE INDEX IF NOT EXISTS idx_milestones_has_embedding
            ON milestones(embedding IS NOT NULL) WHERE embedding IS NOT NULL;
        CREATE INDEX IF NOT EXISTS idx_episodes_has_embedding
            ON episodes(embedding IS NOT NULL) WHERE embedding IS NOT NULL;

        -- Record migration
        INSERT INTO schema_version (version) VALUES (2);
        "#,
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_migrations() {
        let pool = ConnectionPool::in_memory().expect("Failed to create pool");
        run_migrations(&pool).expect("Migrations failed");

        // Verify tables exist
        let tables: Vec<String> = pool
            .conn()
            .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            .expect("Failed to prepare statement")
            .query_map([], |row| row.get(0))
            .expect("Failed to query")
            .filter_map(|r| r.ok())
            .collect();

        assert!(tables.contains(&"task_intents".to_string()));
        assert!(tables.contains(&"work_streams".to_string()));
        assert!(tables.contains(&"milestones".to_string()));
        assert!(tables.contains(&"episodes".to_string()));
    }
}

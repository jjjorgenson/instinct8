//! Repository functions for CRUD operations on H-MEM layers.

use super::ConnectionPool;
use crate::error::Result;
use crate::models::*;
use rusqlite::params;

// ========== Task Intent ==========

pub fn insert_task_intent(pool: &ConnectionPool, intent: &TaskIntent) -> Result<()> {
    let conn = pool.conn();

    let success_criteria = serde_json::to_string(&intent.success_criteria)?;
    let constraints = serde_json::to_string(&intent.constraints)?;
    let goal_decisions = serde_json::to_string(&intent.goal_decisions)?;

    conn.execute(
        "INSERT INTO task_intents (
            id, session_id, created_at, updated_at,
            goal_statement, original_goal_statement,
            success_criteria, constraints, status,
            goal_decisions, token_count
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
        params![
            intent.id.to_string(),
            intent.session_id,
            intent.created_at,
            intent.updated_at,
            intent.goal_statement,
            intent.original_goal_statement,
            success_criteria,
            constraints,
            intent.status.as_str(),
            goal_decisions,
            intent.token_budget.total_tokens,
        ],
    )?;

    Ok(())
}

pub fn get_task_intent_by_session(pool: &ConnectionPool, session_id: &str) -> Result<Option<TaskIntent>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, session_id, created_at, updated_at,
                goal_statement, original_goal_statement,
                success_criteria, constraints, status,
                goal_decisions, token_count
         FROM task_intents WHERE session_id = ?1",
    )?;

    let result = stmt.query_row(params![session_id], |row| {
        let id: String = row.get(0)?;
        let success_criteria: String = row.get(6)?;
        let constraints: String = row.get(7)?;
        let status: String = row.get(8)?;
        let goal_decisions: String = row.get(9)?;
        let token_count: i64 = row.get(10)?;

        Ok(TaskIntent {
            id: HMemId::from_string(&id).unwrap_or_default(),
            session_id: row.get(1)?,
            created_at: row.get(2)?,
            updated_at: row.get(3)?,
            goal_statement: row.get(4)?,
            original_goal_statement: row.get(5)?,
            success_criteria: serde_json::from_str(&success_criteria).unwrap_or_default(),
            constraints: serde_json::from_str(&constraints).unwrap_or_default(),
            status: NodeStatus::from_str(&status).unwrap_or_default(),
            goal_decisions: serde_json::from_str(&goal_decisions).unwrap_or_default(),
            token_budget: TokenBudget::new(token_count, token_count, 0),
        })
    });

    match result {
        Ok(intent) => Ok(Some(intent)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn update_task_intent(pool: &ConnectionPool, intent: &TaskIntent) -> Result<()> {
    let conn = pool.conn();

    let success_criteria = serde_json::to_string(&intent.success_criteria)?;
    let constraints = serde_json::to_string(&intent.constraints)?;
    let goal_decisions = serde_json::to_string(&intent.goal_decisions)?;

    conn.execute(
        "UPDATE task_intents SET
            updated_at = ?1,
            goal_statement = ?2,
            success_criteria = ?3,
            constraints = ?4,
            status = ?5,
            goal_decisions = ?6,
            token_count = ?7
         WHERE id = ?8",
        params![
            intent.updated_at,
            intent.goal_statement,
            success_criteria,
            constraints,
            intent.status.as_str(),
            goal_decisions,
            intent.token_budget.total_tokens,
            intent.id.to_string(),
        ],
    )?;

    Ok(())
}

// ========== Work Stream ==========

pub fn insert_work_stream(pool: &ConnectionPool, stream: &WorkStream) -> Result<()> {
    let conn = pool.conn();

    let depends_on = serde_json::to_string(&stream.depends_on)?;

    conn.execute(
        "INSERT INTO work_streams (
            id, task_intent_id, created_at, updated_at,
            name, description, status, priority, sort_order,
            depends_on, completed_milestones, total_milestones,
            token_count, last_activity
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            stream.id.to_string(),
            stream.task_intent_id.to_string(),
            stream.created_at,
            stream.updated_at,
            stream.name,
            stream.description,
            stream.status.as_str(),
            stream.priority,
            stream.sort_order,
            depends_on,
            stream.completed_milestones,
            stream.total_milestones,
            stream.token_budget.total_tokens,
            stream.last_activity,
        ],
    )?;

    Ok(())
}

pub fn get_work_streams_by_task(pool: &ConnectionPool, task_intent_id: &HMemId) -> Result<Vec<WorkStream>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, task_intent_id, created_at, updated_at,
                name, description, status, priority, sort_order,
                depends_on, completed_milestones, total_milestones,
                token_count, last_activity
         FROM work_streams WHERE task_intent_id = ?1 ORDER BY sort_order, priority DESC",
    )?;

    let rows = stmt.query_map(params![task_intent_id.to_string()], |row| {
        parse_work_stream_row(row)
    })?;

    let mut streams = Vec::new();
    for row in rows {
        streams.push(row?);
    }

    Ok(streams)
}

pub fn get_work_stream_by_id(pool: &ConnectionPool, id: &HMemId) -> Result<Option<WorkStream>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, task_intent_id, created_at, updated_at,
                name, description, status, priority, sort_order,
                depends_on, completed_milestones, total_milestones,
                token_count, last_activity
         FROM work_streams WHERE id = ?1",
    )?;

    let result = stmt.query_row(params![id.to_string()], |row| parse_work_stream_row(row));

    match result {
        Ok(stream) => Ok(Some(stream)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn get_active_work_stream(pool: &ConnectionPool, task_intent_id: &HMemId) -> Result<Option<WorkStream>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, task_intent_id, created_at, updated_at,
                name, description, status, priority, sort_order,
                depends_on, completed_milestones, total_milestones,
                token_count, last_activity
         FROM work_streams
         WHERE task_intent_id = ?1 AND status = 'in_progress'
         ORDER BY last_activity DESC LIMIT 1",
    )?;

    let result = stmt.query_row(params![task_intent_id.to_string()], |row| parse_work_stream_row(row));

    match result {
        Ok(stream) => Ok(Some(stream)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn update_work_stream(pool: &ConnectionPool, stream: &WorkStream) -> Result<()> {
    let conn = pool.conn();

    let depends_on = serde_json::to_string(&stream.depends_on)?;

    conn.execute(
        "UPDATE work_streams SET
            updated_at = ?1,
            name = ?2,
            description = ?3,
            status = ?4,
            priority = ?5,
            sort_order = ?6,
            depends_on = ?7,
            completed_milestones = ?8,
            total_milestones = ?9,
            token_count = ?10,
            last_activity = ?11
         WHERE id = ?12",
        params![
            stream.updated_at,
            stream.name,
            stream.description,
            stream.status.as_str(),
            stream.priority,
            stream.sort_order,
            depends_on,
            stream.completed_milestones,
            stream.total_milestones,
            stream.token_budget.total_tokens,
            stream.last_activity,
            stream.id.to_string(),
        ],
    )?;

    Ok(())
}

fn parse_work_stream_row(row: &rusqlite::Row) -> rusqlite::Result<WorkStream> {
    let id: String = row.get(0)?;
    let task_intent_id: String = row.get(1)?;
    let status: String = row.get(6)?;
    let depends_on: String = row.get(9)?;
    let token_count: i64 = row.get(12)?;

    Ok(WorkStream {
        id: HMemId::from_string(&id).unwrap_or_default(),
        task_intent_id: HMemId::from_string(&task_intent_id).unwrap_or_default(),
        created_at: row.get(2)?,
        updated_at: row.get(3)?,
        name: row.get(4)?,
        description: row.get(5)?,
        status: NodeStatus::from_str(&status).unwrap_or_default(),
        priority: row.get(7)?,
        sort_order: row.get(8)?,
        depends_on: serde_json::from_str(&depends_on).unwrap_or_default(),
        completed_milestones: row.get(10)?,
        total_milestones: row.get(11)?,
        token_budget: TokenBudget::new(token_count, 0, token_count),
        last_activity: row.get(13)?,
    })
}

// ========== Milestone ==========

pub fn insert_milestone(pool: &ConnectionPool, milestone: &Milestone) -> Result<()> {
    let conn = pool.conn();

    let decisions = serde_json::to_string(&milestone.decisions)?;
    let affected_files = serde_json::to_string(&milestone.affected_files)?;
    let embedding_blob = milestone.embedding.as_ref().map(|e| embedding_to_blob(e));

    conn.execute(
        "INSERT INTO milestones (
            id, work_stream_id, created_at, summary,
            decisions, affected_files,
            importance_score, recency_score,
            is_archived, archived_at,
            episode_count, token_count,
            embedding, embedding_model
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            milestone.id.to_string(),
            milestone.work_stream_id.to_string(),
            milestone.created_at,
            milestone.summary,
            decisions,
            affected_files,
            milestone.importance_score,
            milestone.recency_score,
            milestone.is_archived as i32,
            milestone.archived_at,
            milestone.episode_count,
            milestone.token_budget.total_tokens,
            embedding_blob,
            milestone.embedding_model,
        ],
    )?;

    Ok(())
}

pub fn get_milestones_by_work_stream(pool: &ConnectionPool, work_stream_id: &HMemId) -> Result<Vec<Milestone>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, work_stream_id, created_at, summary,
                decisions, affected_files,
                importance_score, recency_score,
                is_archived, archived_at,
                episode_count, token_count
         FROM milestones WHERE work_stream_id = ?1 ORDER BY created_at DESC",
    )?;

    let rows = stmt.query_map(params![work_stream_id.to_string()], |row| {
        parse_milestone_row(row)
    })?;

    let mut milestones = Vec::new();
    for row in rows {
        milestones.push(row?);
    }

    Ok(milestones)
}

pub fn get_milestone_by_id(pool: &ConnectionPool, id: &HMemId) -> Result<Option<Milestone>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, work_stream_id, created_at, summary,
                decisions, affected_files,
                importance_score, recency_score,
                is_archived, archived_at,
                episode_count, token_count
         FROM milestones WHERE id = ?1",
    )?;

    let result = stmt.query_row(params![id.to_string()], |row| parse_milestone_row(row));

    match result {
        Ok(milestone) => Ok(Some(milestone)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn get_milestones_by_relevance(
    pool: &ConnectionPool,
    work_stream_id: Option<&HMemId>,
    limit: usize,
    include_archived: bool,
) -> Result<Vec<Milestone>> {
    let conn = pool.conn();

    let mut milestones = Vec::new();

    if let Some(ws_id) = work_stream_id {
        let sql = format!(
            "SELECT id, work_stream_id, created_at, summary,
                    decisions, affected_files,
                    importance_score, recency_score,
                    is_archived, archived_at,
                    episode_count, token_count
             FROM milestones
             WHERE work_stream_id = ?1
             {}
             ORDER BY (importance_score * 0.6 + recency_score * 0.4) DESC
             LIMIT ?2",
            if include_archived { "" } else { "AND is_archived = 0" }
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params![ws_id.to_string(), limit as i64], |row| {
            parse_milestone_row(row)
        })?;
        for row in rows {
            milestones.push(row?);
        }
    } else {
        let sql = format!(
            "SELECT id, work_stream_id, created_at, summary,
                    decisions, affected_files,
                    importance_score, recency_score,
                    is_archived, archived_at,
                    episode_count, token_count
             FROM milestones
             WHERE 1=1
             {}
             ORDER BY (importance_score * 0.6 + recency_score * 0.4) DESC
             LIMIT ?1",
            if include_archived { "" } else { "AND is_archived = 0" }
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            parse_milestone_row(row)
        })?;
        for row in rows {
            milestones.push(row?);
        }
    }

    Ok(milestones)
}

pub fn get_milestones_by_recency(
    pool: &ConnectionPool,
    work_stream_id: Option<&HMemId>,
    limit: usize,
    include_archived: bool,
) -> Result<Vec<Milestone>> {
    let conn = pool.conn();

    let mut milestones = Vec::new();

    if let Some(ws_id) = work_stream_id {
        let sql = format!(
            "SELECT id, work_stream_id, created_at, summary,
                    decisions, affected_files,
                    importance_score, recency_score,
                    is_archived, archived_at,
                    episode_count, token_count
             FROM milestones
             WHERE work_stream_id = ?1
             {}
             ORDER BY created_at DESC
             LIMIT ?2",
            if include_archived { "" } else { "AND is_archived = 0" }
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params![ws_id.to_string(), limit as i64], |row| {
            parse_milestone_row(row)
        })?;
        for row in rows {
            milestones.push(row?);
        }
    } else {
        let sql = format!(
            "SELECT id, work_stream_id, created_at, summary,
                    decisions, affected_files,
                    importance_score, recency_score,
                    is_archived, archived_at,
                    episode_count, token_count
             FROM milestones
             WHERE 1=1
             {}
             ORDER BY created_at DESC
             LIMIT ?1",
            if include_archived { "" } else { "AND is_archived = 0" }
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            parse_milestone_row(row)
        })?;
        for row in rows {
            milestones.push(row?);
        }
    }

    Ok(milestones)
}

pub fn update_milestone(pool: &ConnectionPool, milestone: &Milestone) -> Result<()> {
    let conn = pool.conn();

    let decisions = serde_json::to_string(&milestone.decisions)?;
    let affected_files = serde_json::to_string(&milestone.affected_files)?;

    conn.execute(
        "UPDATE milestones SET
            summary = ?1,
            decisions = ?2,
            affected_files = ?3,
            importance_score = ?4,
            recency_score = ?5,
            is_archived = ?6,
            archived_at = ?7,
            episode_count = ?8,
            token_count = ?9
         WHERE id = ?10",
        params![
            milestone.summary,
            decisions,
            affected_files,
            milestone.importance_score,
            milestone.recency_score,
            milestone.is_archived as i32,
            milestone.archived_at,
            milestone.episode_count,
            milestone.token_budget.total_tokens,
            milestone.id.to_string(),
        ],
    )?;

    Ok(())
}

pub fn archive_milestone(pool: &ConnectionPool, milestone_id: &HMemId) -> Result<()> {
    let conn = pool.conn();
    let now = chrono::Utc::now().to_rfc3339();

    conn.execute(
        "UPDATE milestones SET is_archived = 1, archived_at = ?1 WHERE id = ?2",
        params![now, milestone_id.to_string()],
    )?;

    // Also archive all episodes for this milestone
    conn.execute(
        "UPDATE episodes SET is_compacted = 1 WHERE milestone_id = ?1",
        params![milestone_id.to_string()],
    )?;

    Ok(())
}

fn parse_milestone_row(row: &rusqlite::Row) -> rusqlite::Result<Milestone> {
    let id: String = row.get(0)?;
    let work_stream_id: String = row.get(1)?;
    let decisions: String = row.get(4)?;
    let affected_files: String = row.get(5)?;
    let is_archived: i32 = row.get(8)?;
    let token_count: i64 = row.get(11)?;

    Ok(Milestone {
        id: HMemId::from_string(&id).unwrap_or_default(),
        work_stream_id: HMemId::from_string(&work_stream_id).unwrap_or_default(),
        created_at: row.get(2)?,
        summary: row.get(3)?,
        decisions: serde_json::from_str(&decisions).unwrap_or_default(),
        affected_files: serde_json::from_str(&affected_files).unwrap_or_default(),
        importance_score: row.get(6)?,
        recency_score: row.get(7)?,
        is_archived: is_archived != 0,
        archived_at: row.get(9)?,
        episode_count: row.get(10)?,
        token_budget: TokenBudget::new(token_count, 0, token_count),
        embedding: None, // Embeddings loaded separately for efficiency
        embedding_model: None,
    })
}

/// Parse milestone row including embeddings.
fn parse_milestone_row_with_embedding(row: &rusqlite::Row) -> rusqlite::Result<Milestone> {
    let id: String = row.get(0)?;
    let work_stream_id: String = row.get(1)?;
    let decisions: String = row.get(4)?;
    let affected_files: String = row.get(5)?;
    let is_archived: i32 = row.get(8)?;
    let token_count: i64 = row.get(11)?;
    let embedding_blob: Option<Vec<u8>> = row.get(12)?;
    let embedding_model: Option<String> = row.get(13)?;

    Ok(Milestone {
        id: HMemId::from_string(&id).unwrap_or_default(),
        work_stream_id: HMemId::from_string(&work_stream_id).unwrap_or_default(),
        created_at: row.get(2)?,
        summary: row.get(3)?,
        decisions: serde_json::from_str(&decisions).unwrap_or_default(),
        affected_files: serde_json::from_str(&affected_files).unwrap_or_default(),
        importance_score: row.get(6)?,
        recency_score: row.get(7)?,
        is_archived: is_archived != 0,
        archived_at: row.get(9)?,
        episode_count: row.get(10)?,
        token_budget: TokenBudget::new(token_count, 0, token_count),
        embedding: embedding_blob.map(|b| blob_to_embedding(&b)),
        embedding_model,
    })
}

// ========== Episode ==========

pub fn insert_episode(pool: &ConnectionPool, episode: &Episode) -> Result<()> {
    let conn = pool.conn();

    let content = serde_json::to_string(&episode.content)?;
    let tool_info = episode.tool_info.as_ref().map(|t| serde_json::to_string(t)).transpose()?;
    let embedding_blob = episode.embedding.as_ref().map(|e| embedding_to_blob(e));

    conn.execute(
        "INSERT INTO episodes (
            id, milestone_id, work_stream_id, created_at,
            episode_type, content, tool_info,
            duration_ms, sequence_number,
            is_compacted, compacted_summary, token_count,
            embedding, embedding_model
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
        params![
            episode.id.to_string(),
            episode.milestone_id.map(|id| id.to_string()),
            episode.work_stream_id.to_string(),
            episode.created_at,
            episode.episode_type.as_str(),
            content,
            tool_info,
            episode.duration_ms,
            episode.sequence_number,
            episode.is_compacted as i32,
            episode.compacted_summary,
            episode.token_budget.total_tokens,
            embedding_blob,
            episode.embedding_model,
        ],
    )?;

    Ok(())
}

pub fn get_episodes_by_milestone(pool: &ConnectionPool, milestone_id: &HMemId) -> Result<Vec<Episode>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, milestone_id, work_stream_id, created_at,
                episode_type, content, tool_info,
                duration_ms, sequence_number,
                is_compacted, compacted_summary, token_count
         FROM episodes WHERE milestone_id = ?1 ORDER BY sequence_number",
    )?;

    let rows = stmt.query_map(params![milestone_id.to_string()], |row| {
        parse_episode_row(row)
    })?;

    let mut episodes = Vec::new();
    for row in rows {
        episodes.push(row?);
    }

    Ok(episodes)
}

pub fn get_episodes_by_work_stream(pool: &ConnectionPool, work_stream_id: &HMemId) -> Result<Vec<Episode>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, milestone_id, work_stream_id, created_at,
                episode_type, content, tool_info,
                duration_ms, sequence_number,
                is_compacted, compacted_summary, token_count
         FROM episodes WHERE work_stream_id = ?1 ORDER BY sequence_number",
    )?;

    let rows = stmt.query_map(params![work_stream_id.to_string()], |row| {
        parse_episode_row(row)
    })?;

    let mut episodes = Vec::new();
    for row in rows {
        episodes.push(row?);
    }

    Ok(episodes)
}

pub fn get_orphan_episodes(pool: &ConnectionPool, work_stream_id: &HMemId, limit: usize) -> Result<Vec<Episode>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, milestone_id, work_stream_id, created_at,
                episode_type, content, tool_info,
                duration_ms, sequence_number,
                is_compacted, compacted_summary, token_count
         FROM episodes
         WHERE work_stream_id = ?1 AND milestone_id IS NULL
         ORDER BY sequence_number
         LIMIT ?2",
    )?;

    let rows = stmt.query_map(params![work_stream_id.to_string(), limit as i64], |row| {
        parse_episode_row(row)
    })?;

    let mut episodes = Vec::new();
    for row in rows {
        episodes.push(row?);
    }

    Ok(episodes)
}

pub fn get_episode_by_id(pool: &ConnectionPool, id: &HMemId) -> Result<Option<Episode>> {
    let conn = pool.conn();

    let mut stmt = conn.prepare(
        "SELECT id, milestone_id, work_stream_id, created_at,
                episode_type, content, tool_info,
                duration_ms, sequence_number,
                is_compacted, compacted_summary, token_count
         FROM episodes WHERE id = ?1",
    )?;

    let result = stmt.query_row(params![id.to_string()], |row| parse_episode_row(row));

    match result {
        Ok(episode) => Ok(Some(episode)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

pub fn get_stale_episodes(pool: &ConnectionPool, threshold_minutes: i64) -> Result<Vec<Episode>> {
    let conn = pool.conn();

    let threshold = chrono::Utc::now() - chrono::Duration::minutes(threshold_minutes);

    let mut stmt = conn.prepare(
        "SELECT id, milestone_id, work_stream_id, created_at,
                episode_type, content, tool_info,
                duration_ms, sequence_number,
                is_compacted, compacted_summary, token_count
         FROM episodes
         WHERE created_at < ?1 AND is_compacted = 0
         ORDER BY created_at",
    )?;

    let rows = stmt.query_map(params![threshold.to_rfc3339()], |row| {
        parse_episode_row(row)
    })?;

    let mut episodes = Vec::new();
    for row in rows {
        episodes.push(row?);
    }

    Ok(episodes)
}

pub fn update_episode(pool: &ConnectionPool, episode: &Episode) -> Result<()> {
    let conn = pool.conn();

    let content = serde_json::to_string(&episode.content)?;
    let tool_info = episode.tool_info.as_ref().map(|t| serde_json::to_string(t)).transpose()?;

    conn.execute(
        "UPDATE episodes SET
            milestone_id = ?1,
            content = ?2,
            tool_info = ?3,
            is_compacted = ?4,
            compacted_summary = ?5,
            token_count = ?6
         WHERE id = ?7",
        params![
            episode.milestone_id.map(|id| id.to_string()),
            content,
            tool_info,
            episode.is_compacted as i32,
            episode.compacted_summary,
            episode.token_budget.total_tokens,
            episode.id.to_string(),
        ],
    )?;

    Ok(())
}

pub fn archive_episodes(pool: &ConnectionPool, episode_ids: &[HMemId]) -> Result<()> {
    let conn = pool.conn();

    for id in episode_ids {
        conn.execute(
            "UPDATE episodes SET is_compacted = 1 WHERE id = ?1",
            params![id.to_string()],
        )?;
    }

    Ok(())
}

fn parse_episode_row(row: &rusqlite::Row) -> rusqlite::Result<Episode> {
    let id: String = row.get(0)?;
    let milestone_id: Option<String> = row.get(1)?;
    let work_stream_id: String = row.get(2)?;
    let episode_type: String = row.get(4)?;
    let content: String = row.get(5)?;
    let tool_info: Option<String> = row.get(6)?;
    let is_compacted: i32 = row.get(9)?;
    let token_count: i64 = row.get(11)?;

    Ok(Episode {
        id: HMemId::from_string(&id).unwrap_or_default(),
        milestone_id: milestone_id.and_then(|s| HMemId::from_string(&s).ok()),
        work_stream_id: HMemId::from_string(&work_stream_id).unwrap_or_default(),
        created_at: row.get(3)?,
        episode_type: EpisodeType::from_str(&episode_type).unwrap_or(EpisodeType::Reasoning),
        content: serde_json::from_str(&content).unwrap_or_default(),
        tool_info: tool_info.and_then(|s| serde_json::from_str(&s).ok()),
        duration_ms: row.get(7)?,
        sequence_number: row.get(8)?,
        is_compacted: is_compacted != 0,
        compacted_summary: row.get(10)?,
        token_budget: TokenBudget::new(token_count, 0, token_count),
        embedding: None, // Embeddings loaded separately for efficiency
        embedding_model: None,
    })
}

/// Parse episode row including embeddings.
fn parse_episode_row_with_embedding(row: &rusqlite::Row) -> rusqlite::Result<Episode> {
    let id: String = row.get(0)?;
    let milestone_id: Option<String> = row.get(1)?;
    let work_stream_id: String = row.get(2)?;
    let episode_type: String = row.get(4)?;
    let content: String = row.get(5)?;
    let tool_info: Option<String> = row.get(6)?;
    let is_compacted: i32 = row.get(9)?;
    let token_count: i64 = row.get(11)?;
    let embedding_blob: Option<Vec<u8>> = row.get(12)?;
    let embedding_model: Option<String> = row.get(13)?;

    Ok(Episode {
        id: HMemId::from_string(&id).unwrap_or_default(),
        milestone_id: milestone_id.and_then(|s| HMemId::from_string(&s).ok()),
        work_stream_id: HMemId::from_string(&work_stream_id).unwrap_or_default(),
        created_at: row.get(3)?,
        episode_type: EpisodeType::from_str(&episode_type).unwrap_or(EpisodeType::Reasoning),
        content: serde_json::from_str(&content).unwrap_or_default(),
        tool_info: tool_info.and_then(|s| serde_json::from_str(&s).ok()),
        duration_ms: row.get(7)?,
        sequence_number: row.get(8)?,
        is_compacted: is_compacted != 0,
        compacted_summary: row.get(10)?,
        token_budget: TokenBudget::new(token_count, 0, token_count),
        embedding: embedding_blob.map(|b| blob_to_embedding(&b)),
        embedding_model,
    })
}

// ========== Aggregate Queries ==========

// ========== Embedding Helpers ==========

/// Convert embedding vector to BLOB for storage.
fn embedding_to_blob(embedding: &[f32]) -> Vec<u8> {
    embedding.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Convert BLOB back to embedding vector.
fn blob_to_embedding(blob: &[u8]) -> Vec<f32> {
    blob.chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect()
}

// ========== Embedding Queries ==========

/// Get milestones with their embeddings for semantic search.
pub fn get_milestones_with_embeddings(
    pool: &ConnectionPool,
    include_archived: bool,
) -> Result<Vec<Milestone>> {
    let conn = pool.conn();

    let sql = format!(
        "SELECT id, work_stream_id, created_at, summary,
                decisions, affected_files,
                importance_score, recency_score,
                is_archived, archived_at,
                episode_count, token_count,
                embedding, embedding_model
         FROM milestones
         WHERE embedding IS NOT NULL
         {}
         ORDER BY created_at DESC",
        if include_archived { "" } else { "AND is_archived = 0" }
    );

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], |row| parse_milestone_row_with_embedding(row))?;

    let mut milestones = Vec::new();
    for row in rows {
        milestones.push(row?);
    }

    Ok(milestones)
}

/// Get episodes with their embeddings for semantic search.
pub fn get_episodes_with_embeddings(
    pool: &ConnectionPool,
    work_stream_id: Option<&HMemId>,
) -> Result<Vec<Episode>> {
    let conn = pool.conn();

    let mut episodes = Vec::new();

    if let Some(ws_id) = work_stream_id {
        let mut stmt = conn.prepare(
            "SELECT id, milestone_id, work_stream_id, created_at,
                    episode_type, content, tool_info,
                    duration_ms, sequence_number,
                    is_compacted, compacted_summary, token_count,
                    embedding, embedding_model
             FROM episodes
             WHERE work_stream_id = ?1 AND embedding IS NOT NULL
             ORDER BY created_at DESC"
        )?;
        let rows = stmt.query_map(params![ws_id.to_string()], |row| {
            parse_episode_row_with_embedding(row)
        })?;
        for row in rows {
            episodes.push(row?);
        }
    } else {
        let mut stmt = conn.prepare(
            "SELECT id, milestone_id, work_stream_id, created_at,
                    episode_type, content, tool_info,
                    duration_ms, sequence_number,
                    is_compacted, compacted_summary, token_count,
                    embedding, embedding_model
             FROM episodes
             WHERE embedding IS NOT NULL
             ORDER BY created_at DESC"
        )?;
        let rows = stmt.query_map([], |row| parse_episode_row_with_embedding(row))?;
        for row in rows {
            episodes.push(row?);
        }
    }

    Ok(episodes)
}

/// Update milestone embedding.
pub fn update_milestone_embedding(
    pool: &ConnectionPool,
    milestone_id: &HMemId,
    embedding: &[f32],
    model: &str,
) -> Result<()> {
    let conn = pool.conn();
    let blob = embedding_to_blob(embedding);

    conn.execute(
        "UPDATE milestones SET embedding = ?1, embedding_model = ?2 WHERE id = ?3",
        params![blob, model, milestone_id.to_string()],
    )?;

    Ok(())
}

/// Update episode embedding.
pub fn update_episode_embedding(
    pool: &ConnectionPool,
    episode_id: &HMemId,
    embedding: &[f32],
    model: &str,
) -> Result<()> {
    let conn = pool.conn();
    let blob = embedding_to_blob(embedding);

    conn.execute(
        "UPDATE episodes SET embedding = ?1, embedding_model = ?2 WHERE id = ?3",
        params![blob, model, episode_id.to_string()],
    )?;

    Ok(())
}

// ========== Aggregate Queries ==========

pub fn get_total_token_count(pool: &ConnectionPool, session_id: &str) -> Result<i64> {
    let conn = pool.conn();

    let total: i64 = conn.query_row(
        "SELECT COALESCE(
            (SELECT token_count FROM task_intents WHERE session_id = ?1) +
            (SELECT COALESCE(SUM(token_count), 0) FROM work_streams ws
             INNER JOIN task_intents ti ON ws.task_intent_id = ti.id
             WHERE ti.session_id = ?1) +
            (SELECT COALESCE(SUM(m.token_count), 0) FROM milestones m
             INNER JOIN work_streams ws ON m.work_stream_id = ws.id
             INNER JOIN task_intents ti ON ws.task_intent_id = ti.id
             WHERE ti.session_id = ?1 AND m.is_archived = 0) +
            (SELECT COALESCE(SUM(e.token_count), 0) FROM episodes e
             INNER JOIN work_streams ws ON e.work_stream_id = ws.id
             INNER JOIN task_intents ti ON ws.task_intent_id = ti.id
             WHERE ti.session_id = ?1 AND e.is_compacted = 0),
        0)",
        params![session_id],
        |row| row.get(0),
    )?;

    Ok(total)
}

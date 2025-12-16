//! WorkStream Layer (L4) - Active context and recent turns.
//!
//! Budget: 20% of context window
//! Contains recent conversation turns and active working context.

use std::collections::HashMap;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::base::{Layer, LayerStats, LayerType};
use crate::compression::TokenCounter;
use crate::types::{Role, Turn};

/// Status of a work stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkStatus {
    Pending,
    InProgress,
    Completed,
    Blocked,
}

impl std::fmt::Display for WorkStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WorkStatus::Pending => write!(f, "pending"),
            WorkStatus::InProgress => write!(f, "in_progress"),
            WorkStatus::Completed => write!(f, "completed"),
            WorkStatus::Blocked => write!(f, "blocked"),
        }
    }
}

/// An active file being worked on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActiveFile {
    /// File path.
    pub path: String,

    /// Last modified time.
    pub last_modified: DateTime<Utc>,

    /// Modification count.
    pub modification_count: u32,
}

/// A recent conversation turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentTurn {
    /// Turn ID.
    pub turn_id: u64,

    /// Speaker role.
    pub role: Role,

    /// Content.
    pub content: String,

    /// Timestamp.
    pub timestamp: DateTime<Utc>,

    /// Whether this turn contains an error.
    pub has_error: bool,

    /// Tool name if this was a tool call.
    pub tool_name: Option<String>,

    /// Token count.
    pub tokens: usize,
}

/// A work stream item.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkStreamItem {
    /// Unique ID.
    pub id: String,

    /// Short name.
    pub name: String,

    /// Description.
    pub description: String,

    /// Current status.
    pub status: WorkStatus,

    /// When created.
    pub created_at: DateTime<Utc>,

    /// Last activity.
    pub last_activity: DateTime<Utc>,

    /// Progress notes.
    pub progress_notes: Vec<String>,
}

/// WorkStream Layer - Active context.
pub struct WorkStreamLayer {
    /// Layer statistics.
    stats: LayerStats,

    /// Token counter.
    token_counter: TokenCounter,

    /// Work streams.
    work_streams: HashMap<String, WorkStreamItem>,

    /// Active files.
    active_files: HashMap<String, ActiveFile>,

    /// Recent turns.
    recent_turns: Vec<RecentTurn>,

    /// Current errors.
    current_errors: Vec<String>,

    /// Current work stream ID.
    current_stream_id: Option<String>,

    /// Turn counter.
    turn_counter: u64,

    /// Inactive threshold in minutes.
    inactive_threshold_minutes: i64,
}

impl WorkStreamLayer {
    /// Maximum recent turns to keep.
    pub const RECENT_TURNS_LIMIT: usize = 8;

    /// Maximum errors to keep.
    pub const MAX_ERRORS: usize = 5;

    /// Maximum active files.
    pub const MAX_ACTIVE_FILES: usize = 10;

    /// Create a new WorkStream layer.
    pub fn new(context_window: usize, token_counter: TokenCounter) -> Self {
        Self {
            stats: LayerStats::new(LayerType::WorkStream, context_window),
            token_counter,
            work_streams: HashMap::new(),
            active_files: HashMap::new(),
            recent_turns: Vec::new(),
            current_errors: Vec::new(),
            current_stream_id: None,
            turn_counter: 0,
            inactive_threshold_minutes: 30,
        }
    }

    /// Add a turn from a Turn struct.
    pub fn add_turn(&mut self, turn: &Turn) {
        self.turn_counter += 1;

        let content = &turn.content;
        let has_error = content.to_lowercase().contains("error")
            || content.to_lowercase().contains("exception")
            || content.to_lowercase().contains("failed");

        let tool_name = turn.tool_call.as_ref().map(|tc| tc.name.clone());

        let tokens = self.token_counter.count(content);

        let recent_turn = RecentTurn {
            turn_id: turn.id,
            role: turn.role,
            content: content.clone(),
            timestamp: turn.timestamp,
            has_error,
            tool_name,
            tokens,
        };

        self.recent_turns.push(recent_turn);

        // Maintain limit
        while self.recent_turns.len() > Self::RECENT_TURNS_LIMIT {
            self.recent_turns.remove(0);
        }

        // Track errors
        if has_error {
            let error_msg = if content.len() > 500 {
                content[..500].to_string()
            } else {
                content.clone()
            };
            if !self.current_errors.contains(&error_msg) {
                self.current_errors.push(error_msg);
                while self.current_errors.len() > Self::MAX_ERRORS {
                    self.current_errors.remove(0);
                }
            }
        }

        self.update_token_count();
    }

    /// Add an active file.
    pub fn add_active_file(&mut self, path: &str) {
        let now = Utc::now();

        if let Some(file) = self.active_files.get_mut(path) {
            file.modification_count += 1;
            file.last_modified = now;
        } else {
            self.active_files.insert(
                path.to_string(),
                ActiveFile {
                    path: path.to_string(),
                    last_modified: now,
                    modification_count: 1,
                },
            );
        }

        // Limit active files
        if self.active_files.len() > Self::MAX_ACTIVE_FILES {
            // Remove oldest
            if let Some(oldest) = self
                .active_files
                .values()
                .min_by_key(|f| f.last_modified)
                .map(|f| f.path.clone())
            {
                self.active_files.remove(&oldest);
            }
        }

        self.update_token_count();
    }

    /// Create a new work stream.
    pub fn create_work_stream(&mut self, name: &str, description: &str) -> String {
        let id = format!("ws_{}_{}", self.work_streams.len(), Utc::now().timestamp());
        let now = Utc::now();

        let stream = WorkStreamItem {
            id: id.clone(),
            name: name.to_string(),
            description: description.to_string(),
            status: WorkStatus::InProgress,
            created_at: now,
            last_activity: now,
            progress_notes: Vec::new(),
        };

        self.work_streams.insert(id.clone(), stream);
        self.current_stream_id = Some(id.clone());
        self.update_token_count();
        id
    }

    /// Update a work stream.
    pub fn update_work_stream(
        &mut self,
        stream_id: &str,
        status: Option<WorkStatus>,
        progress_note: Option<String>,
    ) -> bool {
        if let Some(stream) = self.work_streams.get_mut(stream_id) {
            stream.last_activity = Utc::now();

            if let Some(s) = status {
                stream.status = s;
            }

            if let Some(note) = progress_note {
                stream.progress_notes.push(note);
            }

            self.update_token_count();
            true
        } else {
            false
        }
    }

    /// Clear an error by index.
    pub fn clear_error(&mut self, index: usize) -> bool {
        if index < self.current_errors.len() {
            self.current_errors.remove(index);
            true
        } else {
            false
        }
    }

    fn update_token_count(&mut self) {
        let mut total = 0;

        for ws in self.work_streams.values() {
            total += self.token_counter.count(&ws.description);
        }

        for af in self.active_files.values() {
            total += self.token_counter.count(&af.path);
        }

        for turn in &self.recent_turns {
            total += turn.tokens;
        }

        for error in &self.current_errors {
            total += self.token_counter.count(error);
        }

        self.stats.current_tokens = total;
        self.stats.item_count = self.work_streams.len()
            + self.active_files.len()
            + self.recent_turns.len()
            + self.current_errors.len();
        self.stats.update_utilization();
    }
}

impl Layer for WorkStreamLayer {
    fn layer_type(&self) -> LayerType {
        LayerType::WorkStream
    }

    fn stats(&self) -> &LayerStats {
        &self.stats
    }

    fn compress(&mut self, target_tokens: usize) -> usize {
        if self.stats.current_tokens <= target_tokens {
            return 0;
        }

        let mut tokens_freed = 0;
        let now = Utc::now();
        let threshold = Duration::minutes(self.inactive_threshold_minutes);

        // Remove inactive work streams
        let inactive: Vec<_> = self
            .work_streams
            .iter()
            .filter(|(_, ws)| now - ws.last_activity > threshold)
            .map(|(id, _)| id.clone())
            .collect();

        for id in inactive {
            if let Some(ws) = self.work_streams.remove(&id) {
                tokens_freed += self.token_counter.count(&ws.description);
            }
        }

        // Trim recent turns
        while self.stats.current_tokens - tokens_freed > target_tokens
            && self.recent_turns.len() > 3
        {
            if let Some(turn) = self.recent_turns.first() {
                tokens_freed += turn.tokens;
                self.recent_turns.remove(0);
            }
        }

        // Clear old errors
        while self.current_errors.len() > 3 {
            if let Some(error) = self.current_errors.first() {
                tokens_freed += self.token_counter.count(error);
                self.current_errors.remove(0);
            }
        }

        self.update_token_count();
        self.stats.last_compression = Some(Utc::now());
        tokens_freed
    }

    fn render(&self, _max_tokens: Option<usize>) -> String {
        let mut parts = vec!["=== ACTIVE CONTEXT (Layer 4) ===".to_string()];

        // Active work streams
        let active_streams: Vec<_> = self
            .work_streams
            .values()
            .filter(|ws| ws.status == WorkStatus::InProgress)
            .collect();

        if !active_streams.is_empty() {
            parts.push("\n[WORK STREAMS]".to_string());
            for ws in active_streams {
                let desc = if ws.description.len() > 100 {
                    format!("{}...", &ws.description[..100])
                } else {
                    ws.description.clone()
                };
                parts.push(format!("  - [{}] {}: {}", ws.status, ws.name, desc));
            }
        }

        // Active files
        if !self.active_files.is_empty() {
            parts.push("\n[ACTIVE FILES]".to_string());
            let mut files: Vec<_> = self.active_files.values().collect();
            files.sort_by(|a, b| b.last_modified.cmp(&a.last_modified));
            for f in files.iter().take(5) {
                parts.push(format!("  - {} (modified {}x)", f.path, f.modification_count));
            }
        }

        // Current errors
        if !self.current_errors.is_empty() {
            parts.push("\n[CURRENT ERRORS]".to_string());
            for error in self.current_errors.iter().take(3) {
                let preview = if error.len() > 100 {
                    format!("{}...", &error[..100])
                } else {
                    error.clone()
                };
                parts.push(format!("  - {}", preview));
            }
        }

        // Recent turns
        if !self.recent_turns.is_empty() {
            parts.push("\n[RECENT TURNS]".to_string());
            for turn in &self.recent_turns {
                let mut prefix = format!("[{}]", turn.role);
                if let Some(ref tool) = turn.tool_name {
                    prefix.push_str(&format!(" (tool:{})", tool));
                }
                let content = if turn.content.len() > 150 {
                    format!("{}...", &turn.content[..150])
                } else {
                    turn.content.clone()
                };
                parts.push(format!("  {}: {}", prefix, content));
            }
        }

        parts.join("\n")
    }

    fn reset(&mut self) {
        self.work_streams.clear();
        self.active_files.clear();
        self.recent_turns.clear();
        self.current_errors.clear();
        self.current_stream_id = None;
        self.turn_counter = 0;
        self.stats.current_tokens = 0;
        self.stats.item_count = 0;
        self.stats.utilization = 0.0;
        self.stats.last_compression = None;
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "work_streams": self.work_streams.values().collect::<Vec<_>>(),
            "active_files": self.active_files.values().collect::<Vec<_>>(),
            "recent_turns": self.recent_turns.len(),
            "current_errors": self.current_errors.len(),
            "stats": {
                "current_tokens": self.stats.current_tokens,
                "budget_tokens": self.stats.budget_tokens,
                "utilization": self.stats.utilization,
            }
        })
    }
}

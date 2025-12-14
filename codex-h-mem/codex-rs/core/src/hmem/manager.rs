//! H-MEM Manager - Main integration component.
//!
//! The HMemManager coordinates all H-MEM operations and provides
//! the implementation of the integration traits.

use std::sync::{Arc, Mutex};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

use codex_h_mem::{
    Episode, EpisodeType, HMemId, HMemStore, LayerBudgetManager, Milestone,
    NodeStatus, OffboardDecisionEngine, TaskIntent, WorkStream,
    MemoryRetriever,
    budget::LayerUsage,
    offboard::HierarchicalContext,
};
use codex_protocol::models::{ContentItem, ResponseItem};

use super::config::HMemConfig;
use super::traits::{ContextInjector, EpisodeCapture, MilestonePromoter, OffboardEvaluator};

/// Queued episode for later async processing.
#[derive(Clone)]
struct QueuedEpisode {
    item: ResponseItem,
    turn_id: String,
}

/// Main H-MEM manager that coordinates all operations.
pub struct HMemManager {
    /// Configuration.
    config: HMemConfig,

    /// Storage backend.
    store: Arc<HMemStore>,

    /// Current session ID.
    session_id: RwLock<Option<String>>,

    /// Current task intent ID.
    task_intent_id: RwLock<Option<HMemId>>,

    /// Current active work stream ID.
    active_work_stream_id: RwLock<Option<HMemId>>,

    /// Episode sequence counter.
    episode_sequence: RwLock<i32>,

    /// Unpromoted episode IDs (not yet assigned to a milestone).
    unpromoted_episodes: RwLock<Vec<HMemId>>,

    /// Budget manager.
    budget_manager: LayerBudgetManager,

    /// Offboard decision engine.
    offboard_engine: RwLock<OffboardDecisionEngine>,

    /// Memory retriever.
    retriever: MemoryRetriever,

    /// Queue for episodes to be processed (sync to async bridge).
    episode_queue: Mutex<Vec<QueuedEpisode>>,
}

impl HMemManager {
    /// Create a new H-MEM manager.
    pub fn new(config: HMemConfig, context_window: usize) -> Result<Self, codex_h_mem::HMemError> {
        let db_path = config.get_db_path();
        let store = Arc::new(HMemStore::new(&db_path)?);

        let budget_manager = LayerBudgetManager::new(config.budgets.clone(), context_window);
        let offboard_engine = OffboardDecisionEngine::new(
            config.offboard.clone(),
            LayerBudgetManager::new(config.budgets.clone(), context_window),
        );
        let retriever = MemoryRetriever::new(store.clone());

        Ok(Self {
            config,
            store,
            session_id: RwLock::new(None),
            task_intent_id: RwLock::new(None),
            active_work_stream_id: RwLock::new(None),
            episode_sequence: RwLock::new(0),
            unpromoted_episodes: RwLock::new(Vec::new()),
            budget_manager,
            offboard_engine: RwLock::new(offboard_engine),
            retriever,
            episode_queue: Mutex::new(Vec::new()),
        })
    }

    /// Process any queued episodes (call this from async context).
    pub async fn flush_episode_queue(&self) {
        let queued = {
            let mut queue = self.episode_queue.lock().unwrap();
            std::mem::take(&mut *queue)
        };

        for episode in queued {
            if let Err(e) = self.record_episode(&episode.item, &episode.turn_id).await {
                warn!("Failed to record queued H-MEM episode: {}", e);
            }
        }
    }

    /// Initialize for a new session.
    pub async fn initialize(
        &self,
        session_id: &str,
        initial_goal: Option<&str>,
        constraints: Vec<String>,
        success_criteria: Vec<String>,
    ) -> Result<(), codex_h_mem::HMemError> {
        info!("Initializing H-MEM for session: {}", session_id);

        // Check if we already have a task intent for this session
        if let Some(existing) = self.store.get_task_intent(session_id).await? {
            info!("Resuming existing H-MEM session");
            *self.session_id.write().await = Some(session_id.to_string());
            *self.task_intent_id.write().await = Some(existing.id);

            // Find the active work stream
            let streams = self.store.get_work_streams(&existing.id).await?;
            if let Some(active) = streams.iter().find(|s| s.status == NodeStatus::InProgress) {
                *self.active_work_stream_id.write().await = Some(active.id);
            }

            return Ok(());
        }

        // Create new task intent
        let goal = initial_goal.unwrap_or("Complete the user's request");
        let task_intent = TaskIntent::new(session_id, goal, constraints, success_criteria);
        let task_id = task_intent.id;

        self.store.create_task_intent(&task_intent).await?;

        // Create initial work stream
        let mut work_stream = WorkStream::new(task_id, "Main");
        work_stream.start();
        let ws_id = work_stream.id;

        self.store.create_work_stream(&work_stream).await?;

        *self.session_id.write().await = Some(session_id.to_string());
        *self.task_intent_id.write().await = Some(task_id);
        *self.active_work_stream_id.write().await = Some(ws_id);

        info!("H-MEM initialized with task_intent_id: {}", task_id);
        Ok(())
    }

    /// Record an episode from a ResponseItem.
    pub async fn record_episode(
        &self,
        item: &ResponseItem,
        turn_id: &str,
    ) -> Result<(), codex_h_mem::HMemError> {
        let ws_id = match *self.active_work_stream_id.read().await {
            Some(id) => id,
            None => {
                warn!("No active work stream, skipping episode recording");
                return Ok(());
            }
        };

        let (episode_type, content, tool_info) = self.parse_response_item(item);

        // Skip items that don't map to episodes
        let episode_type = match episode_type {
            Some(t) => t,
            None => return Ok(()),
        };

        let mut seq = self.episode_sequence.write().await;
        *seq += 1;
        let sequence_number = *seq;

        let mut episode = Episode {
            id: HMemId::new(),
            milestone_id: None,
            work_stream_id: ws_id,
            created_at: chrono::Utc::now().to_rfc3339(),
            episode_type,
            content,
            tool_info,
            duration_ms: None,
            sequence_number,
            is_compacted: false,
            compacted_summary: None,
            token_budget: codex_h_mem::TokenBudget::default(),
        };

        // Estimate token count
        let token_estimate = episode.estimate_tokens();
        episode.token_budget.total_tokens = token_estimate;

        self.store.create_episode(&episode).await?;

        // Track as unpromoted
        self.unpromoted_episodes.write().await.push(episode.id);

        debug!(
            "Recorded episode {} (type: {:?}, seq: {})",
            episode.id, episode.episode_type, sequence_number
        );

        Ok(())
    }

    /// Parse a ResponseItem into episode components.
    fn parse_response_item(
        &self,
        item: &ResponseItem,
    ) -> (Option<EpisodeType>, serde_json::Value, Option<codex_h_mem::ToolInfo>) {
        match item {
            ResponseItem::Message { role, content, .. } => {
                let text = content
                    .iter()
                    .filter_map(|c| match c {
                        ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                            Some(text.as_str())
                        }
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n");

                let episode_type = if role == "user" {
                    EpisodeType::UserInput
                } else if role == "assistant" {
                    EpisodeType::AssistantOutput
                } else {
                    return (None, serde_json::Value::Null, None);
                };

                (
                    Some(episode_type),
                    serde_json::json!({ "message": text }),
                    None,
                )
            }
            ResponseItem::FunctionCall { name, arguments, .. } => (
                Some(EpisodeType::ToolCall),
                serde_json::json!({
                    "tool": name,
                    "input": arguments,
                }),
                Some(codex_h_mem::ToolInfo {
                    name: name.clone(),
                    input: serde_json::from_str(arguments).unwrap_or(serde_json::Value::Null),
                    output: serde_json::Value::Null,
                    success: true,
                }),
            ),
            ResponseItem::FunctionCallOutput { output, .. } => (
                Some(EpisodeType::ToolCall),
                serde_json::json!({
                    "output": output.content,
                    "success": output.success,
                }),
                None,
            ),
            ResponseItem::Reasoning { content, summary, .. } => {
                // Extract text from reasoning content or summary
                let text = if let Some(content_items) = content {
                    content_items
                        .iter()
                        .map(|item| format!("{:?}", item))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else if !summary.is_empty() {
                    summary
                        .iter()
                        .map(|s| format!("{:?}", s))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    String::new()
                };
                (
                    Some(EpisodeType::Reasoning),
                    serde_json::json!({ "text": text }),
                    None,
                )
            }
            ResponseItem::WebSearchCall { .. } => (
                Some(EpisodeType::WebSearch),
                serde_json::json!({ "action": "web_search" }),
                None,
            ),
            _ => (None, serde_json::Value::Null, None),
        }
    }

    /// Generate the context prefix for prompt injection.
    pub async fn generate_context(&self) -> String {
        let session_id = match self.session_id.read().await.clone() {
            Some(id) => id,
            None => return String::new(),
        };

        match self.retriever.get_context_snapshot(&session_id).await {
            Ok(snapshot) => snapshot.render(),
            Err(e) => {
                warn!("Failed to generate H-MEM context: {}", e);
                String::new()
            }
        }
    }

    /// Promote unpromoted episodes to a new milestone.
    pub async fn promote_episodes_to_milestone(
        &self,
        summary: &str,
    ) -> Result<Option<HMemId>, codex_h_mem::HMemError> {
        let ws_id = match *self.active_work_stream_id.read().await {
            Some(id) => id,
            None => return Ok(None),
        };

        let unpromoted = self.unpromoted_episodes.read().await.clone();
        if unpromoted.is_empty() {
            return Ok(None);
        }

        // Create milestone
        let mut milestone = Milestone::new(ws_id, summary);
        milestone.episode_count = unpromoted.len() as i32;

        // Calculate token count from episodes
        let mut total_tokens = 0i64;
        for ep_id in &unpromoted {
            if let Ok(Some(ep)) = self.store.get_episode(ep_id).await {
                total_tokens += ep.token_budget.total_tokens;
            }
        }
        milestone.token_budget.total_tokens = total_tokens;

        let milestone_id = milestone.id;
        self.store.create_milestone(&milestone).await?;

        // Update episodes to point to milestone
        for ep_id in &unpromoted {
            if let Ok(Some(mut ep)) = self.store.get_episode(ep_id).await {
                ep.set_milestone(milestone_id);
                self.store.update_episode(&ep).await?;
            }
        }

        // Clear unpromoted list
        self.unpromoted_episodes.write().await.clear();

        // Update work stream milestone count
        if let Ok(Some(mut ws)) = self.store.get_work_stream(&ws_id).await {
            ws.add_milestone();
            self.store.update_work_stream(&ws).await?;
        }

        info!(
            "Promoted {} episodes to milestone {}",
            unpromoted.len(),
            milestone_id
        );

        Ok(Some(milestone_id))
    }

    /// Evaluate and execute offboarding if needed.
    pub async fn evaluate_offboarding(&self) -> Result<(usize, i64), codex_h_mem::HMemError> {
        let session_id = match self.session_id.read().await.clone() {
            Some(id) => id,
            None => return Ok((0, 0)),
        };

        let task_id = match *self.task_intent_id.read().await {
            Some(id) => id,
            None => return Ok((0, 0)),
        };

        // Get current state
        let work_streams = self.store.get_work_streams(&task_id).await?;
        let mut all_milestones = Vec::new();
        let mut all_episodes = Vec::new();

        for ws in &work_streams {
            let milestones = self.store.get_milestones(&ws.id).await?;
            all_milestones.extend(milestones);

            let episodes = self.store.get_episodes_for_work_stream(&ws.id).await?;
            all_episodes.extend(episodes);
        }

        // Calculate current usage
        let task_intent = self.store.get_task_intent(&session_id).await?;
        let current_usage = LayerUsage {
            task_intent: task_intent.map(|t| t.token_budget.total_tokens as usize).unwrap_or(0),
            work_streams: work_streams.iter().map(|w| w.token_budget.total_tokens as usize).sum(),
            milestones: all_milestones.iter().filter(|m| !m.is_archived).map(|m| m.token_budget.total_tokens as usize).sum(),
            episodes: all_episodes.iter().filter(|e| !e.is_compacted).map(|e| e.token_budget.total_tokens as usize).sum(),
        };

        // Build context for offboard evaluation
        let context = HierarchicalContext {
            work_streams: &work_streams,
            milestones: &all_milestones,
            episodes: &all_episodes,
            current_usage,
        };

        // Evaluate triggers
        let mut engine = self.offboard_engine.write().await;
        let decision = engine.evaluate_triggers(&context);

        if decision.candidates.is_empty() {
            return Ok((0, 0));
        }

        // Execute offboarding
        let mut offboarded_count = 0;
        let mut tokens_freed = 0i64;

        for candidate in &decision.candidates {
            match candidate.layer {
                codex_h_mem::MemoryLayer::Episode => {
                    if let Ok(Some(mut ep)) = self.store.get_episode(&candidate.id).await {
                        ep.compact(&format!("Archived: {}", ep.render_summary()));
                        self.store.update_episode(&ep).await?;
                        offboarded_count += 1;
                        tokens_freed += candidate.token_count as i64;
                    }
                }
                codex_h_mem::MemoryLayer::Milestone => {
                    self.store.archive_milestone(&candidate.id).await?;
                    offboarded_count += 1;
                    tokens_freed += candidate.token_count as i64;
                }
                _ => {}
            }
        }

        info!(
            "Offboarded {} items, freed {} tokens",
            offboarded_count, tokens_freed
        );

        Ok((offboarded_count, tokens_freed))
    }

    /// Update the task intent goal.
    pub async fn update_goal(
        &self,
        new_goal: &str,
        rationale: &str,
    ) -> Result<(), codex_h_mem::HMemError> {
        let session_id = match self.session_id.read().await.clone() {
            Some(id) => id,
            None => return Ok(()),
        };

        if let Some(mut intent) = self.store.get_task_intent(&session_id).await? {
            intent.update_goal(new_goal, rationale);
            self.store.update_task_intent(&intent).await?;
            info!("Updated H-MEM goal: {}", new_goal);
        }

        Ok(())
    }

    /// Start a new work stream.
    pub async fn start_work_stream(&self, name: &str) -> Result<HMemId, codex_h_mem::HMemError> {
        let task_id = match *self.task_intent_id.read().await {
            Some(id) => id,
            None => return Err(codex_h_mem::HMemError::Configuration(
                "No task intent initialized".to_string(),
            )),
        };

        // Complete current work stream if any
        if let Some(ws_id) = *self.active_work_stream_id.read().await {
            if let Ok(Some(mut ws)) = self.store.get_work_stream(&ws_id).await {
                ws.status = NodeStatus::Completed;
                self.store.update_work_stream(&ws).await?;
            }
        }

        // Create new work stream
        let mut work_stream = WorkStream::new(task_id, name);
        work_stream.start();
        let ws_id = work_stream.id;

        self.store.create_work_stream(&work_stream).await?;
        *self.active_work_stream_id.write().await = Some(ws_id);

        // Reset episode sequence
        *self.episode_sequence.write().await = 0;

        info!("Started new work stream: {} ({})", name, ws_id);
        Ok(ws_id)
    }

    /// Check if H-MEM is enabled and initialized.
    pub async fn is_active(&self) -> bool {
        self.config.enabled && self.session_id.read().await.is_some()
    }

    /// Get the number of unpromoted episodes.
    pub async fn unpromoted_count(&self) -> usize {
        self.unpromoted_episodes.read().await.len()
    }

    /// Check if we should promote based on milestone interval.
    pub async fn should_promote(&self) -> bool {
        let count = self.unpromoted_count().await;
        count >= self.config.milestone_interval
    }
}

// Implement the traits

impl EpisodeCapture for HMemManager {
    fn on_item_recorded(&self, item: &ResponseItem, turn_id: &str) {
        // Queue the episode for later async processing
        let queued = QueuedEpisode {
            item: item.clone(),
            turn_id: turn_id.to_string(),
        };

        if let Ok(mut queue) = self.episode_queue.lock() {
            queue.push(queued);
            debug!("Queued H-MEM episode for turn {}", turn_id);
        }
    }

    fn has_promotable_episodes(&self) -> bool {
        // Check queue size - actual count requires async
        self.episode_queue
            .lock()
            .map(|q| !q.is_empty())
            .unwrap_or(false)
    }

    fn unpromoted_episode_count(&self) -> usize {
        // Return queue size as approximation
        self.episode_queue
            .lock()
            .map(|q| q.len())
            .unwrap_or(0)
    }
}

impl ContextInjector for HMemManager {
    fn generate_context_prefix(&self, _history: &[ResponseItem]) -> String {
        // This needs to be async, so we return empty for sync interface
        // The actual injection should use the async generate_context() method
        String::new()
    }

    fn estimate_injection_tokens(&self) -> i64 {
        // This is a rough estimate based on typical context size
        // Actual calculation requires async access to store
        0
    }
}

impl MilestonePromoter for HMemManager {
    fn promote_to_milestone(&self, _summary: &str) -> Option<String> {
        // Use async promote_episodes_to_milestone() instead
        None
    }

    fn get_promotable_episode_ids(&self) -> Vec<String> {
        // Use async version instead
        Vec::new()
    }
}

impl OffboardEvaluator for HMemManager {
    fn should_offboard(&self) -> bool {
        // Use async evaluate_offboarding() instead
        false
    }

    fn execute_offboard(&self) -> (usize, i64) {
        // Use async evaluate_offboarding() instead
        (0, 0)
    }
}

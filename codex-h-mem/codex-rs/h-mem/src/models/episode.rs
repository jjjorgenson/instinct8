//! Layer 4: Action Sequences (Episode Layer)
//!
//! Tool calls + outputs + reasoning chains.

use serde::{Deserialize, Serialize};
use super::{HMemId, TokenBudget};

/// Episode Type - what kind of action was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeType {
    /// Tool invocation (shell, MCP, etc.).
    ToolCall,
    /// File edit operation.
    FileEdit,
    /// Agent reasoning block.
    Reasoning,
    /// User input message.
    UserInput,
    /// Assistant output message.
    AssistantOutput,
    /// Web search action.
    WebSearch,
}

impl EpisodeType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::ToolCall => "tool_call",
            Self::FileEdit => "file_edit",
            Self::Reasoning => "reasoning",
            Self::UserInput => "user_input",
            Self::AssistantOutput => "assistant_output",
            Self::WebSearch => "web_search",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "tool_call" => Some(Self::ToolCall),
            "file_edit" => Some(Self::FileEdit),
            "reasoning" => Some(Self::Reasoning),
            "user_input" => Some(Self::UserInput),
            "assistant_output" => Some(Self::AssistantOutput),
            "web_search" => Some(Self::WebSearch),
            _ => None,
        }
    }
}

/// Episode - a single action in the agent's execution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    /// Unique identifier.
    pub id: HMemId,
    /// Parent milestone ID (None if not yet promoted).
    pub milestone_id: Option<HMemId>,
    /// Parent work stream ID.
    pub work_stream_id: HMemId,
    /// When this was created (ISO 8601).
    pub created_at: String,

    /// Type of episode.
    pub episode_type: EpisodeType,

    /// Full content (JSON structure depends on type).
    pub content: serde_json::Value,

    /// Tool-specific fields (for ToolCall type).
    pub tool_info: Option<ToolInfo>,

    /// Duration in milliseconds.
    pub duration_ms: Option<i64>,

    /// Sequence number within parent.
    pub sequence_number: i32,

    /// Compaction status.
    pub is_compacted: bool,
    /// Short summary if compacted.
    pub compacted_summary: Option<String>,

    /// Token tracking.
    pub token_budget: TokenBudget,

    /// Embedding vector for semantic search (RAPTOR-style).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    /// Model used to generate embedding.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_model: Option<String>,
}

/// Tool call information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolInfo {
    /// Tool name (e.g., "local_shell", "mcp:github:search").
    pub name: String,
    /// Tool input (command, arguments, etc.).
    pub input: serde_json::Value,
    /// Tool output (stdout, stderr, etc.).
    pub output: serde_json::Value,
    /// Whether the tool call succeeded.
    pub success: bool,
}

impl Episode {
    /// Create a new tool call episode.
    pub fn new_tool_call(
        work_stream_id: HMemId,
        sequence_number: i32,
        tool_name: impl Into<String>,
        input: serde_json::Value,
        output: serde_json::Value,
        success: bool,
        duration_ms: Option<i64>,
    ) -> Self {
        let tool_info = ToolInfo {
            name: tool_name.into(),
            input: input.clone(),
            output: output.clone(),
            success,
        };

        Self {
            id: HMemId::new(),
            milestone_id: None,
            work_stream_id,
            created_at: chrono::Utc::now().to_rfc3339(),
            episode_type: EpisodeType::ToolCall,
            content: serde_json::json!({
                "tool": tool_info.name,
                "input": input,
                "output": output,
                "success": success,
            }),
            tool_info: Some(tool_info),
            duration_ms,
            sequence_number,
            is_compacted: false,
            compacted_summary: None,
            token_budget: TokenBudget::default(),
            embedding: None,
            embedding_model: None,
        }
    }

    /// Create a new reasoning episode.
    pub fn new_reasoning(
        work_stream_id: HMemId,
        sequence_number: i32,
        reasoning_text: impl Into<String>,
    ) -> Self {
        let text = reasoning_text.into();
        Self {
            id: HMemId::new(),
            milestone_id: None,
            work_stream_id,
            created_at: chrono::Utc::now().to_rfc3339(),
            episode_type: EpisodeType::Reasoning,
            content: serde_json::json!({ "text": text }),
            tool_info: None,
            duration_ms: None,
            sequence_number,
            is_compacted: false,
            compacted_summary: None,
            token_budget: TokenBudget::default(),
            embedding: None,
            embedding_model: None,
        }
    }

    /// Create a new user input episode.
    pub fn new_user_input(
        work_stream_id: HMemId,
        sequence_number: i32,
        message: impl Into<String>,
    ) -> Self {
        let text = message.into();
        Self {
            id: HMemId::new(),
            milestone_id: None,
            work_stream_id,
            created_at: chrono::Utc::now().to_rfc3339(),
            episode_type: EpisodeType::UserInput,
            content: serde_json::json!({ "message": text }),
            tool_info: None,
            duration_ms: None,
            sequence_number,
            is_compacted: false,
            compacted_summary: None,
            token_budget: TokenBudget::default(),
            embedding: None,
            embedding_model: None,
        }
    }

    /// Create a new assistant output episode.
    pub fn new_assistant_output(
        work_stream_id: HMemId,
        sequence_number: i32,
        message: impl Into<String>,
    ) -> Self {
        let text = message.into();
        Self {
            id: HMemId::new(),
            milestone_id: None,
            work_stream_id,
            created_at: chrono::Utc::now().to_rfc3339(),
            episode_type: EpisodeType::AssistantOutput,
            content: serde_json::json!({ "message": text }),
            tool_info: None,
            duration_ms: None,
            sequence_number,
            is_compacted: false,
            compacted_summary: None,
            token_budget: TokenBudget::default(),
            embedding: None,
            embedding_model: None,
        }
    }

    /// Compact this episode to a summary.
    pub fn compact(&mut self, summary: impl Into<String>) {
        self.is_compacted = true;
        self.compacted_summary = Some(summary.into());
        // Update token budget to reflect compaction
        self.token_budget.compressible_tokens =
            (self.compacted_summary.as_ref().map(|s| s.len()).unwrap_or(0) / 4) as i64;
    }

    /// Promote this episode to a milestone.
    pub fn set_milestone(&mut self, milestone_id: HMemId) {
        self.milestone_id = Some(milestone_id);
    }

    /// Get token count (full or compacted).
    pub fn effective_token_count(&self) -> i64 {
        if self.is_compacted {
            self.token_budget.compressible_tokens
        } else {
            self.token_budget.total_tokens
        }
    }

    /// Check if this episode is old enough to offboard.
    pub fn is_stale(&self, threshold_minutes: i64) -> bool {
        if let Ok(created) = chrono::DateTime::parse_from_rfc3339(&self.created_at) {
            let elapsed = chrono::Utc::now().signed_duration_since(created);
            elapsed.num_minutes() > threshold_minutes
        } else {
            false
        }
    }

    /// Render a summary for context.
    pub fn render_summary(&self) -> String {
        if let Some(ref summary) = self.compacted_summary {
            return summary.clone();
        }

        match self.episode_type {
            EpisodeType::ToolCall => {
                if let Some(ref tool) = self.tool_info {
                    format!(
                        "Tool: {} -> {}",
                        tool.name,
                        if tool.success { "success" } else { "failed" }
                    )
                } else {
                    "Tool call".to_string()
                }
            }
            EpisodeType::Reasoning => {
                if let Some(text) = self.content.get("text").and_then(|v| v.as_str()) {
                    let truncated = if text.len() > 100 {
                        format!("{}...", &text[..100])
                    } else {
                        text.to_string()
                    };
                    format!("Reasoning: {}", truncated)
                } else {
                    "Reasoning".to_string()
                }
            }
            EpisodeType::UserInput => {
                if let Some(msg) = self.content.get("message").and_then(|v| v.as_str()) {
                    let truncated = if msg.len() > 50 {
                        format!("{}...", &msg[..50])
                    } else {
                        msg.to_string()
                    };
                    format!("User: {}", truncated)
                } else {
                    "User input".to_string()
                }
            }
            EpisodeType::AssistantOutput => "Assistant response".to_string(),
            EpisodeType::FileEdit => "File edit".to_string(),
            EpisodeType::WebSearch => "Web search".to_string(),
        }
    }

    /// Estimate token count.
    pub fn estimate_tokens(&self) -> i64 {
        let content_str = serde_json::to_string(&self.content).unwrap_or_default();
        (content_str.len() / 4) as i64
    }

    /// Render text for embedding generation.
    pub fn render_for_embedding(&self) -> String {
        match self.episode_type {
            EpisodeType::ToolCall => {
                if let Some(ref tool) = self.tool_info {
                    let input_str = serde_json::to_string(&tool.input).unwrap_or_default();
                    format!("Tool {} with {}", tool.name, input_str)
                } else {
                    "Tool call".to_string()
                }
            }
            EpisodeType::Reasoning => {
                self.content.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string()
            }
            EpisodeType::UserInput | EpisodeType::AssistantOutput => {
                self.content.get("message").and_then(|v| v.as_str()).unwrap_or("").to_string()
            }
            EpisodeType::FileEdit => {
                serde_json::to_string(&self.content).unwrap_or_default()
            }
            EpisodeType::WebSearch => {
                self.content.get("query").and_then(|v| v.as_str()).unwrap_or("web search").to_string()
            }
        }
    }

    /// Set embedding.
    pub fn set_embedding(&mut self, embedding: Vec<f32>, model: &str) {
        self.embedding = Some(embedding);
        self.embedding_model = Some(model.to_string());
    }

    /// Check if embedding is available.
    pub fn has_embedding(&self) -> bool {
        self.embedding.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tool_call_episode() {
        let ws_id = HMemId::new();
        let episode = Episode::new_tool_call(
            ws_id,
            1,
            "local_shell",
            serde_json::json!({"command": "ls -la"}),
            serde_json::json!({"stdout": "file1.txt\nfile2.txt"}),
            true,
            Some(150),
        );

        assert_eq!(episode.episode_type, EpisodeType::ToolCall);
        assert!(episode.tool_info.is_some());
        assert!(episode.tool_info.as_ref().is_some_and(|t| t.success));
    }

    #[test]
    fn test_compaction() {
        let ws_id = HMemId::new();
        let mut episode = Episode::new_reasoning(ws_id, 1, "Long reasoning text here...");

        assert!(!episode.is_compacted);

        episode.compact("Analyzed options and chose approach A");
        assert!(episode.is_compacted);
        assert!(episode.compacted_summary.is_some());
    }
}

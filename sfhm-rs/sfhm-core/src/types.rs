//! Core types for SFHM.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Role in a conversation turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    #[default]
    User,
    Assistant,
    System,
    Tool,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Role::User => write!(f, "user"),
            Role::Assistant => write!(f, "assistant"),
            Role::System => write!(f, "system"),
            Role::Tool => write!(f, "tool"),
        }
    }
}

/// A conversation turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Turn {
    /// Turn ID (sequential).
    pub id: u64,

    /// Role of the speaker.
    pub role: Role,

    /// Content of the turn.
    pub content: String,

    /// When the turn occurred.
    #[serde(default = "Utc::now")]
    pub timestamp: DateTime<Utc>,

    /// Optional tool call information.
    #[serde(default)]
    pub tool_call: Option<ToolCall>,
}

impl Default for Turn {
    fn default() -> Self {
        Self {
            id: 0,
            role: Role::User,
            content: String::new(),
            timestamp: Utc::now(),
            tool_call: None,
        }
    }
}

/// Tool call information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Name of the tool.
    pub name: String,

    /// Tool arguments (JSON).
    #[serde(default)]
    pub arguments: serde_json::Value,

    /// Tool result if available.
    #[serde(default)]
    pub result: Option<String>,
}

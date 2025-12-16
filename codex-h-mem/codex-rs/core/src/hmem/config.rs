//! Configuration for H-MEM integration.

use codex_h_mem::{LayerTokenBudgets, OffboardConfig};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Configuration for H-MEM hierarchical memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HMemConfig {
    /// Whether H-MEM is enabled.
    pub enabled: bool,

    /// Path to the SQLite database.
    /// Defaults to ~/.codex/hmem.db
    pub db_path: Option<PathBuf>,

    /// Offboarding configuration.
    pub offboard: OffboardConfig,

    /// Token budget allocation per layer.
    pub budgets: LayerTokenBudgets,

    /// Keyframe interval (episodes between automatic milestones).
    pub milestone_interval: usize,

    /// Maximum milestones to keep per work stream.
    pub max_milestones_per_stream: usize,

    /// Enable automatic work stream detection.
    pub auto_work_stream_detection: bool,
}

impl Default for HMemConfig {
    fn default() -> Self {
        Self {
            enabled: false, // Disabled by default
            db_path: None,
            offboard: OffboardConfig::default(),
            budgets: LayerTokenBudgets::default(),
            milestone_interval: 10,
            max_milestones_per_stream: 5,
            auto_work_stream_detection: true,
        }
    }
}

impl HMemConfig {
    /// Create a new enabled configuration with defaults.
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Default::default()
        }
    }

    /// Get the database path, using default if not specified.
    pub fn get_db_path(&self) -> PathBuf {
        self.db_path.clone().unwrap_or_else(|| {
            dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".codex")
                .join("hmem.db")
        })
    }

    /// Create config from environment or defaults.
    pub fn from_env() -> Self {
        let mut config = Self::default();

        // Check environment variable to enable
        if std::env::var("CODEX_HMEM_ENABLED").is_ok() {
            config.enabled = true;
        }

        // Check for custom db path
        if let Ok(path) = std::env::var("CODEX_HMEM_DB_PATH") {
            config.db_path = Some(PathBuf::from(path));
        }

        config
    }
}

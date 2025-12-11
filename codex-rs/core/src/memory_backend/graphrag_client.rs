//! GraphRAG-rs client implementation for long-term memory.
//!
//! This module wraps the graphrag-rs library to provide persistent,
//! graph-based retrieval-augmented generation for coding context.

use super::traits::{MemoryBackend, MemoryError, MemoryItem, MemoryResult, RetrievedContext};
use async_trait::async_trait;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{debug, error, info, warn};

/// Configuration for the GraphRAG client.
#[derive(Debug, Clone)]
pub struct GraphRAGConfig {
    /// Base storage path for all graphs
    pub storage_path: PathBuf,
    /// Whether to use project-specific graphs
    pub project_specific: bool,
    /// Maximum nodes to retrieve per query
    pub max_retrieved_nodes: usize,
    /// Similarity threshold for retrieval (0.0 to 1.0)
    pub similarity_threshold: f32,
    /// Weight for project-specific results vs global (0.0 to 1.0)
    pub project_weight: f32,
}

impl Default for GraphRAGConfig {
    fn default() -> Self {
        Self {
            storage_path: dirs::home_dir()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(".codex")
                .join("memory"),
            project_specific: true,
            max_retrieved_nodes: 5,
            similarity_threshold: 0.7,
            project_weight: 0.7,
        }
    }
}

/// GraphRAG client for long-term memory storage.
///
/// Supports hybrid storage with:
/// - Global graph at `{storage_path}/global.lance`
/// - Project graphs at `{storage_path}/projects/{project_hash}/graph.lance`
pub struct GraphRAGClient {
    config: GraphRAGConfig,
    /// Cache of project path to hash mapping
    project_hashes: RwLock<HashMap<PathBuf, String>>,
    /// Whether the client is initialized
    initialized: bool,
}

impl GraphRAGClient {
    /// Create a new GraphRAG client with the given configuration.
    pub fn new(config: GraphRAGConfig) -> MemoryResult<Self> {
        // Ensure storage directory exists
        std::fs::create_dir_all(&config.storage_path).map_err(|e| {
            MemoryError::StorageError(format!(
                "Failed to create storage directory {:?}: {}",
                config.storage_path, e
            ))
        })?;

        // Create projects subdirectory
        let projects_dir = config.storage_path.join("projects");
        std::fs::create_dir_all(&projects_dir).map_err(|e| {
            MemoryError::StorageError(format!(
                "Failed to create projects directory {:?}: {}",
                projects_dir, e
            ))
        })?;

        info!(
            "GraphRAG client initialized with storage at {:?}",
            config.storage_path
        );

        Ok(Self {
            config,
            project_hashes: RwLock::new(HashMap::new()),
            initialized: true,
        })
    }

    /// Create a new GraphRAG client with default configuration.
    pub fn with_defaults() -> MemoryResult<Self> {
        Self::new(GraphRAGConfig::default())
    }

    /// Get a hash for a project path (for directory naming).
    async fn get_project_hash(&self, project: &Path) -> String {
        // Check cache first
        {
            let cache = self.project_hashes.read().await;
            if let Some(hash) = cache.get(project) {
                return hash.clone();
            }
        }

        // Generate hash from canonical path
        let canonical = project.canonicalize().unwrap_or_else(|_| project.to_path_buf());
        let hash = format!("{:x}", md5_hash(canonical.to_string_lossy().as_bytes()));
        let short_hash = &hash[..16]; // Use first 16 chars

        // Cache it
        {
            let mut cache = self.project_hashes.write().await;
            cache.insert(project.to_path_buf(), short_hash.to_string());
        }

        short_hash.to_string()
    }

    /// Get the storage path for a project-specific graph.
    async fn get_project_storage_path(&self, project: &Path) -> PathBuf {
        let hash = self.get_project_hash(project).await;
        self.config
            .storage_path
            .join("projects")
            .join(&hash)
    }

    /// Get the global storage path.
    fn get_global_storage_path(&self) -> PathBuf {
        self.config.storage_path.join("global.lance")
    }

    /// Index to the global graph.
    async fn index_to_global(&self, item: &MemoryItem) -> MemoryResult<()> {
        let storage_path = self.get_global_storage_path();
        self.index_to_storage(&storage_path, item).await
    }

    /// Index to a project-specific graph.
    async fn index_to_project(&self, item: &MemoryItem, project: &Path) -> MemoryResult<()> {
        let storage_path = self.get_project_storage_path(project).await;

        // Ensure project directory exists
        std::fs::create_dir_all(&storage_path).map_err(|e| {
            MemoryError::StorageError(format!(
                "Failed to create project storage {:?}: {}",
                storage_path, e
            ))
        })?;

        self.index_to_storage(&storage_path.join("graph.lance"), item).await
    }

    /// Index an item to a specific storage location.
    async fn index_to_storage(&self, _storage_path: &Path, item: &MemoryItem) -> MemoryResult<()> {
        // TODO: Integrate with actual graphrag-rs API
        // For now, log the indexing operation
        debug!(
            "Indexing item to memory: {} bytes, tags: {:?}",
            item.content.len(),
            item.tags
        );

        // Placeholder for graphrag-rs integration:
        // ```
        // use graphrag_rs::{GraphRAG, ConfigPreset};
        // let mut graph = GraphRAG::builder()
        //     .with_preset(ConfigPreset::Balanced)
        //     .with_storage_path(storage_path)
        //     .build()?;
        // graph.add_text(&item.content, item.tags.clone())?;
        // graph.persist()?;
        // ```

        Ok(())
    }

    /// Retrieve from a specific storage location.
    async fn retrieve_from_storage(
        &self,
        _storage_path: &Path,
        query: &str,
        limit: usize,
    ) -> MemoryResult<Vec<RetrievedContext>> {
        // TODO: Integrate with actual graphrag-rs API
        debug!(
            "Retrieving from memory: query='{}', limit={}",
            query, limit
        );

        // Placeholder for graphrag-rs integration:
        // ```
        // use graphrag_rs::{GraphRAG, ConfigPreset};
        // let graph = GraphRAG::load(storage_path)?;
        // let results = graph.query(query, limit)?;
        // results.iter().map(|r| RetrievedContext { ... }).collect()
        // ```

        Ok(vec![])
    }
}

#[async_trait]
impl MemoryBackend for GraphRAGClient {
    async fn index_item(&self, item: MemoryItem, project: Option<&Path>) -> MemoryResult<()> {
        if !self.initialized {
            return Err(MemoryError::NotAvailable);
        }

        // Determine where to index based on tags and project
        let is_global_worthy = item.tags.iter().any(|t| {
            matches!(
                t.as_str(),
                "decision" | "architecture" | "pattern" | "error_resolution"
            )
        });

        // Always index to project if provided
        if let Some(project) = project {
            self.index_to_project(&item, project).await?;
        }

        // Index to global if it's valuable cross-project knowledge
        if is_global_worthy || project.is_none() {
            self.index_to_global(&item).await?;
        }

        Ok(())
    }

    async fn retrieve(
        &self,
        query: &str,
        project: Option<&Path>,
        limit: usize,
    ) -> MemoryResult<Vec<RetrievedContext>> {
        if !self.initialized {
            return Err(MemoryError::NotAvailable);
        }

        let mut results = Vec::new();
        let project_limit = (limit as f32 * self.config.project_weight).ceil() as usize;
        let global_limit = limit.saturating_sub(project_limit).max(1);

        // Query project-specific graph first (higher weight)
        if let Some(project) = project {
            let project_path = self.get_project_storage_path(project).await.join("graph.lance");
            if project_path.exists() {
                match self
                    .retrieve_from_storage(&project_path, query, project_limit)
                    .await
                {
                    Ok(mut project_results) => {
                        // Boost project results by project_weight
                        for r in &mut project_results {
                            r.score *= self.config.project_weight;
                            r.project = Some(project.to_string_lossy().to_string());
                        }
                        results.extend(project_results);
                    }
                    Err(e) => {
                        warn!("Failed to retrieve from project graph: {}", e);
                    }
                }
            }
        }

        // Query global graph
        let global_path = self.get_global_storage_path();
        if global_path.exists() {
            match self
                .retrieve_from_storage(&global_path, query, global_limit)
                .await
            {
                Ok(mut global_results) => {
                    // Apply global weight
                    for r in &mut global_results {
                        r.score *= 1.0 - self.config.project_weight;
                    }
                    results.extend(global_results);
                }
                Err(e) => {
                    warn!("Failed to retrieve from global graph: {}", e);
                }
            }
        }

        // Sort by score and limit
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(limit);

        // Filter by threshold
        results.retain(|r| r.score >= self.config.similarity_threshold);

        Ok(results)
    }

    async fn list(
        &self,
        project: Option<&Path>,
        tags: Option<&[String]>,
        limit: usize,
    ) -> MemoryResult<Vec<RetrievedContext>> {
        if !self.initialized {
            return Err(MemoryError::NotAvailable);
        }

        // TODO: Implement listing functionality
        debug!(
            "Listing memories: project={:?}, tags={:?}, limit={}",
            project, tags, limit
        );

        Ok(vec![])
    }

    async fn persist(&self) -> MemoryResult<()> {
        if !self.initialized {
            return Err(MemoryError::NotAvailable);
        }

        // GraphRAG-rs handles persistence internally
        debug!("Persisting GraphRAG storage");
        Ok(())
    }

    fn is_available(&self) -> bool {
        self.initialized
    }
}

/// Simple MD5 hash for project path hashing.
/// Using a simple implementation to avoid additional dependencies.
fn md5_hash(data: &[u8]) -> u128 {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(data);
    let result = hasher.finalize();
    // Take first 16 bytes as u128
    u128::from_be_bytes(result[..16].try_into().unwrap_or([0u8; 16]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn test_graphrag_client_creation() {
        let temp_dir = tempdir().unwrap();
        let config = GraphRAGConfig {
            storage_path: temp_dir.path().to_path_buf(),
            ..Default::default()
        };

        let client = GraphRAGClient::new(config).unwrap();
        assert!(client.is_available());
    }

    #[tokio::test]
    async fn test_project_hash_caching() {
        let temp_dir = tempdir().unwrap();
        let config = GraphRAGConfig {
            storage_path: temp_dir.path().to_path_buf(),
            ..Default::default()
        };

        let client = GraphRAGClient::new(config).unwrap();
        let project = PathBuf::from("/test/project");

        let hash1 = client.get_project_hash(&project).await;
        let hash2 = client.get_project_hash(&project).await;

        assert_eq!(hash1, hash2);
        assert_eq!(hash1.len(), 16);
    }

    #[tokio::test]
    async fn test_index_and_retrieve() {
        let temp_dir = tempdir().unwrap();
        let config = GraphRAGConfig {
            storage_path: temp_dir.path().to_path_buf(),
            similarity_threshold: 0.0, // Accept all for testing
            ..Default::default()
        };

        let client = GraphRAGClient::new(config).unwrap();

        let item = MemoryItem {
            content: "Test memory content".to_string(),
            tags: vec!["test".to_string()],
            metadata: None,
        };

        // Index should succeed
        client.index_item(item, None).await.unwrap();

        // Retrieve (will be empty until graphrag-rs is integrated)
        let results = client.retrieve("test", None, 5).await.unwrap();
        assert!(results.is_empty()); // Expected until real implementation
    }
}

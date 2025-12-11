//! GraphRAG-rs client implementation for long-term memory.
//!
//! This module provides persistent, embedding-based retrieval-augmented
//! generation for coding context using OpenAI embeddings.

use super::traits::{MemoryBackend, MemoryError, MemoryItem, MemoryResult, RetrievedContext};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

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
    /// OpenAI API key for embeddings
    pub openai_api_key: Option<String>,
    /// Embedding model name
    pub embedding_model: String,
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
            similarity_threshold: 0.5,
            project_weight: 0.7,
            openai_api_key: std::env::var("OPENAI_API_KEY").ok(),
            embedding_model: "text-embedding-3-small".to_string(),
        }
    }
}

/// Stored memory document with embedding
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredMemory {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub timestamp: u64,
    pub embedding: Option<Vec<f32>>,
    pub metadata: Option<serde_json::Value>,
}

/// OpenAI embedding response
#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
}

/// GraphRAG client for long-term memory storage.
///
/// Supports hybrid storage with:
/// - Global graph at `{storage_path}/global/`
/// - Project graphs at `{storage_path}/projects/{project_hash}/`
pub struct GraphRAGClient {
    config: GraphRAGConfig,
    /// Cache of project path to hash mapping
    project_hashes: RwLock<HashMap<PathBuf, String>>,
    /// In-memory cache of stored memories (global)
    global_memories: RwLock<Vec<StoredMemory>>,
    /// In-memory cache of project memories
    project_memories: RwLock<HashMap<String, Vec<StoredMemory>>>,
    /// Whether the client is initialized
    initialized: bool,
    /// HTTP client for OpenAI API
    http_client: reqwest::Client,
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

        // Create subdirectories
        let global_dir = config.storage_path.join("global");
        std::fs::create_dir_all(&global_dir).map_err(|e| {
            MemoryError::StorageError(format!(
                "Failed to create global directory {:?}: {}",
                global_dir, e
            ))
        })?;

        let projects_dir = config.storage_path.join("projects");
        std::fs::create_dir_all(&projects_dir).map_err(|e| {
            MemoryError::StorageError(format!(
                "Failed to create projects directory {:?}: {}",
                projects_dir, e
            ))
        })?;

        let has_api_key = config.openai_api_key.is_some();
        info!(
            "GraphRAG client initialized with storage at {:?}, embeddings: {}",
            config.storage_path,
            if has_api_key { "OpenAI" } else { "keyword-based" }
        );

        let client = Self {
            config,
            project_hashes: RwLock::new(HashMap::new()),
            global_memories: RwLock::new(Vec::new()),
            project_memories: RwLock::new(HashMap::new()),
            initialized: true,
            http_client: reqwest::Client::new(),
        };

        Ok(client)
    }

    /// Create a new GraphRAG client with default configuration.
    pub fn with_defaults() -> MemoryResult<Self> {
        Self::new(GraphRAGConfig::default())
    }

    /// Create from memory backend config
    pub fn from_config(
        memory_config: &crate::config::types::MemoryBackendConfig,
        openai_api_key: Option<String>,
    ) -> MemoryResult<Self> {
        let storage_path = memory_config
            .storage_path
            .clone()
            .unwrap_or_else(|| {
                dirs::home_dir()
                    .unwrap_or_else(|| PathBuf::from("."))
                    .join(".codex")
                    .join("memory")
            });

        let config = GraphRAGConfig {
            storage_path,
            project_specific: memory_config.project_specific,
            max_retrieved_nodes: memory_config.max_retrieved_nodes,
            similarity_threshold: memory_config.similarity_threshold,
            project_weight: memory_config.project_weight,
            openai_api_key,
            embedding_model: memory_config.embedding_model.clone(),
        };

        Self::new(config)
    }

    /// Load memories from disk into cache
    pub async fn load_from_disk(&self) -> MemoryResult<()> {
        // Load global memories
        let global_path = self.config.storage_path.join("global").join("memories.json");
        if global_path.exists() {
            match std::fs::read_to_string(&global_path) {
                Ok(content) => {
                    if let Ok(memories) = serde_json::from_str::<Vec<StoredMemory>>(&content) {
                        let mut cache = self.global_memories.write().await;
                        *cache = memories;
                        info!("Loaded {} global memories from disk", cache.len());
                    }
                }
                Err(e) => {
                    warn!("Failed to load global memories: {}", e);
                }
            }
        }

        // Load project memories
        let projects_dir = self.config.storage_path.join("projects");
        if let Ok(entries) = std::fs::read_dir(&projects_dir) {
            for entry in entries.flatten() {
                if entry.path().is_dir() {
                    let memories_path = entry.path().join("memories.json");
                    if memories_path.exists() {
                        if let Ok(content) = std::fs::read_to_string(&memories_path) {
                            if let Ok(memories) = serde_json::from_str::<Vec<StoredMemory>>(&content)
                            {
                                let project_hash = entry.file_name().to_string_lossy().to_string();
                                let mut cache = self.project_memories.write().await;
                                info!("Loaded {} memories for project {}", memories.len(), project_hash);
                                cache.insert(project_hash, memories);
                            }
                        }
                    }
                }
            }
        }

        Ok(())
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

    /// Get embedding from OpenAI
    async fn get_embedding(&self, text: &str) -> Option<Vec<f32>> {
        let api_key = self.config.openai_api_key.as_ref()?;

        let url = "https://api.openai.com/v1/embeddings";
        let body = serde_json::json!({
            "model": self.config.embedding_model,
            "input": text
        });

        match self
            .http_client
            .post(url)
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
        {
            Ok(response) => {
                if response.status().is_success() {
                    match response.json::<EmbeddingResponse>().await {
                        Ok(embed_response) => {
                            if let Some(data) = embed_response.data.first() {
                                return Some(data.embedding.clone());
                            }
                        }
                        Err(e) => {
                            debug!("Failed to parse embedding response: {}", e);
                        }
                    }
                } else {
                    let status = response.status();
                    let body = response.text().await.unwrap_or_default();
                    debug!("OpenAI embedding API error {}: {}", status, body);
                }
                None
            }
            Err(e) => {
                debug!("Failed to get embedding from OpenAI: {}", e);
                None
            }
        }
    }

    /// Calculate cosine similarity between two vectors
    fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }

        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a * norm_b)
    }

    /// Simple keyword-based similarity (fallback when embeddings unavailable)
    fn keyword_similarity(query: &str, content: &str) -> f32 {
        let query_lower = query.to_lowercase();
        let query_words: std::collections::HashSet<&str> = query_lower
            .split_whitespace()
            .filter(|w| w.len() > 2)
            .collect();

        let content_lower = content.to_lowercase();
        let content_words: std::collections::HashSet<&str> = content_lower
            .split_whitespace()
            .filter(|w| w.len() > 2)
            .collect();

        if query_words.is_empty() {
            return 0.0;
        }

        let intersection = query_words.intersection(&content_words).count();
        intersection as f32 / query_words.len() as f32
    }

    /// Index a memory item to storage
    async fn index_memory(
        &self,
        item: &MemoryItem,
        is_global: bool,
        project_hash: Option<&str>,
    ) -> MemoryResult<()> {
        // Truncate content for embedding (OpenAI has token limits)
        let embed_content = if item.content.len() > 8000 {
            &item.content[..8000]
        } else {
            &item.content
        };

        let embedding = self.get_embedding(embed_content).await;
        let has_embedding = embedding.is_some();

        let stored = StoredMemory {
            id: uuid::Uuid::new_v4().to_string(),
            content: item.content.clone(),
            tags: item.tags.clone(),
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0),
            embedding,
            metadata: item.metadata.clone(),
        };

        if is_global {
            let mut cache = self.global_memories.write().await;
            cache.push(stored);

            // Persist to disk
            let path = self.config.storage_path.join("global").join("memories.json");
            if let Ok(json) = serde_json::to_string_pretty(&*cache) {
                if let Err(e) = std::fs::write(&path, json) {
                    warn!("Failed to persist global memories: {}", e);
                }
            }
        } else if let Some(hash) = project_hash {
            let mut cache = self.project_memories.write().await;
            let memories = cache.entry(hash.to_string()).or_insert_with(Vec::new);
            memories.push(stored);

            // Persist to disk
            let dir = self.config.storage_path.join("projects").join(hash);
            std::fs::create_dir_all(&dir).ok();
            let path = dir.join("memories.json");
            if let Ok(json) = serde_json::to_string_pretty(memories) {
                if let Err(e) = std::fs::write(&path, json) {
                    warn!("Failed to persist project memories: {}", e);
                }
            }
        }

        debug!(
            "Indexed memory: {} bytes, tags: {:?}, has_embedding: {}",
            item.content.len(),
            item.tags,
            has_embedding
        );

        Ok(())
    }

    /// Retrieve memories from storage
    async fn retrieve_memories(
        &self,
        query: &str,
        memories: &[StoredMemory],
        limit: usize,
    ) -> Vec<(StoredMemory, f32)> {
        let query_embedding = self.get_embedding(query).await;

        let mut scored: Vec<(StoredMemory, f32)> = memories
            .iter()
            .map(|m| {
                let score = if let (Some(q_emb), Some(m_emb)) = (&query_embedding, &m.embedding) {
                    Self::cosine_similarity(q_emb, m_emb)
                } else {
                    Self::keyword_similarity(query, &m.content)
                };
                (m.clone(), score)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(limit);
        scored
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
            let hash = self.get_project_hash(project).await;
            self.index_memory(&item, false, Some(&hash)).await?;
        }

        // Index to global if it's valuable cross-project knowledge
        if is_global_worthy || project.is_none() {
            self.index_memory(&item, true, None).await?;
        }

        Ok(())
    }

    async fn index_tool_output(
        &self,
        tool_name: &str,
        content: &str,
        project: Option<&Path>,
    ) -> MemoryResult<()> {
        // Skip indexing very short outputs
        if content.len() < 50 {
            return Ok(());
        }

        // Create a memory item from tool output
        let item = MemoryItem {
            content: content.to_string(),
            tags: vec![format!("tool:{}", tool_name)],
            metadata: Some(serde_json::json!({
                "source": "tool_output",
                "tool_name": tool_name
            })),
        };

        self.index_item(item, project).await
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

        // Query project-specific memories first (higher weight)
        if let Some(project) = project {
            let hash = self.get_project_hash(project).await;
            let cache = self.project_memories.read().await;
            if let Some(memories) = cache.get(&hash) {
                let project_results = self.retrieve_memories(query, memories, project_limit).await;
                for (mem, score) in project_results {
                    if score >= self.config.similarity_threshold {
                        results.push(RetrievedContext {
                            content: mem.content,
                            score: score * self.config.project_weight + (1.0 - self.config.project_weight),
                            tags: mem.tags,
                            project: Some(project.to_string_lossy().to_string()),
                            timestamp: Some(mem.timestamp.to_string()),
                        });
                    }
                }
            }
        }

        // Query global memories
        {
            let cache = self.global_memories.read().await;
            let global_results = self.retrieve_memories(query, &cache, global_limit).await;
            for (mem, score) in global_results {
                if score >= self.config.similarity_threshold {
                    results.push(RetrievedContext {
                        content: mem.content,
                        score,
                        tags: mem.tags,
                        project: None,
                        timestamp: Some(mem.timestamp.to_string()),
                    });
                }
            }
        }

        // Sort by score and limit
        results.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(limit);

        debug!(
            "Retrieved {} memories for query: '{}'",
            results.len(),
            if query.len() > 50 { &query[..50] } else { query }
        );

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

        let mut results = Vec::new();

        // Collect from project if specified
        if let Some(project) = project {
            let hash = self.get_project_hash(project).await;
            let cache = self.project_memories.read().await;
            if let Some(memories) = cache.get(&hash) {
                for mem in memories {
                    let matches_tags = tags.map_or(true, |t| {
                        t.iter().any(|tag| mem.tags.contains(tag))
                    });
                    if matches_tags {
                        results.push(RetrievedContext {
                            content: mem.content.clone(),
                            score: 1.0,
                            tags: mem.tags.clone(),
                            project: Some(project.to_string_lossy().to_string()),
                            timestamp: Some(mem.timestamp.to_string()),
                        });
                    }
                }
            }
        }

        // Collect from global
        {
            let cache = self.global_memories.read().await;
            for mem in cache.iter() {
                let matches_tags = tags.map_or(true, |t| {
                    t.iter().any(|tag| mem.tags.contains(tag))
                });
                if matches_tags {
                    results.push(RetrievedContext {
                        content: mem.content.clone(),
                        score: 1.0,
                        tags: mem.tags.clone(),
                        project: None,
                        timestamp: Some(mem.timestamp.to_string()),
                    });
                }
            }
        }

        results.truncate(limit);
        Ok(results)
    }

    async fn persist(&self) -> MemoryResult<()> {
        if !self.initialized {
            return Err(MemoryError::NotAvailable);
        }

        // Global memories
        {
            let cache = self.global_memories.read().await;
            let path = self.config.storage_path.join("global").join("memories.json");
            if let Ok(json) = serde_json::to_string_pretty(&*cache) {
                std::fs::write(&path, json).map_err(|e| {
                    MemoryError::StorageError(format!("Failed to persist global memories: {}", e))
                })?;
            }
        }

        // Project memories
        {
            let cache = self.project_memories.read().await;
            for (hash, memories) in cache.iter() {
                let dir = self.config.storage_path.join("projects").join(hash);
                std::fs::create_dir_all(&dir).ok();
                let path = dir.join("memories.json");
                if let Ok(json) = serde_json::to_string_pretty(memories) {
                    std::fs::write(&path, json).map_err(|e| {
                        MemoryError::StorageError(format!(
                            "Failed to persist project memories: {}",
                            e
                        ))
                    })?;
                }
            }
        }

        debug!("Persisted all memories to disk");
        Ok(())
    }

    fn is_available(&self) -> bool {
        self.initialized
    }
}

/// Simple hash for project path hashing.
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
            openai_api_key: None, // Disable OpenAI for tests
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
            openai_api_key: None,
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
    async fn test_index_and_retrieve_without_openai() {
        let temp_dir = tempdir().unwrap();
        let config = GraphRAGConfig {
            storage_path: temp_dir.path().to_path_buf(),
            similarity_threshold: 0.0, // Accept all for testing
            openai_api_key: None,      // Use keyword similarity
            ..Default::default()
        };

        let client = GraphRAGClient::new(config).unwrap();

        let item = MemoryItem {
            content: "We decided to use singleton pattern for database connections".to_string(),
            tags: vec!["decision".to_string(), "architecture".to_string()],
            metadata: None,
        };

        // Index should succeed
        client.index_item(item, None).await.unwrap();

        // Retrieve with matching keywords
        let results = client.retrieve("database singleton", None, 5).await.unwrap();
        assert!(!results.is_empty());
        assert!(results[0].content.contains("singleton"));
    }

    #[tokio::test]
    async fn test_persistence() {
        let temp_dir = tempdir().unwrap();
        let config = GraphRAGConfig {
            storage_path: temp_dir.path().to_path_buf(),
            openai_api_key: None,
            similarity_threshold: 0.0,
            ..Default::default()
        };

        // Create and populate
        {
            let client = GraphRAGClient::new(config.clone()).unwrap();
            let item = MemoryItem {
                content: "Test memory for persistence".to_string(),
                tags: vec!["test".to_string()],
                metadata: None,
            };
            client.index_item(item, None).await.unwrap();
            client.persist().await.unwrap();
        }

        // Reload and verify
        {
            let client = GraphRAGClient::new(config).unwrap();
            client.load_from_disk().await.unwrap();
            let results = client.list(None, None, 10).await.unwrap();
            assert!(!results.is_empty());
            assert!(results[0].content.contains("persistence"));
        }
    }

    #[test]
    fn test_keyword_similarity() {
        let score = GraphRAGClient::keyword_similarity(
            "database connection pooling",
            "We use connection pooling for our database to improve performance",
        );
        assert!(score > 0.5);

        let score_low =
            GraphRAGClient::keyword_similarity("unrelated query", "something completely different");
        assert!(score_low < 0.3);
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((GraphRAGClient::cosine_similarity(&a, &b) - 1.0).abs() < 0.001);

        let c = vec![0.0, 1.0, 0.0];
        assert!(GraphRAGClient::cosine_similarity(&a, &c).abs() < 0.001);
    }
}

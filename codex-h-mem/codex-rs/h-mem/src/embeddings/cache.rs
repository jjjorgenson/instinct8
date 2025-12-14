//! Embedding cache to avoid re-computing embeddings for the same text.
//!
//! Uses a simple in-memory LRU-style cache keyed by text hash.

use super::EmbeddingProvider;
use crate::error::Result;
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use tracing::debug;

/// Hash function for cache keys.
fn hash_text(text: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// Cached embedding with metadata.
#[derive(Clone)]
struct CachedEmbedding {
    embedding: Vec<f32>,
    #[allow(dead_code)]
    model_id: String,
}

/// Embedding cache that wraps another provider.
pub struct EmbeddingCache {
    inner: Arc<dyn EmbeddingProvider>,
    cache: Arc<Mutex<HashMap<u64, CachedEmbedding>>>,
    max_entries: usize,
}

impl EmbeddingCache {
    /// Create a new caching wrapper around an embedding provider.
    pub fn new(inner: Arc<dyn EmbeddingProvider>, max_entries: usize) -> Self {
        Self {
            inner,
            cache: Arc::new(Mutex::new(HashMap::new())),
            max_entries,
        }
    }

    /// Get cache statistics.
    pub fn stats(&self) -> CacheStats {
        let cache = self.cache.lock().unwrap();
        CacheStats {
            entries: cache.len(),
            max_entries: self.max_entries,
        }
    }

    /// Clear the cache.
    pub fn clear(&self) {
        let mut cache = self.cache.lock().unwrap();
        cache.clear();
    }

    /// Evict oldest entries if cache is full.
    fn maybe_evict(&self) {
        let mut cache = self.cache.lock().unwrap();
        if cache.len() >= self.max_entries {
            // Simple eviction: remove ~10% of entries
            let to_remove = self.max_entries / 10;
            let keys: Vec<_> = cache.keys().take(to_remove).copied().collect();
            for key in keys {
                cache.remove(&key);
            }
            debug!("Evicted {} cache entries", to_remove);
        }
    }
}

#[async_trait]
impl EmbeddingProvider for EmbeddingCache {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let key = hash_text(text);

        // Check cache first
        {
            let cache = self.cache.lock().unwrap();
            if let Some(cached) = cache.get(&key) {
                debug!("Cache hit for embedding");
                return Ok(cached.embedding.clone());
            }
        }

        // Generate embedding
        let embedding = self.inner.embed(text).await?;

        // Store in cache
        self.maybe_evict();
        {
            let mut cache = self.cache.lock().unwrap();
            cache.insert(
                key,
                CachedEmbedding {
                    embedding: embedding.clone(),
                    model_id: self.inner.model_id().to_string(),
                },
            );
        }

        Ok(embedding)
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        // Check which texts need embedding
        let mut results = vec![None; texts.len()];
        let mut uncached_indices = Vec::new();
        let mut uncached_texts = Vec::new();

        {
            let cache = self.cache.lock().unwrap();
            for (i, text) in texts.iter().enumerate() {
                let key = hash_text(text);
                if let Some(cached) = cache.get(&key) {
                    results[i] = Some(cached.embedding.clone());
                } else {
                    uncached_indices.push(i);
                    uncached_texts.push(*text);
                }
            }
        }

        debug!(
            "Batch: {} cached, {} to generate",
            texts.len() - uncached_texts.len(),
            uncached_texts.len()
        );

        // Generate uncached embeddings
        if !uncached_texts.is_empty() {
            let new_embeddings = self.inner.embed_batch(&uncached_texts).await?;

            self.maybe_evict();
            {
                let mut cache = self.cache.lock().unwrap();
                for (i, embedding) in new_embeddings.into_iter().enumerate() {
                    let original_idx = uncached_indices[i];
                    let text = uncached_texts[i];
                    let key = hash_text(text);

                    cache.insert(
                        key,
                        CachedEmbedding {
                            embedding: embedding.clone(),
                            model_id: self.inner.model_id().to_string(),
                        },
                    );
                    results[original_idx] = Some(embedding);
                }
            }
        }

        Ok(results.into_iter().map(|r| r.unwrap_or_default()).collect())
    }

    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    fn model_id(&self) -> &str {
        self.inner.model_id()
    }
}

/// Cache statistics.
#[derive(Debug, Clone)]
pub struct CacheStats {
    /// Number of entries in the cache.
    pub entries: usize,
    /// Maximum number of entries allowed.
    pub max_entries: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_text() {
        let h1 = hash_text("hello world");
        let h2 = hash_text("hello world");
        let h3 = hash_text("different text");

        assert_eq!(h1, h2);
        assert_ne!(h1, h3);
    }
}

//! OpenAI embeddings API client.
//!
//! Implements the EmbeddingProvider trait using OpenAI's embedding models.

use super::EmbeddingProvider;
use crate::error::{HMemError, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tracing::debug;

/// OpenAI embeddings client.
pub struct OpenAIEmbeddings {
    client: reqwest::Client,
    api_key: String,
    model: String,
    dimension: usize,
}

impl OpenAIEmbeddings {
    /// Create a new OpenAI embeddings client.
    ///
    /// # Arguments
    /// * `api_key` - OpenAI API key
    /// * `model` - Model name (e.g., "text-embedding-3-small")
    pub fn new(api_key: String, model: Option<String>) -> Self {
        let model = model.unwrap_or_else(|| "text-embedding-3-small".to_string());
        let dimension = Self::model_dimension(&model);

        Self {
            client: reqwest::Client::new(),
            api_key,
            model,
            dimension,
        }
    }

    /// Create from environment variable OPENAI_API_KEY.
    pub fn from_env() -> Result<Self> {
        let api_key = std::env::var("OPENAI_API_KEY")
            .map_err(|_| HMemError::Configuration("OPENAI_API_KEY not set".to_string()))?;
        Ok(Self::new(api_key, None))
    }

    /// Get the dimension for a given model.
    fn model_dimension(model: &str) -> usize {
        match model {
            "text-embedding-3-small" => 1536,
            "text-embedding-3-large" => 3072,
            "text-embedding-ada-002" => 1536,
            _ => 1536, // Default
        }
    }

    /// Make an API request to OpenAI embeddings endpoint.
    async fn request(&self, input: Vec<String>) -> Result<EmbeddingResponse> {
        let request = EmbeddingRequest {
            input,
            model: self.model.clone(),
            encoding_format: "float".to_string(),
        };

        let response = self
            .client
            .post("https://api.openai.com/v1/embeddings")
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await
            .map_err(|e| HMemError::Embedding(format!("HTTP error: {}", e)))?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            return Err(HMemError::Embedding(format!(
                "OpenAI API error ({}): {}",
                status, body
            )));
        }

        response
            .json::<EmbeddingResponse>()
            .await
            .map_err(|e| HMemError::Embedding(format!("JSON parse error: {}", e)))
    }
}

#[async_trait]
impl EmbeddingProvider for OpenAIEmbeddings {
    async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        if text.is_empty() {
            return Ok(vec![0.0; self.dimension]);
        }

        debug!("Generating embedding for text ({} chars)", text.len());
        let response = self.request(vec![text.to_string()]).await?;

        response
            .data
            .into_iter()
            .next()
            .map(|d| d.embedding)
            .ok_or_else(|| HMemError::Embedding("No embedding in response".to_string()))
    }

    async fn embed_batch(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Filter out empty texts and track indices
        let (non_empty_texts, indices): (Vec<_>, Vec<_>) = texts
            .iter()
            .enumerate()
            .filter(|(_, t)| !t.is_empty())
            .map(|(i, t)| (t.to_string(), i))
            .unzip();

        if non_empty_texts.is_empty() {
            return Ok(vec![vec![0.0; self.dimension]; texts.len()]);
        }

        debug!(
            "Generating batch embeddings for {} texts",
            non_empty_texts.len()
        );

        // OpenAI has a limit of ~8000 tokens per request, so chunk if needed
        let chunk_size = 100; // Safe batch size
        let mut all_embeddings = vec![vec![0.0; self.dimension]; texts.len()];

        for chunk in non_empty_texts.chunks(chunk_size) {
            let response = self.request(chunk.to_vec()).await?;

            for (i, data) in response.data.into_iter().enumerate() {
                if let Some(&original_idx) = indices.get(i) {
                    all_embeddings[original_idx] = data.embedding;
                }
            }
        }

        Ok(all_embeddings)
    }

    fn dimension(&self) -> usize {
        self.dimension
    }

    fn model_id(&self) -> &str {
        &self.model
    }
}

/// OpenAI embeddings API request.
#[derive(Debug, Serialize)]
struct EmbeddingRequest {
    input: Vec<String>,
    model: String,
    encoding_format: String,
}

/// OpenAI embeddings API response.
#[derive(Debug, Deserialize)]
struct EmbeddingResponse {
    data: Vec<EmbeddingData>,
    #[allow(dead_code)]
    usage: Option<EmbeddingUsage>,
}

#[derive(Debug, Deserialize)]
struct EmbeddingData {
    embedding: Vec<f32>,
    #[allow(dead_code)]
    index: usize,
}

#[derive(Debug, Deserialize)]
struct EmbeddingUsage {
    #[allow(dead_code)]
    prompt_tokens: u32,
    #[allow(dead_code)]
    total_tokens: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_model_dimension() {
        assert_eq!(OpenAIEmbeddings::model_dimension("text-embedding-3-small"), 1536);
        assert_eq!(OpenAIEmbeddings::model_dimension("text-embedding-3-large"), 3072);
        assert_eq!(OpenAIEmbeddings::model_dimension("text-embedding-ada-002"), 1536);
    }
}

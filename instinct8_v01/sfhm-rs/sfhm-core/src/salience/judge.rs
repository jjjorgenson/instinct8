//! Agent-as-Judge salience extraction using GPT-4o.

use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

use crate::error::{Error, Result};
use crate::types::Turn;

/// Result from salience extraction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtractionResult {
    /// The salient content.
    pub content: String,

    /// Salience score (0.0 to 1.0).
    pub score: f64,

    /// Source turn index.
    pub source_turn: i64,

    /// Why this is goal-critical.
    pub reasoning: String,

    /// Category: constraint, decision, fact, tool_output.
    pub category: String,
}

/// Salience Judge using GPT-4o.
pub struct SalienceJudge {
    /// OpenAI API client.
    client: Option<reqwest::Client>,

    /// API key.
    api_key: Option<String>,

    /// Model to use.
    model: String,

    /// Sampling temperature.
    temperature: f64,

    /// Maximum tokens for response.
    max_tokens: usize,
}

impl SalienceJudge {
    /// Default model.
    pub const DEFAULT_MODEL: &'static str = "gpt-4o";

    /// Default temperature.
    pub const DEFAULT_TEMPERATURE: f64 = 0.3;

    /// Default max tokens.
    pub const DEFAULT_MAX_TOKENS: usize = 2000;

    /// Create a new salience judge.
    pub fn new() -> Self {
        let api_key = std::env::var("OPENAI_API_KEY").ok();
        let client = api_key.as_ref().map(|_| reqwest::Client::new());

        Self {
            client,
            api_key,
            model: Self::DEFAULT_MODEL.to_string(),
            temperature: Self::DEFAULT_TEMPERATURE,
            max_tokens: Self::DEFAULT_MAX_TOKENS,
        }
    }

    /// Create with custom model.
    pub fn with_model(mut self, model: &str) -> Self {
        self.model = model.to_string();
        self
    }

    /// Check if OpenAI API is available.
    pub fn is_available(&self) -> bool {
        self.client.is_some() && self.api_key.is_some()
    }

    /// Extract salient information from conversation context.
    pub async fn extract(
        &self,
        context: &[Turn],
        goal: &str,
        constraints: &[String],
    ) -> Result<Vec<ExtractionResult>> {
        if context.is_empty() {
            return Ok(vec![]);
        }

        if !self.is_available() {
            return self.fallback_extract(context, goal, constraints);
        }

        // Build prompt
        let prompt = self.build_extraction_prompt(context, goal, constraints);

        // Call OpenAI API
        match self.call_openai(&prompt).await {
            Ok(results) => Ok(results),
            Err(e) => {
                warn!("OpenAI extraction failed: {}, using fallback", e);
                self.fallback_extract(context, goal, constraints)
            }
        }
    }

    /// Score a single piece of content.
    pub async fn score_single(&self, content: &str, goal: &str, constraints: &[String]) -> f64 {
        if !self.is_available() {
            return self.fallback_score(content, goal, constraints);
        }

        let prompt = format!(
            r#"Rate how critical this information is for completing the task.

TASK GOAL: {}

CONSTRAINTS: {}

INFORMATION: {}

Answer with a JSON object:
{{"score": <0.0-1.0>, "reasoning": "<why this score>"}}

Score Guidelines:
- 1.0: Absolutely critical, task cannot be completed without this
- 0.7-0.9: Very important, significant impact on task
- 0.4-0.6: Moderately useful context
- 0.1-0.3: Nice to know but not essential
- 0.0: Irrelevant to the task"#,
            goal,
            constraints.join("; "),
            content
        );

        match self.call_openai_simple(&prompt).await {
            Ok(response) => {
                // Parse score from response
                if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(&response) {
                    parsed["score"].as_f64().unwrap_or(0.5)
                } else {
                    0.5
                }
            }
            Err(_) => self.fallback_score(content, goal, constraints),
        }
    }

    fn build_extraction_prompt(&self, context: &[Turn], goal: &str, constraints: &[String]) -> String {
        let context_str: String = context
            .iter()
            .enumerate()
            .map(|(i, turn)| format!("[Turn {}] {}: {}", i, turn.role, turn.content))
            .collect::<Vec<_>>()
            .join("\n\n");

        format!(
            r#"You are an expert at identifying goal-critical information in conversations.

TASK GOAL: {goal}

CONSTRAINTS:
{constraints}

CONVERSATION CONTEXT:
{context}

For each piece of information in the conversation, answer this key question:
"Would removing this information prevent completing the task?"

Extract ONLY information that is CRITICAL for task completion. Be selective.

Respond with a JSON array of extracted items:
[
  {{
    "content": "<the critical information>",
    "score": <0.0-1.0 importance>,
    "source_turn": <turn index>,
    "reasoning": "<why this is goal-critical>",
    "category": "<constraint|decision|fact|tool_output>"
  }}
]

Categories:
- constraint: Hard requirements that MUST be followed
- decision: Key decisions made during the task
- fact: Important factual information
- tool_output: Significant results from tool executions

Only include items with score >= 0.5. Return empty array if nothing is critical."#,
            goal = goal,
            constraints = constraints.join("\n- "),
            context = context_str
        )
    }

    async fn call_openai(&self, prompt: &str) -> Result<Vec<ExtractionResult>> {
        let client = self.client.as_ref().ok_or_else(|| {
            Error::OpenAIError("OpenAI client not initialized".to_string())
        })?;

        let api_key = self.api_key.as_ref().ok_or_else(|| {
            Error::OpenAIError("API key not set".to_string())
        })?;

        let request_body = serde_json::json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant that extracts goal-critical information from conversations. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"}
        });

        let response = client
            .post("https://api.openai.com/v1/chat/completions")
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json")
            .json(&request_body)
            .send()
            .await
            .map_err(|e| Error::OpenAIError(e.to_string()))?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            return Err(Error::OpenAIError(format!(
                "API request failed: {} - {}",
                status, text
            )));
        }

        let response_json: serde_json::Value = response
            .json()
            .await
            .map_err(|e| Error::OpenAIError(e.to_string()))?;

        let content = response_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("[]");

        debug!("OpenAI response: {}", content);

        // Parse the JSON response
        let results: Vec<ExtractionResult> = serde_json::from_str(content)
            .or_else(|_| {
                // Try parsing as object with "items" key
                let obj: serde_json::Value = serde_json::from_str(content)?;
                if let Some(items) = obj.get("items") {
                    serde_json::from_value(items.clone())
                } else {
                    serde_json::from_str("[]")
                }
            })
            .unwrap_or_default();

        Ok(results)
    }

    async fn call_openai_simple(&self, prompt: &str) -> Result<String> {
        let client = self.client.as_ref().ok_or_else(|| {
            Error::OpenAIError("OpenAI client not initialized".to_string())
        })?;

        let api_key = self.api_key.as_ref().ok_or_else(|| {
            Error::OpenAIError("API key not set".to_string())
        })?;

        let request_body = serde_json::json!({
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": self.temperature,
            "max_tokens": 200,
            "response_format": {"type": "json_object"}
        });

        let response = client
            .post("https://api.openai.com/v1/chat/completions")
            .header("Authorization", format!("Bearer {}", api_key))
            .header("Content-Type", "application/json")
            .json(&request_body)
            .send()
            .await
            .map_err(|e| Error::OpenAIError(e.to_string()))?;

        let response_json: serde_json::Value = response
            .json()
            .await
            .map_err(|e| Error::OpenAIError(e.to_string()))?;

        Ok(response_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("{}")
            .to_string())
    }

    fn fallback_extract(
        &self,
        context: &[Turn],
        goal: &str,
        constraints: &[String],
    ) -> Result<Vec<ExtractionResult>> {
        let mut results = Vec::new();
        let goal_lower = goal.to_lowercase();
        let constraint_words: Vec<_> = constraints
            .iter()
            .flat_map(|c| c.to_lowercase().split_whitespace().map(String::from).collect::<Vec<_>>())
            .collect();

        for (i, turn) in context.iter().enumerate() {
            let content_lower = turn.content.to_lowercase();

            // Check for constraint-related content
            if constraint_words.iter().any(|w| content_lower.contains(w)) {
                results.push(ExtractionResult {
                    content: turn.content.clone(),
                    score: 0.8,
                    source_turn: i as i64,
                    reasoning: "Contains constraint-related keywords".to_string(),
                    category: "constraint".to_string(),
                });
                continue;
            }

            // Check for goal-related content
            let goal_words: Vec<_> = goal_lower.split_whitespace().collect();
            let matches = goal_words.iter().filter(|w| content_lower.contains(*w)).count();
            if matches >= 2 {
                results.push(ExtractionResult {
                    content: turn.content.clone(),
                    score: 0.6 + (matches as f64 * 0.1).min(0.3),
                    source_turn: i as i64,
                    reasoning: "Contains goal-related keywords".to_string(),
                    category: "fact".to_string(),
                });
                continue;
            }

            // Check for decision keywords
            let decision_keywords = ["chose", "decided", "will use", "going with", "selected"];
            if decision_keywords.iter().any(|kw| content_lower.contains(kw)) {
                results.push(ExtractionResult {
                    content: turn.content.clone(),
                    score: 0.7,
                    source_turn: i as i64,
                    reasoning: "Contains decision keywords".to_string(),
                    category: "decision".to_string(),
                });
            }
        }

        Ok(results)
    }

    fn fallback_score(&self, content: &str, goal: &str, constraints: &[String]) -> f64 {
        let content_lower = content.to_lowercase();
        let goal_lower = goal.to_lowercase();

        // Check constraints
        for constraint in constraints {
            if content_lower.contains(&constraint.to_lowercase()) {
                return 0.9;
            }
        }

        // Check goal keywords
        let goal_words: Vec<_> = goal_lower.split_whitespace().collect();
        let matches = goal_words.iter().filter(|w| content_lower.contains(*w)).count();

        if matches >= 3 {
            0.7
        } else if matches >= 2 {
            0.5
        } else if matches >= 1 {
            0.3
        } else {
            0.1
        }
    }
}

impl Default for SalienceJudge {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fallback_extraction() {
        let judge = SalienceJudge::new();
        let turns = vec![
            Turn {
                id: 0,
                role: crate::types::Role::User,
                content: "We need to use Rust for this project".to_string(),
                ..Default::default()
            },
            Turn {
                id: 1,
                role: crate::types::Role::Assistant,
                content: "I decided to use tokio for async runtime".to_string(),
                ..Default::default()
            },
        ];

        let results = judge
            .fallback_extract(&turns, "Build a CLI tool", &["Must use Rust".to_string()])
            .unwrap();

        assert!(!results.is_empty());
    }

    #[test]
    fn test_fallback_score() {
        let judge = SalienceJudge::new();

        let score = judge.fallback_score(
            "We must use Rust for performance",
            "Build a fast CLI",
            &["Must use Rust".to_string()],
        );

        assert!(score > 0.5);
    }
}

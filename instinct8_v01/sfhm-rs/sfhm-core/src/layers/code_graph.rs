//! CodeGraph Layer (L3) - Structured code knowledge.
//!
//! Budget: 15% of context window
//! Contains code entities and relationships extracted from conversation.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::base::{Layer, LayerStats, LayerType};
use crate::compression::TokenCounter;

/// Type of code entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityType {
    Function,
    Class,
    Module,
    File,
    Variable,
    Struct,
    Trait,
    Enum,
}

impl std::fmt::Display for EntityType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EntityType::Function => write!(f, "fn"),
            EntityType::Class => write!(f, "class"),
            EntityType::Module => write!(f, "mod"),
            EntityType::File => write!(f, "file"),
            EntityType::Variable => write!(f, "var"),
            EntityType::Struct => write!(f, "struct"),
            EntityType::Trait => write!(f, "trait"),
            EntityType::Enum => write!(f, "enum"),
        }
    }
}

/// Type of relationship between entities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RelationType {
    Calls,
    Contains,
    Imports,
    Implements,
    Inherits,
    Uses,
    Defines,
}

/// A code entity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeEntity {
    /// Unique identifier.
    pub id: String,

    /// Entity name.
    pub name: String,

    /// Entity type.
    pub entity_type: EntityType,

    /// File path (if known).
    pub file_path: Option<String>,

    /// Brief description.
    pub description: Option<String>,

    /// When first seen.
    pub created_at: DateTime<Utc>,

    /// Last access time.
    pub last_accessed: DateTime<Utc>,

    /// Access count.
    pub access_count: u32,

    /// Token count.
    pub tokens: usize,
}

/// A relationship between entities.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodeRelation {
    /// Source entity ID.
    pub source_id: String,

    /// Target entity ID.
    pub target_id: String,

    /// Relationship type.
    pub relation_type: RelationType,
}

/// CodeGraph Layer - Structured code knowledge.
pub struct CodeGraphLayer {
    /// Layer statistics.
    stats: LayerStats,

    /// Token counter.
    token_counter: TokenCounter,

    /// Code entities by ID.
    entities: HashMap<String, CodeEntity>,

    /// Relations between entities.
    relations: Vec<CodeRelation>,

    /// Entity name to ID mapping.
    name_to_id: HashMap<String, String>,

    /// Compiled regex patterns for extraction.
    patterns: ExtractionPatterns,
}

struct ExtractionPatterns {
    file_path: Regex,
    rust_fn: Regex,
    rust_struct: Regex,
    rust_impl: Regex,
    rust_trait: Regex,
    rust_enum: Regex,
    rust_mod: Regex,
    python_fn: Regex,
    python_class: Regex,
    js_fn: Regex,
    js_class: Regex,
}

impl ExtractionPatterns {
    fn new() -> Self {
        Self {
            file_path: Regex::new(r"[\w/.-]+\.(?:rs|py|js|ts|tsx|go|java|cpp|c|h|hpp|rb|php)")
                .unwrap(),
            rust_fn: Regex::new(r"fn\s+(\w+)").unwrap(),
            rust_struct: Regex::new(r"struct\s+(\w+)").unwrap(),
            rust_impl: Regex::new(r"impl(?:<[^>]+>)?\s+(\w+)").unwrap(),
            rust_trait: Regex::new(r"trait\s+(\w+)").unwrap(),
            rust_enum: Regex::new(r"enum\s+(\w+)").unwrap(),
            rust_mod: Regex::new(r"mod\s+(\w+)").unwrap(),
            python_fn: Regex::new(r"def\s+(\w+)").unwrap(),
            python_class: Regex::new(r"class\s+(\w+)").unwrap(),
            js_fn: Regex::new(r"function\s+(\w+)").unwrap(),
            js_class: Regex::new(r"class\s+(\w+)").unwrap(),
        }
    }
}

impl CodeGraphLayer {
    /// Create a new CodeGraph layer.
    pub fn new(context_window: usize, token_counter: TokenCounter) -> Self {
        Self {
            stats: LayerStats::new(LayerType::CodeGraph, context_window),
            token_counter,
            entities: HashMap::new(),
            relations: Vec::new(),
            name_to_id: HashMap::new(),
            patterns: ExtractionPatterns::new(),
        }
    }

    /// Add an entity.
    pub fn add_entity(&mut self, entity: CodeEntity) -> String {
        let id = entity.id.clone();
        self.name_to_id.insert(entity.name.clone(), id.clone());
        self.entities.insert(id.clone(), entity);
        self.update_token_count();
        id
    }

    /// Add a relation.
    pub fn add_relation(&mut self, relation: CodeRelation) {
        if !self.relations.iter().any(|r| {
            r.source_id == relation.source_id
                && r.target_id == relation.target_id
                && r.relation_type == relation.relation_type
        }) {
            self.relations.push(relation);
        }
    }

    /// Mark an entity as accessed.
    pub fn mark_accessed(&mut self, entity_id: &str) {
        if let Some(entity) = self.entities.get_mut(entity_id) {
            entity.last_accessed = Utc::now();
            entity.access_count += 1;
        }
    }

    /// Extract entities from content.
    pub fn extract_from_content(&mut self, content: &str, _source_turn: &str) -> usize {
        // Collect all matches first to avoid borrow checker issues
        let file_matches: Vec<String> = self.patterns.file_path
            .find_iter(content)
            .map(|m| m.as_str().to_string())
            .collect();

        let rust_fn_matches: Vec<String> = self.patterns.rust_fn
            .captures_iter(content)
            .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
            .collect();

        let rust_struct_matches: Vec<String> = self.patterns.rust_struct
            .captures_iter(content)
            .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
            .collect();

        let python_fn_matches: Vec<String> = self.patterns.python_fn
            .captures_iter(content)
            .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
            .collect();

        let python_class_matches: Vec<String> = self.patterns.python_class
            .captures_iter(content)
            .filter_map(|cap| cap.get(1).map(|m| m.as_str().to_string()))
            .collect();

        let mut extracted = 0;

        // Process file paths
        for path in file_matches {
            if !self.name_to_id.contains_key(&path) {
                let tokens = self.token_counter.count(&path);
                let entity = CodeEntity {
                    id: format!("file_{}", self.entities.len()),
                    name: path.clone(),
                    entity_type: EntityType::File,
                    file_path: Some(path),
                    description: None,
                    created_at: Utc::now(),
                    last_accessed: Utc::now(),
                    access_count: 1,
                    tokens,
                };
                self.add_entity(entity);
                extracted += 1;
            } else if let Some(id) = self.name_to_id.get(&path).cloned() {
                self.mark_accessed(&id);
            }
        }

        // Process Rust functions
        for name in rust_fn_matches {
            if !self.name_to_id.contains_key(&name) {
                let tokens = self.token_counter.count(&name);
                let entity = CodeEntity {
                    id: format!("fn_{}", self.entities.len()),
                    name,
                    entity_type: EntityType::Function,
                    file_path: None,
                    description: None,
                    created_at: Utc::now(),
                    last_accessed: Utc::now(),
                    access_count: 1,
                    tokens,
                };
                self.add_entity(entity);
                extracted += 1;
            }
        }

        // Process Rust structs
        for name in rust_struct_matches {
            if !self.name_to_id.contains_key(&name) {
                let tokens = self.token_counter.count(&name);
                let entity = CodeEntity {
                    id: format!("struct_{}", self.entities.len()),
                    name,
                    entity_type: EntityType::Struct,
                    file_path: None,
                    description: None,
                    created_at: Utc::now(),
                    last_accessed: Utc::now(),
                    access_count: 1,
                    tokens,
                };
                self.add_entity(entity);
                extracted += 1;
            }
        }

        // Process Python functions
        for name in python_fn_matches {
            if !self.name_to_id.contains_key(&name) {
                let tokens = self.token_counter.count(&name);
                let entity = CodeEntity {
                    id: format!("fn_{}", self.entities.len()),
                    name,
                    entity_type: EntityType::Function,
                    file_path: None,
                    description: None,
                    created_at: Utc::now(),
                    last_accessed: Utc::now(),
                    access_count: 1,
                    tokens,
                };
                self.add_entity(entity);
                extracted += 1;
            }
        }

        // Process Python classes
        for name in python_class_matches {
            if !self.name_to_id.contains_key(&name) {
                let tokens = self.token_counter.count(&name);
                let entity = CodeEntity {
                    id: format!("class_{}", self.entities.len()),
                    name,
                    entity_type: EntityType::Class,
                    file_path: None,
                    description: None,
                    created_at: Utc::now(),
                    last_accessed: Utc::now(),
                    access_count: 1,
                    tokens,
                };
                self.add_entity(entity);
                extracted += 1;
            }
        }

        self.update_token_count();
        extracted
    }

    /// Get entity by name.
    pub fn get_by_name(&self, name: &str) -> Option<&CodeEntity> {
        self.name_to_id.get(name).and_then(|id| self.entities.get(id))
    }

    fn update_token_count(&mut self) {
        self.stats.current_tokens = self.entities.values().map(|e| e.tokens).sum();
        self.stats.item_count = self.entities.len();
        self.stats.update_utilization();
    }
}

impl Layer for CodeGraphLayer {
    fn layer_type(&self) -> LayerType {
        LayerType::CodeGraph
    }

    fn stats(&self) -> &LayerStats {
        &self.stats
    }

    fn compress(&mut self, target_tokens: usize) -> usize {
        if self.stats.current_tokens <= target_tokens {
            return 0;
        }

        let mut tokens_freed = 0;

        // Sort entities by access count (least accessed first)
        let mut entities: Vec<_> = self.entities.values().cloned().collect();
        entities.sort_by_key(|e| e.access_count);

        // Remove least accessed until under budget
        for entity in entities {
            if self.stats.current_tokens - tokens_freed <= target_tokens {
                break;
            }
            tokens_freed += entity.tokens;
            self.entities.remove(&entity.id);
            self.name_to_id.remove(&entity.name);
        }

        // Remove orphaned relations
        let entity_ids: std::collections::HashSet<_> = self.entities.keys().cloned().collect();
        self.relations.retain(|r| {
            entity_ids.contains(&r.source_id) && entity_ids.contains(&r.target_id)
        });

        self.update_token_count();
        self.stats.last_compression = Some(Utc::now());
        tokens_freed
    }

    fn render(&self, _max_tokens: Option<usize>) -> String {
        if self.entities.is_empty() {
            return String::new();
        }

        let mut parts = vec!["=== CODE KNOWLEDGE (Layer 3) ===".to_string()];

        // Group by type
        for entity_type in [
            EntityType::File,
            EntityType::Struct,
            EntityType::Class,
            EntityType::Function,
            EntityType::Trait,
            EntityType::Enum,
        ] {
            let entities: Vec<_> = self
                .entities
                .values()
                .filter(|e| e.entity_type == entity_type)
                .collect();

            if !entities.is_empty() {
                parts.push(format!("\n[{}S]", entity_type.to_string().to_uppercase()));
                for entity in entities {
                    let desc = entity
                        .description
                        .as_ref()
                        .map(|d| format!(": {}", d))
                        .unwrap_or_default();
                    parts.push(format!("  - {}{}", entity.name, desc));
                }
            }
        }

        parts.join("\n")
    }

    fn reset(&mut self) {
        self.entities.clear();
        self.relations.clear();
        self.name_to_id.clear();
        self.stats.current_tokens = 0;
        self.stats.item_count = 0;
        self.stats.utilization = 0.0;
        self.stats.last_compression = None;
    }

    fn to_json(&self) -> serde_json::Value {
        json!({
            "entities": self.entities.values().collect::<Vec<_>>(),
            "relations": self.relations,
            "stats": {
                "current_tokens": self.stats.current_tokens,
                "budget_tokens": self.stats.budget_tokens,
                "utilization": self.stats.utilization,
            }
        })
    }
}

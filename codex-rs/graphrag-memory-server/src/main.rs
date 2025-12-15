//! GraphRAG Memory Server - MCP server for long-term memory storage.
//!
//! This MCP server provides tools for agents to store and retrieve
//! context from GraphRAG-based long-term memory.
//!
//! Tools provided:
//! - `memory_store`: Save knowledge to long-term memory
//! - `memory_query`: Retrieve relevant past context
//! - `memory_list`: List stored memories for a project

#![deny(clippy::print_stdout, clippy::print_stderr)]

use std::io::Result as IoResult;
use std::path::PathBuf;
use std::sync::Arc;

use mcp_types::{
    CallToolRequestParams, CallToolResult, ContentBlock, Implementation, InitializeResult,
    JSONRPCError, JSONRPCErrorError, JSONRPCMessage, JSONRPCNotification, JSONRPCRequest,
    JSONRPCResponse, ListToolsResult, ModelContextProtocolRequest, RequestId,
    ServerCapabilities, ServerCapabilitiesTools, ServerNotification, TextContent, Tool,
    ToolInputSchema,
    ClientRequest as McpClientRequest,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};
use tracing_subscriber::EnvFilter;

use codex_core::memory_backend::{GraphRAGClient, MemoryBackend, MemoryItem, RetrievedContext};

const CHANNEL_CAPACITY: usize = 128;
const INVALID_REQUEST_ERROR_CODE: i64 = -32600;

// Tool parameter schemas

/// Parameters for the memory_store tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MemoryStoreParams {
    /// The content to store in memory.
    pub content: String,
    /// Tags to categorize the memory (e.g., ["architecture", "decision"]).
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional project path to associate with this memory.
    pub project: Option<String>,
}

/// Parameters for the memory_query tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MemoryQueryParams {
    /// The query to search for in memory.
    pub query: String,
    /// Maximum number of results to return (default: 5).
    #[serde(default = "default_limit")]
    pub limit: usize,
    /// Optional project path to search within.
    pub project: Option<String>,
}

/// Parameters for the memory_list tool.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct MemoryListParams {
    /// Optional project path to list memories for.
    pub project: Option<String>,
    /// Filter by tags.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Maximum number of results to return (default: 10).
    #[serde(default = "default_list_limit")]
    pub limit: usize,
}

fn default_limit() -> usize {
    5
}

fn default_list_limit() -> usize {
    10
}

/// MCP Server for GraphRAG memory operations.
struct MemoryServer {
    outgoing_tx: mpsc::UnboundedSender<JSONRPCMessage>,
    memory_backend: Arc<GraphRAGClient>,
    initialized: bool,
}

impl MemoryServer {
    fn new(
        outgoing_tx: mpsc::UnboundedSender<JSONRPCMessage>,
        memory_backend: Arc<GraphRAGClient>,
    ) -> Self {
        Self {
            outgoing_tx,
            memory_backend,
            initialized: false,
        }
    }

    async fn process_message(&mut self, msg: JSONRPCMessage) {
        match msg {
            JSONRPCMessage::Request(request) => self.process_request(request).await,
            JSONRPCMessage::Response(response) => self.process_response(response),
            JSONRPCMessage::Notification(notification) => {
                self.process_notification(notification).await
            }
            JSONRPCMessage::Error(error) => self.process_error(error),
        }
    }

    async fn process_request(&mut self, request: JSONRPCRequest) {
        let request_id = request.id.clone();

        let client_request = match McpClientRequest::try_from(request) {
            Ok(r) => r,
            Err(e) => {
                warn!("Failed to convert request: {e}");
                return;
            }
        };

        match client_request {
            McpClientRequest::InitializeRequest(params) => {
                self.handle_initialize(request_id, params).await;
            }
            McpClientRequest::PingRequest(_) => {
                self.send_response(request_id, json!({})).await;
            }
            McpClientRequest::ListToolsRequest(_) => {
                self.handle_list_tools(request_id).await;
            }
            McpClientRequest::CallToolRequest(params) => {
                self.handle_call_tool(request_id, params).await;
            }
            _ => {
                debug!("Unhandled request type");
            }
        }
    }

    fn process_response(&mut self, response: JSONRPCResponse) {
        debug!("Received response: {:?}", response);
    }

    async fn process_notification(&mut self, notification: JSONRPCNotification) {
        let server_notification = match ServerNotification::try_from(notification) {
            Ok(n) => n,
            Err(e) => {
                warn!("Failed to convert notification: {e}");
                return;
            }
        };

        match server_notification {
            ServerNotification::CancelledNotification(params) => {
                debug!("Cancelled notification: {:?}", params);
            }
            _ => {
                debug!("Unhandled notification type");
            }
        }
    }

    fn process_error(&mut self, error: JSONRPCError) {
        error!("Received error: {:?}", error);
    }

    async fn handle_initialize(
        &mut self,
        id: RequestId,
        params: <mcp_types::InitializeRequest as ModelContextProtocolRequest>::Params,
    ) {
        if self.initialized {
            let error = JSONRPCErrorError {
                code: INVALID_REQUEST_ERROR_CODE,
                message: "initialize called more than once".to_string(),
                data: None,
            };
            self.send_error(id, error).await;
            return;
        }

        self.initialized = true;

        let result = InitializeResult {
            capabilities: ServerCapabilities {
                completions: None,
                experimental: None,
                logging: None,
                prompts: None,
                resources: None,
                tools: Some(ServerCapabilitiesTools {
                    list_changed: Some(true),
                }),
            },
            instructions: Some(
                "GraphRAG Memory Server provides long-term memory storage for coding context. \
                Use memory_store to save important decisions, patterns, and context. \
                Use memory_query to retrieve relevant past information. \
                Use memory_list to browse stored memories."
                    .to_string(),
            ),
            protocol_version: params.protocol_version,
            server_info: Implementation {
                name: "graphrag-memory-server".to_string(),
                version: env!("CARGO_PKG_VERSION").to_string(),
                title: Some("GraphRAG Memory Server".to_string()),
                user_agent: None,
            },
        };

        self.send_response(id, serde_json::to_value(result).unwrap())
            .await;
    }

    async fn handle_list_tools(&self, id: RequestId) {
        let tools = vec![
            create_memory_store_tool(),
            create_memory_query_tool(),
            create_memory_list_tool(),
        ];

        let result = ListToolsResult {
            tools,
            next_cursor: None,
        };

        self.send_response(id, serde_json::to_value(result).unwrap())
            .await;
    }

    async fn handle_call_tool(&self, id: RequestId, params: CallToolRequestParams) {
        let CallToolRequestParams { name, arguments } = params;

        let result = match name.as_str() {
            "memory_store" => self.handle_memory_store(arguments).await,
            "memory_query" => self.handle_memory_query(arguments).await,
            "memory_list" => self.handle_memory_list(arguments).await,
            _ => CallToolResult {
                content: vec![ContentBlock::TextContent(TextContent {
                    r#type: "text".to_string(),
                    text: format!("Unknown tool '{name}'"),
                    annotations: None,
                })],
                is_error: Some(true),
                structured_content: None,
            },
        };

        self.send_response(id, serde_json::to_value(result).unwrap())
            .await;
    }

    async fn handle_memory_store(&self, arguments: Option<serde_json::Value>) -> CallToolResult {
        let params: MemoryStoreParams = match arguments {
            Some(args) => match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return CallToolResult {
                        content: vec![ContentBlock::TextContent(TextContent {
                            r#type: "text".to_string(),
                            text: format!("Invalid parameters: {e}"),
                            annotations: None,
                        })],
                        is_error: Some(true),
                        structured_content: None,
                    };
                }
            },
            None => {
                return CallToolResult {
                    content: vec![ContentBlock::TextContent(TextContent {
                        r#type: "text".to_string(),
                        text: "Missing required parameters".to_string(),
                        annotations: None,
                    })],
                    is_error: Some(true),
                    structured_content: None,
                };
            }
        };

        let item = MemoryItem {
            content: params.content.clone(),
            tags: params.tags.clone(),
            metadata: None,
        };

        let project_path = params.project.as_ref().map(PathBuf::from);

        match self
            .memory_backend
            .index_item(item, project_path.as_deref())
            .await
        {
            Ok(()) => {
                info!(
                    "Stored memory with {} bytes, tags: {:?}",
                    params.content.len(),
                    params.tags
                );
                CallToolResult {
                    content: vec![ContentBlock::TextContent(TextContent {
                        r#type: "text".to_string(),
                        text: format!(
                            "Successfully stored memory ({} bytes, tags: {:?})",
                            params.content.len(),
                            params.tags
                        ),
                        annotations: None,
                    })],
                    is_error: Some(false),
                    structured_content: None,
                }
            }
            Err(e) => {
                error!("Failed to store memory: {e}");
                CallToolResult {
                    content: vec![ContentBlock::TextContent(TextContent {
                        r#type: "text".to_string(),
                        text: format!("Failed to store memory: {e}"),
                        annotations: None,
                    })],
                    is_error: Some(true),
                    structured_content: None,
                }
            }
        }
    }

    async fn handle_memory_query(&self, arguments: Option<serde_json::Value>) -> CallToolResult {
        let params: MemoryQueryParams = match arguments {
            Some(args) => match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return CallToolResult {
                        content: vec![ContentBlock::TextContent(TextContent {
                            r#type: "text".to_string(),
                            text: format!("Invalid parameters: {e}"),
                            annotations: None,
                        })],
                        is_error: Some(true),
                        structured_content: None,
                    };
                }
            },
            None => {
                return CallToolResult {
                    content: vec![ContentBlock::TextContent(TextContent {
                        r#type: "text".to_string(),
                        text: "Missing required parameters".to_string(),
                        annotations: None,
                    })],
                    is_error: Some(true),
                    structured_content: None,
                };
            }
        };

        let project_path = params.project.as_ref().map(PathBuf::from);

        match self
            .memory_backend
            .retrieve(&params.query, project_path.as_deref(), params.limit)
            .await
        {
            Ok(results) => {
                if results.is_empty() {
                    CallToolResult {
                        content: vec![ContentBlock::TextContent(TextContent {
                            r#type: "text".to_string(),
                            text: "No relevant memories found.".to_string(),
                            annotations: None,
                        })],
                        is_error: Some(false),
                        structured_content: None,
                    }
                } else {
                    let formatted = format_retrieved_contexts(&results);
                    CallToolResult {
                        content: vec![ContentBlock::TextContent(TextContent {
                            r#type: "text".to_string(),
                            text: formatted,
                            annotations: None,
                        })],
                        is_error: Some(false),
                        structured_content: None,
                    }
                }
            }
            Err(e) => {
                error!("Failed to query memory: {e}");
                CallToolResult {
                    content: vec![ContentBlock::TextContent(TextContent {
                        r#type: "text".to_string(),
                        text: format!("Failed to query memory: {e}"),
                        annotations: None,
                    })],
                    is_error: Some(true),
                    structured_content: None,
                }
            }
        }
    }

    async fn handle_memory_list(&self, arguments: Option<serde_json::Value>) -> CallToolResult {
        let params: MemoryListParams = match arguments {
            Some(args) => match serde_json::from_value(args) {
                Ok(p) => p,
                Err(e) => {
                    return CallToolResult {
                        content: vec![ContentBlock::TextContent(TextContent {
                            r#type: "text".to_string(),
                            text: format!("Invalid parameters: {e}"),
                            annotations: None,
                        })],
                        is_error: Some(true),
                        structured_content: None,
                    };
                }
            },
            None => MemoryListParams {
                project: None,
                tags: vec![],
                limit: default_list_limit(),
            },
        };

        let project_path = params.project.as_ref().map(PathBuf::from);
        let tags: Option<&[String]> = if params.tags.is_empty() {
            None
        } else {
            Some(&params.tags)
        };

        match self
            .memory_backend
            .list(project_path.as_deref(), tags, params.limit)
            .await
        {
            Ok(results) => {
                if results.is_empty() {
                    CallToolResult {
                        content: vec![ContentBlock::TextContent(TextContent {
                            r#type: "text".to_string(),
                            text: "No memories stored yet.".to_string(),
                            annotations: None,
                        })],
                        is_error: Some(false),
                        structured_content: None,
                    }
                } else {
                    let formatted = format_retrieved_contexts(&results);
                    CallToolResult {
                        content: vec![ContentBlock::TextContent(TextContent {
                            r#type: "text".to_string(),
                            text: formatted,
                            annotations: None,
                        })],
                        is_error: Some(false),
                        structured_content: None,
                    }
                }
            }
            Err(e) => {
                error!("Failed to list memories: {e}");
                CallToolResult {
                    content: vec![ContentBlock::TextContent(TextContent {
                        r#type: "text".to_string(),
                        text: format!("Failed to list memories: {e}"),
                        annotations: None,
                    })],
                    is_error: Some(true),
                    structured_content: None,
                }
            }
        }
    }

    async fn send_response(&self, id: RequestId, result: serde_json::Value) {
        let response = JSONRPCResponse {
            jsonrpc: "2.0".to_string(),
            id,
            result,
        };
        let _ = self.outgoing_tx.send(JSONRPCMessage::Response(response));
    }

    async fn send_error(&self, id: RequestId, error: JSONRPCErrorError) {
        let err = JSONRPCError {
            jsonrpc: "2.0".to_string(),
            id,
            error,
        };
        let _ = self.outgoing_tx.send(JSONRPCMessage::Error(err));
    }
}

fn create_memory_store_tool() -> Tool {
    Tool {
        name: "memory_store".to_string(),
        description: Some(
            "Store knowledge in long-term memory. Use this to save important decisions, \
            architectural patterns, error resolutions, and other valuable context \
            that should be remembered across sessions."
                .to_string(),
        ),
        input_schema: ToolInputSchema {
            r#type: "object".to_string(),
            properties: Some(json!({
                "content": {
                    "type": "string",
                    "description": "The content to store in memory"
                },
                "tags": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Tags to categorize the memory (e.g., 'architecture', 'decision', 'error_resolution')"
                },
                "project": {
                    "type": "string",
                    "description": "Optional project path to associate this memory with"
                }
            })),
            required: Some(vec!["content".to_string()]),
        },
        annotations: None,
        output_schema: None,
        title: None,
    }
}

fn create_memory_query_tool() -> Tool {
    Tool {
        name: "memory_query".to_string(),
        description: Some(
            "Query long-term memory for relevant past context. Use this to recall \
            previous decisions, patterns, or solutions from past coding sessions."
                .to_string(),
        ),
        input_schema: ToolInputSchema {
            r#type: "object".to_string(),
            properties: Some(json!({
                "query": {
                    "type": "string",
                    "description": "The query to search for in memory"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 5)"
                },
                "project": {
                    "type": "string",
                    "description": "Optional project path to search within"
                }
            })),
            required: Some(vec!["query".to_string()]),
        },
        annotations: None,
        output_schema: None,
        title: None,
    }
}

fn create_memory_list_tool() -> Tool {
    Tool {
        name: "memory_list".to_string(),
        description: Some(
            "List stored memories, optionally filtered by project or tags. \
            Use this to browse what has been stored in long-term memory."
                .to_string(),
        ),
        input_schema: ToolInputSchema {
            r#type: "object".to_string(),
            properties: Some(json!({
                "project": {
                    "type": "string",
                    "description": "Optional project path to list memories for"
                },
                "tags": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Filter by specific tags"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 10)"
                }
            })),
            required: None,
        },
        annotations: None,
        output_schema: None,
        title: None,
    }
}

fn format_retrieved_contexts(contexts: &[RetrievedContext]) -> String {
    let mut output = format!("Found {} memories:\n\n", contexts.len());

    for (i, ctx) in contexts.iter().enumerate() {
        output.push_str(&format!(
            "{}. [Score: {:.2}]\n",
            i + 1,
            ctx.score
        ));
        if let Some(ref project) = ctx.project {
            output.push_str(&format!("   Project: {}\n", project));
        }
        output.push_str(&format!("   Content: {}\n\n", ctx.content));
    }

    output
}

#[tokio::main]
async fn main() -> IoResult<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(EnvFilter::from_default_env())
        .init();

    info!("Starting GraphRAG Memory Server");

    // Initialize the memory backend
    let memory_backend = match GraphRAGClient::with_defaults() {
        Ok(client) => Arc::new(client),
        Err(e) => {
            error!("Failed to initialize GraphRAG client: {e}");
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("Failed to initialize GraphRAG: {e}"),
            ));
        }
    };

    // Set up channels
    let (incoming_tx, mut incoming_rx) = mpsc::channel::<JSONRPCMessage>(CHANNEL_CAPACITY);
    let (outgoing_tx, mut outgoing_rx) = mpsc::unbounded_channel::<JSONRPCMessage>();

    // Task: read from stdin
    let stdin_reader_handle = tokio::spawn(async move {
        let stdin = tokio::io::stdin();
        let reader = BufReader::new(stdin);
        let mut lines = reader.lines();

        while let Some(line) = lines.next_line().await.unwrap_or_default() {
            match serde_json::from_str::<JSONRPCMessage>(&line) {
                Ok(msg) => {
                    if incoming_tx.send(msg).await.is_err() {
                        break;
                    }
                }
                Err(e) => error!("Failed to deserialize message: {e}"),
            }
        }

        debug!("stdin reader finished (EOF)");
    });

    // Task: process incoming messages
    let processor_handle = tokio::spawn({
        let mut server = MemoryServer::new(outgoing_tx, memory_backend);
        async move {
            while let Some(msg) = incoming_rx.recv().await {
                server.process_message(msg).await;
            }
            info!("processor task exited");
        }
    });

    // Task: write to stdout
    let stdout_writer_handle = tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(msg) = outgoing_rx.recv().await {
            match serde_json::to_string(&msg) {
                Ok(json) => {
                    if let Err(e) = stdout.write_all(json.as_bytes()).await {
                        error!("Failed to write to stdout: {e}");
                        break;
                    }
                    if let Err(e) = stdout.write_all(b"\n").await {
                        error!("Failed to write newline: {e}");
                        break;
                    }
                }
                Err(e) => error!("Failed to serialize message: {e}"),
            }
        }
        info!("stdout writer exited");
    });

    // Wait for all tasks
    let _ = tokio::join!(stdin_reader_handle, processor_handle, stdout_writer_handle);

    Ok(())
}

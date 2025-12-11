# GraphRAG Memory Backend

The memory backend provides long-term memory storage for Codex, allowing agents to remember context across sessions using OpenAI embeddings for semantic search.

## How It Works

```
┌─────────────────────────────────────────────────────────────────┐
│                         Codex Agent                             │
└─────────────────┬───────────────────────────┬───────────────────┘
                  │                           │
                  ▼                           ▼
┌─────────────────────────┐   ┌───────────────────────────────────┐
│   Short-term Memory     │   │   Long-term Memory                │
│   (Context Window)      │   │   (GraphRAG - OpenAI Embeddings)  │
│   - Current session     │   │   - Cross-session recall          │
│   - Compaction as usual │   │   - Project knowledge             │
└─────────────────────────┘   │   - Code patterns                 │
                              │   - Past decisions                │
                              └───────────────────────────────────┘
```

### Automatic Features

1. **Indexing**: Tool outputs are automatically indexed to memory
2. **Retrieval**: Relevant past context is retrieved before each model turn
3. **Hybrid Storage**: Project-specific + global knowledge graphs

## Configuration

Add to `~/.codex/config.toml`:

```toml
[memory_backend]
enabled = true

# Optional settings (these are the defaults):
# storage_path = "~/.codex/memory/"
# project_specific = true
# index_tool_outputs = true
# max_retrieved_nodes = 5
# similarity_threshold = 0.5
# project_weight = 0.7
# embedding_model = "text-embedding-3-small"
```

## Prerequisites

1. **OpenAI API Key**: Set the `OPENAI_API_KEY` environment variable
   ```bash
   export OPENAI_API_KEY="your-key-here"
   ```

2. **Build with graphrag feature**: (for development)
   ```bash
   cargo build --features graphrag
   ```

## Storage Structure

```
~/.codex/memory/
├── global/
│   └── memories.json      # Cross-project knowledge
└── projects/
    ├── {project_hash_1}/
    │   └── memories.json  # Project-specific context
    └── {project_hash_2}/
        └── memories.json
```

## MCP Server (Optional)

For explicit memory control, run the graphrag-memory-server MCP:

```toml
[mcp_servers.graphrag-memory]
command = "graphrag-memory-server"
enabled = true
```

Available tools:
- `memory_store`: Save knowledge to long-term memory
- `memory_query`: Retrieve relevant past context
- `memory_list`: Browse stored memories

## Cost

OpenAI's `text-embedding-3-small` costs ~$0.02 per 1M tokens, making it very economical for memory operations.

## Troubleshooting

### Memory not being indexed
- Check that `enabled = true` in config
- Ensure `OPENAI_API_KEY` is set
- Check logs for initialization errors

### No results from retrieval
- Lower `similarity_threshold` (default: 0.5)
- Check that memories exist in `~/.codex/memory/`
- Verify project path matches

### High API costs
- Use `text-embedding-3-small` (default, cheapest)
- Reduce `index_tool_outputs` if indexing too much

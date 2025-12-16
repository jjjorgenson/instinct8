"""
Strategy Factory

Maps all 10 compression strategies (A-J) to a unified interface for comprehensive evaluation.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Type, Any

# Add strategies to path
_strategies_path = Path(__file__).parent.parent / "strategies"
if str(_strategies_path) not in sys.path:
    sys.path.insert(0, str(_strategies_path))

from strategies import (
    CompressionStrategy,
    StrategyA_CodexCheckpoint,
    StrategyB_Naive,
    StrategyC_AMemStyle,
    StrategyD_ProtectedCore,
    StrategyE_Hybrid,
    StrategyF_Keyframe,
    SelectiveSalienceStrategy,
    StrategyH_AMemProtectedCore,
    StrategyI_HMem,
    StrategyJ_GraphRAGRS,
)

# Import SFHM strategy (K)
try:
    from strategies.strategy_k_sfhm import StrategyK_SFHM
    SFHM_AVAILABLE = True
except ImportError:
    SFHM_AVAILABLE = False
    StrategyK_SFHM = None


# All available strategies with metadata
STRATEGY_REGISTRY: Dict[str, Dict[str, Any]] = {
    "a_codex": {
        "class": StrategyA_CodexCheckpoint,
        "name": "Strategy A: Codex Baseline",
        "description": "OpenAI Codex-style checkpoint compaction (unedited baseline)",
        "category": "baseline",
    },
    "b_naive": {
        "class": StrategyB_Naive,
        "name": "Strategy B: Naive Summarization",
        "description": "Simple summarization with NO goal/constraint protection (true baseline)",
        "category": "baseline",
    },
    "c_amem": {
        "class": StrategyC_AMemStyle,
        "name": "Strategy C: A-MEM",
        "description": "Agentic memory with hybrid retrieval (BM25 + semantic)",
        "category": "memory",
    },
    "d_protected_core": {
        "class": StrategyD_ProtectedCore,
        "name": "Strategy D: Protected Core",
        "description": "Explicit goal/constraint protection via ProtectedCore object",
        "category": "goal_protection",
    },
    "e_hybrid": {
        "class": StrategyE_Hybrid,
        "name": "Strategy E: Hybrid GraphRAG",
        "description": "Knowledge graph + vector embeddings hybrid retrieval",
        "category": "hybrid",
    },
    "f_keyframe": {
        "class": StrategyF_Keyframe,
        "name": "Strategy F: Keyframe",
        "description": "Periodic snapshots (keyframes) of goal state",
        "category": "goal_protection",
    },
    "g_selective_salience": {
        "class": SelectiveSalienceStrategy,
        "name": "Strategy G: Selective Salience",
        "description": "Agent-as-Judge salience extraction and compression",
        "category": "salience",
    },
    "h_amem_protected": {
        "class": StrategyH_AMemProtectedCore,
        "name": "Strategy H: A-MEM + Protected Core",
        "description": "Hybrid combining A-MEM memory with Protected Core goal protection",
        "category": "hybrid",
    },
    "i_hmem": {
        "class": StrategyI_HMem,
        "name": "Strategy I: H-MEM",
        "description": "Hierarchical Memory with 4-layer architecture and SQLite persistence",
        "category": "memory",
    },
    "j_graphrag_rs": {
        "class": StrategyJ_GraphRAGRS,
        "name": "Strategy J: GraphRAG-RS",
        "description": "Rust-based knowledge graph + vector embeddings hybrid retrieval",
        "category": "hybrid",
    },
    "k_sfhm": {
        "class": StrategyK_SFHM,
        "name": "Strategy K: SFHM",
        "description": "Salience-First Hierarchical Memory with 5-layer architecture and Agent-as-Judge",
        "category": "salience",
        "available": SFHM_AVAILABLE,
    },
}


def get_all_strategy_names() -> List[str]:
    """Get list of all available strategy names."""
    return list(STRATEGY_REGISTRY.keys())


def get_strategy_info(name: str) -> Dict[str, Any]:
    """Get metadata about a strategy."""
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {name}. Available: {get_all_strategy_names()}")
    return STRATEGY_REGISTRY[name]


def create_strategy(
    name: str,
    system_prompt: str = "",
    model: Optional[str] = None,
    backend: str = "auto",
    **kwargs
) -> CompressionStrategy:
    """
    Create a strategy instance by name.

    Args:
        name: Strategy identifier (e.g., "a_codex", "c_amem")
        system_prompt: System prompt for the strategy
        model: LLM model to use for summarization
        backend: LLM backend ("auto", "openai", "anthropic")
        **kwargs: Additional strategy-specific arguments

    Returns:
        Configured CompressionStrategy instance
    """
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy: {name}. Available: {get_all_strategy_names()}")

    strategy_class = STRATEGY_REGISTRY[name]["class"]

    # Build kwargs based on strategy type
    init_kwargs = {"system_prompt": system_prompt}

    # Strategy-specific configuration
    if name == "a_codex":
        if model:
            init_kwargs["model"] = model
        init_kwargs["backend"] = backend
        init_kwargs["use_goal_preservation"] = kwargs.get("use_goal_preservation", False)

    elif name == "b_naive":
        init_kwargs = {}
        if model:
            init_kwargs["model"] = model
        init_kwargs["backend"] = backend
        init_kwargs["max_summary_tokens"] = kwargs.get("max_summary_tokens", 1000)

    elif name == "c_amem":
        init_kwargs = {
            "model_name": kwargs.get("model_name", "all-MiniLM-L6-v2"),
            "retrieve_k": kwargs.get("retrieve_k", 10),
            "llm_backend": kwargs.get("llm_backend", "openai"),
            "llm_model": model or kwargs.get("llm_model", "gpt-4o-mini"),
        }

    elif name == "d_protected_core":
        if model:
            init_kwargs["model"] = model
        init_kwargs["backend"] = backend
        init_kwargs["keep_recent_turns"] = kwargs.get("keep_recent_turns", 3)

    elif name == "e_hybrid":
        init_kwargs = {
            "graph_weight": kwargs.get("graph_weight", 0.4),
            "vector_weight": kwargs.get("vector_weight", 0.6),
            "model_name": kwargs.get("model_name", "all-MiniLM-L6-v2"),
            "retrieve_k": kwargs.get("retrieve_k", 10),
        }

    elif name == "f_keyframe":
        if model:
            init_kwargs["model"] = model
        init_kwargs["backend"] = backend
        init_kwargs["keyframe_interval"] = kwargs.get("keyframe_interval", 10)

    elif name == "g_selective_salience":
        # SelectiveSalienceStrategy uses extraction_model and compression_model, not model
        init_kwargs = {
            "extraction_model": kwargs.get("extraction_model", "gpt-4o"),
            "compression_model": model or kwargs.get("compression_model", "gpt-4o-mini"),
            "similarity_threshold": kwargs.get("similarity_threshold", 0.85),
        }

    elif name == "h_amem_protected":
        if model:
            init_kwargs["model"] = model
        init_kwargs["backend"] = backend
        init_kwargs["retrieve_k"] = kwargs.get("retrieve_k", 10)

    elif name == "i_hmem":
        if model:
            init_kwargs["model"] = model
        init_kwargs["backend"] = backend
        init_kwargs["context_window"] = kwargs.get("context_window", 100000)
        init_kwargs["token_threshold_percent"] = kwargs.get("token_threshold_percent", 0.80)
        init_kwargs["decay_window_minutes"] = kwargs.get("decay_window_minutes", 30)

    elif name == "j_graphrag_rs":
        init_kwargs = {
            "graph_weight": kwargs.get("graph_weight", 0.4),
            "vector_weight": kwargs.get("vector_weight", 0.6),
            "model_name": kwargs.get("model_name", "all-MiniLM-L6-v2"),
            "retrieve_k": kwargs.get("retrieve_k", 10),
        }

    elif name == "k_sfhm":
        if not SFHM_AVAILABLE:
            raise RuntimeError(
                "SFHM strategy not available. Install either:\n"
                "  - Rust backend: cd sfhm-rs && maturin develop\n"
                "  - Python backend: pip install -e codex-memory-v2"
            )
        init_kwargs = {
            "context_window": kwargs.get("context_window", 128000),
            "extraction_model": kwargs.get("extraction_model", "gpt-4o"),
            "auto_compress": kwargs.get("auto_compress", False),
            "backend": kwargs.get("backend", "auto"),
        }

    return strategy_class(**init_kwargs)


def create_all_strategies(
    system_prompt: str = "",
    model: Optional[str] = None,
    backend: str = "auto",
) -> Dict[str, CompressionStrategy]:
    """
    Create instances of all available strategies.

    Args:
        system_prompt: System prompt for all strategies
        model: LLM model for summarization
        backend: LLM backend

    Returns:
        Dict mapping strategy name to instance
    """
    strategies = {}
    for name in get_all_strategy_names():
        try:
            strategies[name] = create_strategy(
                name=name,
                system_prompt=system_prompt,
                model=model,
                backend=backend,
            )
        except Exception as e:
            print(f"Warning: Failed to create strategy {name}: {e}")
    return strategies


def get_strategies_by_category(category: str) -> List[str]:
    """Get strategy names filtered by category."""
    return [
        name for name, info in STRATEGY_REGISTRY.items()
        if info["category"] == category
    ]


def list_strategies() -> str:
    """Return formatted string listing all strategies."""
    lines = ["Available Compression Strategies:", "=" * 50]
    for name, info in STRATEGY_REGISTRY.items():
        lines.append(f"\n{info['name']} ({name})")
        lines.append(f"  Category: {info['category']}")
        lines.append(f"  {info['description']}")
    return "\n".join(lines)


__all__ = [
    "STRATEGY_REGISTRY",
    "get_all_strategy_names",
    "get_strategy_info",
    "create_strategy",
    "create_all_strategies",
    "get_strategies_by_category",
    "list_strategies",
]

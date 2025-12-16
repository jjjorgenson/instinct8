# Context Compression Strategies
# This package contains implementations of different compression strategies
# for long-running LLM agents.

from .strategy_base import CompressionStrategy, Turn, ToolCall, ProbeResults
from .strategy_a_codex import StrategyA_CodexCheckpoint, create_codex_strategy
from .strategy_b_naive import StrategyB_Naive
from .strategy_c_amem import StrategyC_AMemStyle, create_amem_strategy
from .strategy_d_protected_core import StrategyD_ProtectedCore, create_protected_core_strategy
from .strategy_e_hybrid import StrategyE_Hybrid, create_hybrid_strategy
from .strategy_g_selective_salience import SelectiveSalienceStrategy
from .strategy_f_keyframe import StrategyF_Keyframe, create_keyframe_strategy
from .strategy_h_hybrid_amem_protected import StrategyH_AMemProtectedCore, create_amem_protected_strategy
from .strategy_i_hmem import StrategyI_HMem, create_hmem_strategy
from .strategy_j_graphrag_rs import StrategyJ_GraphRAGRS, create_graphrag_rs_strategy

__all__ = [
    # Base
    "CompressionStrategy",
    "Turn",
    "ToolCall",
    "ProbeResults",
    # Strategy A - Codex (Baseline)
    "StrategyA_CodexCheckpoint",
    "create_codex_strategy",
    # Strategy B - Naive Summarization (True Baseline)
    "StrategyB_Naive",
    # Strategy C - A-MEM
    "StrategyC_AMemStyle",
    "create_amem_strategy",
    # Strategy D - Protected Core + Goal Re-assertion (Novel)
    "StrategyD_ProtectedCore",
    "create_protected_core_strategy",
    # Strategy E - Hybrid GraphRAG
    "StrategyE_Hybrid",
    "create_hybrid_strategy",
    # Strategy F - Keyframe Compression
    "StrategyF_Keyframe",
    "create_keyframe_strategy",
    # Strategy G - Selective Salience Compression (Agent-as-Judge)
    "SelectiveSalienceStrategy",
    # Strategy H - A-MEM + Protected Core Hybrid
    "StrategyH_AMemProtectedCore",
    "create_amem_protected_strategy",
    # Strategy I - H-MEM (Hierarchical Memory)
    "StrategyI_HMem",
    "create_hmem_strategy",
    # Strategy J - GraphRAG-RS (Rust-based Knowledge Graph)
    "StrategyJ_GraphRAGRS",
    "create_graphrag_rs_strategy",
]


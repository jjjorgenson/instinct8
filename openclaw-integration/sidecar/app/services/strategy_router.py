from typing import Any, Optional
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import logging

import tiktoken

from app.services.strategy_f import StrategyF

logger = logging.getLogger(__name__)


class StrategyRouter:
    def __init__(
        self,
        strategy_f: StrategyF,
        strategy_h: Optional[Any] = None,
        strategy_h_timeout: float = 15.0
    ):
        """
        Initialize StrategyRouter with both Strategy F (fallback) and Strategy H (primary).
        
        Args:
            strategy_f: Strategy F (Protected Core) implementation
            strategy_h: Strategy H (Selective Salience) implementation (optional)
            strategy_h_timeout: Timeout for Strategy H in seconds (default: 15.0)
        """
        self.strategy_f = strategy_f
        self.strategy_h = strategy_h
        self.strategy_h_timeout = strategy_h_timeout
        self.encoding = tiktoken.encoding_for_model("gpt-4")
        
        logger.info(
            f"StrategyRouter initialized with Strategy F and Strategy H "
            f"(timeout={strategy_h_timeout}s)"
        )

    def compress(
        self,
        context: list[dict[str, Any]],
        goal: str,
        constraints: list[str],
        strategy_name: str = "selective-salience",
        request_id: str = "unknown",
        keep_recent_turns: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Route compression to appropriate strategy with automatic fallback.
        
        Args:
            context: List of message dicts
            goal: Original goal statement
            constraints: List of hard constraints
            strategy_name: "selective-salience" (Strategy H) or "protected-core" (Strategy F)
            request_id: Request ID for logging
            keep_recent_turns: Number of recent turns to preserve (optional override)
            
        Returns:
            Dict with compressed_context, tokens, ratio, strategy_used, fallback info
        """
        if strategy_name == "selective-salience":
            # Try Strategy H with timeout, fallback to Strategy F on failure
            if self.strategy_h is None:
                logger.warning(
                    "Strategy H requested but not available, falling back to Strategy F",
                    extra={"request_id": request_id}
                )
                return self._compress_with_strategy_f(
                    context, goal, constraints, request_id, keep_recent_turns,
                    fallback_reason="strategy_h_unavailable"
                )
            
            try:
                # Execute Strategy H with timeout
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        self._compress_with_strategy_h,
                        context, goal, constraints, request_id, keep_recent_turns
                    )
                    result = future.result(timeout=self.strategy_h_timeout)
                    return result
            
            except FuturesTimeoutError:
                logger.warning(
                    f"Strategy H timeout ({self.strategy_h_timeout}s), falling back to Strategy F",
                    extra={"request_id": request_id}
                )
                return self._compress_with_strategy_f(
                    context, goal, constraints, request_id, keep_recent_turns,
                    fallback_reason="timeout"
                )
            
            except Exception as e:
                logger.error(
                    f"Strategy H error: {e}, falling back to Strategy F",
                    extra={"request_id": request_id},
                    exc_info=True
                )
                return self._compress_with_strategy_f(
                    context, goal, constraints, request_id, keep_recent_turns,
                    fallback_reason=f"error: {type(e).__name__}"
                )
        
        elif strategy_name == "protected-core":
            # Direct Strategy F execution (no fallback chain)
            return self._compress_with_strategy_f(
                context, goal, constraints, request_id, keep_recent_turns
            )
        
        else:
            raise ValueError(f"Unsupported strategy: {strategy_name}")
    
    def _compress_with_strategy_h(
        self,
        context: list[dict[str, Any]],
        goal: str,
        constraints: list[str],
        request_id: str,
        keep_recent_turns: Optional[int]
    ) -> dict[str, Any]:
        """Execute Strategy H compression."""
        if keep_recent_turns is not None:
            self.strategy_h.keep_recent_turns = keep_recent_turns
        
        self.strategy_h.initialize(goal, constraints)
        
        original_tokens = self._count_tokens(context)
        result = self.strategy_h.compress(context, request_id=request_id)
        
        # Strategy H now returns dict with compressed_context and metadata
        compressed_context = result["compressed_context"]
        metadata = result.get("metadata", {})
        
        compressed_tokens = self._count_tokens(compressed_context)
        
        compression_ratio = (
            compressed_tokens / original_tokens if original_tokens > 0 else 1.0
        )
        
        model = getattr(
            getattr(self.strategy_h, "summarizer", None),
            "compression_model",
            "unknown",
        )
        
        return {
            "compressed_context": compressed_context,
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "compression_ratio": compression_ratio,
            "strategy_used": "selective-salience",
            "model": model,
            "fallback_triggered": False,
            "fallback_reason": None,
            "metadata": metadata,
        }
    
    def _compress_with_strategy_f(
        self,
        context: list[dict[str, Any]],
        goal: str,
        constraints: list[str],
        request_id: str,
        keep_recent_turns: Optional[int],
        fallback_reason: Optional[str] = None
    ) -> dict[str, Any]:
        """Execute Strategy F compression (may be fallback or direct)."""
        if keep_recent_turns is not None:
            self.strategy_f.keep_recent_turns = keep_recent_turns

        self.strategy_f.initialize(goal, constraints)

        original_tokens = self._count_tokens(context)
        compressed_context = self.strategy_f.compress(context, request_id=request_id)
        compressed_tokens = self._count_tokens(compressed_context)

        compression_ratio = (
            compressed_tokens / original_tokens if original_tokens > 0 else 1.0
        )

        model = getattr(
            getattr(self.strategy_f, "summarizer", None),
            "compression_model",
            "unknown",
        )

        return {
            "compressed_context": compressed_context,
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "compression_ratio": compression_ratio,
            "strategy_used": "protected-core",
            "model": model,
            "fallback_triggered": fallback_reason is not None,
            "fallback_reason": fallback_reason,
        }

    def _count_tokens(self, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            total += len(self.encoding.encode(str(message.get("content", ""))))
        return total

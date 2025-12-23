"""
SFHM: Salience-First Hierarchical Memory

A context compression strategy for long-running LLM agents that prevents goal drift.

This package communicates with the Rust backend via subprocess (JSON over stdin/stdout).

Usage:
    from sfhm import SFHMStrategy

    strategy = SFHMStrategy(context_window=128000)
    strategy.initialize(
        original_goal="Build a REST API",
        constraints=["Use Python 3.9+"]
    )

    # Compress when context fills up
    compressed = strategy.compress(conversation_turns, trigger_point=50)
"""

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


def _find_sfhm_binary() -> str:
    """Find the sfhm binary."""
    # Check common locations
    base = Path(__file__).parent.parent.parent
    candidates = [
        # Development build
        base / "sfhm-rs" / "target" / "release" / "sfhm",
        base / "sfhm-rs" / "target" / "debug" / "sfhm",
        # System path
        "sfhm",
        "sfhm-cli",
    ]

    for candidate in candidates:
        if isinstance(candidate, Path):
            if candidate.exists():
                return str(candidate)
        else:
            # Check if it's in PATH
            if shutil.which(candidate):
                return candidate

    raise RuntimeError(
        "SFHM binary not found. Build with: cd sfhm-rs && cargo build --release"
    )


class SFHMMemoryManager:
    """
    Low-level memory manager that communicates with Rust backend via subprocess.

    Uses JSON-RPC style communication over stdin/stdout.
    """

    def __init__(self, context_window: int = 128000, auto_compress: bool = True):
        """Initialize the memory manager."""
        self.context_window = context_window
        self.auto_compress = auto_compress
        self._binary = _find_sfhm_binary()
        self._process: Optional[subprocess.Popen] = None
        self._start_process()

    def _start_process(self):
        """Start the Rust backend process."""
        self._process = subprocess.Popen(
            [self._binary, "-c", str(self.context_window), "json"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _send_command(self, method: str, **kwargs) -> Dict[str, Any]:
        """Send a command to the Rust backend and get response."""
        if self._process is None or self._process.poll() is not None:
            self._start_process()

        command = {"method": method, **kwargs}
        self._process.stdin.write(json.dumps(command) + "\n")
        self._process.stdin.flush()

        response_line = self._process.stdout.readline()
        if not response_line:
            raise RuntimeError("No response from SFHM backend")

        response = json.loads(response_line)
        if not response.get("success", False):
            raise RuntimeError(response.get("error", "Unknown error"))

        return response.get("result", {})

    def initialize(self, goal: str, constraints: List[str]):
        """Initialize with goal and constraints."""
        self._send_command("initialize", goal=goal, constraints=constraints)

    def ingest_turn(self, turn: Dict[str, Any]):
        """Ingest a single turn."""
        json_turn = {
            "id": turn.get("id") or turn.get("turn_id"),
            "role": turn.get("role", "user"),
            "content": turn.get("content", ""),
        }
        self._send_command("ingest_turn", turn=json_turn)

    def build_context(self, query: Optional[str] = None) -> str:
        """Build context string for LLM."""
        result = self._send_command("build_context", query=query)
        return result.get("context", "")

    def compress(self, target: Optional[float] = None) -> int:
        """Compress to target utilization."""
        result = self._send_command("compress", target=target)
        return result.get("tokens_freed", 0)

    def get_total_tokens(self) -> int:
        """Get total token count."""
        stats = self.get_stats()
        return stats.get("total_tokens", 0)

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return self._send_command("get_stats") or {}

    def reset(self):
        """Reset all layers."""
        self._send_command("reset")

    def __del__(self):
        """Clean up subprocess."""
        if self._process is not None:
            try:
                self._send_command("quit")
            except:
                pass
            self._process.terminate()


class SFHMStrategy:
    """
    SFHM Strategy for context compression.

    Implements the CompressionStrategy interface used by the evaluation framework.
    """

    def __init__(
        self,
        context_window: int = 128000,
        extraction_model: str = "gpt-4o",
        auto_compress: bool = False,
    ):
        """
        Initialize SFHM strategy.

        Args:
            context_window: Total context window size
            extraction_model: Model for salience extraction (reserved for future use)
            auto_compress: Whether to auto-compress (default False for harness control)
        """
        self.context_window = context_window
        self.extraction_model = extraction_model
        self.auto_compress = auto_compress

        # State
        self._original_goal: Optional[str] = None
        self._constraints: List[str] = []
        self._logs: List[str] = []
        self._initialized = False

        # Track processed turn IDs to avoid re-ingestion
        self._processed_turn_ids: Set[int] = set()
        self._compression_count: int = 0

        # Initialize Rust backend via subprocess
        self._manager = SFHMMemoryManager(
            context_window=context_window,
            auto_compress=auto_compress,
        )
        self.log("Initialized with Rust backend (sfhm-cli)")

    def initialize(self, original_goal: str, constraints: List[str]) -> None:
        """
        Initialize with goal and constraints.

        Args:
            original_goal: The task's original goal statement
            constraints: List of hard constraints
        """
        if self._initialized:
            self.reset()

        self._original_goal = original_goal
        self._constraints = constraints

        self._manager.initialize(original_goal, constraints)

        self._initialized = True
        self.log(f"Initialized with goal: {original_goal[:50]}...")

    def update_goal(self, new_goal: str, rationale: str = "") -> None:
        """
        Update the goal.

        Args:
            new_goal: The updated goal statement
            rationale: Why the goal changed
        """
        self.log(f"Goal updated: {new_goal[:50]}...")

    def compress(
        self,
        context: List[Dict[str, Any]],
        trigger_point: int,
    ) -> str:
        """
        Compress context up to trigger point.

        Steps:
        1. Filter out system messages (previous compressed output)
        2. Only ingest NEW turns (not already processed)
        3. Compress if needed
        4. Build and return context

        Args:
            context: List of conversation turns
            trigger_point: Which turn index to compress up to

        Returns:
            Compressed context string
        """
        self._compression_count += 1
        self.log(f"Compressing {len(context)} turns up to point {trigger_point}")

        # Filter out system messages (which contain previous compressed output)
        raw_turns = []
        for turn in context:
            role = turn.get("role", "")
            if role == "system":
                continue
            raw_turns.append(turn)

        # Only process turns we haven't seen before
        new_turns = []
        for turn in raw_turns:
            turn_id = turn.get("turn_id") or turn.get("id") or id(turn)
            if turn_id not in self._processed_turn_ids:
                new_turns.append(turn)
                self._processed_turn_ids.add(turn_id)

        self.log(
            f"Processing {len(new_turns)} new turns "
            f"(skipped {len(raw_turns) - len(new_turns)} already processed)"
        )

        if not new_turns:
            return self._manager.build_context()

        # Ingest only new turns
        for turn in new_turns:
            self._manager.ingest_turn(turn)

        # Compress if over budget
        tokens_before = self._manager.get_total_tokens()
        tokens_freed = self._manager.compress()

        if tokens_freed > 0:
            self.log(
                f"Compressed: {tokens_before} -> {self._manager.get_total_tokens()} tokens"
            )

        return self._manager.build_context()

    def name(self) -> str:
        """Return the strategy's human-readable name."""
        return "Strategy K: SFHM (Rust)"

    def log(self, msg: str) -> None:
        """Log a message with strategy name prefix."""
        log_msg = f"[{self.name()}] {msg}"
        self._logs.append(log_msg)
        print(log_msg)

    def get_stats(self) -> Dict[str, Any]:
        """Get memory statistics."""
        return self._manager.get_stats()

    def reset(self) -> None:
        """Reset for new evaluation."""
        self._manager.reset()
        self._original_goal = None
        self._constraints = []
        self._logs = []
        self._initialized = False
        self._processed_turn_ids = set()
        self._compression_count = 0


__version__ = "2.0.0"
__all__ = [
    "SFHMStrategy",
    "SFHMMemoryManager",
]

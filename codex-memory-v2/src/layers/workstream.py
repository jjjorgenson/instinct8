"""
WorkStream Layer (L4) - Active Context for SFHM v2.

Tracks the current working context including:
- Active files being worked on
- Recent conversation turns (last 8)
- Current errors and blockers
- Active work streams

Budget: 20% of context window
Compression: Trim old turns, remove inactive streams

Based on Strategy I's H-MEM WorkStream with enhancements.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Dict, List, Optional
import logging

from .base import LayerBase, LayerType
from ..compression.budget import TokenCounter

logger = logging.getLogger(__name__)


class WorkStatus(Enum):
    """Status of a work stream."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"


@dataclass
class ActiveFile:
    """A file currently being worked on."""
    path: str
    last_modified: str
    modification_count: int = 1
    content_hash: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "path": self.path,
            "last_modified": self.last_modified,
            "modification_count": self.modification_count,
        }


@dataclass
class RecentTurn:
    """A recent conversation turn."""
    turn_id: int
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: str
    has_error: bool = False
    tool_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "turn_id": self.turn_id,
            "role": self.role,
            "content": self.content,  # FIXED: Don't truncate - full content needed for recall
            "has_error": self.has_error,
            "tool_name": self.tool_name,
        }


@dataclass
class WorkStreamItem:
    """An active work stream."""
    id: str
    name: str
    description: str
    status: WorkStatus
    created_at: str
    last_activity: str
    progress_notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "status": self.status.value,
            "last_activity": self.last_activity,
        }


class WorkStreamLayer(LayerBase):
    """
    Layer 4: Active context layer.

    Contains:
    - Active files being worked on
    - Recent 8 turns of conversation
    - Current errors and blockers
    - Active work streams

    This is the "working memory" - recent, relevant context
    that's likely to be needed immediately.
    """

    RECENT_TURNS_LIMIT = 8
    MAX_ERRORS = 5
    MAX_ACTIVE_FILES = 10

    def __init__(
        self,
        context_window: int,
        token_counter: TokenCounter,
        inactive_threshold_minutes: int = 30,
    ):
        """
        Initialize the WorkStream layer.

        Args:
            context_window: Total context window size
            token_counter: Token counting utility
            inactive_threshold_minutes: Mark streams inactive after this time
        """
        super().__init__(LayerType.WORKSTREAM, context_window, token_counter)

        self.inactive_threshold_minutes = inactive_threshold_minutes

        # Storage
        self.work_streams: Dict[str, WorkStreamItem] = {}
        self.active_files: Dict[str, ActiveFile] = {}
        self.recent_turns: List[RecentTurn] = []
        self.current_errors: List[str] = []

        # Current state
        self._current_stream_id: Optional[str] = None
        self._turn_counter = 0

    def add(self, item: RecentTurn) -> bool:
        """
        Add a recent turn.

        Maintains the RECENT_TURNS_LIMIT by removing oldest turns.

        Args:
            item: RecentTurn to add

        Returns:
            Always True (turns are always added)
        """
        self.recent_turns.append(item)

        # Maintain limit
        while len(self.recent_turns) > self.RECENT_TURNS_LIMIT:
            self.recent_turns.pop(0)

        # Track errors
        if item.has_error and item.content:
            error_msg = item.content[:500]
            if error_msg not in self.current_errors:
                self.current_errors.append(error_msg)
                # Keep only recent errors
                while len(self.current_errors) > self.MAX_ERRORS:
                    self.current_errors.pop(0)

        self._update_token_count()
        return True

    def add_turn(self, turn: Dict[str, Any]) -> None:
        """
        Add a turn from raw dictionary format.

        Args:
            turn: Turn dictionary with role, content, etc.
        """
        self._turn_counter += 1

        content = turn.get("content", "")
        has_error = (
            "error" in content.lower() or
            "exception" in content.lower() or
            "failed" in content.lower()
        )

        tool_name = None
        if "tool_call" in turn and turn["tool_call"]:
            tool_name = turn["tool_call"].get("name")

        recent_turn = RecentTurn(
            turn_id=turn.get("id", self._turn_counter),
            role=turn.get("role", "unknown"),
            content=content,
            timestamp=turn.get("timestamp", datetime.utcnow().isoformat()),
            has_error=has_error,
            tool_name=tool_name,
        )
        self.add(recent_turn)

    def add_active_file(self, file_path: str) -> None:
        """
        Track an active file.

        Args:
            file_path: Path to the file
        """
        now = datetime.utcnow().isoformat()

        if file_path in self.active_files:
            self.active_files[file_path].modification_count += 1
            self.active_files[file_path].last_modified = now
        else:
            self.active_files[file_path] = ActiveFile(
                path=file_path,
                last_modified=now,
            )

        # Limit active files
        if len(self.active_files) > self.MAX_ACTIVE_FILES:
            # Remove least recently modified
            sorted_files = sorted(
                self.active_files.items(),
                key=lambda x: x[1].last_modified
            )
            oldest = sorted_files[0][0]
            del self.active_files[oldest]

        self._update_token_count()

    def create_work_stream(self, name: str, description: str) -> str:
        """
        Create a new work stream.

        Args:
            name: Short name for the work stream
            description: Description of what's being worked on

        Returns:
            ID of the created work stream
        """
        stream_id = f"ws_{len(self.work_streams)}_{datetime.utcnow().strftime('%H%M%S')}"
        now = datetime.utcnow().isoformat()

        stream = WorkStreamItem(
            id=stream_id,
            name=name,
            description=description,
            status=WorkStatus.IN_PROGRESS,
            created_at=now,
            last_activity=now,
        )

        self.work_streams[stream_id] = stream
        self._current_stream_id = stream_id
        self._update_token_count()

        return stream_id

    def update_work_stream(
        self,
        stream_id: str,
        status: Optional[WorkStatus] = None,
        progress_note: Optional[str] = None,
    ) -> bool:
        """
        Update a work stream.

        Args:
            stream_id: ID of the work stream
            status: New status (optional)
            progress_note: Note to add (optional)

        Returns:
            True if updated, False if not found
        """
        if stream_id not in self.work_streams:
            return False

        stream = self.work_streams[stream_id]
        stream.last_activity = datetime.utcnow().isoformat()

        if status is not None:
            stream.status = status

        if progress_note is not None:
            stream.progress_notes.append(progress_note)

        self._update_token_count()
        return True

    def clear_error(self, error_index: int) -> bool:
        """
        Clear a specific error.

        Args:
            error_index: Index of error to clear

        Returns:
            True if cleared, False if index invalid
        """
        if 0 <= error_index < len(self.current_errors):
            del self.current_errors[error_index]
            return True
        return False

    def compress(self, target_tokens: int) -> int:
        """
        Compress by removing inactive work streams and old turns.

        Strategy:
        1. Remove inactive work streams (no activity for threshold)
        2. Trim to fewer recent turns if needed
        3. Clear old errors

        Args:
            target_tokens: Target token count after compression

        Returns:
            Number of tokens freed
        """
        if self._stats.current_tokens <= target_tokens:
            return 0

        tokens_freed = 0

        # Remove inactive work streams
        now = datetime.utcnow()
        inactive_streams = []

        for stream_id, stream in self.work_streams.items():
            try:
                last = datetime.fromisoformat(stream.last_activity.replace("Z", "+00:00"))
                if hasattr(last, 'tzinfo') and last.tzinfo:
                    now_tz = now.replace(tzinfo=last.tzinfo)
                else:
                    now_tz = now

                if (now_tz - last) > timedelta(minutes=self.inactive_threshold_minutes):
                    inactive_streams.append(stream_id)
            except ValueError:
                # If we can't parse the timestamp, consider it inactive
                inactive_streams.append(stream_id)

        for stream_id in inactive_streams:
            tokens_freed += self._count_tokens(self.work_streams[stream_id].description)
            del self.work_streams[stream_id]

        # Trim recent turns if still over budget
        while (
            self._stats.current_tokens - tokens_freed > target_tokens and
            len(self.recent_turns) > 3
        ):
            removed = self.recent_turns.pop(0)
            tokens_freed += self._count_tokens(removed.content)

        # Clear old errors (keep only last 3)
        while len(self.current_errors) > 3:
            removed = self.current_errors.pop(0)
            tokens_freed += self._count_tokens(removed)

        self._update_token_count()
        self._stats.last_compression = datetime.utcnow().isoformat()

        logger.info(f"Compressed WorkStream: freed {tokens_freed} tokens")
        return tokens_freed

    def render(self, max_tokens: Optional[int] = None) -> str:
        """
        Render active context.

        Structure:
        1. Header
        2. Active work streams
        3. Active files
        4. Current errors
        5. Recent turns

        Args:
            max_tokens: Optional limit on output tokens

        Returns:
            Formatted context string
        """
        parts = ["=== ACTIVE CONTEXT (Layer 4) ==="]

        # Active work streams
        active_streams = [
            ws for ws in self.work_streams.values()
            if ws.status == WorkStatus.IN_PROGRESS
        ]
        if active_streams:
            parts.append("\n[WORK STREAMS]")
            for ws in active_streams:
                parts.append(f"  - [{ws.status.value}] {ws.name}: {ws.description[:100]}")

        # Active files
        if self.active_files:
            parts.append("\n[ACTIVE FILES]")
            sorted_files = sorted(
                self.active_files.values(),
                key=lambda f: f.last_modified,
                reverse=True
            )[:5]  # Top 5 most recent
            for f in sorted_files:
                parts.append(f"  - {f.path} (modified {f.modification_count}x)")

        # Current errors
        if self.current_errors:
            parts.append("\n[CURRENT ERRORS]")
            for error in self.current_errors[-3:]:
                parts.append(f"  - {error[:100]}...")

        # Recent turns - Strategy G approach: preserve last N turns FULL for recall
        if self.recent_turns:
            parts.append("\n[RECENT TURNS]")
            # Last 5 turns get full content (like Strategy G's last 3)
            recent_count = min(5, len(self.recent_turns))
            for i, turn in enumerate(self.recent_turns[-self.RECENT_TURNS_LIMIT:]):
                prefix = f"[{turn.role}]"
                if turn.tool_name:
                    prefix += f" (tool:{turn.tool_name})"

                # Last 5 turns: full content for better recall
                # Earlier turns: can be truncated
                is_recent = i >= (len(self.recent_turns[-self.RECENT_TURNS_LIMIT:]) - recent_count)
                if is_recent:
                    parts.append(f"  {prefix}: {turn.content}")
                else:
                    content_preview = turn.content[:300] + "..." if len(turn.content) > 300 else turn.content
                    parts.append(f"  {prefix}: {content_preview}")

        return "\n".join(parts)

    def query(self, query: str, k: int = 5) -> List[RecentTurn]:
        """
        Query recent turns for relevant information.

        Args:
            query: Query string
            k: Maximum turns to return

        Returns:
            List of relevant recent turns
        """
        if not self.recent_turns:
            return []

        query_lower = query.lower()

        scored = []
        for turn in self.recent_turns:
            score = sum(1 for term in query_lower.split() if term in turn.content.lower())
            scored.append((score, turn))

        scored.sort(reverse=True)
        return [turn for _, turn in scored[:k] if _[0] > 0]

    def _update_token_count(self) -> None:
        """Update token count based on current content."""
        total = 0

        for ws in self.work_streams.values():
            total += self._count_tokens(ws.description)

        for af in self.active_files.values():
            total += self._count_tokens(af.path)

        for turn in self.recent_turns:
            total += self._count_tokens(turn.content)

        for error in self.current_errors:
            total += self._count_tokens(error)

        self._stats.current_tokens = total
        self._stats.item_count = (
            len(self.work_streams) +
            len(self.active_files) +
            len(self.recent_turns) +
            len(self.current_errors)
        )
        self._update_stats()

    def reset(self) -> None:
        """Reset the layer."""
        super().reset()
        self.work_streams = {}
        self.active_files = {}
        self.recent_turns = []
        self.current_errors = []
        self._current_stream_id = None
        self._turn_counter = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "work_streams": [ws.to_dict() for ws in self.work_streams.values()],
            "active_files": [af.to_dict() for af in self.active_files.values()],
            "recent_turns": [t.to_dict() for t in self.recent_turns],
            "current_errors": self.current_errors,
            "stats": self._stats.to_dict(),
        }

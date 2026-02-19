from enum import Enum
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class Turn(BaseModel):
    role: Role
    content: str


class CompressionRequest(BaseModel):
    context: list[Turn]
    goal: str
    constraints: list[str] = Field(default_factory=list)
    strategy: Literal["selective-salience", "protected-core"] = "selective-salience"
    keep_recent_turns: int = Field(default=5, ge=1)


class CompressionResponse(BaseModel):
    compressed_context: list[Turn]
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    latency_ms: int
    strategy: str
    model: str
    metadata: Optional[Dict[str, Any]] = None

"""
Simple Memory Store for GraphRAG Strategy

A lightweight in-memory vector store using OpenAI embeddings.
This mirrors the Rust GraphRAG implementation for evaluation purposes.
"""

import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional
import math

from openai import OpenAI


@dataclass
class MemoryItem:
    """A single item stored in memory."""
    content: str
    tags: List[str]
    embedding: Optional[List[float]] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    metadata: Optional[Dict] = None


class SimpleMemoryStore:
    """
    Lightweight vector store for evaluation.

    Uses OpenAI embeddings + cosine similarity for semantic search.
    Mirrors the Rust GraphRAGClient implementation.
    """

    def __init__(self, model: str = "text-embedding-3-small"):
        """
        Initialize the memory store.

        Args:
            model: OpenAI embedding model to use
        """
        api_key = os.environ.get("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key) if api_key else None
        self.model = model
        self.items: List[MemoryItem] = []
        self._embedding_cache: Dict[str, List[float]] = {}

    def store(self, content: str, tags: List[str], metadata: Optional[Dict] = None) -> None:
        """
        Store content in memory with tags.

        Args:
            content: The text content to store
            tags: Tags for categorization (e.g., ["goal", "critical"])
            metadata: Optional metadata dictionary
        """
        embedding = self._get_embedding(content)
        item = MemoryItem(
            content=content,
            tags=tags,
            embedding=embedding,
            metadata=metadata,
        )
        self.items.append(item)

    def retrieve(self, query: str, limit: int = 5, tags: Optional[List[str]] = None) -> List[MemoryItem]:
        """
        Retrieve relevant memories for a query.

        Args:
            query: The search query
            limit: Maximum number of results
            tags: Optional tag filter (items must have at least one matching tag)

        Returns:
            List of MemoryItems sorted by relevance
        """
        if not self.items:
            return []

        # Filter by tags if specified
        candidates = self.items
        if tags:
            candidates = [item for item in self.items
                         if any(tag in item.tags for tag in tags)]

        if not candidates:
            return []

        # Get query embedding
        query_embedding = self._get_embedding(query)

        # Score all candidates
        scored = []
        for item in candidates:
            if item.embedding and query_embedding:
                score = self._cosine_similarity(query_embedding, item.embedding)
            else:
                # Fallback to keyword matching
                score = self._keyword_similarity(query, item.content)
            scored.append((score, item))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        return [item for _, item in scored[:limit]]

    def retrieve_by_tags(self, tags: List[str], limit: int = 10) -> List[MemoryItem]:
        """
        Retrieve memories that have any of the specified tags.

        Args:
            tags: Tags to filter by
            limit: Maximum number of results

        Returns:
            List of matching MemoryItems
        """
        matching = [item for item in self.items
                   if any(tag in item.tags for tag in tags)]
        return matching[:limit]

    def clear(self) -> None:
        """Clear all stored memories."""
        self.items = []
        self._embedding_cache = {}

    def _get_embedding(self, text: str) -> Optional[List[float]]:
        """
        Get embedding for text using OpenAI API.

        Uses caching to avoid redundant API calls.
        """
        if not self.client:
            return None

        # Check cache
        cache_key = text[:500]  # Truncate for cache key
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=text[:8000]  # Truncate to model limit
            )
            embedding = response.data[0].embedding
            self._embedding_cache[cache_key] = embedding
            return embedding
        except Exception as e:
            print(f"[memory] Failed to get embedding: {e}")
            return None

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return dot_product / (norm1 * norm2)

    def _keyword_similarity(self, query: str, content: str) -> float:
        """
        Fallback keyword-based similarity.

        Used when embeddings are not available.
        """
        query_words = set(query.lower().split())
        content_words = set(content.lower().split())

        if not query_words:
            return 0.0

        overlap = len(query_words & content_words)
        return overlap / len(query_words)

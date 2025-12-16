"""
CodeGraph Layer (L3) - Structured Code Knowledge for SFHM v2.

Maintains a knowledge graph of code entities and their relationships,
extracted from conversation context using regex patterns.

Budget: 15% of context window
Compression: Remove least-accessed entities

Based on Strategy J's CodingKnowledgeGraph approach.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set
import re
import logging

from .base import LayerBase, LayerType
from ..compression.budget import TokenCounter

logger = logging.getLogger(__name__)


@dataclass
class CodeEntity:
    """
    A code entity (file, function, class, module, variable).

    Represents a single code artifact extracted from conversation.
    """
    id: str
    entity_type: str  # "file", "function", "class", "module", "variable"
    name: str
    content: Optional[str] = None
    file_path: Optional[str] = None
    line_number: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    access_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "entity_type": self.entity_type,
            "name": self.name,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "access_count": self.access_count,
        }


@dataclass
class CodeRelation:
    """
    A relationship between code entities.

    Represents connections like imports, calls, inheritance, etc.
    """
    source_id: str
    target_id: str
    relation_type: str  # "imports", "calls", "inherits", "contains", "modifies"
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "source_id": self.source_id,
            "target_id": self.target_id,
            "relation_type": self.relation_type,
            "weight": self.weight,
        }


class CodeGraphLayer(LayerBase):
    """
    Layer 3: Structured code knowledge graph.

    Maintains a graph of:
    - Files and their contents
    - Functions and their calls
    - Classes and inheritance
    - Imports and dependencies

    Entities are extracted from conversation context using regex patterns.
    The graph supports:
    - Entity extraction from text
    - Relationship inference
    - Relevance-based retrieval
    - Access-based compression
    """

    # Regex patterns for entity extraction
    FILE_PATTERNS = [
        r'(?:file|path)[:\s]+["\']?([^\s"\']+\.[a-z]+)["\']?',
        r'([a-zA-Z_][a-zA-Z0-9_/]*\.(?:py|js|ts|tsx|rs|go|java|cpp|c|h|hpp|rb|php))',
    ]

    FUNCTION_PATTERNS = [
        r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
        r'function\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
        r'fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*[<(]',
        r'func\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',
    ]

    CLASS_PATTERNS = [
        r'class\s+([A-Z][a-zA-Z0-9_]*)',
        r'struct\s+([A-Z][a-zA-Z0-9_]*)',
        r'interface\s+([A-Z][a-zA-Z0-9_]*)',
    ]

    IMPORT_PATTERNS = [
        r'import\s+([a-zA-Z_][a-zA-Z0-9_.]*)',
        r'from\s+([a-zA-Z_][a-zA-Z0-9_.]*)\s+import',
        r'require\(["\']([^"\']+)["\']\)',
    ]

    def __init__(
        self,
        context_window: int,
        token_counter: TokenCounter,
    ):
        """
        Initialize the CodeGraph layer.

        Args:
            context_window: Total context window size
            token_counter: Token counting utility
        """
        super().__init__(LayerType.CODE_GRAPH, context_window, token_counter)

        # Graph storage
        self.entities: Dict[str, CodeEntity] = {}
        self.relations: List[CodeRelation] = []

        # Adjacency lists for traversal
        self.adjacency: Dict[str, List[str]] = defaultdict(list)
        self.reverse_adjacency: Dict[str, List[str]] = defaultdict(list)

        # Access tracking for compression decisions
        self._access_counts: Dict[str, int] = defaultdict(int)

    def add(self, item: CodeEntity) -> bool:
        """
        Add a code entity to the graph.

        Args:
            item: CodeEntity to add

        Returns:
            True if added, False if already exists
        """
        if item.id in self.entities:
            # Update access count for existing entity
            self.entities[item.id].access_count += 1
            return False

        self.entities[item.id] = item
        self._update_token_count()
        return True

    def add_relation(self, relation: CodeRelation) -> None:
        """
        Add a relationship between entities.

        Args:
            relation: CodeRelation to add
        """
        self.relations.append(relation)
        self.adjacency[relation.source_id].append(relation.target_id)
        self.reverse_adjacency[relation.target_id].append(relation.source_id)

    def extract_from_content(self, content: str, turn_id: str) -> List[CodeEntity]:
        """
        Extract code entities from text content.

        Uses regex patterns to identify:
        - File paths
        - Function definitions
        - Class definitions
        - Import statements

        Args:
            content: Text content to extract from
            turn_id: Turn identifier for tracking

        Returns:
            List of newly extracted entities
        """
        entities = []

        # Extract files
        for pattern in self.FILE_PATTERNS:
            for match in re.finditer(pattern, content, re.IGNORECASE):
                file_path = match.group(1)
                entity = CodeEntity(
                    id=f"file_{file_path}",
                    entity_type="file",
                    name=file_path.split("/")[-1],
                    file_path=file_path,
                )
                if self.add(entity):
                    entities.append(entity)

        # Extract functions
        for pattern in self.FUNCTION_PATTERNS:
            for match in re.finditer(pattern, content):
                func_name = match.group(1)
                entity = CodeEntity(
                    id=f"func_{func_name}_{turn_id}",
                    entity_type="function",
                    name=func_name,
                )
                if self.add(entity):
                    entities.append(entity)

        # Extract classes
        for pattern in self.CLASS_PATTERNS:
            for match in re.finditer(pattern, content):
                class_name = match.group(1)
                entity = CodeEntity(
                    id=f"class_{class_name}_{turn_id}",
                    entity_type="class",
                    name=class_name,
                )
                if self.add(entity):
                    entities.append(entity)

        # Extract imports/modules
        for pattern in self.IMPORT_PATTERNS:
            for match in re.finditer(pattern, content):
                module_name = match.group(1)
                entity = CodeEntity(
                    id=f"module_{module_name}",
                    entity_type="module",
                    name=module_name,
                )
                if self.add(entity):
                    entities.append(entity)

        # Generate relationships between extracted entities
        if entities:
            self._generate_relations(entities)

        logger.debug(f"Extracted {len(entities)} code entities from turn {turn_id}")
        return entities

    def compress(self, target_tokens: int) -> int:
        """
        Compress by removing least-accessed entities.

        Priority for preservation:
        1. Recently accessed entities
        2. Entities with many connections
        3. Core structural entities (files, main classes)

        Args:
            target_tokens: Target token count after compression

        Returns:
            Number of tokens freed
        """
        if self._stats.current_tokens <= target_tokens:
            return 0

        tokens_to_free = self._stats.current_tokens - target_tokens
        tokens_freed = 0

        # Score entities by importance
        scores = {}
        for entity_id, entity in self.entities.items():
            connection_score = (
                len(self.adjacency.get(entity_id, [])) +
                len(self.reverse_adjacency.get(entity_id, []))
            )
            access_score = entity.access_count + self._access_counts.get(entity_id, 0)

            # Type bonus: files and classes are more important
            type_bonus = 2.0 if entity.entity_type in ("file", "class") else 1.0

            scores[entity_id] = (connection_score + access_score) * type_bonus

        # Sort by score (ascending = lowest first for removal)
        sorted_entities = sorted(scores.items(), key=lambda x: x[1])

        entities_to_remove = []
        for entity_id, _ in sorted_entities:
            if tokens_freed >= tokens_to_free:
                break

            entity = self.entities[entity_id]
            entity_tokens = self._count_tokens(f"{entity.entity_type}:{entity.name}")
            entities_to_remove.append(entity_id)
            tokens_freed += entity_tokens

        # Remove entities
        for entity_id in entities_to_remove:
            self._remove_entity(entity_id)

        self._update_token_count()
        self._stats.last_compression = datetime.utcnow().isoformat()

        logger.info(f"Compressed CodeGraph: removed {len(entities_to_remove)} entities, freed {tokens_freed} tokens")
        return tokens_freed

    def render(self, max_tokens: Optional[int] = None) -> str:
        """
        Render the code graph as structured context.

        Structure:
        1. Header
        2. FILES (if any)
        3. CLASSES (if any)
        4. FUNCTIONS (if any)
        5. MODULES (if any)
        6. Key relationships

        Args:
            max_tokens: Optional limit on output tokens

        Returns:
            Formatted context string
        """
        if not self.entities:
            return ""

        parts = ["=== CODE STRUCTURE (Layer 3) ==="]

        # Group by entity type
        by_type: Dict[str, List[CodeEntity]] = defaultdict(list)
        for entity in self.entities.values():
            by_type[entity.entity_type].append(entity)

        # Render in priority order
        for entity_type in ["file", "class", "function", "module"]:
            if entity_type in by_type:
                parts.append(f"\n[{entity_type.upper()}S]")
                for entity in sorted(by_type[entity_type], key=lambda e: e.access_count, reverse=True):
                    parts.append(f"  - {entity.name}")

        # Add key relationships (top 10 by weight)
        if self.relations:
            parts.append("\n[RELATIONSHIPS]")
            important_relations = sorted(
                self.relations,
                key=lambda r: r.weight,
                reverse=True
            )[:10]
            for rel in important_relations:
                source = self.entities.get(rel.source_id)
                target = self.entities.get(rel.target_id)
                if source and target:
                    parts.append(f"  - {source.name} --[{rel.relation_type}]--> {target.name}")

        return "\n".join(parts)

    def query(self, query: str, k: int = 5) -> List[CodeEntity]:
        """
        Query for relevant code entities.

        Uses keyword matching on entity names and metadata.

        Args:
            query: Query string
            k: Maximum entities to return

        Returns:
            List of relevant entities
        """
        if not self.entities:
            return []

        query_terms = set(query.lower().split())

        scored = []
        for entity in self.entities.values():
            score = self._score_entity(entity, query_terms)
            if score > 0:
                scored.append((score, entity))
                # Update access count
                entity.access_count += 1
                self._access_counts[entity.id] += 1

        scored.sort(reverse=True)
        return [entity for _, entity in scored[:k]]

    def get_subgraph(self, seed_ids: List[str], max_depth: int = 2) -> Set[str]:
        """
        Get connected subgraph starting from seed entities.

        Args:
            seed_ids: Starting entity IDs
            max_depth: Maximum traversal depth

        Returns:
            Set of entity IDs in the subgraph
        """
        visited = set()
        current_level = set(seed_ids)

        for _ in range(max_depth):
            next_level = set()
            for nid in current_level:
                if nid not in visited:
                    visited.add(nid)
                    next_level.update(self.adjacency.get(nid, []))
                    next_level.update(self.reverse_adjacency.get(nid, []))
            current_level = next_level - visited

        return visited

    def _generate_relations(self, entities: List[CodeEntity]) -> None:
        """Auto-generate relations between extracted entities."""
        by_type = defaultdict(list)
        for e in entities:
            by_type[e.entity_type].append(e)

        # Files contain functions and classes
        for file_entity in by_type.get("file", []):
            for func_entity in by_type.get("function", []):
                self.add_relation(CodeRelation(
                    source_id=file_entity.id,
                    target_id=func_entity.id,
                    relation_type="contains",
                ))
            for class_entity in by_type.get("class", []):
                self.add_relation(CodeRelation(
                    source_id=file_entity.id,
                    target_id=class_entity.id,
                    relation_type="contains",
                ))

        # Files import modules
        for file_entity in by_type.get("file", []):
            for module_entity in by_type.get("module", []):
                self.add_relation(CodeRelation(
                    source_id=file_entity.id,
                    target_id=module_entity.id,
                    relation_type="imports",
                ))

    def _score_entity(self, entity: CodeEntity, query_terms: Set[str]) -> float:
        """Score an entity's relevance to query terms."""
        score = 0.0

        # Name matching
        name_terms = set(entity.name.lower().replace("_", " ").split())
        score += len(query_terms & name_terms) * 2.0

        # Type bonus
        if entity.entity_type in ("function", "class"):
            score *= 1.2

        return score

    def _remove_entity(self, entity_id: str) -> None:
        """Remove an entity and its relations."""
        if entity_id in self.entities:
            del self.entities[entity_id]

        # Clean up relations
        self.relations = [
            r for r in self.relations
            if r.source_id != entity_id and r.target_id != entity_id
        ]

        # Clean up adjacency
        if entity_id in self.adjacency:
            del self.adjacency[entity_id]
        if entity_id in self.reverse_adjacency:
            del self.reverse_adjacency[entity_id]

        for neighbors in list(self.adjacency.values()):
            if entity_id in neighbors:
                neighbors.remove(entity_id)
        for neighbors in list(self.reverse_adjacency.values()):
            if entity_id in neighbors:
                neighbors.remove(entity_id)

    def _update_token_count(self) -> None:
        """Update token count based on current entities."""
        total_tokens = 0
        for entity in self.entities.values():
            total_tokens += self._count_tokens(f"{entity.entity_type}:{entity.name}")
        for rel in self.relations:
            total_tokens += 5  # Approximate tokens per relation

        self._stats.current_tokens = total_tokens
        self._stats.item_count = len(self.entities)
        self._update_stats()

    def reset(self) -> None:
        """Reset the layer."""
        super().reset()
        self.entities = {}
        self.relations = []
        self.adjacency = defaultdict(list)
        self.reverse_adjacency = defaultdict(list)
        self._access_counts = defaultdict(int)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "entities": [e.to_dict() for e in self.entities.values()],
            "relations": [r.to_dict() for r in self.relations],
            "stats": self._stats.to_dict(),
        }

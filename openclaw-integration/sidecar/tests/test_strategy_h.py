"""
Comprehensive test suite for Strategy H (Selective Salience Compression).

Tests all four phases:
1. Salience extraction (verbatim quote extraction)
2. Semantic deduplication (sentence-transformers, cosine similarity > 0.85)
3. Background compression (summarize non-salient context)
4. Context rebuild (three-section format: SALIENT + BACKGROUND + RECENT)
"""
import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

from app.services.strategy_h import SelectiveSalienceStrategy


class FakeSummarizer:
    """Fake AnthropicSummarizer for testing without real API calls."""
    
    compression_model = "fake-model"
    
    def __init__(self):
        self.extract_salience_called = []
        self.compress_background_called = []
        self.salience_items = []
        self.background_summary = ""
        
    def extract_salience(self, context, goal, constraints, request_id="unknown"):
        self.extract_salience_called.append({
            "context": context,
            "goal": goal,
            "constraints": constraints,
            "request_id": request_id
        })
        return self.salience_items
    
    def compress_background(self, context, salience_set, request_id="unknown"):
        self.compress_background_called.append({
            "context": context,
            "salience_set": salience_set,
            "request_id": request_id
        })
        return self.background_summary


class FakeEmbeddingModel:
    """Fake SentenceTransformer for testing semantic deduplication."""
    
    def __init__(self):
        self.embeddings = None
        
    def encode(self, texts):
        """Return mock embeddings based on text length for deterministic testing."""
        if self.embeddings is not None:
            return self.embeddings
        
        # Create simple embeddings based on text length and first char
        # This allows us to control similarity for testing
        embeddings = []
        for text in texts:
            # Simple embedding: [length, ord(first_char), 0, 0, ...]
            embedding = np.zeros(384)  # all-MiniLM-L6-v2 has 384 dimensions
            embedding[0] = len(text) / 100.0  # Normalize length
            embedding[1] = ord(text[0]) / 255.0 if text else 0
            embeddings.append(embedding)
        
        return np.array(embeddings)


# ============================================================================
# PHASE 1 TESTS: Salience Extraction
# ============================================================================

def test_extract_verbatim_quotes_from_conversation():
    """Test: Extract verbatim quotes from conversation."""
    summarizer = FakeSummarizer()
    summarizer.salience_items = [
        "User must use Python 3.9",
        "Decision: Use FastAPI framework",
        "Project deadline is March 1st"
    ]
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    strategy.initialize(goal="Build API", constraints=["Use Python"])
    
    context = [
        {"role": "user", "content": "We need to build an API"},
        {"role": "assistant", "content": "I'll use Python"}
    ]
    
    result = strategy._extract_salience_phase(context, request_id="test-001")
    
    assert result == [
        "User must use Python 3.9",
        "Decision: Use FastAPI framework",
        "Project deadline is March 1st"
    ]
    assert len(summarizer.extract_salience_called) == 1
    assert summarizer.extract_salience_called[0]["context"] == context
    assert summarizer.extract_salience_called[0]["goal"] == "Build API"
    assert summarizer.extract_salience_called[0]["constraints"] == ["Use Python"]


def test_prioritize_constraints_over_decisions_over_facts():
    """Test: Prioritize constraints > decisions > facts."""
    summarizer = FakeSummarizer()
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    # Mix of constraints, decisions, and facts (unordered)
    items = [
        "The project started in January",  # fact
        "Decision: We chose PostgreSQL for the database",  # decision
        "User cannot access admin panel",  # constraint
        "The team has 5 members",  # fact
        "Required: API must use HTTPS",  # constraint
        "We decided to use Docker for deployment"  # decision
    ]
    
    result = strategy._prioritize_salience(items)
    
    # Verify constraints come first
    assert "cannot" in result[0].lower() or "required" in result[0].lower()
    assert "cannot" in result[1].lower() or "required" in result[1].lower()
    
    # Verify decisions come next
    assert "decision" in result[2].lower() or "decided" in result[2].lower()
    assert "decision" in result[3].lower() or "decided" in result[3].lower()
    
    # Verify facts come last
    assert "January" in result[4] or "members" in result[4]
    assert "January" in result[5] or "members" in result[5]


def test_handle_empty_conversation():
    """Test: Handle empty conversation."""
    summarizer = FakeSummarizer()
    summarizer.salience_items = []  # No items extracted from empty conversation
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    strategy.initialize(goal="Test goal", constraints=[])
    
    result = strategy._extract_salience_phase([], request_id="test-002")
    
    assert result == []
    assert len(summarizer.extract_salience_called) == 1


def test_handle_anthropic_api_errors_in_extraction():
    """Test: Handle Anthropic API errors gracefully."""
    summarizer = Mock()
    summarizer.compression_model = "fake-model"
    summarizer.extract_salience.side_effect = Exception("Anthropic API Error: Rate limit exceeded")
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    strategy.initialize(goal="Test goal", constraints=[])
    
    context = [{"role": "user", "content": "Hello"}]
    
    # Verify error is propagated (not swallowed)
    with pytest.raises(Exception, match="Anthropic API Error"):
        strategy._extract_salience_phase(context, request_id="test-003")


# ============================================================================
# PHASE 2 TESTS: Semantic Deduplication
# ============================================================================

def test_detect_duplicates_with_high_similarity():
    """Test: Detect duplicates with cosine similarity > 0.85."""
    summarizer = FakeSummarizer()
    
    fake_embedding_model = FakeEmbeddingModel()
    
    # Create embeddings that are highly similar (>0.85 cosine similarity)
    # Normalized vectors with high cosine similarity
    vec1 = np.zeros(384)
    vec1[0] = 1.0  # Unit vector in dimension 0
    
    vec2 = np.zeros(384)
    vec2[0] = 0.95  # Almost same direction (high cosine similarity)
    vec2[1] = 0.31  # Small orthogonal component to make it slightly different
    
    vec3 = np.zeros(384)
    vec3[100] = 1.0  # Completely different direction (low cosine similarity)
    
    fake_embedding_model.embeddings = np.array([vec1, vec2, vec3])
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = fake_embedding_model
        strategy = SelectiveSalienceStrategy(
            summarizer=summarizer,
            similarity_threshold=0.85
        )
    
    new_items = [
        "The user must authenticate",
        "User must authenticate",  # Near duplicate
        "System uses PostgreSQL"   # Different
    ]
    
    result = strategy._deduplicate_salience_phase(new_items, request_id="test-004")
    
    # Should keep only 2 items (first two are duplicates, keep shorter one)
    assert len(result) == 2
    # Verify the duplicate was removed and PostgreSQL item kept
    assert any("PostgreSQL" in item for item in result)


def test_keep_unique_quotes_below_threshold():
    """Test: Keep unique quotes below threshold."""
    summarizer = FakeSummarizer()
    
    fake_embedding_model = FakeEmbeddingModel()
    
    # Create embeddings that are all dissimilar (similarity < 0.85)
    fake_embedding_model.embeddings = np.array([
        np.array([1.0, 0.0] + [0.0] * 382),
        np.array([0.0, 1.0] + [0.0] * 382),
        np.array([0.0, 0.0, 1.0] + [0.0] * 381)
    ])
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = fake_embedding_model
        strategy = SelectiveSalienceStrategy(
            summarizer=summarizer,
            similarity_threshold=0.85
        )
    
    new_items = [
        "User must authenticate",
        "System uses PostgreSQL",
        "Deploy using Docker"
    ]
    
    result = strategy._deduplicate_salience_phase(new_items, request_id="test-005")
    
    # All items are unique, should keep all 3
    assert len(result) == 3


def test_handle_embedding_model_errors():
    """Test: Handle embedding model errors."""
    summarizer = FakeSummarizer()
    
    fake_embedding_model = Mock()
    fake_embedding_model.encode.side_effect = Exception("Embedding model failed to load")
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = fake_embedding_model
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    new_items = ["Test item"]
    
    # Verify error is propagated
    with pytest.raises(Exception, match="Embedding model failed"):
        strategy._deduplicate_salience_phase(new_items, request_id="test-006")


def test_preserve_quote_order_after_dedup():
    """Test: Preserve quote order after deduplication."""
    summarizer = FakeSummarizer()
    
    fake_embedding_model = FakeEmbeddingModel()
    
    # All dissimilar items - using orthogonal unit vectors
    vec1 = np.zeros(384)
    vec1[0] = 1.0
    
    vec2 = np.zeros(384)
    vec2[50] = 1.0
    
    vec3 = np.zeros(384)
    vec3[100] = 1.0
    
    vec4 = np.zeros(384)
    vec4[150] = 1.0
    
    fake_embedding_model.embeddings = np.array([vec1, vec2, vec3, vec4])
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = fake_embedding_model
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    # Items with clear priority: constraint, decision, facts
    new_items = [
        "System should use caching",  # fact
        "Decision: We chose Redis",   # decision
        "User cannot delete others' posts",  # constraint
        "The database is PostgreSQL"  # fact
    ]
    
    result = strategy._deduplicate_salience_phase(new_items, request_id="test-007")
    
    # After prioritization: constraint first, then decision, then facts
    assert "cannot" in result[0].lower()
    assert "decision" in result[1].lower()
    # Facts come last - verify all 4 items preserved
    assert len(result) == 4


# ============================================================================
# PHASE 3 TESTS: Background Compression
# ============================================================================

def test_compress_non_salient_context():
    """Test: Compress non-salient context."""
    summarizer = FakeSummarizer()
    summarizer.background_summary = "The team discussed implementation details and timeline."
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
        strategy.cumulative_salience_set = ["Constraint: Use Python"]
    
    context = [
        {"role": "user", "content": "Let's discuss the project"},
        {"role": "assistant", "content": "Sure, what do you need?"}
    ]
    
    result = strategy._compress_background_phase(context, request_id="test-008")
    
    assert result == "The team discussed implementation details and timeline."
    assert len(summarizer.compress_background_called) == 1
    assert summarizer.compress_background_called[0]["salience_set"] == ["Constraint: Use Python"]


def test_respect_token_budget():
    """Test: Respect token budget."""
    summarizer = FakeSummarizer()
    # Background summary should be concise (2-3 sentences)
    summarizer.background_summary = "Summary sentence one. Summary sentence two."
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    context = [{"role": "user", "content": "Long conversation " * 100}]
    
    result = strategy._compress_background_phase(context, request_id="test-009")
    
    # Verify result is concise
    assert len(result.split('.')) <= 3  # Max 3 sentences
    assert len(result) < 500  # Reasonable character limit


def test_handle_empty_background():
    """Test: Handle empty background."""
    summarizer = FakeSummarizer()
    summarizer.background_summary = ""  # Empty background
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    result = strategy._compress_background_phase([], request_id="test-010")
    
    assert result == ""


def test_background_compression_api_error_handling():
    """Test: API error handling in background compression."""
    summarizer = Mock()
    summarizer.compression_model = "fake-model"
    summarizer.compress_background.side_effect = Exception("API Error: Timeout")
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    context = [{"role": "user", "content": "Hello"}]
    
    # Verify error is propagated
    with pytest.raises(Exception, match="API Error"):
        strategy._compress_background_phase(context, request_id="test-011")


# ============================================================================
# PHASE 4 TESTS: Context Rebuild
# ============================================================================

def test_three_section_format_structure():
    """Test: Three-section format structure."""
    summarizer = FakeSummarizer()
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(
            summarizer=summarizer,
            keep_recent_turns=2
        )
        strategy.cumulative_salience_set = [
            "Constraint: Use Python",
            "Decision: Use FastAPI"
        ]
    
    context = [
        {"role": "user", "content": "Build API"},
        {"role": "assistant", "content": "Will do"},
        {"role": "user", "content": "What's the status?"}
    ]
    
    background_summary = "Team discussed implementation details."
    
    result = strategy._rebuild_context_phase(context, background_summary)
    
    # _rebuild_context_phase now returns list directly (not dict)
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["role"] == "system"
    content = result[0]["content"]
    
    # Verify all three sections present
    assert "=== SALIENT INFORMATION ===" in content
    assert "=== BACKGROUND SUMMARY ===" in content
    assert "=== RECENT TURNS ===" in content
    
    # Verify salience items numbered
    assert "1. Constraint: Use Python" in content
    assert "2. Decision: Use FastAPI" in content
    
    # Verify background included
    assert "Team discussed implementation details." in content
    
    # Verify recent turns formatted correctly
    assert "[ASSISTANT] Will do" in content
    assert "[USER] What's the status?" in content


def test_recent_turns_always_included():
    """Test: Recent turns always included."""
    summarizer = FakeSummarizer()
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(
            summarizer=summarizer,
            keep_recent_turns=3
        )
        strategy.cumulative_salience_set = []
    
    context = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Turn 2"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Turn 4"},
        {"role": "user", "content": "Turn 5"}
    ]
    
    result = strategy._rebuild_context_phase(context, "")
    
    # _rebuild_context_phase now returns list directly (not dict)
    content = result[0]["content"]
    
    # Should include last 3 turns
    assert "Turn 3" in content
    assert "Turn 4" in content
    assert "Turn 5" in content
    
    # Should NOT include earlier turns
    assert "Turn 1" not in content
    assert "Turn 2" not in content


def test_cumulative_salience_across_compressions():
    """Test: Cumulative salience set grows across multiple compressions (multi-turn sessions)."""
    summarizer = FakeSummarizer()
    
    fake_embedding_model = FakeEmbeddingModel()
    
    # All items dissimilar
    fake_embedding_model.embeddings = np.array([
        np.array([1.0, 0.0] + [0.0] * 382),
        np.array([0.0, 1.0] + [0.0] * 382),
        np.array([0.0, 0.0, 1.0] + [0.0] * 381),
        np.array([0.0, 0.0, 0.0, 1.0] + [0.0] * 380)
    ])
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = fake_embedding_model
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    # First compression
    summarizer.salience_items = ["Constraint: Use Python", "Decision: Use FastAPI"]
    summarizer.background_summary = "Discussion about tools."
    
    strategy.initialize(goal="Build API", constraints=[])
    
    context1 = [{"role": "user", "content": "Let's build an API"}]
    # Use reset_cumulative_state=False for multi-turn session behavior
    result1 = strategy.compress(context1, request_id="test-012-1", reset_cumulative_state=False)
    
    # Verify cumulative set after first compression
    # Expected: GOAL + 2 LLM-extracted items = 3 total
    assert len(strategy.cumulative_salience_set) == 3
    assert "GOAL: Build API" in strategy.cumulative_salience_set[0]
    assert "Python" in strategy.cumulative_salience_set[1] or "Python" in strategy.cumulative_salience_set[2]
    
    # Second compression with NEW salience items
    summarizer.salience_items = ["Constraint: Use HTTPS"]
    summarizer.background_summary = "Discussed security."
    
    # Reset embeddings for second dedup call
    fake_embedding_model.embeddings = np.array([
        np.array([1.0, 0.0] + [0.0] * 382),  # existing item 1 (GOAL)
        np.array([0.0, 1.0] + [0.0] * 382),  # existing item 2 (Python)
        np.array([0.0, 0.0, 1.0] + [0.0] * 381),  # existing item 3 (FastAPI)
        np.array([0.0, 0.0, 0.0, 1.0] + [0.0] * 380)  # new item (HTTPS)
    ])
    
    context2 = [{"role": "user", "content": "What about security?"}]
    # Continue multi-turn session - do NOT reset cumulative state
    result2 = strategy.compress(context2, request_id="test-012-2", reset_cumulative_state=False)
    
    # Verify cumulative set GREW (not replaced)
    # Expected: GOAL + 3 unique items (Python, FastAPI, HTTPS) = 4 total
    # Note: GOAL is deduplicated (removed and re-added), so still only 1 copy
    assert len(strategy.cumulative_salience_set) == 4
    assert any("GOAL: Build API" in item for item in strategy.cumulative_salience_set)
    assert any("Python" in item for item in strategy.cumulative_salience_set)
    assert any("FastAPI" in item for item in strategy.cumulative_salience_set)
    assert any("HTTPS" in item for item in strategy.cumulative_salience_set)
    
    # Verify final output includes ALL cumulative salience
    content = result2["compressed_context"][0]["content"]
    assert "Python" in content
    assert "FastAPI" in content
    assert "HTTPS" in content


# ============================================================================
# BUG FIX TESTS: Goal/Constraints Preservation
# ============================================================================

def test_goal_constraints_preservation():
    """
    Test: Goal and constraints are ALWAYS preserved in salience output (never pruned).
    
    Bug reproduction:
    - User provides goal="Verify sidecar backend configuration..."
    - User provides constraints=["Option B: quick isolation test first", "TEA status: Round 3 PASS"]
    - After compression, goal and constraints are LOST (not marked as salient)
    
    Expected behavior:
    - Goal and constraints should be explicitly injected into salience output
    - They should NEVER be pruned, regardless of LLM salience extraction results
    """
    summarizer = FakeSummarizer()
    summarizer.salience_items = ["User wants to build an API"]  # LLM extracted this
    summarizer.background_summary = "Team discussed requirements."
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    # Initialize with goal and constraints
    strategy.initialize(
        goal="Build REST API for user management",
        constraints=[
            "Must use Python 3.9 or higher",
            "Database must be PostgreSQL",
            "API must support OAuth2 authentication"
        ]
    )
    
    context = [
        {"role": "user", "content": "Let's build a REST API"},
        {"role": "assistant", "content": "I'll use Python and PostgreSQL"}
    ]
    
    result = strategy.compress(context, request_id="test-goal-001")
    
    content = result["compressed_context"][0]["content"]
    
    # Verify goal is present in output
    assert "GOAL: Build REST API for user management" in content
    
    # Verify ALL constraints are present in output
    assert "CONSTRAINT: Must use Python 3.9 or higher" in content
    assert "CONSTRAINT: Database must be PostgreSQL" in content
    assert "CONSTRAINT: API must support OAuth2 authentication" in content


def test_goal_constraints_preserved_even_with_empty_salience():
    """
    Test: Goal/constraints preserved even when LLM extracts zero salient items.
    """
    summarizer = FakeSummarizer()
    summarizer.salience_items = []  # LLM found nothing salient
    summarizer.background_summary = "Brief discussion."
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    strategy.initialize(
        goal="Test goal text",
        constraints=["Constraint 1", "Constraint 2"]
    )
    
    context = [{"role": "user", "content": "Hello"}]
    
    result = strategy.compress(context, request_id="test-goal-002")
    
    content = result["compressed_context"][0]["content"]
    
    # Even with zero LLM-extracted items, goal/constraints should be present
    assert "GOAL: Test goal text" in content
    assert "CONSTRAINT: Constraint 1" in content
    assert "CONSTRAINT: Constraint 2" in content


def test_goal_constraints_not_duplicated_across_compressions():
    """
    Test: Goal/constraints are not duplicated across multiple compressions.
    
    When reset_cumulative_state=False (multi-turn sessions), goal/constraints
    should only appear ONCE in the cumulative set, not duplicated each turn.
    """
    summarizer = FakeSummarizer()
    
    fake_embedding_model = FakeEmbeddingModel()
    # Configure embeddings so goal/constraints are detected as duplicates
    # (high cosine similarity between identical text)
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = fake_embedding_model
        strategy = SelectiveSalienceStrategy(
            summarizer=summarizer,
            similarity_threshold=0.85
        )
    
    strategy.initialize(
        goal="Build API",
        constraints=["Use Python"]
    )
    
    # Turn 1
    summarizer.salience_items = ["Item 1"]
    summarizer.background_summary = "Summary 1"
    
    context_1 = [{"role": "user", "content": "Turn 1"}]
    result_1 = strategy.compress(context_1, request_id="turn-1", reset_cumulative_state=False)
    
    content_1 = result_1["compressed_context"][0]["content"]
    
    # Count occurrences of goal/constraints in Turn 1
    goal_count_1 = content_1.count("GOAL: Build API")
    constraint_count_1 = content_1.count("CONSTRAINT: Use Python")
    
    # Turn 2 (should NOT duplicate goal/constraints)
    summarizer.salience_items = ["Item 2"]
    summarizer.background_summary = "Summary 2"
    
    context_2 = [{"role": "user", "content": "Turn 2"}]
    result_2 = strategy.compress(context_2, request_id="turn-2", reset_cumulative_state=False)
    
    content_2 = result_2["compressed_context"][0]["content"]
    
    # Count occurrences in Turn 2
    goal_count_2 = content_2.count("GOAL: Build API")
    constraint_count_2 = content_2.count("CONSTRAINT: Use Python")
    
    # Goal/constraints should appear exactly ONCE (not duplicated)
    assert goal_count_1 == 1
    assert constraint_count_1 == 1
    assert goal_count_2 == 1
    assert constraint_count_2 == 1

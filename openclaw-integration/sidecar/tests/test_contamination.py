"""
Cross-request contamination tests for Strategy H.

Verifies that cumulative_salience_set does NOT leak across independent requests.
Tests the fix for Bug #1: Information Contamination.
"""
import pytest
import numpy as np
from unittest.mock import Mock, patch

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
        """Return mock embeddings - all orthogonal (no similarity)."""
        if self.embeddings is not None:
            return self.embeddings
        
        # Create orthogonal embeddings (cosine similarity = 0)
        embeddings = []
        for i, text in enumerate(texts):
            embedding = np.zeros(384)
            embedding[i % 384] = 1.0  # Each item gets unique direction
            embeddings.append(embedding)
        
        return np.array(embeddings)


def test_no_contamination_between_requests():
    """
    Test: No contamination between independent requests.
    
    Bug reproduction:
    - Request A about groceries → salience set contains "Budget is important", "mobile browsers", etc.
    - Request B about sidecar configuration → Output INCORRECTLY contains grocery items
    
    Expected behavior:
    - Request A and B are independent → no shared state
    - Request B output should contain ZERO items from Request A
    """
    summarizer = FakeSummarizer()
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    # ========== REQUEST A: Groceries project ==========
    summarizer.salience_items = [
        "Budget is important - keep infrastructure costs low",
        "App must work on mobile browsers",
        "Support multiple store chains",
        "Users can compare prices and set alerts"
    ]
    summarizer.background_summary = "Team discussed grocery app features."
    
    strategy.initialize(
        goal="Build grocery price comparison app",
        constraints=["Keep costs low", "Mobile-first design"]
    )
    
    context_a = [
        {"role": "user", "content": "We need a grocery app with price comparison."},
        {"role": "assistant", "content": "I'll design it mobile-first to keep costs low."}
    ]
    
    result_a = strategy.compress(
        context_a,
        request_id="groceries-001",
        reset_cumulative_state=True  # Fresh state for this request
    )
    
    # Verify Request A output contains grocery items
    content_a = result_a["compressed_context"][0]["content"]
    assert "grocery" in content_a.lower() or "price" in content_a.lower()
    
    # ========== REQUEST B: Sidecar configuration (DIFFERENT project) ==========
    summarizer.salience_items = [
        "Sidecar must use Strategy H compression",
        "Backend configured with Anthropic API key",
        "Health endpoint returns 200 OK"
    ]
    summarizer.background_summary = "Team configured sidecar backend."
    
    strategy.initialize(
        goal="Configure sidecar backend and test Strategy H",
        constraints=["Use Anthropic Claude models", "Verify health endpoint"]
    )
    
    context_b = [
        {"role": "user", "content": "Configure sidecar with new API key."},
        {"role": "assistant", "content": "Updated .env and restarted docker-compose."}
    ]
    
    result_b = strategy.compress(
        context_b,
        request_id="sidecar-001",
        reset_cumulative_state=True  # Fresh state for this request (NO CONTAMINATION)
    )
    
    # ========== VERIFICATION: No contamination ==========
    content_b = result_b["compressed_context"][0]["content"]
    
    # Request B should contain sidecar items
    assert "sidecar" in content_b.lower() or "strategy h" in content_b.lower()
    
    # Request B should contain ZERO grocery items (NO CONTAMINATION)
    assert "budget" not in content_b.lower()
    assert "mobile browser" not in content_b.lower()
    assert "store" not in content_b.lower()
    assert "compare prices" not in content_b.lower()
    assert "grocery" not in content_b.lower()
    
    # Request B should NOT contain any items from Request A
    for item in summarizer.extract_salience_called[0]["context"]:
        # Grocery conversation should not appear in sidecar output
        assert "grocery" not in item["content"] or "grocery" not in content_b.lower()


def test_model_state_reset():
    """
    Test: Model state is properly reset between requests.
    
    Verifies that cumulative_salience_set is cleared when reset_cumulative_state=True.
    """
    summarizer = FakeSummarizer()
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    # Request 1: Populate cumulative state
    summarizer.salience_items = ["Item A", "Item B"]
    summarizer.background_summary = "Summary A"
    
    strategy.initialize(goal="Goal A", constraints=["Constraint A"])
    
    context_1 = [{"role": "user", "content": "Request 1"}]
    strategy.compress(context_1, request_id="req-1", reset_cumulative_state=True)
    
    # Verify state was populated
    assert len(strategy.cumulative_salience_set) > 0
    
    # Request 2: State should be cleared
    summarizer.salience_items = ["Item X", "Item Y"]
    summarizer.background_summary = "Summary B"
    
    strategy.initialize(goal="Goal B", constraints=["Constraint B"])
    
    context_2 = [{"role": "user", "content": "Request 2"}]
    result = strategy.compress(context_2, request_id="req-2", reset_cumulative_state=True)
    
    # Verify cumulative set does NOT contain items from Request 1
    content = result["compressed_context"][0]["content"]
    assert "Item A" not in content
    assert "Item B" not in content
    
    # Verify cumulative set ONLY contains items from Request 2
    assert "Item X" in content or "Item Y" in content


def test_embedding_cache_isolation():
    """
    Test: Embedding cache does not leak across requests.
    
    Verifies that embeddings computed for Request 1 are not reused in Request 2.
    """
    summarizer = FakeSummarizer()
    
    fake_embedding_model = Mock()
    encode_call_count = 0
    
    def mock_encode(texts):
        """Track encode calls to verify cache isolation."""
        nonlocal encode_call_count
        encode_call_count += 1
        
        # Return orthogonal embeddings (no similarity)
        embeddings = []
        for i in range(len(texts)):
            embedding = np.zeros(384)
            embedding[i % 384] = 1.0
            embeddings.append(embedding)
        return np.array(embeddings)
    
    fake_embedding_model.encode = mock_encode
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = fake_embedding_model
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    # Request 1: Compute embeddings
    summarizer.salience_items = ["Grocery item 1", "Grocery item 2"]
    summarizer.background_summary = "Grocery summary"
    
    strategy.initialize(goal="Grocery app", constraints=[])
    
    context_1 = [{"role": "user", "content": "Build grocery app"}]
    strategy.compress(context_1, request_id="req-1", reset_cumulative_state=True)
    
    initial_encode_count = encode_call_count
    assert initial_encode_count > 0  # Embeddings were computed
    
    # Request 2: Should NOT reuse embeddings from Request 1
    summarizer.salience_items = ["Sidecar item 1", "Sidecar item 2"]
    summarizer.background_summary = "Sidecar summary"
    
    strategy.initialize(goal="Sidecar config", constraints=[])
    
    context_2 = [{"role": "user", "content": "Configure sidecar"}]
    strategy.compress(context_2, request_id="req-2", reset_cumulative_state=True)
    
    # Verify encode was called again (not using cached embeddings)
    assert encode_call_count > initial_encode_count


def test_reset_cumulative_state_false_allows_accumulation():
    """
    Test: reset_cumulative_state=False allows state to accumulate (multi-turn sessions).
    
    This is the INTENDED behavior for multi-turn session compression where salience
    should accumulate across turns. The fix should NOT break this use case.
    """
    summarizer = FakeSummarizer()
    
    with patch('app.services.strategy_h.SentenceTransformer') as mock_st:
        mock_st.return_value = FakeEmbeddingModel()
        strategy = SelectiveSalienceStrategy(summarizer=summarizer)
    
    strategy.initialize(goal="Build API", constraints=[])
    
    # Turn 1
    summarizer.salience_items = ["Item 1"]
    summarizer.background_summary = "Summary 1"
    
    context_1 = [{"role": "user", "content": "Turn 1"}]
    strategy.compress(context_1, request_id="turn-1", reset_cumulative_state=False)
    
    # Turn 2: Should accumulate (not reset)
    summarizer.salience_items = ["Item 2"]
    summarizer.background_summary = "Summary 2"
    
    context_2 = [{"role": "user", "content": "Turn 2"}]
    result = strategy.compress(context_2, request_id="turn-2", reset_cumulative_state=False)
    
    # Verify BOTH items present (accumulation)
    content = result["compressed_context"][0]["content"]
    assert "Item 1" in content
    assert "Item 2" in content

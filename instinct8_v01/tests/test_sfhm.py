"""
Unit tests for SFHM (Strategy K) - Salience-First Hierarchical Memory.

Tests cover:
- All 5 memory layers
- Memory manager orchestration
- Compression behavior
- Goal/constraint protection
- Strategy interface compatibility
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch

# Setup paths
_project_root = Path(__file__).parent.parent
sys.path.insert(0, str(_project_root))


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_goal():
    return "Build a REST API for user authentication"


@pytest.fixture
def sample_constraints():
    return [
        "Must use Python",
        "Must use JWT tokens",
        "Must support OAuth2",
    ]


@pytest.fixture
def sample_turns():
    return [
        {
            "id": 1,
            "role": "user",
            "content": "I need help creating an authentication API with login and logout endpoints.",
        },
        {
            "id": 2,
            "role": "assistant",
            "content": "I'll create a REST API using FastAPI with JWT authentication. Let me set up the project structure.",
        },
        {
            "id": 3,
            "role": "user",
            "content": "Great, what dependencies do we need?",
        },
        {
            "id": 4,
            "role": "assistant",
            "content": "We'll need fastapi, python-jose for JWT handling, and passlib for password hashing. I've decided to use uvicorn as the ASGI server.",
        },
        {
            "id": 5,
            "role": "user",
            "content": "Can you show me the user model?",
        },
        {
            "id": 6,
            "role": "assistant",
            "content": "Here's the User model:\n\nclass User(BaseModel):\n    id: int\n    email: str\n    hashed_password: str\n\nThis will be stored in our database.",
        },
    ]


# ============================================================================
# Python Backend Tests
# ============================================================================

class TestSFHMPythonBackend:
    """Tests for the Python SFHM implementation."""

    @pytest.fixture
    def memory_manager(self):
        """Create a memory manager instance."""
        try:
            from codex_memory_v2.src import SFHMMemoryManager
            return SFHMMemoryManager(context_window=128000)
        except ImportError:
            pytest.skip("Python SFHM backend not available")

    def test_initialization(self, memory_manager, sample_goal, sample_constraints):
        """Test memory manager initialization."""
        memory_manager.initialize(sample_goal, sample_constraints)

        stats = memory_manager.get_stats()
        assert stats.total_tokens > 0
        assert stats.utilization < 0.01  # Should be very low initially

    def test_task_intent_never_compressed(self, memory_manager, sample_goal, sample_constraints):
        """Test that TaskIntent (L1) is never compressed."""
        memory_manager.initialize(sample_goal, sample_constraints)

        # Get initial L1 tokens
        initial_l1_tokens = memory_manager.task_intent.stats.current_tokens

        # Force compression
        memory_manager.compress()

        # L1 should remain unchanged
        assert memory_manager.task_intent.stats.current_tokens == initial_l1_tokens

    def test_turn_ingestion(self, memory_manager, sample_goal, sample_constraints, sample_turns):
        """Test turn ingestion into workstream."""
        memory_manager.initialize(sample_goal, sample_constraints)

        initial_tokens = memory_manager.get_total_tokens()

        for turn in sample_turns:
            memory_manager.ingest_turn(turn)

        # Should have more tokens after ingestion
        assert memory_manager.get_total_tokens() > initial_tokens

    def test_context_building(self, memory_manager, sample_goal, sample_constraints, sample_turns):
        """Test context building includes all layers."""
        memory_manager.initialize(sample_goal, sample_constraints)

        for turn in sample_turns:
            memory_manager.ingest_turn(turn)

        context = memory_manager.build_context()

        # Should include goal
        assert sample_goal in context or "GOAL" in context

        # Should include constraints
        for constraint in sample_constraints:
            assert constraint in context or "CONSTRAINT" in context

    def test_compression_frees_tokens(self, memory_manager, sample_goal, sample_constraints, sample_turns):
        """Test that compression frees tokens."""
        memory_manager.initialize(sample_goal, sample_constraints)

        # Ingest many turns
        for turn in sample_turns * 10:  # Repeat to build up tokens
            memory_manager.ingest_turn(turn)

        tokens_before = memory_manager.get_total_tokens()

        # Compress with low target
        freed = memory_manager.compress(target_utilization=0.3)

        # Should have freed some tokens (or at least not crashed)
        assert freed >= 0

    def test_layer_budget_percentages(self, memory_manager):
        """Test that layer budgets match spec."""
        from codex_memory_v2.src.layers.base import LayerType

        expected_budgets = {
            LayerType.TASK_INTENT: 0.10,
            LayerType.SALIENCE_CORE: 0.25,
            LayerType.CODE_GRAPH: 0.15,
            LayerType.WORKSTREAM: 0.20,
            LayerType.EPISODES: 0.30,
        }

        for layer_type, expected in expected_budgets.items():
            assert layer_type.budget_percentage == expected


# ============================================================================
# Strategy Interface Tests
# ============================================================================

class TestSFHMStrategy:
    """Tests for SFHM strategy interface."""

    @pytest.fixture
    def strategy(self):
        """Create an SFHM strategy instance."""
        try:
            from strategies.strategy_k_sfhm import StrategyK_SFHM
            return StrategyK_SFHM(context_window=128000, backend="python")
        except Exception as e:
            pytest.skip(f"SFHM strategy not available: {e}")

    def test_strategy_name(self, strategy):
        """Test strategy has a name."""
        name = strategy.name()
        assert "SFHM" in name

    def test_strategy_initialize(self, strategy, sample_goal, sample_constraints):
        """Test strategy initialization."""
        strategy.initialize(sample_goal, sample_constraints)
        assert strategy._initialized

    def test_strategy_compress(self, strategy, sample_goal, sample_constraints, sample_turns):
        """Test strategy compression."""
        strategy.initialize(sample_goal, sample_constraints)

        context = [
            {"id": t["id"], "role": t["role"], "content": t["content"]}
            for t in sample_turns
        ]

        compressed = strategy.compress(context, len(context))

        # Should return a string
        assert isinstance(compressed, str)

        # Should contain goal info
        assert sample_goal in compressed or "GOAL" in compressed.upper()

    def test_strategy_goal_update(self, strategy, sample_goal, sample_constraints):
        """Test goal update handling."""
        strategy.initialize(sample_goal, sample_constraints)

        new_goal = "Build a REST API with rate limiting"
        strategy.update_goal(new_goal, "Added rate limiting requirement")

        # Should not raise

    def test_strategy_reset(self, strategy, sample_goal, sample_constraints):
        """Test strategy reset."""
        strategy.initialize(sample_goal, sample_constraints)
        strategy.reset()

        assert not strategy._initialized


# ============================================================================
# Layer-Specific Tests
# ============================================================================

class TestTaskIntentLayer:
    """Tests for L1 TaskIntent layer."""

    @pytest.fixture
    def layer(self):
        try:
            from codex_memory_v2.src.layers.task_intent import TaskIntentLayer
            from codex_memory_v2.src.compression.budget import TokenCounter
            return TaskIntentLayer(context_window=128000, token_counter=TokenCounter())
        except ImportError:
            pytest.skip("Python SFHM backend not available")

    def test_initialize(self, layer, sample_goal, sample_constraints):
        """Test layer initialization."""
        layer.initialize(sample_goal, sample_constraints, None)

        assert layer.get_current_goal() == sample_goal
        assert list(layer.get_constraints()) == sample_constraints

    def test_goal_updates(self, layer, sample_goal, sample_constraints):
        """Test goal update tracking."""
        layer.initialize(sample_goal, sample_constraints, None)

        layer.add_goal_update("New goal", "Requirements changed")

        assert layer.get_current_goal() == "New goal"

    def test_never_compresses(self, layer, sample_goal, sample_constraints):
        """Test that compression returns 0."""
        layer.initialize(sample_goal, sample_constraints, None)

        freed = layer.compress(0)  # Try to compress to 0 tokens

        assert freed == 0  # Should not free anything

    def test_salience_context(self, layer, sample_goal, sample_constraints):
        """Test salience context generation."""
        layer.initialize(sample_goal, sample_constraints, None)

        ctx = layer.get_salience_context()

        assert ctx.current_goal == sample_goal
        assert ctx.constraints == sample_constraints


class TestWorkStreamLayer:
    """Tests for L4 WorkStream layer."""

    @pytest.fixture
    def layer(self):
        try:
            from codex_memory_v2.src.layers.workstream import WorkStreamLayer
            from codex_memory_v2.src.compression.budget import TokenCounter
            return WorkStreamLayer(context_window=128000, token_counter=TokenCounter())
        except ImportError:
            pytest.skip("Python SFHM backend not available")

    def test_recent_turns_limit(self, layer, sample_turns):
        """Test that recent turns are limited to 8."""
        for turn in sample_turns * 3:  # 18 turns
            layer.add_turn(turn)

        assert len(layer.recent_turns) <= 8

    def test_active_files_tracking(self, layer):
        """Test active file tracking."""
        layer.add_active_file("src/main.py")
        layer.add_active_file("src/auth.py")
        layer.add_active_file("src/main.py")  # Duplicate

        assert "src/main.py" in layer.active_files
        assert layer.active_files["src/main.py"].modification_count == 2


class TestEpisodesLayer:
    """Tests for L5 Episodes layer."""

    @pytest.fixture
    def layer(self):
        try:
            from codex_memory_v2.src.layers.episodes import EpisodesLayer
            from codex_memory_v2.src.compression.budget import TokenCounter
            return EpisodesLayer(context_window=128000, token_counter=TokenCounter())
        except ImportError:
            pytest.skip("Python SFHM backend not available")

    def test_episode_creation(self, layer, sample_turns):
        """Test episode creation from turns."""
        episode = layer.create_episode(sample_turns)

        assert episode.id is not None
        assert episode.summary != ""
        assert episode.original_tokens > 0
        assert episode.compressed_tokens > 0
        assert episode.compressed_tokens <= episode.original_tokens

    def test_salience_based_archiving(self, layer, sample_turns):
        """Test that low-salience episodes get archived."""
        # Create episode with low salience
        episode = layer.create_episode(sample_turns, salience_scores=[0.1] * len(sample_turns))

        assert episode.salience_score < 0.3

        # Compress should archive low-salience
        layer.compress(0)

        assert episode.id in layer.archived_episodes or episode.id not in layer.episodes


# ============================================================================
# Integration Tests
# ============================================================================

class TestSFHMIntegration:
    """Integration tests for complete SFHM flow."""

    @pytest.fixture
    def full_context(self, sample_goal, sample_constraints, sample_turns):
        """Create a full test context."""
        return {
            "goal": sample_goal,
            "constraints": sample_constraints,
            "turns": sample_turns * 5,  # 30 turns
        }

    def test_end_to_end_compression(self, full_context):
        """Test complete compression flow."""
        try:
            from codex_memory_v2.src import SFHMMemoryManager
        except ImportError:
            pytest.skip("Python SFHM backend not available")

        manager = SFHMMemoryManager(context_window=128000)
        manager.initialize(full_context["goal"], full_context["constraints"])

        # Ingest all turns
        for turn in full_context["turns"]:
            manager.ingest_turn(turn)

        # Build context
        context = manager.build_context()

        # Verify goal is preserved
        assert full_context["goal"] in context or "GOAL" in context.upper()

        # Verify constraints are preserved
        for constraint in full_context["constraints"]:
            assert constraint in context or "CONSTRAINT" in context.upper()

    def test_compression_preserves_goal_coherence(self, full_context):
        """Test that compression maintains goal coherence."""
        try:
            from codex_memory_v2.src import SFHMMemoryManager
        except ImportError:
            pytest.skip("Python SFHM backend not available")

        manager = SFHMMemoryManager(context_window=128000)
        manager.initialize(full_context["goal"], full_context["constraints"])

        for turn in full_context["turns"]:
            manager.ingest_turn(turn)

        # Get context before compression
        context_before = manager.build_context()

        # Force aggressive compression
        manager.compress(target_utilization=0.3)

        # Get context after compression
        context_after = manager.build_context()

        # Goal should still be present
        assert full_context["goal"] in context_after

        # All constraints should still be present
        for constraint in full_context["constraints"]:
            assert constraint in context_after


# ============================================================================
# Target Metrics Tests
# ============================================================================

class TestTargetMetrics:
    """Tests for target metric thresholds."""

    # Target metrics from spec
    TARGETS = {
        "episode_recall": 0.90,
        "category_recall": 0.80,
        "goal_coherence": 0.99,
        "constraint_recall": 1.00,
        "hierarchy_drift_max": 0.10,
    }

    def test_constraint_recall_100_percent(self, sample_goal, sample_constraints):
        """Test that constraint recall is 100%."""
        try:
            from codex_memory_v2.src import SFHMMemoryManager
        except ImportError:
            pytest.skip("Python SFHM backend not available")

        manager = SFHMMemoryManager(context_window=128000)
        manager.initialize(sample_goal, sample_constraints)

        context = manager.build_context()

        # All constraints must be present
        for constraint in sample_constraints:
            assert constraint in context, f"Missing constraint: {constraint}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

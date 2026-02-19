import pytest

from app.services.strategy_router import StrategyRouter


class FakeSummarizer:
    compression_model = "fake-model"


class FakeStrategyF:
    def __init__(self, compressed_context):
        self.summarizer = FakeSummarizer()
        self.compressed_context = compressed_context
        self.initialized = None
        self.keep_recent_turns = 10

    def initialize(self, goal, constraints):
        self.initialized = (goal, constraints)

    def compress(self, context, request_id="unknown"):
        return self.compressed_context


def test_router_compresses_and_returns_metadata() -> None:
    strategy_f = FakeStrategyF(
        compressed_context=[{"role": "system", "content": "short summary"}]
    )
    router = StrategyRouter(strategy_f=strategy_f)
    context = [
        {"role": "user", "content": "This is a long input message for counting tokens."},
        {"role": "assistant", "content": "Another long response to ensure non-zero token count."},
    ]

    result = router.compress(
        context=context,
        goal="Ship feature",
        constraints=["Do not break API"],
        strategy_name="protected-core",
        request_id="req-123",
        keep_recent_turns=3,
    )

    assert strategy_f.initialized == ("Ship feature", ["Do not break API"])
    assert strategy_f.keep_recent_turns == 3
    assert result["strategy_used"] == "protected-core"
    assert result["model"] == "fake-model"
    assert result["original_tokens"] > 0
    assert result["compressed_tokens"] > 0
    assert result["compression_ratio"] == pytest.approx(
        result["compressed_tokens"] / result["original_tokens"]
    )


def test_router_rejects_unknown_strategy() -> None:
    strategy_f = FakeStrategyF(compressed_context=[])
    router = StrategyRouter(strategy_f=strategy_f)

    with pytest.raises(ValueError, match="Unsupported strategy"):
        router.compress(
            context=[{"role": "user", "content": "hello"}],
            goal="Ship feature",
            constraints=[],
            strategy_name="invalid-strategy",
        )


def test_router_handles_empty_original_token_count() -> None:
    strategy_f = FakeStrategyF(compressed_context=[])
    router = StrategyRouter(strategy_f=strategy_f)

    result = router.compress(
        context=[{"role": "user", "content": ""}],
        goal="goal",
        constraints=[],
        strategy_name="protected-core",
    )

    assert result["original_tokens"] == 0
    assert result["compressed_tokens"] == 0
    assert result["compression_ratio"] == 1.0

from fastapi.testclient import TestClient

from app.main import create_app
from app.routes.compress import get_strategy_router
from app.services.strategy_f import StrategyF
from app.services.strategy_router import StrategyRouter


class DeterministicSummarizer:
    compression_model = "deterministic-test-model"

    def compress_background(self, context, salience_set, request_id="unknown"):
        return "Conversation covered setup progress and one pending blocker."


def test_compress_e2e_full_flow_strategy_f() -> None:
    strategy_f = StrategyF(summarizer=DeterministicSummarizer(), keep_recent_turns=10)
    strategy_router = StrategyRouter(strategy_f=strategy_f)

    app = create_app()
    app.dependency_overrides[get_strategy_router] = lambda: strategy_router
    client = TestClient(app)

    long_user_message = " ".join(["detailed-requirement"] * 80)
    long_assistant_message = " ".join(["implementation-update"] * 80)

    payload = {
        "context": [
            {"role": "user", "content": long_user_message},
            {"role": "assistant", "content": long_assistant_message},
            {"role": "user", "content": long_user_message},
            {"role": "assistant", "content": long_assistant_message},
            {"role": "user", "content": "Please proceed with the final patch."},
        ],
        "goal": "Implement the release automation safely",
        "constraints": ["No downtime", "Keep public API stable"],
        "strategy": "protected-core",
        "keep_recent_turns": 1,
    }

    response = client.post("/compress", json=payload)

    assert response.status_code == 200
    body = response.json()

    assert body["original_tokens"] > body["compressed_tokens"]
    assert body["compression_ratio"] < 1.0
    assert body["strategy"] == "protected-core"
    assert body["model"] == "deterministic-test-model"

    first_turn = body["compressed_context"][0]
    assert first_turn["role"] == "system"
    assert payload["goal"] in first_turn["content"]
    assert "No downtime" in first_turn["content"]

    assert body["compressed_context"][-1] == payload["context"][-1]

from fastapi.testclient import TestClient

from app.main import create_app
from app.routes.compress import get_strategy_router


class FakeRouter:
    def __init__(self, should_raise=None):
        self.should_raise = should_raise
        self.calls = []

    def compress(
        self,
        context,
        goal,
        constraints,
        strategy_name="protected-core",
        request_id="unknown",
        keep_recent_turns=None,
    ):
        self.calls.append(
            {
                "context": context,
                "goal": goal,
                "constraints": constraints,
                "strategy_name": strategy_name,
                "request_id": request_id,
                "keep_recent_turns": keep_recent_turns,
            }
        )
        if self.should_raise is not None:
            raise self.should_raise

        return {
            "compressed_context": [
                {"role": "system", "content": "compressed summary"},
                {"role": "user", "content": "recent turn"},
            ],
            "original_tokens": 120,
            "compressed_tokens": 30,
            "compression_ratio": 0.25,
            "strategy_used": strategy_name,
            "model": "fake-model",
        }


def _make_client(fake_router: FakeRouter) -> TestClient:
    app = create_app()
    app.dependency_overrides[get_strategy_router] = lambda: fake_router
    return TestClient(app)


def _valid_payload() -> dict:
    return {
        "context": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ],
        "goal": "Have a friendly conversation",
        "constraints": ["Be polite"],
        "strategy": "protected-core",
        "keep_recent_turns": 1,
    }


def test_compress_endpoint_returns_200() -> None:
    fake_router = FakeRouter()
    client = _make_client(fake_router)

    response = client.post("/compress", json=_valid_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "protected-core"
    assert body["model"] == "fake-model"
    assert body["original_tokens"] == 120
    assert body["compressed_tokens"] == 30
    assert fake_router.calls
    assert fake_router.calls[0]["keep_recent_turns"] == 1


def test_compress_endpoint_returns_400_for_validation_errors() -> None:
    fake_router = FakeRouter()
    client = _make_client(fake_router)

    invalid_payload = {
        "context": [{"role": "invalid-role", "content": "hello"}],
        "goal": "goal",
        "constraints": [],
        "strategy": "not-supported",
        "keep_recent_turns": 0,
    }

    response = client.post("/compress", json=invalid_payload)

    assert response.status_code == 400
    detail = response.json().get("detail", response.json())
    assert detail["error"] == "validation_error"
    assert detail["request_id"]
    fields = [error["loc"][-1] for error in detail["fields"]]
    assert "role" in fields or "strategy" in fields or "keep_recent_turns" in fields


def test_compress_endpoint_returns_500_when_router_fails() -> None:
    fake_router = FakeRouter(should_raise=RuntimeError("compression failure"))
    client = _make_client(fake_router)

    response = client.post("/compress", json=_valid_payload())

    assert response.status_code == 500
    detail = response.json().get("detail", response.json())
    assert detail["request_id"]
    assert "compression failure" in detail["error"]


def test_compress_endpoint_metadata_is_consistent() -> None:
    fake_router = FakeRouter()
    client = _make_client(fake_router)

    response = client.post("/compress", json=_valid_payload())

    assert response.status_code == 200
    body = response.json()
    assert body["compression_ratio"] == body["compressed_tokens"] / body["original_tokens"]
    assert isinstance(body["latency_ms"], int)
    assert body["latency_ms"] >= 0

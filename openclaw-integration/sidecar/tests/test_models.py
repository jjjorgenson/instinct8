import pytest
from pydantic import ValidationError

from app.models import CompressionRequest, CompressionResponse, Role, Turn


def test_turn_accepts_valid_roles() -> None:
    user_turn = Turn(role=Role.USER, content="hello")
    assistant_turn = Turn(role="assistant", content="hi")
    system_turn = Turn(role="system", content="rules")

    assert user_turn.role == Role.USER
    assert assistant_turn.role == Role.ASSISTANT
    assert system_turn.role == Role.SYSTEM


def test_turn_rejects_invalid_role() -> None:
    with pytest.raises(ValidationError):
        Turn(role="tool", content="invalid")


def test_compression_request_defaults_and_required_fields() -> None:
    request = CompressionRequest(
        context=[Turn(role="user", content="start")],
        goal="Ship feature",
    )

    assert request.constraints == []
    assert request.strategy == "selective-salience"
    assert request.keep_recent_turns == 5


def test_compression_request_rejects_invalid_strategy() -> None:
    with pytest.raises(ValidationError):
        CompressionRequest(
            context=[Turn(role="user", content="start")],
            goal="Ship feature",
            strategy="invalid-strategy",
        )


def test_compression_request_validates_keep_recent_turns() -> None:
    with pytest.raises(ValidationError):
        CompressionRequest(
            context=[Turn(role="user", content="start")],
            goal="Ship feature",
            keep_recent_turns=0,
        )


def test_compression_response_shape() -> None:
    response = CompressionResponse(
        compressed_context=[Turn(role="system", content="summary")],
        original_tokens=100,
        compressed_tokens=25,
        compression_ratio=0.25,
        latency_ms=123,
        strategy="protected-core",
        model="claude-haiku-3-20250314",
    )

    assert response.original_tokens == 100
    assert response.compressed_tokens == 25
    assert response.compression_ratio == 0.25

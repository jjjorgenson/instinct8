# Story 1.9: /compress Endpoint Implementation

**Epic:** Epic 1 - Python Sidecar (Strategy F-only remediation)  
**Size:** M (3 hours)  
**Priority:** P0 (Primary API endpoint)  
**Dependencies:** Story 1.8 (strategy router)  
**Assignee:** Backend Developer

## Description

Implement the `/compress` HTTP endpoint that accepts compression requests, validates input, calls the strategy router (Strategy F only), and returns compressed context with metadata.

## Acceptance Criteria

- [x] Implement `POST /compress` in `app/routes/compress.py`
- [x] Request validation using Pydantic:
  - `CompressionRequest` model with required/optional fields
  - Validate `context: List[Turn]` (role enum, required fields)
  - Validate `strategy` enum: `"protected-core"` only
  - Validate `keep_recent_turns >= 1`
- [x] Request handling:
  - Extract request payload, generate request_id (UUID)
  - Log request: `{"event": "compression_request", "request_id": "...", "strategy": "...", "tokens": ...}`
  - Call `strategy_router.compress(context, goal, constraints, strategy_name="protected-core")`
  - Measure latency (start to finish)
  - Build `CompressionResponse` with compressed_context + metadata
  - Log response: `{"event": "compression_success", "request_id": "...", "latency_ms": ..., "ratio": ...}`
- [x] Error handling:
  - 400 Bad Request: Validation errors (field-level details)
  - 500 Internal Server Error: Compression failures (error details)
  - All errors include request_id for correlation
- [x] Response metadata:
  - `original_tokens`, `compressed_tokens`, `compression_ratio`
  - `latency_ms`, `strategy`, `model`
- [x] Unit tests:
  - Valid requests return 200 OK
  - Invalid requests return 400 with validation errors
  - Compression errors return 500 with details
  - Response metadata correctness validated

## Tasks/Subtasks

- [x] Task 1: Create Pydantic Models (`app/models.py`)
- [x] Task 2: Create Strategy Router (`app/services/strategy_router.py`)
- [x] Task 3: Implement `/compress` Endpoint (`app/routes/compress.py`)
- [x] Task 4: Wire Dependencies (`app/main.py`)
- [x] Task 5: Integration Test (`tests/test_compress_e2e.py`)

## Dev Agent Record

### Implementation Notes

Implemented Strategy F-only compression MVP end-to-end:
- Added request/response domain models in `app/models.py` with strict validation for role, strategy (`protected-core`), and `keep_recent_turns >= 1`.
- Added `StrategyRouter` in `app/services/strategy_router.py` that initializes Strategy F, computes token counts via `tiktoken` (`gpt-4` encoding), calculates compression ratio, and returns metadata including strategy/model.
- Replaced `/compress` stub with full handler in `app/routes/compress.py`:
  - Generates UUID request IDs.
  - Performs explicit Pydantic validation with field-level 400 responses.
  - Logs structured request/success/error events.
  - Calls strategy router and returns typed `CompressionResponse` with latency metadata.
- Wired dependencies in `app/main.py` by instantiating `AnthropicSummarizer`, `StrategyF`, and `StrategyRouter`, then injecting via route dependency setter.
- Added comprehensive test suite:
  - `tests/test_models.py`
  - `tests/test_strategy_router.py`
  - `tests/test_compress_endpoint.py`
  - `tests/test_compress_e2e.py`
- Ensured Python 3.9 runtime compatibility by replacing `| None` union annotations with `Optional[...]` in impacted files.

### File List

- sidecar/app/models.py
- sidecar/app/services/strategy_router.py
- sidecar/app/routes/compress.py
- sidecar/app/main.py
- sidecar/app/config.py
- sidecar/app/middleware/logging_mw.py
- sidecar/app/services/strategy_f.py
- sidecar/requirements.txt
- sidecar/tests/test_models.py
- sidecar/tests/test_strategy_router.py
- sidecar/tests/test_compress_endpoint.py
- sidecar/tests/test_compress_e2e.py

## Status

review

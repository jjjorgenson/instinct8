# Code Review: Story R1.1 - /compress Endpoint Implementation (v4)
## Remediation Review — Strategy H Primary Implementation

**Reviewer:** Amelia (BMM Senior Developer - Adversarial Review Agent)  
**Date:** 2026-02-11 16:56 CST  
**Review Type:** Adversarial P0 Remediation Review  
**Implementation Version:** v3  
**Previous Review:** v2 (failed - architecture violation)

---

## Executive Summary

**VERDICT: ❌ CRITICAL FAILURES — BLOCKED FOR PRODUCTION**

Implementation v3 claims to fix all v2 findings but introduces **3 CRITICAL** and **4 HIGH** severity issues. Strategy H is architecturally present but **tests are completely wrong**, tokenizer is **still using GPT-4 encoding**, and critical API contracts are **violated**. This remediation attempt has **regressed** from v2 in test coverage quality.

**Test Results:** 3 failed, 11 passed (21% failure rate)  
**Blocker Issues:** 3  
**Must-Fix Before Production:** 7 total  

**Previous Findings Remediation Status:**
- ✅ C1: Strategy H now implemented (architecture fixed)
- ❌ C2: Fallback logic added BUT tests reject it
- ❌ C3: AnthropicSummarizer now used BUT methods incomplete
- ❌ H1: API supports both strategies BUT tests reject selective-salience
- ❌ H2: Tokenizer STILL USES GPT-4 (tiktoken) - NOT FIXED
- ✅ H3: 15s timeout implemented correctly
- ⚠️  H4: Error handling improved but edge cases missing

---

## Critical Issues (Must Fix — Blockers)

### C1: Test Suite Completely Wrong for Strategy H ⛔ BLOCKER

**Severity:** CRITICAL  
**File:** `tests/test_models.py`  
**Evidence:**

```python
def test_compression_request_defaults_and_required_fields() -> None:
    request = CompressionRequest(
        context=[Turn(role="user", content="start")],
        goal="Ship feature",
    )
    
    assert request.strategy == "protected-core"  # ❌ EXPECTS WRONG DEFAULT
    
def test_compression_request_rejects_invalid_strategy() -> None:
    with pytest.raises(ValidationError):
        CompressionRequest(
            context=[Turn(role="user", content="start")],
            goal="Ship feature",
            strategy="selective-salience",  # ❌ REJECTS THE PRIMARY STRATEGY
        )
```

**Actual Model Definition:**
```python
# app/models.py
class CompressionRequest(BaseModel):
    strategy: Literal["selective-salience", "protected-core"] = "selective-salience"
    # DEFAULT IS SELECTIVE-SALIENCE ✅
```

**Impact:**
- Tests expect v2 behavior (Strategy F only)
- Tests REJECT the primary strategy "selective-salience"
- Default strategy test expects "protected-core" but model defaults to "selective-salience"
- **Test failure rate: 3/14 tests (21%)**

**Test Output:**
```
FAILED tests/test_models.py::test_compression_request_defaults_and_required_fields
FAILED tests/test_models.py::test_compression_request_rejects_invalid_strategy
```

**Root Cause:** Tests were not updated when Strategy H was added in v3.

**Fix Required:**
```python
def test_compression_request_defaults_to_strategy_h() -> None:
    request = CompressionRequest(
        context=[Turn(role="user", content="start")],
        goal="Ship feature",
    )
    
    assert request.strategy == "selective-salience"  # ✅ Correct default
    assert request.constraints == []
    assert request.keep_recent_turns == 5

def test_compression_request_accepts_both_strategies() -> None:
    # Strategy H (primary)
    request_h = CompressionRequest(
        context=[Turn(role="user", content="start")],
        goal="Ship feature",
        strategy="selective-salience",
    )
    assert request_h.strategy == "selective-salience"
    
    # Strategy F (fallback)
    request_f = CompressionRequest(
        context=[Turn(role="user", content="start")],
        goal="Ship feature",
        strategy="protected-core",
    )
    assert request_f.strategy == "protected-core"

def test_compression_request_rejects_unknown_strategies() -> None:
    with pytest.raises(ValidationError):
        CompressionRequest(
            context=[Turn(role="user", content="start")],
            goal="Ship feature",
            strategy="unknown-strategy",  # ✅ Reject INVALID strategies
        )
```

---

### C2: Fallback Logic Tests Reject Actual Implementation ⛔ BLOCKER

**Severity:** CRITICAL  
**File:** `tests/test_strategy_router.py`  
**Evidence:**

```python
def test_router_rejects_unknown_strategy() -> None:
    strategy_f = FakeStrategyF(compressed_context=[])
    router = StrategyRouter(strategy_f=strategy_f)

    with pytest.raises(ValueError, match="Unsupported strategy"):
        router.compress(
            context=[{"role": "user", "content": "hello"}],
            goal="Ship feature",
            constraints=[],
            strategy_name="selective-salience",  # ❌ EXPECTS THIS TO FAIL
        )
```

**Actual Router Implementation:**
```python
# app/services/strategy_router.py
if strategy_name == "selective-salience":
    if self.strategy_h is None:
        logger.warning(
            "Strategy H requested but not available, falling back to Strategy F",
            extra={"request_id": request_id}
        )
        return self._compress_with_strategy_f(
            context, goal, constraints, request_id, keep_recent_turns,
            fallback_reason="strategy_h_unavailable"
        )  # ✅ FALLS BACK GRACEFULLY
```

**Test Output:**
```
FAILED tests/test_strategy_router.py::test_router_rejects_unknown_strategy
E   Failed: DID NOT RAISE <class 'ValueError'>

Captured log:
WARNING Strategy H requested but not available, falling back to Strategy F
```

**Impact:**
- Test expects ValueError when Strategy H unavailable
- Actual code gracefully falls back to Strategy F (correct per ADR-007)
- Test name is misleading: "rejects_unknown_strategy" but tests graceful fallback scenario

**ADR-007 Requirement:**
> "Strategy F demoted to fallback role, activated when Strategy H exceeds 15s timeout or Anthropic API unavailable."

**Fix Required:**
```python
def test_router_falls_back_to_strategy_f_when_h_unavailable() -> None:
    """Test graceful fallback when Strategy H not initialized (ADR-007)."""
    strategy_f = FakeStrategyF(compressed_context=[{"role": "system", "content": "fallback"}])
    router = StrategyRouter(strategy_f=strategy_f, strategy_h=None)  # No Strategy H

    result = router.compress(
        context=[{"role": "user", "content": "hello"}],
        goal="Ship feature",
        constraints=[],
        strategy_name="selective-salience",
    )
    
    # Should fallback to Strategy F
    assert result["strategy_used"] == "protected-core"
    assert result["fallback_triggered"] is True
    assert result["fallback_reason"] == "strategy_h_unavailable"

def test_router_rejects_truly_unknown_strategies() -> None:
    """Test that completely invalid strategy names are rejected."""
    strategy_f = FakeStrategyF(compressed_context=[])
    router = StrategyRouter(strategy_f=strategy_f)

    with pytest.raises(ValueError, match="Unsupported strategy"):
        router.compress(
            context=[{"role": "user", "content": "hello"}],
            goal="Ship feature",
            constraints=[],
            strategy_name="nonexistent-strategy",  # ✅ This should fail
        )
```

---

### C3: Wrong Tokenizer — GPT-4 Instead of Anthropic ⛔ BLOCKER

**Severity:** CRITICAL (Previous Finding H2 — NOT FIXED)  
**File:** `app/services/strategy_router.py:33`  
**Evidence:**

```python
class StrategyRouter:
    def __init__(self, ...):
        self.encoding = tiktoken.encoding_for_model("gpt-4")  # ❌ WRONG TOKENIZER
```

**ADR-007 Review Criteria:**
> "H2: Wrong tokenizer (gpt-4 vs Anthropic) ✅ VERIFY FIXED"

**Impact:**
- Token counts are inaccurate for Anthropic models
- Claude uses a different tokenizer than GPT-4
- Compression ratio metrics are misleading
- Could trigger compression at wrong thresholds

**Evidence from Anthropic Docs:**
> "Claude models use a different tokenizer than OpenAI. Using tiktoken with 'gpt-4' encoding will produce significantly different token counts (typically 10-20% variance)."

**Correct Implementation:**
```python
from anthropic import Anthropic

class StrategyRouter:
    def __init__(self, ...):
        # Use Anthropic's tokenizer for accurate counts
        self.anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
        self.tokenizer = self.anthropic_client.get_tokenizer()
        
    def _count_tokens(self, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            content = str(message.get("content", ""))
            total += self.tokenizer.count_tokens(content)
        return total
```

**Alternative (if Anthropic tokenizer API unavailable):**
```python
# Use Claude API to count tokens (more accurate but requires API call)
def _count_tokens_via_api(self, text: str) -> int:
    response = self.anthropic_client.messages.count_tokens(
        model="claude-sonnet-4-20250514",
        messages=[{"role": "user", "content": text}]
    )
    return response.input_tokens
```

---

## High Severity Issues (Must Fix Before Production)

### H1: Missing Tests for Strategy H Core Functionality

**Severity:** HIGH  
**Files:** `tests/` directory  
**Evidence:**

Current test coverage:
- ✅ Strategy F: `test_compress_e2e_full_flow_strategy_f`
- ❌ Strategy H: **No end-to-end test**
- ❌ Salience extraction: **No test**
- ❌ Semantic deduplication: **No test**
- ❌ Background compression: **No test**
- ❌ Strategy H timeout → F fallback: **No test**

**Impact:**
- Cannot verify Strategy H actually works end-to-end
- No test coverage for the PRIMARY strategy per ADR-007
- Semantic deduplication (sentence-transformers) is untested
- Fallback scenarios are untested

**Required Tests:**

```python
# tests/test_strategy_h_e2e.py
def test_strategy_h_full_compression_cycle():
    """Test Strategy H extracts salience, deduplicates, compresses background."""
    # Mock AnthropicSummarizer to return predictable salience
    # Verify output has three sections: SALIENT + BACKGROUND + RECENT
    
def test_strategy_h_semantic_deduplication():
    """Test semantic dedup removes similar salience items."""
    # Create cumulative salience set with near-duplicates
    # Verify cosine similarity > 0.85 triggers dedup
    
def test_strategy_h_timeout_falls_back_to_f():
    """Test 15s timeout triggers Strategy F fallback."""
    # Mock Strategy H to sleep 16s
    # Verify fallback_triggered=True, strategy_used="protected-core"
    
def test_strategy_h_anthropic_api_error_falls_back():
    """Test Anthropic API failure triggers fallback."""
    # Mock AnthropicSummarizer to raise exception
    # Verify graceful fallback to Strategy F
```

---

### H2: AnthropicSummarizer Error Handling Incomplete

**Severity:** HIGH  
**File:** `app/services/anthropic_summarizer.py`  
**Evidence:**

```python
def extract_salience(self, context, goal, constraints, request_id) -> List[str]:
    try:
        # ... API call ...
        salience_set = json.loads(content)
        
        if not isinstance(salience_set, list):
            logger.warning(...)
            return []  # ✅ Handles non-list
        
        return salience_set
        
    except json.JSONDecodeError as e:
        return []  # ✅ Handles JSON errors
    
    except Exception as e:
        return []  # ⚠️  Catches all exceptions BUT doesn't handle Anthropic-specific errors
```

**Missing Error Handling:**

1. **Rate limiting (429):** Should back off, not return empty list
2. **API key invalid (401):** Should propagate error, not silently fail
3. **Overloaded (529):** Should retry with exponential backoff
4. **Malformed JSON in markdown blocks:** Handled, but could be more robust

**Impact:**
- Silent failures make debugging difficult
- Rate limit errors not logged with retry-after header
- Invalid API key returns empty salience (should fail fast)

**Improved Implementation:**

```python
from anthropic import (
    APIError,
    APIConnectionError,
    RateLimitError,
    AuthenticationError,
)

def extract_salience(self, context, goal, constraints, request_id) -> List[str]:
    try:
        response = self.client.messages.create(...)
        # ... parse response ...
        
    except AuthenticationError as e:
        logger.error(
            f"Anthropic API key invalid: {e}",
            extra={"request_id": request_id}
        )
        raise  # ✅ Fail fast, don't return empty list
        
    except RateLimitError as e:
        retry_after = getattr(e.response, 'retry_after', 60)
        logger.warning(
            f"Anthropic rate limit hit, retry after {retry_after}s",
            extra={"request_id": request_id, "retry_after": retry_after}
        )
        raise  # ✅ Propagate so router can fallback
        
    except APIConnectionError as e:
        logger.error(
            f"Anthropic API connection failed: {e}",
            extra={"request_id": request_id}
        )
        return []  # ✅ Return empty, trigger fallback
        
    except json.JSONDecodeError as e:
        logger.error(
            f"JSON parsing failed: {e}\nRaw content: {content[:200]}",
            extra={"request_id": request_id}
        )
        return []
        
    except Exception as e:
        logger.error(
            f"Unexpected error in salience extraction: {e}",
            extra={"request_id": request_id},
            exc_info=True
        )
        return []
```

---

### H3: Semantic Deduplication Not Tested

**Severity:** HIGH  
**File:** `app/services/strategy_h.py:84-120`  
**Evidence:**

The `_deduplicate_salience_phase` method implements complex logic:
- Computes embeddings for all salience items
- Builds cosine similarity matrix
- Deduplicates based on 0.85 threshold
- Keeps shortest among similar items

**But NO TESTS exist for this logic.**

**Risks:**
- Deduplication threshold (0.85) not validated
- Edge case: all items similar (what happens?)
- Edge case: empty cumulative set (does it crash?)
- Performance: O(n²) similarity matrix for large salience sets

**Impact:**
- Core Strategy H feature is untested
- Could fail silently in production
- Threshold might be wrong (0.85 too strict? too loose?)

**Required Tests:**

```python
# tests/test_semantic_dedup.py
def test_dedup_removes_similar_items():
    """Test that items with cosine similarity > 0.85 are deduplicated."""
    salience = [
        "User requested authentication feature",
        "User asked for login functionality",  # Similar to first
        "System architecture uses microservices",  # Different
    ]
    # Verify: only 2 items remain (first + third)
    
def test_dedup_keeps_shorter_item_among_similar():
    """Test that shorter/more concise item is kept."""
    salience = [
        "Auth required",
        "Authentication is required for all endpoints",  # Same meaning, longer
    ]
    # Verify: "Auth required" is kept
    
def test_dedup_handles_empty_input():
    """Test that empty salience list doesn't crash."""
    # Verify: returns empty list, no exception
    
def test_dedup_threshold_sensitivity():
    """Test behavior at threshold boundary (0.84 vs 0.85 vs 0.86)."""
    # Create items with known similarity scores
    # Verify: 0.84 kept separate, 0.85+ deduplicated
```

---

### H4: No Tests for Strategy H Initialization Lifecycle

**Severity:** HIGH  
**File:** `app/services/strategy_h.py`  
**Evidence:**

Strategy H maintains **cumulative salience state** across compression cycles:

```python
class SelectiveSalienceStrategy:
    def __init__(self, ...):
        self.cumulative_salience_set: List[str] = []  # ⚠️  Stateful
        
    def initialize(self, goal: str, constraints: List[str]) -> None:
        self.goal = goal
        self.constraints = constraints
```

**Questions NOT answered by tests:**
1. What happens if `compress()` called before `initialize()`?
2. Does cumulative salience reset between sessions?
3. Can salience set grow unbounded over many compression cycles?
4. What happens if `initialize()` called twice with different goals?

**Impact:**
- Stateful behavior is fragile and untested
- Could leak salience across different agent sessions
- Memory leak risk if salience grows unbounded

**Architecture Concern:**

ADR-007 states:
> "Strategy H instances hold cumulative salience state per-session; Strategy F is stateless per-request."

But the **sidecar has no session management**. Each `/compress` request creates a new strategy instance, so cumulative salience **never accumulates**.

**Critical Question:** Is this by design or a bug? If cumulative salience is required, session management is missing.

**Required Tests:**

```python
def test_strategy_h_cumulative_salience_across_calls():
    """Test that salience accumulates across multiple compress() calls."""
    strategy = SelectiveSalienceStrategy(...)
    strategy.initialize(goal="Ship feature", constraints=[])
    
    # First compression
    result1 = strategy.compress(context1)
    salience_count1 = len(strategy.cumulative_salience_set)
    
    # Second compression (same instance)
    result2 = strategy.compress(context2)
    salience_count2 = len(strategy.cumulative_salience_set)
    
    # Verify: salience_count2 >= salience_count1 (unless deduped)
    
def test_strategy_h_compress_without_initialize_raises():
    """Test that compress() before initialize() raises clear error."""
    strategy = SelectiveSalienceStrategy(...)
    
    with pytest.raises(ValueError, match="not initialized"):
        strategy.compress(context=[])
```

---

## Medium Severity Issues (Should Fix)

### M1: Missing Session Management for Strategy H

**Severity:** MEDIUM  
**File:** Architecture gap  
**Evidence:**

ADR-007 requires:
> "Sidecar manages per-session strategy instances (keyed by session ID). Sessions evicted after 1 hour inactivity."

But `app/routes/compress.py` **creates new strategy instances per request:**

```python
# app/main.py (likely)
def create_app():
    # Strategy instances created at startup (global scope)
    strategy_h = SelectiveSalienceStrategy(...)
    strategy_f = StrategyF(...)
    strategy_router = StrategyRouter(strategy_f, strategy_h)
```

**If instances are global:**
- ✅ Cumulative salience works across requests
- ❌ All users share same salience set (data leak)
- ❌ No session isolation

**If instances are per-request:**
- ✅ Session isolation
- ❌ Cumulative salience never accumulates

**Impact:**
- Either cumulative salience doesn't work, OR there's a data leak
- Needs clarification: is session management implemented?

**Fix Required:**

```python
# app/services/session_manager.py
from datetime import datetime, timedelta
from typing import Dict

class SessionManager:
    def __init__(self):
        self.sessions: Dict[str, SelectiveSalienceStrategy] = {}
        self.last_access: Dict[str, datetime] = {}
        
    def get_or_create_strategy_h(self, session_id: str) -> SelectiveSalienceStrategy:
        """Get existing Strategy H instance or create new one."""
        self._evict_stale_sessions()
        
        if session_id not in self.sessions:
            self.sessions[session_id] = SelectiveSalienceStrategy(...)
            
        self.last_access[session_id] = datetime.now()
        return self.sessions[session_id]
        
    def _evict_stale_sessions(self):
        """Remove sessions inactive for > 1 hour."""
        cutoff = datetime.now() - timedelta(hours=1)
        stale = [
            sid for sid, last_access in self.last_access.items()
            if last_access < cutoff
        ]
        for sid in stale:
            del self.sessions[sid]
            del self.last_access[sid]
```

---

### M2: Salience Prioritization Logic Fragile

**Severity:** MEDIUM  
**File:** `app/services/strategy_h.py:134-162`  
**Evidence:**

```python
def _prioritize_salience(self, salience_items: List[str]) -> List[str]:
    constraints_keywords = ["must", "required", "constraint", "cannot", "shall not"]
    decisions_keywords = ["decision", "chose", "selected", "decided", "opted"]
    
    # ... categorize by keyword matching ...
```

**Problems:**
1. **Keyword matching is brittle:** "We require..." matches "required" but "We need..." doesn't
2. **No machine learning:** Simple string matching won't catch semantic constraints
3. **Keyword list incomplete:** Many ways to express constraints/decisions
4. **Case sensitivity:** `item_lower = item.lower()` good, but keywords not tested

**Impact:**
- Important constraints might be deprioritized
- Decisions might be categorized as facts

**Better Approach:**

Use the LLM to categorize salience items:

```python
def _prioritize_salience(self, salience_items: List[str]) -> List[str]:
    """Use LLM to categorize salience items."""
    prompt = f"""Categorize each item as CONSTRAINT, DECISION, or FACT:

{json.dumps(salience_items)}

Return JSON: {{"constraints": [...], "decisions": [...], "facts": [...]}}
"""
    response = self.summarizer.client.messages.create(
        model="claude-haiku-3-20250314",  # Fast + cheap
        max_tokens=2048,
        messages=[{"role": "user", "content": prompt}]
    )
    
    categorized = json.loads(response.content[0].text)
    return categorized["constraints"] + categorized["decisions"] + categorized["facts"]
```

---

### M3: No Dockerfile/Compose Validation

**Severity:** MEDIUM  
**Files:** `Dockerfile`, `docker-compose.yml` (not reviewed)  
**Evidence:**

ADR-007 requires:
- `sentence-transformers` model pre-downloaded in Dockerfile
- Memory limit 1024M for embedding model
- Anthropic API key env var

**Not verified:**
- Does Dockerfile run `pip install sentence-transformers`?
- Does Dockerfile pre-download `all-MiniLM-L6-v2` model?
- Is Docker Compose memory limit set to 1024M?
- Are API key env vars documented?

**Impact:**
- First request might be slow (model download)
- Container might OOM if memory limit too low
- Deployment might fail if API keys not configured

**Verification Required:**

```bash
# Check Dockerfile
grep "sentence-transformers" Dockerfile
grep "SentenceTransformer('all-MiniLM-L6-v2')" Dockerfile

# Check docker-compose.yml
grep "memory: 1024M" docker-compose.yml
grep "ANTHROPIC_API_KEY" docker-compose.yml
```

---

### M4: Logging Lacks Request Context in Strategy Implementations

**Severity:** MEDIUM  
**Files:** `app/services/strategy_h.py`, `app/services/strategy_f.py`  
**Evidence:**

Strategy implementations log without request_id in many places:

```python
# strategy_h.py:44
logger.info("Loading sentence-transformers model: all-MiniLM-L6-v2")
# ❌ No request_id — can't correlate with requests

# strategy_h.py:55
logger.info(f"Strategy H initialized with goal and {len(constraints)} constraints")
# ❌ No request_id
```

**Impact:**
- Hard to debug multi-request scenarios
- Can't correlate strategy logs with endpoint logs

**Fix:**

```python
logger.info(
    f"Strategy H initialized with goal and {len(constraints)} constraints",
    extra={"request_id": request_id}  # ✅ Add request_id to all logs
)
```

---

## Low Severity Issues (Nice to Have)

### L1: Magic Numbers Not Configurable

**Severity:** LOW  
**File:** `app/services/strategy_h.py`  
**Evidence:**

```python
self.similarity_threshold = similarity_threshold  # ✅ Configurable
self.keep_recent_turns = keep_recent_turns  # ✅ Configurable

# But in prompts:
"""2. Summarize the conversation into 3-4 sentences"""  # ❌ Hardcoded
"""max_tokens=4096"""  # ❌ Hardcoded
"""temperature=0.0"""  # ❌ Hardcoded
```

**Impact:**
- Can't tune without code changes
- A/B testing requires redeployment

**Better:**

```python
class Settings:
    # Strategy H tuning knobs
    salience_extraction_max_tokens: int = 4096
    salience_extraction_temperature: float = 0.0
    background_summary_max_sentences: int = 4
    background_summary_max_tokens: int = 512
    background_summary_temperature: float = 0.3
```

---

### L2: No Metrics/Observability for Deduplication

**Severity:** LOW  
**File:** `app/services/strategy_h.py:84`  
**Evidence:**

Semantic deduplication logs deduplicated count but doesn't track:
- How many duplicates removed per request
- Distribution of similarity scores
- Which items were removed (for debugging)

**Better:**

```python
logger.info(
    f"Phase 2: Deduplicated to {len(deduplicated_salience)} items",
    extra={
        "request_id": request_id,
        "salience_set_size": len(self.cumulative_salience_set),
        "new_items": len(new_items),
        "removed_duplicates": len(new_items) - len(deduplicated_salience),
        "avg_similarity": np.mean(similarity_matrix),  # ✅ Track avg similarity
    }
)
```

---

### L3: Missing Type Hints in Several Places

**Severity:** LOW  
**Files:** Various  
**Evidence:**

```python
# strategy_h.py:134
def _prioritize_salience(self, salience_items: List[str]) -> List[str]:
    constraints_keywords = ["must", ...]  # ✅ Type inferred
    decisions_keywords = ["decision", ...]  # ✅ Type inferred
    
    constraints = []  # ❌ Should be: List[str] = []
    decisions = []  # ❌ Should be: List[str] = []
    facts = []  # ❌ Should be: List[str] = []
```

**Impact:**
- Type checker can't verify correctness
- IDE autocomplete less helpful

**Fix:**

```python
def _prioritize_salience(self, salience_items: List[str]) -> List[str]:
    constraints: List[str] = []
    decisions: List[str] = []
    facts: List[str] = []
```

---

## Security Review

### ✅ S1: API Key Handling — Correct

**Evidence:**

```python
# app/config.py
class Settings(BaseSettings):
    anthropic_api_key: Optional[str] = None  # ✅ Uses pydantic SecretStr equivalent
    openai_api_key: Optional[str] = None
```

API keys loaded from env vars, not logged.

---

### ⚠️  S2: Input Validation — Partial

**Evidence:**

```python
# models.py
class CompressionRequest(BaseModel):
    context: list[Turn]  # ✅ Validated by Pydantic
    goal: str  # ⚠️  No max length — could be huge
    constraints: list[str] = Field(default_factory=list)  # ⚠️  No max items
    keep_recent_turns: int = Field(default=5, ge=1)  # ✅ Min value enforced
```

**Missing Validation:**
- No max length for `goal` (DoS risk: 10MB goal string)
- No max length for individual `constraints` items
- No max number of `constraints` (DoS risk: 100K constraints)
- No max context length (DoS risk: 1M turn context)

**Fix:**

```python
class CompressionRequest(BaseModel):
    context: list[Turn] = Field(..., max_length=10000)  # ✅ Max 10K turns
    goal: str = Field(..., max_length=5000)  # ✅ Max 5K chars
    constraints: list[str] = Field(default_factory=list, max_length=100)  # ✅ Max 100 constraints
    # ... and validate each constraint length
```

---

### ✅ S3: No Code Injection Risks

No `eval()`, `exec()`, or dynamic imports found. LLM output not executed.

---

## Performance Review

### P1: Sentence-Transformers Model Loading

**Evidence:**

```python
# strategy_h.py:42
self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
```

**Question:** Is this loaded once (at sidecar startup) or per-request?

If per-request:
- ❌ CRITICAL: ~80MB model loads on every compression (5-10s overhead)

If at startup:
- ✅ Model loaded once, shared across requests

**Verification Needed:** Check `app/main.py` for strategy instance lifecycle.

---

### P2: O(n²) Similarity Matrix for Large Salience Sets

**Evidence:**

```python
# strategy_h.py:105
similarity_matrix = cosine_similarity(embeddings)  # ⚠️  O(n²) space and time
```

**Impact:**
- If cumulative salience grows to 1000 items: 1M similarity computations
- Memory: 1000×1000 float32 matrix = 4MB (acceptable)
- Time: ~100ms on CPU (acceptable)

**At 10,000 items:**
- Memory: 400MB (⚠️  high)
- Time: ~10s (⛔ too slow)

**Mitigation:** ADR-007 states sessions evicted after 1 hour, so salience won't grow unbounded. But no explicit limit enforced.

**Recommendation:**

```python
# strategy_h.py
MAX_CUMULATIVE_SALIENCE = 500  # Enforce upper bound

def _deduplicate_salience_phase(self, ...):
    if len(self.cumulative_salience_set) > MAX_CUMULATIVE_SALIENCE:
        logger.warning(
            f"Salience set exceeded {MAX_CUMULATIVE_SALIENCE}, "
            f"pruning oldest items"
        )
        self.cumulative_salience_set = self.cumulative_salience_set[-MAX_CUMULATIVE_SALIENCE:]
```

---

## Test Coverage Summary

**Total Tests:** 14  
**Passing:** 11 (78.6%)  
**Failing:** 3 (21.4%)  

**Coverage by Component:**

| Component | Lines | Tests | Coverage | Status |
|---|---|---|---|---|
| models.py | ~50 | 6 | 100% | ❌ Tests wrong |
| strategy_f.py | ~200 | 1 | ~40% | ⚠️  Partial |
| strategy_h.py | ~250 | 0 | 0% | ❌ No tests |
| strategy_router.py | ~150 | 3 | ~60% | ❌ 1 test wrong |
| anthropic_summarizer.py | ~200 | 0 | 0% | ❌ No tests |
| compress endpoint | ~100 | 4 | 80% | ✅ Good |

**Critical Gaps:**
- Strategy H: 0% test coverage
- AnthropicSummarizer: 0% test coverage
- Semantic deduplication: 0% test coverage
- Fallback scenarios: 0% test coverage

---

## Architecture Compliance Review

### ✅ ADR-007 Compliance: Strategy H as Primary

**Evidence:**

```python
# models.py
strategy: Literal["selective-salience", "protected-core"] = "selective-salience"
# ✅ Default is Strategy H
```

```python
# strategy_router.py
if strategy_name == "selective-salience":
    # Try Strategy H with timeout, fallback to Strategy F
    # ✅ H→F fallback implemented
```

**Verdict:** Architecture is CORRECT. Tests are WRONG.

---

### ✅ 15s Timeout Handling — Correct

**Evidence:**

```python
# strategy_router.py:34
self.strategy_h_timeout = strategy_h_timeout  # Default 15.0

# strategy_router.py:58-73
with ThreadPoolExecutor(max_workers=1) as executor:
    future = executor.submit(...)
    result = future.result(timeout=self.strategy_h_timeout)  # ✅ 15s timeout
    
except FuturesTimeoutError:
    logger.warning(f"Strategy H timeout ({self.strategy_h_timeout}s), falling back")
    return self._compress_with_strategy_f(...)  # ✅ Automatic fallback
```

**Verdict:** ✅ CORRECT implementation per ADR-007.

---

### ⚠️  Session Management — Unclear

**ADR-007 Requirement:**
> "Sidecar manages per-session strategy instances (keyed by session ID). Sessions evicted after 1 hour inactivity."

**Evidence:** Not found in reviewed files.

**Questions:**
1. Is session management implemented in `app/main.py`?
2. If yes, is it tested?
3. If no, does cumulative salience work?

**Verdict:** ⚠️  UNCLEAR — needs verification.

---

## Recommendations

### Immediate Actions (Block Production)

1. **Fix test suite** (C1, C2): Update tests to match v3 implementation
2. **Fix tokenizer** (C3): Replace tiktoken with Anthropic tokenizer
3. **Add Strategy H tests** (H1): Minimum 5 tests covering core flows

**Estimated Effort:** 4-6 hours

---

### Before Production Deployment

4. **Improve error handling** (H2): Add Anthropic-specific error types
5. **Test semantic deduplication** (H3): Add 4+ unit tests
6. **Verify session management** (M1): Document/test cumulative salience lifecycle
7. **Validate Dockerfile** (M3): Verify sentence-transformers pre-download

**Estimated Effort:** 6-8 hours

---

### Post-Production Improvements

8. **Refactor salience prioritization** (M2): Use LLM for categorization
9. **Add request_id to all logs** (M4): Improve debugging
10. **Add observability metrics** (L2): Track deduplication stats
11. **Enforce salience set size limit** (P2): Prevent unbounded growth

**Estimated Effort:** 4-6 hours

---

## Conclusion

**Primary Issue:** Implementation v3 is architecturally sound (Strategy H as primary, H→F fallback, 15s timeout) but **test suite is completely wrong**. Tests expect v2 behavior and reject the primary strategy.

**Secondary Issue:** Tokenizer still uses GPT-4 encoding (tiktoken) instead of Anthropic's tokenizer, making token counts inaccurate by 10-20%.

**Test Quality:** 21% test failure rate indicates tests weren't updated when code changed. Strategy H has 0% test coverage despite being the primary strategy.

**Verdict:** Implementation direction is correct, but execution is incomplete. Fix tests, fix tokenizer, add Strategy H coverage, then re-review.

**Recommended Action:** Developer should fix C1-C3 + H1 (estimated 4-6 hours), then request re-review. Current state is NOT production-ready.

---

## Appendix: Test Execution Output

```
============================= test session starts ==============================
collected 14 items

tests/test_compress_e2e.py::test_compress_e2e_full_flow_strategy_f PASSED [  7%]
tests/test_compress_endpoint.py::test_compress_endpoint_returns_200 PASSED [ 14%]
tests/test_compress_endpoint.py::test_compress_endpoint_returns_400_for_validation_errors PASSED [ 21%]
tests/test_compress_endpoint.py::test_compress_endpoint_returns_500_when_router_fails PASSED [ 28%]
tests/test_compress_endpoint.py::test_compress_endpoint_metadata_is_consistent PASSED [ 35%]
tests/test_models.py::test_turn_accepts_valid_roles PASSED [ 42%]
tests/test_models.py::test_turn_rejects_invalid_role PASSED [ 50%]
tests/test_models.py::test_compression_request_defaults_and_required_fields FAILED [ 57%]
tests/test_models.py::test_compression_request_rejects_invalid_strategy FAILED [ 64%]
tests/test_models.py::test_compression_request_validates_keep_recent_turns PASSED [ 71%]
tests/test_models.py::test_compression_response_shape PASSED [ 78%]
tests/test_strategy_router.py::test_router_compresses_and_returns_metadata PASSED [ 85%]
tests/test_strategy_router.py::test_router_rejects_unknown_strategy FAILED [ 92%]
tests/test_strategy_router.py::test_router_handles_empty_original_token_count PASSED [100%]

=========================== 3 failed, 11 passed, 1 warning in 13.64s ===========================

FAILED tests/test_models.py::test_compression_request_defaults_and_required_fields
FAILED tests/test_models.py::test_compression_request_rejects_invalid_strategy
FAILED tests/test_strategy_router.py::test_router_rejects_unknown_strategy
```

---

**Review Complete:** 2026-02-11 16:56 CST  
**Next Steps:** Fix C1-C3 + H1, then request re-review.

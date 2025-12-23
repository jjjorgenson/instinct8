# SFHM Architecture

## Overview

SFHM (Salience-First Hierarchical Memory) is a 5-layer memory architecture designed to prevent goal drift in long-running LLM agent conversations.

## The Problem

When LLM context windows fill up, traditional compression strategies cause:
- **Goal drift**: Agent forgets original objectives
- **Constraint loss**: Hard constraints are summarized away
- **Context degradation**: Important details lost to aggressive compression

SFHM solves this by:
1. Protecting goals and constraints in a dedicated layer (never compressed)
2. Using Agent-as-Judge to identify truly important information
3. Organizing context hierarchically by importance and recency

## 5-Layer Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    SFHM Memory System                        │
├─────────────────────────────────────────────────────────────┤
│  L1 TaskIntent (10%)   │ Goals & Constraints - PROTECTED    │
│                        │ Never compressed, always included  │
├─────────────────────────────────────────────────────────────┤
│  L2 SalienceCore (25%) │ Agent-as-Judge Extracted Items     │
│                        │ High-value information identified  │
│                        │ by LLM judge                       │
├─────────────────────────────────────────────────────────────┤
│  L3 CodeGraph (15%)    │ Structured Code Knowledge          │
│                        │ Functions, classes, relationships  │
├─────────────────────────────────────────────────────────────┤
│  L4 WorkStream (20%)   │ Active Context & Recent Turns      │
│                        │ Last N turns, current work items   │
├─────────────────────────────────────────────────────────────┤
│  L5 Episodes (30%)     │ Compressed History                 │
│                        │ Summarized past conversations      │
└─────────────────────────────────────────────────────────────┘
```

### L1: TaskIntent (10% budget)

**Purpose**: Protect the agent's mission

**Contents**:
- Original goal statement
- Hard constraints (must-haves)
- Success criteria
- Goal evolution history

**Compression**: NEVER - this layer is sacred

### L2: SalienceCore (25% budget)

**Purpose**: Preserve important information identified by Agent-as-Judge

**Contents**:
- Key decisions made
- Important facts discovered
- User preferences
- Critical context

**Compression**: Deduplicate, merge similar items, remove stale entries

### L3: CodeGraph (15% budget)

**Purpose**: Maintain structured code knowledge

**Contents**:
- Function signatures
- Class hierarchies
- File relationships
- API contracts

**Compression**: Prune unused entities, merge related items

### L4: WorkStream (20% budget)

**Purpose**: Keep active context available

**Contents**:
- Recent conversation turns
- Active files
- Current task state
- Pending items

**Compression**: Trim oldest turns, archive completed items

### L5: Episodes (30% budget)

**Purpose**: Preserve historical context

**Contents**:
- Compressed conversation summaries
- Past decisions
- Resolved issues

**Compression**: Further summarize, archive low-salience episodes

## Agent-as-Judge

The key innovation in SFHM is using an LLM as a judge to identify salient information.

```python
# Simplified salience extraction
for turn in new_turns:
    salience_items = llm.extract(
        prompt=f"""
        Given the goal: {goal}
        And constraints: {constraints}

        What information from this turn should be preserved?
        {turn.content}
        """,
        model="gpt-4o"
    )
    salience_core.add(salience_items)
```

This ensures the most goal-relevant information is preserved, not just recent information.

## Compression Flow

```
New Turn Arrives
       │
       ▼
┌──────────────────┐
│  Ingest to L4    │ (WorkStream)
│  Extract to L3   │ (CodeGraph)
│  Batch for L2    │ (SalienceCore)
└────────┬─────────┘
         │
         ▼
   Budget Check
         │
    Over 85%?
     │      │
    No     Yes
     │      │
     │      ▼
     │  ┌──────────────────┐
     │  │   Compression    │
     │  │   L4 → L3 → L2   │
     │  │   → L5 (last)    │
     │  └────────┬─────────┘
     │           │
     ▼           ▼
   Continue   Target 70%
```

## Performance Results

| Metric | SFHM | Codex Baseline |
|--------|------|----------------|
| Goal Coherence (120 turns) | 100% | 77% |
| Constraint Recall | 100% | 70% |
| Compression Ratio | 2-3% | 11% |

## Backend Options

### Python Backend (sfhm-py)
- Pure Python implementation
- Easy to debug and modify
- Good for development

### Rust Backend (sfhm-rs)
- 10-50x faster token counting
- Lower memory footprint
- Recommended for production

Both backends implement the same interface and produce identical results.

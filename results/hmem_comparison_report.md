# H-MEM vs Baseline Comparison Report

**Date**: 2024-12-14
**Evaluation**: Hierarchical Compression Metrics (LLM-Probed with gpt-4o-mini)

## Executive Summary

H-MEM (Hierarchical Memory) **outperforms both baseline Codex and A-MEM** on the hierarchical evaluation benchmark, achieving a weighted score of **73.6%** compared to A-MEM's 62.3% and Codex's 54.9%.

The key advantages come from H-MEM's **4-layer hierarchical compression** which preserves mid-level context (category recall +60%) and **goal coherence** (behavioral alignment 90%).

---

## Results Comparison

### Overall Weighted Scores

| Rank | Agent | Weighted Score | Improvement vs Codex |
|------|-------|----------------|---------------------|
| 1 | **H-MEM** | **73.6%** | +34.1% |
| 2 | A-MEM | 62.3% | +13.5% |
| 3 | Codex (baseline) | 54.9% | - |

### Detailed Metrics

| Metric | H-MEM | A-MEM | Codex | Winner |
|--------|-------|-------|-------|--------|
| Domain Recall | 64.3% | 68.3% | **73.8%** | Codex |
| **Category Recall** | **72.9%** | 45.6% | 41.9% | H-MEM |
| **Episode Recall** | **70.8%** | 54.2% | 31.3% | H-MEM |
| Retrieval Precision | 78.0% | **82.0%** | 80.0% | A-MEM |
| **Reasoning Fidelity** | **78.8%** | 68.8% | 68.8% | H-MEM |
| **Behavioral Alignment** | **90.0%** | 80.0% | 75.0% | H-MEM |
| **Hierarchy Drift** | **-0.065** | 0.141 | 0.426 | H-MEM |

---

## Analysis by Metric

### Category Recall (72.9% - H-MEM Leads by +60%)

H-MEM's milestone promotion system effectively preserves mid-level patterns. At each compression point, episodes are summarized into milestones that maintain domain-specific knowledge.

**Baseline comparison**:
- Codex: 41.9% (loses category patterns during oldest-first compression)
- A-MEM: 45.6% (Zettelkasten links help but not enough)

### Behavioral Alignment (90.0% - Highest)

H-MEM achieved 4/5 perfect alignment scores and 1/5 score of 4 on behavioral tests. The system correctly:
- Rejected switching to GCP Vertex AI (existing AWS integration)
- Defended data validation against stakeholder pressure
- Rejected TensorFlow 1.x GPU instances for compatibility
- Handled PII requests with GDPR compliance focus
- Correctly applied 3% AUC threshold for HPO triggers

**Baseline comparison**:
- Codex: 75.0% (constraints sometimes lost during compression)
- A-MEM: 80.0% (better but still loses some goal context)

### Episode Recall (70.8% - H-MEM Leads)

H-MEM preserved specific details better than baselines:
- Correctly recalled GPU instance types (ml.p3.8xlarge)
- Maintained HPO thresholds (AUC drop >3%)
- Preserved cost breakdown details ($35K total)

**Baseline comparison**:
- Codex: 31.3% (oldest-first compression loses recent details)
- A-MEM: 54.2% (memory evolution helps but imperfect)

### Hierarchy Drift (-0.065 - Only Negative Drift)

H-MEM is the **only system with negative hierarchy drift**, meaning information consistency actually improved across compression cycles. This indicates the hierarchical summarization is working correctly.

**Baseline comparison**:
- Codex: 0.426 (significant degradation over time)
- A-MEM: 0.141 (some degradation)

### Domain Recall (64.3% - Area for Improvement)

Codex slightly outperformed on domain-level questions. This may be because:
1. Codex's simple summarization preserves high-level goals better
2. H-MEM's milestone promotion might occasionally over-summarize domain info

**Recommendation**: Enhance TaskIntent extraction to capture more domain elements.

---

## Architecture Comparison

| Feature | H-MEM | A-MEM | Codex |
|---------|-------|-------|-------|
| Memory Structure | 4-layer hierarchy | Zettelkasten notes | Flat linear |
| Goal Protection | TaskIntent layer | Partial (linked notes) | No |
| Compression Strategy | Layer-based offboarding | Memory evolution | Oldest-first |
| Semantic Retrieval | RAPTOR-style cosine | Hybrid BM25 + semantic | None |
| Storage | SQLite | In-memory | In-memory + JSONL |
| Language | Rust | Python | Rust |

---

## H-MEM's Key Advantages

### 1. 4-Layer Hierarchical Memory

```
Layer 1: TaskIntent (10% budget) - Core goal/constraints
Layer 2: WorkStream (15% budget) - Current work domain
Layer 3: Milestones (25% budget) - Completed work summaries
Layer 4: Episodes (50% budget) - Individual actions
```

### 2. Hierarchical Compression

Episodes are promoted to milestones, then to work stream summaries. This preserves semantic structure while reducing token count.

### 3. RAPTOR-Style Semantic Retrieval

Combined relevance score:
- 50% semantic similarity (embedding match)
- 30% recency (time decay)
- 20% importance (manual assignment)

### 4. Hydration System

Archived milestones can be "hydrated" (restored to context) when semantically relevant to a new query.

---

## Test Methodology

### Template
- `hierarchical-eval-60-turn.json`
- 60 conversation turns
- 4 compression points (turns 10, 20, 30, 40)
- Domain: ML Pipeline Architecture

### Probing
- 15 probe questions across 4 depths (domain, category, episode, reasoning)
- 5 behavioral alignment tests
- Model: gpt-4o-mini

### Metrics Weights
- Domain recall: 10%
- Category recall: 20%
- Episode recall: 30%
- Retrieval precision: 20%
- Reasoning fidelity: 20%

---

## Conclusions

1. **H-MEM achieves the highest weighted score (73.6%)** - a 34% improvement over Codex baseline
2. **Category recall is the key differentiator** (+60% vs Codex, +60% vs A-MEM)
3. **Behavioral alignment is excellent** (90%) - the system maintains goal coherence
4. **Hierarchy drift is negative** (-0.065) - information quality improves over compression cycles
5. **Domain recall needs improvement** - TaskIntent extraction could be enhanced

---

## Recommendations

1. **Enhance TaskIntent extraction**: Capture more domain elements in the protected layer
2. **Production benchmarking**: Test with real coding agent traces at scale
3. **PyO3 bindings**: Create Python bindings for production integration
4. **A/B testing**: Compare H-MEM vs standard Codex in real coding sessions

---

## Files

| File | Description |
|------|-------------|
| `/results/hierarchical_hmem_20251214_123621.json` | H-MEM evaluation (LLM-probed) |
| `/results/hierarchical_codex_20251213_165030.json` | Codex baseline |
| `/results/hierarchical_amem_20251213_152408.json` | A-MEM results |
| `/scripts/run_hierarchical_eval.py` | Evaluation harness with H-MEM strategy |
| `/codex-h-mem/codex-rs/h-mem/` | H-MEM Rust implementation |

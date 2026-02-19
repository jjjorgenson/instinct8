"""
Prometheus metrics for compression service.

All metrics are module-level singletons to ensure they persist across requests.
"""
from prometheus_client import Counter, Histogram, Gauge

# Request counters
compression_requests_total = Counter(
    'compression_requests_total',
    'Total number of compression requests',
    ['strategy', 'status']  # Labels: strategy=(selective-salience|protected-core), status=(success|failure|fallback)
)

# Latency histogram
compression_latency_seconds = Histogram(
    'compression_latency_seconds',
    'Compression latency in seconds',
    ['strategy'],
    buckets=[0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0]  # Custom buckets for compression latency
)

# Compression ratio histogram
compression_ratio = Histogram(
    'compression_ratio',
    'Compression ratio (compressed_tokens / original_tokens)',
    ['strategy'],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

# Goal coherence gauge (current value)
goal_coherence_score = Gauge(
    'goal_coherence_score',
    'Current goal coherence score',
    ['strategy']
)

# Fallback counters
fallback_triggered_total = Counter(
    'fallback_triggered_total',
    'Total number of fallback events',
    ['from_strategy', 'to_strategy', 'reason']  # Reason: timeout, api_error, etc.
)

# Strategy H specific
salience_extraction_count = Counter(
    'salience_extraction_count',
    'Number of salience extraction operations'
)

salience_deduplication_removed = Counter(
    'salience_deduplication_removed',
    'Number of salience items removed by deduplication'
)

salience_set_size = Gauge(
    'salience_set_size',
    'Current size of cumulative salience set'
)

# Model usage
model_api_calls_total = Counter(
    'model_api_calls_total',
    'Total number of API calls to LLM providers',
    ['provider', 'model', 'operation']  # provider=(anthropic|openai), operation=(extraction|compression)
)

# Instinct8 Compression Sidecar

FastAPI service used by `instinct8-compaction` plugin to compress context.

## Endpoints

- `POST /compress`
- `GET /health`
- `GET /metrics`

## Quickstart

```bash
cd openclaw-integration/sidecar
cp .env.example .env
# set ANTHROPIC_API_KEY in .env

docker compose up -d --build
curl -sS http://localhost:8765/health
curl -sS http://localhost:8765/metrics
```

## Local run (no Docker)

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8765
```

## Expected `/compress` response shape

```json
{
  "compressed_context": [
    {"role": "system", "content": "..."}
  ],
  "original_tokens": 150000,
  "compressed_tokens": 12000,
  "compression_ratio": 0.08,
  "latency_ms": 2400,
  "strategy": "selective-salience",
  "model": "claude-3-5-haiku-20241022",
  "metadata": {}
}
```

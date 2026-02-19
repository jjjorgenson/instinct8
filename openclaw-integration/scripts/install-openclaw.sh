#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/install-openclaw.sh [options]

Options:
  --percent <int>          Trigger percentage of context window (default: 75)
  --context-window <int>   Context window tokens for percent math (default: 200000)
  --threshold <int>        Explicit threshold tokens (overrides --percent)
  --sidecar-url <url>      Sidecar URL for plugin config (default: http://localhost:8765)
  --strategy <name>        Primary strategy (default: selective-salience)
  --fallback <name>        Fallback strategy (default: protected-core)
  --timeout-ms <int>       Sidecar timeout in ms (default: 18000)
  --retries <int>          Compression retry attempts (default: 2)
  --verbose                Enable plugin verbose logging
  --skip-sidecar           Skip starting the sidecar
  -h, --help               Show this help
EOF
}

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Missing required command: $1" >&2
    exit 1
  fi
}

PERCENT=75
CONTEXT_WINDOW=200000
THRESHOLD=""
SIDECAR_URL="http://localhost:8765"
STRATEGY="selective-salience"
FALLBACK_STRATEGY="protected-core"
TIMEOUT_MS=18000
RETRIES=2
VERBOSE=false
SKIP_SIDECAR=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --percent)
      PERCENT="$2"
      shift 2
      ;;
    --context-window)
      CONTEXT_WINDOW="$2"
      shift 2
      ;;
    --threshold)
      THRESHOLD="$2"
      shift 2
      ;;
    --sidecar-url)
      SIDECAR_URL="$2"
      shift 2
      ;;
    --strategy)
      STRATEGY="$2"
      shift 2
      ;;
    --fallback)
      FALLBACK_STRATEGY="$2"
      shift 2
      ;;
    --timeout-ms)
      TIMEOUT_MS="$2"
      shift 2
      ;;
    --retries)
      RETRIES="$2"
      shift 2
      ;;
    --verbose)
      VERBOSE=true
      shift 1
      ;;
    --skip-sidecar)
      SKIP_SIDECAR=true
      shift 1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$THRESHOLD" ]]; then
  THRESHOLD=$((CONTEXT_WINDOW * PERCENT / 100))
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INTEGRATION_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
PLUGIN_DIR="${INTEGRATION_DIR}/plugin"
SIDECAR_DIR="${INTEGRATION_DIR}/sidecar"

require_cmd openclaw
require_cmd jq
require_cmd npm
if [[ "$SKIP_SIDECAR" == "false" ]]; then
  require_cmd docker
  require_cmd curl
fi

echo "Installing instinct8-compaction plugin from ${PLUGIN_DIR}"
cd "${PLUGIN_DIR}"
npm ci
npm run build
openclaw plugins install "${PLUGIN_DIR}"

if [[ "$SKIP_SIDECAR" == "false" ]]; then
  echo "Starting sidecar from ${SIDECAR_DIR}"
  cd "${SIDECAR_DIR}"
  if [[ ! -f .env && -f .env.example ]]; then
    cp .env.example .env
    echo "Created ${SIDECAR_DIR}/.env from .env.example (set ANTHROPIC_API_KEY if needed)."
  fi
  docker compose up -d --build

  HEALTH_URL="${SIDECAR_URL%/}/health"
  echo "Waiting for sidecar health at ${HEALTH_URL}"
  ok=0
  for _ in $(seq 1 30); do
    if curl -fsS "${HEALTH_URL}" >/dev/null 2>&1; then
      ok=1
      break
    fi
    sleep 1
  done

  if [[ "$ok" -ne 1 ]]; then
    echo "Sidecar health check failed at ${HEALTH_URL}" >&2
    exit 1
  fi
fi

echo "Applying OpenClaw config patch (threshold=${THRESHOLD} tokens)"
HASH="$(openclaw gateway call config.get --json | jq -r '.result.hash')"

PATCH="$(jq -nc \
  --arg sidecarUrl "$SIDECAR_URL" \
  --arg strategy "$STRATEGY" \
  --arg fallbackStrategy "$FALLBACK_STRATEGY" \
  --argjson threshold "$THRESHOLD" \
  --argjson timeout "$TIMEOUT_MS" \
  --argjson retries "$RETRIES" \
  --argjson verbose "$VERBOSE" \
  '{
    plugins: {
      entries: {
        "instinct8-compaction": {
          enabled: true,
          config: {
            sidecarUrl: $sidecarUrl,
            threshold: $threshold,
            strategy: $strategy,
            fallbackStrategy: $fallbackStrategy,
            timeout: $timeout,
            retries: $retries,
            fallbackToStandard: true,
            verbose: $verbose
          }
        }
      }
    }
  }')"

PARAMS="$(jq -nc \
  --arg raw "$PATCH" \
  --arg baseHash "$HASH" \
  --arg note "Enable instinct8-compaction at ${THRESHOLD} tokens" \
  '{raw:$raw, baseHash:$baseHash, note:$note}')"

openclaw gateway call config.patch --json --params "${PARAMS}" >/dev/null

echo "Done."
echo "Plugin: instinct8-compaction enabled"
echo "Threshold: ${THRESHOLD} tokens (${PERCENT}% of ${CONTEXT_WINDOW} if computed)"
echo "Verify:"
echo "  openclaw plugins info instinct8-compaction"
echo "  openclaw plugins list --enabled"
echo "  tail -n 100 ~/.openclaw/logs/gateway.log | rg \"\\[instinct8\\]\""

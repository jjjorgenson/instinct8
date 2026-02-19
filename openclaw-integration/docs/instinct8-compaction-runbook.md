# Instinct8 -> OpenClaw Compaction Runbook

**Date:** 2026-02-19
**Goal:** from fresh clone to "instinct8 compaction enabled in OpenClaw and triggered at X% context usage".

## 1) Clone instinct8

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/jjjorgenson/instinct8.git
cd instinct8
```

## 2) Install + enable integration

Run the helper from this repo:

```bash
cd openclaw-integration
./scripts/install-openclaw.sh --percent 75 --context-window 200000
```

This builds/installs the plugin, starts sidecar, and applies OpenClaw config patch.

## 3) Verify hook and sidecar

```bash
openclaw plugins info instinct8-compaction
openclaw plugins list --enabled
curl -sS http://localhost:8765/health
```

Check runtime logs:

```bash
rg -n "\[instinct8\] (Initializing compression plugin|Threshold exceeded|Compression successful|Falling back to standard OpenClaw compaction)" ~/.openclaw/logs/gateway.log | tail -n 50
```

Expected sequence:

1. `Initializing compression plugin`
2. `Sidecar health check: OK`
3. `Threshold exceeded (...)`
4. `Compression successful: ...`

## 4) Set compaction at target X%

The plugin uses token threshold (`threshold`), not percent directly.

```text
threshold_tokens = floor(context_window_tokens * X / 100)
```

Examples with 200k context window:

- `70%` -> `140000`
- `75%` -> `150000`
- `80%` -> `160000`

To reinstall with a different trigger:

```bash
./scripts/install-openclaw.sh --percent 80 --context-window 200000
```

Or set a direct threshold:

```bash
./scripts/install-openclaw.sh --threshold 160000
```

## 5) Important OpenClaw install path

After `openclaw plugins install`, the plugin is stored at:

- `~/.openclaw/extensions/instinct8-compaction`

Not at:

- `~/.openclaw/plugins/`

## 6) Manual fallback flow (without helper script)

### Build and install plugin

```bash
cd openclaw-integration/plugin
npm ci
npm run build
openclaw plugins install "$(pwd)"
```

### Start sidecar

```bash
cd ../sidecar
cp .env.example .env
# set ANTHROPIC_API_KEY in .env
docker compose up -d --build
curl -sS http://localhost:8765/health
```

### Apply config patch

```bash
HASH="$(openclaw gateway call config.get --json | jq -r '.result.hash')"

PATCH="$(jq -nc '{
  plugins: {
    entries: {
      "instinct8-compaction": {
        enabled: true,
        config: {
          sidecarUrl: "http://localhost:8765",
          threshold: 150000,
          strategy: "selective-salience",
          fallbackStrategy: "protected-core",
          timeout: 18000,
          retries: 2,
          fallbackToStandard: true,
          verbose: false
        }
      }
    }
  }
}')"

openclaw gateway call config.patch --json --params "$(jq -nc \
  --arg raw "$PATCH" \
  --arg baseHash "$HASH" \
  --arg note "Enable instinct8-compaction" \
  '{raw:$raw, baseHash:$baseHash, note:$note}')"
```

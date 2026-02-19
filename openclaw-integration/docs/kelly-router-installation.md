# Kelly Router Integration - Installation Guide

## Prerequisites

1. OpenClaw installed
2. Docker running
3. `openclaw`, `jq`, `npm` available in PATH

## Recommended install path

From the `instinct8` repo root:

```bash
cd openclaw-integration
./scripts/install-openclaw.sh --percent 75 --context-window 200000
```

This will install plugin + sidecar and enable plugin config in OpenClaw.

## Verify Kelly Router wiring

```bash
openclaw plugins info instinct8-compaction
openclaw plugins list --enabled
curl -sS http://localhost:8765/health
```

Check OpenClaw logs for plugin activity:

```bash
rg -n "\[instinct8\]" ~/.openclaw/logs/gateway.log | tail -n 50
```

## Important path

Installed plugin location is:

- `~/.openclaw/extensions/instinct8-compaction`

Not:

- `~/.openclaw/plugins/`

## Troubleshooting

### Plugin not loading

- Re-run install from `openclaw-integration/plugin`
- Confirm plugin exists in `~/.openclaw/extensions/instinct8-compaction`
- Check logs: `tail -n 200 ~/.openclaw/logs/gateway.log`

### Sidecar not healthy

- Check container: `docker compose -f openclaw-integration/sidecar/docker-compose.yml ps`
- Check logs: `docker compose -f openclaw-integration/sidecar/docker-compose.yml logs instinct8-sidecar`
- Verify endpoint: `curl -sS http://localhost:8765/health`

### Compression not triggering

- Lower threshold: `./scripts/install-openclaw.sh --threshold 100000`
- Confirm context length exceeds threshold
- Check logs for `Threshold exceeded` and `Compression successful`

# Instinct8 OpenClaw Integration

This package contains everything needed to run Instinct8 compaction inside OpenClaw:

- `plugin/`: OpenClaw plugin (`instinct8-compaction`) that hooks `before_agent_start`
- `sidecar/`: FastAPI service that performs compaction (`/compress`, `/health`, `/metrics`)
- `scripts/install-openclaw.sh`: one-command install + config patch helper
- `docs/`: detailed runbook and Kelly Router docs

## Quickstart (clone -> enabled)

From the `instinct8` repo root:

```bash
cd openclaw-integration
./scripts/install-openclaw.sh --percent 75 --context-window 200000
```

That will:

1. Build and install plugin from `openclaw-integration/plugin`
2. Start sidecar with Docker from `openclaw-integration/sidecar`
3. Patch OpenClaw config to enable `instinct8-compaction`
4. Set token threshold from your X% target

## Verify

```bash
openclaw plugins info instinct8-compaction
openclaw plugins list --enabled
curl -sS http://localhost:8765/health
rg -n "\\[instinct8\\]" ~/.openclaw/logs/gateway.log | tail -n 50
```

## Important path note

`openclaw plugins install ...` installs to:

- `~/.openclaw/extensions/instinct8-compaction`

It does **not** install to `~/.openclaw/plugins/`.

## Configure X% manually

If your context window is `W` and desired compaction trigger is `X%`:

```text
threshold_tokens = floor(W * X / 100)
```

Example: `W=200000`, `X=75` -> `threshold=150000`.

## More docs

- `openclaw-integration/docs/instinct8-compaction-runbook.md`
- `openclaw-integration/plugin/README.md`
- `openclaw-integration/sidecar/README.md`

# Instinct8 Compaction Plugin for OpenClaw

OpenClaw plugin that monitors context size and triggers Instinct8 sidecar compression before context overflow.

## What it does

- Hooks `before_agent_start`
- Computes token pressure against configured `threshold`
- Calls sidecar `/compress` using `selective-salience` (with fallback strategy)
- Replaces context with compressed context on success

## Install

From this repo:

```bash
cd openclaw-integration/plugin
npm ci
npm run build
openclaw plugins install "$(pwd)"
```

Installed location:

- `~/.openclaw/extensions/instinct8-compaction`

Note: OpenClaw uses `extensions/` for installed plugins, not `~/.openclaw/plugins/`.

## Enable config

Set plugin config under `plugins.entries.instinct8-compaction`:

```json
{
  "plugins": {
    "entries": {
      "instinct8-compaction": {
        "enabled": true,
        "config": {
          "sidecarUrl": "http://localhost:8765",
          "threshold": 150000,
          "strategy": "selective-salience",
          "fallbackStrategy": "protected-core",
          "timeout": 18000,
          "retries": 2,
          "fallbackToStandard": true,
          "verbose": false
        }
      }
    }
  }
}
```

## Development

```bash
npm run build
npm test
```

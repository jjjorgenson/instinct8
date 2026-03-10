# Instinct8 Compaction Plugin for OpenClaw

OpenClaw plugin that rewrites the context window using Instinct8 sidecar compression when OpenClaw runs compaction.

## What it does

- Hooks **`before_compaction`** (pre-compaction). OpenClaw does not allow context rewrite from `before_agent_start`; the compaction path does.
- When OpenClaw is about to compact, the plugin receives the current context, calls the sidecar `/compress` (e.g. `selective-salience` with fallback), and returns the compressed context so OpenClaw uses it as the new context window.
- Set OpenClaw's compaction threshold to your desired trigger (e.g. 75%); keep OpenClaw's built-in compaction higher as a functional fallback if the plugin fails.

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

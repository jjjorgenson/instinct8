# Kelly Router Integration - Validation Checklist

Use this checklist to verify `instinct8-compaction` is active in OpenClaw.

## Install

- [ ] `openclaw-integration/scripts/install-openclaw.sh` completed successfully
- [ ] Plugin installed under `~/.openclaw/extensions/instinct8-compaction`
- [ ] Sidecar container is running
- [ ] `curl http://localhost:8765/health` returns healthy response

## OpenClaw config

- [ ] `openclaw plugins info instinct8-compaction` shows plugin present
- [ ] `openclaw plugins list --enabled` includes `instinct8-compaction`
- [ ] Plugin config contains expected `threshold` for target X%

## Runtime behavior

- [ ] Log shows plugin initialization
- [ ] Log shows threshold crossing when context exceeds threshold
- [ ] Log shows successful compression event
- [ ] Session continues after compression without overflow failures

## Monitoring

- [ ] `curl http://localhost:8765/metrics` returns metrics output
- [ ] Sidecar logs show `/compress` calls when threshold is exceeded

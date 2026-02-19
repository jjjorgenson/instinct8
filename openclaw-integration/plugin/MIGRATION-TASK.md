# Story 3.4: Plugin Migration to OpenClaw 2026.2.9 API

## Objective
Migrate instinct8-compaction plugin from 2025 patterns to OpenClaw 2026.2.9 API.

## Root Causes
1. Plugin uses old hook return pattern - needs api.on() registration
2. Missing TypeScript configSchema with safeParse() - only has JSON schema
3. Config validation strictness blocks plugin load

## Required Changes

### 1. src/index.ts - Primary Migration

**Current pattern (2025):** Returns hooks object
**New pattern (2026.2.9):** Export default with register(api) function

#### Import
```typescript
import type { OpenClawPluginApi } from "openclaw/plugin-sdk";
```

#### Export Structure
```typescript
export default {
  id: "instinct8-compaction",
  name: "Instinct8 Compaction",
  description: "Intelligent context compression using Instinct8 salience detection",
  
  configSchema: {
    safeParse(config: any) {
      // Validate all config fields:
      // - sidecarUrl (string, required)
      // - threshold (number, optional, default 0.3)
      // - strategy (string, optional, default "adaptive")
      // - fallbackStrategy (string, optional, default "standard")
      // - timeout (number, optional, default 30000)
      // - retries (number, optional, default 2)
      // - fallbackToStandard (boolean, optional, default true)
      // - verbose (boolean, optional, default false)
      
      // Return { success: true, data: validatedConfig } or { success: false, error: "..." }
      return { success: true, data: config };
    }
  },
  
  register(api: OpenClawPluginApi) {
    api.on("before_agent_start", async (event, ctx) => {
      // Move existing compression logic here
      // Access config via ctx.config
      // Keep all existing compression detection logic
      // Keep all existing HTTP client logic
      // Keep all existing fallback logic
    });
  }
};
```

### 2. package.json
Update `openclaw.extensions` to point to compiled output:
```json
"openclaw.extensions": "./dist/index.js"
```

### 3. openclaw.plugin.json
Verify JSON schema is complete (should already have all config properties).

## Working Reference
Study `/opt/homebrew/lib/node_modules/openclaw/extensions/matrix/index.ts` for correct 2026.2.9 patterns.

## Validation
1. `npm run build` - Compile TypeScript
2. `openclaw plugins install <path-to-instinct8>/openclaw-integration/plugin`
3. `openclaw plugins list --enabled --json --verbose` - Check hookCount > 0
4. Gateway restart - No crashes

## Constraints
- Do NOT change sidecar (Python)
- Do NOT change compression algorithms/logic
- ONLY migrate architecture patterns (hook registration, config schema, module export)
- Keep all existing functionality intact

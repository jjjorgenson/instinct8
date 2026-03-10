/**
 * Instinct8 Compression Plugin for OpenClaw 2026.2.9+
 *
 * Uses the pre-compaction hook (before_compaction) so we can rewrite the context window.
 * OpenClaw does not allow context rewrite from before_agent_start; the compaction path does.
 */

// Type definitions for OpenClaw Plugin API (2026.2.9+)
interface OpenClawPluginApi {
  runtime: {
    config: any;
  };
  pluginConfig?: any;
  on(event: string, handler: (event: any, ctx?: any) => Promise<any>): void;
}

import { PluginConfig, AgentContext, Message } from './types';
import { CompressionDetector } from './compression-detector';
import { extractGoal } from './goal-extractor';
import { extractConstraints } from './constraint-extractor';

/** Normalize a single message to { role, content: string }. */
function normalizeMessage(m: any): Message | null {
  if (!m || typeof m.role !== 'string') return null;
  let content: string;
  if (typeof m.content === 'string') {
    content = m.content;
  } else if (Array.isArray(m.content)) {
    content = (m.content as any[])
      .filter((p: any) => p?.type === 'text' && typeof p.text === 'string')
      .map((p: any) => p.text)
      .join('\n');
  } else {
    return null;
  }
  const role = m.role as 'system' | 'user' | 'assistant';
  if (!['system', 'user', 'assistant'].includes(role)) return null;
  return { role, content };
}

/** Normalize before_compaction event into AgentContext. OpenClaw sends { messageCount, compactingCount, messages, sessionFile }. */
function eventToAgentContext(event: any): AgentContext | null {
  const raw = event?.messages ?? event?.context?.messages ?? event?.context;
  const arr = Array.isArray(raw) ? raw : (raw?.messages ? raw.messages : null);
  if (!Array.isArray(arr) || arr.length === 0) return null;

  const messages: Message[] = [];
  for (const m of arr) {
    const norm = normalizeMessage(m);
    if (norm) messages.push(norm);
  }
  if (messages.length === 0) return null;

  return {
    messages,
    metadata: event?.metadata ?? event?.context?.metadata,
  };
}

/** Return replacement in the shape OpenClaw expects: { ...event, messages }. */
function buildReturnEvent(event: any, updatedContext: AgentContext): any {
  return { ...event, messages: updatedContext.messages };
}

const plugin = {
  id: "instinct8-compaction",
  name: "Instinct8 Compaction",
  description: "Goal-preserving context compression using Strategy H",
  
  configSchema: {
    safeParse(config: any) {
      // Validate required: sidecarUrl (string)
      if (!config.sidecarUrl || typeof config.sidecarUrl !== 'string') {
        return { 
          success: false, 
          error: { message: "sidecarUrl is required and must be a string" }
        };
      }
      
      // Optional fields validation
      if (config.threshold !== undefined && typeof config.threshold !== 'number') {
        return { 
          success: false, 
          error: { message: "threshold must be a number" }
        };
      }
      
      if (config.strategy !== undefined && typeof config.strategy !== 'string') {
        return { 
          success: false, 
          error: { message: "strategy must be a string" }
        };
      }
      
      if (config.fallbackStrategy !== undefined && typeof config.fallbackStrategy !== 'string') {
        return { 
          success: false, 
          error: { message: "fallbackStrategy must be a string" }
        };
      }
      
      if (config.timeout !== undefined && typeof config.timeout !== 'number') {
        return { 
          success: false, 
          error: { message: "timeout must be a number" }
        };
      }
      
      if (config.retries !== undefined && typeof config.retries !== 'number') {
        return { 
          success: false, 
          error: { message: "retries must be a number" }
        };
      }
      
      if (config.fallbackToStandard !== undefined && typeof config.fallbackToStandard !== 'boolean') {
        return { 
          success: false, 
          error: { message: "fallbackToStandard must be a boolean" }
        };
      }
      
      if (config.verbose !== undefined && typeof config.verbose !== 'boolean') {
        return { 
          success: false, 
          error: { message: "verbose must be a boolean" }
        };
      }
      
      return { success: true, data: config };
    }
  },
  
  register(api: OpenClawPluginApi) {
    let detector: CompressionDetector | null = null;
    
    // Get configuration — pluginConfig is the correct API path per OpenClaw extension convention
    const cfg = (api.pluginConfig ?? {}) as PluginConfig;
    
    // register() is only called for enabled plugins — always initialize
    console.log('[instinct8] Initializing compression plugin');
    console.log(`[instinct8] Sidecar: ${cfg.sidecarUrl}`);
    console.log(`[instinct8] Threshold: ${cfg.threshold} tokens`);
    console.log(`[instinct8] Strategy: ${cfg.strategy}`);
    console.log(`[instinct8] Fallback: ${cfg.fallbackStrategy}`);

    detector = new CompressionDetector(cfg);

    // Verify sidecar connectivity (async, don't block registration)
    detector.verifySidecarHealth()
      .then(healthy => {
        if (healthy) {
          console.log('[instinct8] Sidecar health check: OK');
        } else {
          console.warn('[instinct8] Sidecar health check: FAILED (will retry on first compression)');
        }
      })
      .catch(error => {
        console.warn(`[instinct8] Sidecar health check error: ${error}`);
      });

    // Pre-compaction hook: we can rewrite the context window here (before_agent_start cannot).
    api.on("before_compaction", async (event, ctx) => {
      if (!detector) {
        return event;
      }

      if (cfg.verbose) {
        console.log('[instinct8] before_compaction event keys:', Object.keys(event || {}));
      }

      const agentContext = eventToAgentContext(event);
      if (!agentContext) {
        console.warn('[instinct8] before_compaction: could not extract context from event, passing through');
        return event;
      }

      try {
        const goal = extractGoal(agentContext, ctx?.workspaceDir);
        const constraints = extractConstraints(agentContext, ctx?.workspaceDir);

        if (cfg.verbose) {
          console.log(`[instinct8] before_compaction: ${agentContext.messages.length} messages, goal length=${goal.length}, constraints=${constraints.length}`);
        }

        const updatedContext = await detector.compressOnly(agentContext, goal, constraints);
        const result = buildReturnEvent(event, updatedContext);

        if (cfg.verbose) {
          console.log(`[instinct8] before_compaction: returning ${updatedContext.messages.length} messages`);
        }

        return result;
      } catch (error) {
        console.error(`[instinct8] before_compaction error: ${error}`);
        if (cfg.fallbackToStandard) {
          console.log('[instinct8] Returning original event (OpenClaw standard compaction will apply)');
        }
        return event;
      }
    });
  }
};

export default plugin;

// Export for testing
export { CompressionDetector } from './compression-detector';
export { extractGoal } from './goal-extractor';
export { extractConstraints } from './constraint-extractor';
export { getTokenCounter } from './token-counter';
export { SidecarClient } from './sidecar-client';
export { readSalienceData, writeSalienceData, extractSessionKey } from './salience-persistence';

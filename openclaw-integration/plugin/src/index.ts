/**
 * Instinct8 Compression Plugin for OpenClaw 2026.2.9+
 * 
 * Monitors context size and triggers goal-preserving compression via sidecar service.
 */

// Type definitions for OpenClaw Plugin API (2026.2.9+)
interface OpenClawPluginApi {
  runtime: {
    config: any;
  };
  pluginConfig?: any;
  on(event: string, handler: (event: any, ctx?: any) => Promise<any>): void;
}

import { PluginConfig, AgentContext } from './types';
import { CompressionDetector } from './compression-detector';
import { extractGoal } from './goal-extractor';
import { extractConstraints } from './constraint-extractor';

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

    // Register before_agent_start hook
    api.on("before_agent_start", async (event, ctx) => {
      if (!detector) {
        return event;
      }
      
      try {
        // Extract goal and constraints
        const goal = extractGoal(event.context, ctx?.workspaceDir);
        const constraints = extractConstraints(event.context, ctx?.workspaceDir);
        
        if (cfg.verbose) {
          console.log(`[instinct8] Goal: ${goal.substring(0, 100)}...`);
          console.log(`[instinct8] Constraints: ${constraints.length} found`);
        }
        
        // Check and compress if needed
        const updatedContext = await detector.checkAndCompress(
          event.context,
          goal,
          constraints
        );
        
        return { ...event, context: updatedContext };
        
      } catch (error) {
        console.error(`[instinct8] Plugin error: ${error}`);
        
        // Never crash the agent — always return valid context
        if (cfg.fallbackToStandard) {
          console.log('[instinct8] Returning original context due to error');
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

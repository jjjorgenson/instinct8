/**
 * Context size detection and compression orchestration.
 */

import { AgentContext, PluginConfig, CompressionRequest, Message } from './types';
import { getTokenCounter } from './token-counter';
import { SidecarClient } from './sidecar-client';
import { readSalienceData, writeSalienceData, extractSessionKey } from './salience-persistence';

/**
 * Context compression detector.
 * Monitors context size and triggers compression when threshold exceeded.
 */
export class CompressionDetector {
  private config: PluginConfig;
  private sidecarClient: SidecarClient;

  constructor(config: PluginConfig) {
    this.config = config;
    this.sidecarClient = new SidecarClient(config);
  }

  /**
   * Check if compression is needed and perform if threshold exceeded.
   * 
   * @param context Agent context (messages)
   * @param goal Agent's original goal
   * @param constraints Agent's constraints
   * @returns Updated context (compressed if threshold exceeded, original if not)
   */
  async checkAndCompress(
    context: AgentContext,
    goal: string,
    constraints: string[]
  ): Promise<AgentContext> {
    if (!this.config.enabled) {
      if (this.config.verbose) {
        console.log('[instinct8] Plugin disabled, skipping compression check');
      }
      return context;
    }

    // Count tokens
    const tokenCounter = getTokenCounter();
    const tokenCount = tokenCounter.countTokens(context.messages);

    if (this.config.verbose) {
      console.log(
        `[instinct8] Context size: ${tokenCount} tokens (threshold: ${this.config.threshold})`
      );
    }

    // Check if threshold exceeded
    if (tokenCount < this.config.threshold) {
      if (this.config.verbose) {
        console.log('[instinct8] Below threshold, no compression needed');
      }
      return context;
    }

    console.log(
      `[instinct8] Threshold exceeded (${tokenCount} > ${this.config.threshold}), triggering compression`
    );

    // Attempt compression
    try {
      const compressedContext = await this._performCompression(
        context,
        goal,
        constraints
      );
      
      return compressedContext;
      
    } catch (error) {
      console.error(`[instinct8] Compression failed: ${error}`);
      
      // Fallback to standard compaction if configured
      if (this.config.fallbackToStandard) {
        console.log('[instinct8] Falling back to standard OpenClaw compaction');
        return this._fallbackToStandardCompaction(context);
      }
      
      // Otherwise, return original context (agent continues)
      console.warn('[instinct8] No fallback configured, continuing with full context');
      return context;
    }
  }

  /**
   * Perform compression via sidecar.
   */
  private async _performCompression(
    context: AgentContext,
    goal: string,
    constraints: string[]
  ): Promise<AgentContext> {
    // Extract session key from context
    const sessionKey = extractSessionKey(context);
    
    // Read prior salience data (if available)
    const priorSalience = await readSalienceData(sessionKey);
    
    if (this.config.verbose && priorSalience) {
      console.log(
        `[instinct8] Loaded prior salience: ${priorSalience.salience.totalItems} items, ` +
        `compression count: ${priorSalience.compressionCount}`
      );
    }
    
    // Build compression request
    const request: CompressionRequest = {
      context: context.messages,
      goal: goal,
      constraints: constraints,
      strategy: this.config.strategy
    };

    // Call sidecar
    const response = await this.sidecarClient.compress(request);
    const strategyUsed = response.strategy_used || response.strategy || 'unknown';

    // Log compression metrics
    console.log(
      `[instinct8] Compression successful: ${response.original_tokens} → ${response.compressed_tokens} tokens ` +
      `(${(response.compression_ratio * 100).toFixed(1)}% ratio, ${response.latency_ms}ms, strategy: ${strategyUsed})`
    );

    // Extract salience items from response metadata (if available)
    const salienceItems = response.metadata?.salience_items || [];
    
    // Persist salience data to disk
    if (salienceItems.length > 0) {
      await writeSalienceData(sessionKey, salienceItems, {
        strategy: strategyUsed,
        model: String(context.metadata?.model || 'unknown'),
        deduplicationRate: 0 // TODO: Calculate actual dedup rate if needed
      });
    }

    // Create user-visible notification message
    const notificationMessage: Message = {
      role: 'system' as const,
      content: `🧠 instinct8 compaction: ${response.original_tokens.toLocaleString()}→${response.compressed_tokens.toLocaleString()} tokens (${(response.compression_ratio * 100).toFixed(1)}% ratio, ${response.latency_ms}ms, ${strategyUsed})`
    };

    // Return updated context with notification
    return {
      messages: [...response.compressed_context, notificationMessage],
      metadata: {
        ...context.metadata,
        sessionKey, // Include session key in metadata
        compression: {
          original_tokens: response.original_tokens,
          compressed_tokens: response.compressed_tokens,
          compression_ratio: response.compression_ratio,
          strategy: strategyUsed,
          timestamp: new Date().toISOString(),
          salience_count: salienceItems.length
        }
      }
    };
  }

  /**
   * Perform compression without threshold check (for pre-compaction hook).
   * Use when OpenClaw has already decided to compact; we supply the replacement context.
   *
   * @param context Agent context (messages)
   * @param goal Agent's original goal
   * @param constraints Agent's constraints
   * @returns Compressed context, or original on error if fallbackToStandard
   */
  async compressOnly(
    context: AgentContext,
    goal: string,
    constraints: string[]
  ): Promise<AgentContext> {
    if (!this.config.enabled) {
      return context;
    }
    try {
      return await this._performCompression(context, goal, constraints);
    } catch (error) {
      console.error(`[instinct8] Compression failed: ${error}`);
      if (this.config.fallbackToStandard) {
        console.log('[instinct8] Falling back to original context (standard compaction will apply)');
        return context;
      }
      return context;
    }
  }

  /**
   * Fallback to OpenClaw's standard compaction (placeholder).
   * 
   * TODO: Integrate with OpenClaw's compaction API (Story 2.7).
   * For now, this is a no-op that returns original context.
   */
  private _fallbackToStandardCompaction(context: AgentContext): AgentContext {
    console.log('[instinct8] Standard compaction not yet implemented, returning original context');
    return context;
  }

  /**
   * Health check: verify sidecar is reachable.
   */
  async verifySidecarHealth(): Promise<boolean> {
    return await this.sidecarClient.healthCheck();
  }
}

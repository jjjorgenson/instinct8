/**
 * TypeScript type definitions for Instinct8 compression plugin.
 */

/**
 * Plugin configuration schema (matches openclaw.plugin.json).
 */
export interface PluginConfig {
  enabled: boolean;
  sidecarUrl: string;
  threshold: number;
  strategy: 'selective-salience' | 'protected-core';
  fallbackStrategy: 'selective-salience' | 'protected-core' | 'standard';
  timeout: number;
  retries: number;
  fallbackToStandard: boolean;
  verbose: boolean;
}

/**
 * OpenClaw agent context (simplified for Story 2.1).
 * TODO: Expand in Story 2.3 with full message structure.
 */
export interface AgentContext {
  messages: Message[];
  metadata?: Record<string, unknown>;
}

/**
 * Message format (OpenClaw standard).
 */
export interface Message {
  role: 'system' | 'user' | 'assistant';
  content: string;
  timestamp?: string;
}

/**
 * Sidecar compression request payload.
 * TODO: Define in Story 2.4.
 */
export interface CompressionRequest {
  context: Message[];
  goal: string;
  constraints: string[];
  strategy: string;
}

/**
 * Sidecar compression response payload.
 * TODO: Define in Story 2.4.
 */
export interface CompressionResponse {
  compressed_context: Message[];
  original_tokens: number;
  compressed_tokens: number;
  compression_ratio: number;
  strategy_used?: string;
  strategy?: string;
  latency_ms: number;
  goal_coherence?: number;
  metadata?: {
    salience_items?: string[];
    salience_count?: number;
    [key: string]: unknown;
  };
}

/**
 * Salience persistence data structure.
 */
export interface SalienceData {
  sessionKey: string;
  lastCompressed: string;
  compressionCount: number;
  salience: {
    items: string[];
    totalItems: number;
    deduplicationRate?: number;
  };
  metadata: {
    strategy: string;
    model: string;
    cumulativeSetSize: number;
    lastUpdateTimestamp: string;
  };
}

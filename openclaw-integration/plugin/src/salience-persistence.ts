/**
 * Salience persistence layer.
 * 
 * Reads and writes salience data to ~/.openclaw/workspace/salience/<sessionKey>.json
 * to preserve salience across compression sessions.
 */

import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { SalienceData } from './types';

const logger = {
  info: (msg: string, meta?: Record<string, unknown>) => {
    console.log(`[instinct8] ${msg}`, meta ? JSON.stringify(meta) : '');
  },
  warn: (msg: string, meta?: Record<string, unknown>) => {
    console.warn(`[instinct8] ${msg}`, meta ? JSON.stringify(meta) : '');
  },
  error: (msg: string, meta?: Record<string, unknown>) => {
    console.error(`[instinct8] ${msg}`, meta ? JSON.stringify(meta) : '');
  }
};

/**
 * Get the salience directory path.
 */
function getSalienceDir(): string {
  return path.join(os.homedir(), '.openclaw', 'workspace', 'salience');
}

/**
 * Get the salience file path for a session.
 */
function getSaliencePath(sessionKey: string): string {
  return path.join(getSalienceDir(), `${sessionKey}.json`);
}

/**
 * Read salience data from disk.
 * 
 * @param sessionKey Session identifier
 * @returns Salience data if found, null otherwise
 */
export async function readSalienceData(sessionKey: string): Promise<SalienceData | null> {
  const saliencePath = getSaliencePath(sessionKey);
  
  try {
    // Check if file exists
    if (!fs.existsSync(saliencePath)) {
      logger.info('No prior salience data found (first compression for session)', { sessionKey });
      return null;
    }
    
    // Read and parse file
    const data = await fs.promises.readFile(saliencePath, 'utf-8');
    const parsed = JSON.parse(data) as SalienceData;
    
    logger.info('Loaded prior salience data', {
      sessionKey,
      itemCount: parsed.salience.totalItems,
      compressionCount: parsed.compressionCount
    });
    
    return parsed;
    
  } catch (error) {
    logger.warn('Failed to read salience data, proceeding without prior salience', {
      sessionKey,
      error: error instanceof Error ? error.message : String(error)
    });
    return null;
  }
}

/**
 * Write salience data to disk.
 * 
 * @param sessionKey Session identifier
 * @param salience Salience items to persist
 * @param metadata Compression metadata
 */
export async function writeSalienceData(
  sessionKey: string,
  salience: string[],
  metadata: {
    strategy?: string;
    model?: string;
    deduplicationRate?: number;
  }
): Promise<void> {
  const salienceDir = getSalienceDir();
  const saliencePath = getSaliencePath(sessionKey);
  
  try {
    // Create directory if doesn't exist
    await fs.promises.mkdir(salienceDir, { recursive: true });
    
    // Read existing data to increment compression count
    const existing = await readSalienceData(sessionKey);
    const compressionCount = (existing?.compressionCount || 0) + 1;
    
    // Build salience data structure
    const data: SalienceData = {
      sessionKey,
      lastCompressed: new Date().toISOString(),
      compressionCount,
      salience: {
        items: salience,
        totalItems: salience.length,
        deduplicationRate: metadata.deduplicationRate || 0
      },
      metadata: {
        strategy: metadata.strategy || 'selective-salience',
        model: metadata.model || 'claude-opus-4-20250514',
        cumulativeSetSize: salience.length,
        lastUpdateTimestamp: new Date().toISOString()
      }
    };
    
    // Write to file
    await fs.promises.writeFile(
      saliencePath,
      JSON.stringify(data, null, 2),
      'utf-8'
    );
    
    logger.info('Salience data persisted', {
      sessionKey,
      itemCount: salience.length,
      compressionCount
    });
    
  } catch (error) {
    logger.error('Failed to write salience data', {
      sessionKey,
      error: error instanceof Error ? error.message : String(error)
    });
    // Don't throw — this is non-critical, compression can continue
  }
}

/**
 * Extract session key from agent context.
 * 
 * For now, we'll use a simple hash of the goal or first few messages.
 * In production, OpenClaw should provide this via context.metadata.sessionKey.
 * 
 * @param context Agent context
 * @returns Session key
 */
export function extractSessionKey(context: { messages: Array<{ content: string }>; metadata?: Record<string, unknown> }): string {
  // Try to get from metadata first
  if (context.metadata?.sessionKey) {
    return String(context.metadata.sessionKey);
  }
  
  // Fallback: Create hash from first message content
  // This is a temporary solution until OpenClaw provides sessionKey
  const firstMessage = context.messages[0]?.content || 'default';
  const hash = simpleHash(firstMessage);
  
  return `session-${hash}`;
}

/**
 * Simple hash function for session key generation.
 */
function simpleHash(str: string): string {
  let hash = 0;
  for (let i = 0; i < str.length; i++) {
    const char = str.charCodeAt(i);
    hash = ((hash << 5) - hash) + char;
    hash = hash & hash; // Convert to 32bit integer
  }
  return Math.abs(hash).toString(36);
}

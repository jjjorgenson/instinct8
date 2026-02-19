/**
 * Token counting utilities using tiktoken.
 * Approximates GPT-4 tokenization for context size detection.
 */

import { encoding_for_model, Tiktoken } from 'tiktoken';
import { Message } from './types';

/**
 * Token counter using tiktoken cl100k_base encoding (GPT-4 compatible).
 */
export class TokenCounter {
  private encoder: Tiktoken;

  constructor() {
    // Use gpt-4o encoding (cl100k_base)
    this.encoder = encoding_for_model('gpt-4o');
  }

  /**
   * Count tokens in a context (list of messages).
   * 
   * @param context List of message objects
   * @returns Estimated token count (±10% accuracy)
   */
  countTokens(context: Message[]): number {
    // Format context as text (similar to chat completion format)
    const text = this.formatContext(context);
    
    // Encode and count tokens
    const tokens = this.encoder.encode(text);
    
    // Add overhead for message formatting (4 tokens per message on average)
    const messageOverhead = context.length * 4;
    
    return tokens.length + messageOverhead;
  }

  /**
   * Count tokens in a single message.
   */
  countMessageTokens(message: Message): number {
    const text = `${message.role}: ${message.content}`;
    const tokens = this.encoder.encode(text);
    return tokens.length + 4; // +4 for message formatting overhead
  }

  /**
   * Format context as plain text for token counting.
   */
  private formatContext(context: Message[]): string {
    return context
      .map(msg => `${msg.role}: ${msg.content}`)
      .join('\n');
  }

  /**
   * Free encoder resources (important for long-running processes).
   */
  dispose(): void {
    this.encoder.free();
  }
}

/**
 * Singleton instance for reuse across plugin invocations.
 */
let globalCounter: TokenCounter | null = null;

/**
 * Get or create the global token counter instance.
 */
export function getTokenCounter(): TokenCounter {
  if (!globalCounter) {
    globalCounter = new TokenCounter();
  }
  return globalCounter;
}

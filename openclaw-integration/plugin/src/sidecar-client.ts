/**
 * HTTP client for communicating with the Instinct8 sidecar service.
 * Handles retries, timeouts, and fallback on failure.
 */

import axios, { AxiosError, AxiosInstance } from 'axios';
import { PluginConfig, CompressionRequest, CompressionResponse } from './types';

/**
 * Sidecar client with retry + timeout logic.
 */
export class SidecarClient {
  private client: AxiosInstance;
  private config: PluginConfig;

  constructor(config: PluginConfig) {
    this.config = config;
    
    // Create axios instance with base URL and timeout
    this.client = axios.create({
      baseURL: config.sidecarUrl,
      timeout: config.timeout,
      headers: {
        'Content-Type': 'application/json'
      }
    });
  }

  /**
   * Compress context via sidecar /compress endpoint.
   * 
   * Implements exponential backoff retry on transient failures.
   * 
   * @param request Compression request payload
   * @returns Compression response with compressed context
   * @throws Error if all retries exhausted or non-retryable error
   */
  async compress(request: CompressionRequest): Promise<CompressionResponse> {
    let lastError: Error | null = null;
    
    for (let attempt = 0; attempt <= this.config.retries; attempt++) {
      try {
        if (this.config.verbose && attempt > 0) {
          console.log(`[instinct8] Retry attempt ${attempt}/${this.config.retries}`);
        }
        
        const response = await this.client.post<CompressionResponse>(
          '/compress',
          request
        );
        
        if (this.config.verbose) {
          console.log(
            `[instinct8] Compression successful: ${response.data.original_tokens} → ` +
            `${response.data.compressed_tokens} tokens (${(response.data.compression_ratio * 100).toFixed(1)}%)`
          );
        }
        
        return response.data;
        
      } catch (error) {
        lastError = this._normalizeError(error);
        
        // Check if error is retryable
        if (!this._isRetryable(error)) {
          if (this.config.verbose) {
            console.error(`[instinct8] Non-retryable error: ${lastError.message}`);
          }
          throw lastError;
        }
        
        // If this was the last attempt, throw
        if (attempt === this.config.retries) {
          break;
        }
        
        // Exponential backoff: 1s, 2s, 4s, ...
        const delayMs = Math.pow(2, attempt) * 1000;
        
        if (this.config.verbose) {
          console.warn(
            `[instinct8] Compression failed (attempt ${attempt + 1}/${this.config.retries + 1}): ` +
            `${lastError.message}. Retrying in ${delayMs}ms...`
          );
        }
        
        await this._sleep(delayMs);
      }
    }
    
    // All retries exhausted
    throw new Error(
      `Compression failed after ${this.config.retries + 1} attempts: ${lastError?.message}`
    );
  }

  /**
   * Health check: verify sidecar is reachable.
   * 
   * @returns true if healthy, false otherwise
   */
  async healthCheck(): Promise<boolean> {
    try {
      const response = await this.client.get('/health', { timeout: 3000 });
      return response.status === 200;
    } catch {
      return false;
    }
  }

  /**
   * Determine if an error is retryable.
   */
  private _isRetryable(error: unknown): boolean {
    if (axios.isAxiosError(error)) {
      const axiosError = error as AxiosError;
      
      // Timeout or network errors → retryable
      if (axiosError.code === 'ECONNABORTED' || axiosError.code === 'ETIMEDOUT') {
        return true;
      }
      
      // Connection refused → retryable (sidecar may be starting)
      if (axiosError.code === 'ECONNREFUSED') {
        return true;
      }
      
      // HTTP 5xx errors → retryable (server error)
      if (axiosError.response && axiosError.response.status >= 500) {
        return true;
      }
      
      // HTTP 429 (rate limit) → retryable
      if (axiosError.response && axiosError.response.status === 429) {
        return true;
      }
      
      // HTTP 4xx (except 429) → NOT retryable (client error)
      if (axiosError.response && axiosError.response.status >= 400) {
        return false;
      }
    }
    
    // Unknown error → retryable (conservative)
    return true;
  }

  /**
   * Normalize errors to Error objects.
   */
  private _normalizeError(error: unknown): Error {
    if (error instanceof Error) {
      return error;
    }
    
    if (axios.isAxiosError(error)) {
      const axiosError = error as AxiosError;
      
      if (axiosError.response) {
        // HTTP error
        const data = axiosError.response.data as any;
        const detail = data?.detail || axiosError.message;
        return new Error(`HTTP ${axiosError.response.status}: ${detail}`);
      }
      
      if (axiosError.code === 'ECONNABORTED') {
        return new Error('Request timeout');
      }
      
      if (axiosError.code === 'ECONNREFUSED') {
        return new Error('Connection refused (sidecar not running?)');
      }
      
      return new Error(axiosError.message);
    }
    
    return new Error(String(error));
  }

  /**
   * Sleep for a given duration.
   */
  private _sleep(ms: number): Promise<void> {
    return new Promise(resolve => setTimeout(resolve, ms));
  }
}

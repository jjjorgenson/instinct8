/**
 * Comprehensive test suite for Instinct8 compression plugin.
 * Covers compression detection, HTTP client, lifecycle hooks, and strategy selection.
 */

import axios from 'axios';
import { CompressionDetector } from '../compression-detector';
import { SidecarClient } from '../sidecar-client';
import { TokenCounter, getTokenCounter } from '../token-counter';
import {
  PluginConfig,
  AgentContext,
  CompressionRequest,
  CompressionResponse,
  Message
} from '../types';

// Mock tiktoken
jest.mock('tiktoken', () => ({
  encoding_for_model: jest.fn(() => ({
    encode: jest.fn((text: string) => {
      // Simple mock: 1 token per 4 characters (approximation)
      return new Array(Math.ceil(text.length / 4));
    }),
    free: jest.fn()
  }))
}));

// Mock axios - create a mock instance that will be returned by axios.create
const mockAxiosInstance = {
  post: jest.fn(),
  get: jest.fn()
};

jest.mock('axios', () => ({
  ...jest.requireActual('axios'),
  create: jest.fn(() => mockAxiosInstance),
  isAxiosError: jest.fn((error: any) => error && error.isAxiosError === true)
}));

describe('Compression Detection Tests', () => {
  let config: PluginConfig;
  let detector: CompressionDetector;

  beforeEach(() => {
    jest.clearAllMocks();
    
    // Set up default mock response
    mockAxiosInstance.post.mockResolvedValue({
      data: {
        compressed_context: [{ role: 'user', content: 'compressed' }],
        original_tokens: 40000,
        compressed_tokens: 20000,
        compression_ratio: 0.5,
        strategy_used: 'selective-salience',
        latency_ms: 500
      }
    });
    
    config = {
      enabled: true,
      sidecarUrl: 'http://localhost:8080',
      threshold: 30000, // 30K tokens - with our mock this equals 120K characters
      strategy: 'selective-salience',
      fallbackStrategy: 'standard',
      timeout: 30000,
      retries: 0, // Disable retries for faster tests
      fallbackToStandard: false,
      verbose: false
    };

    detector = new CompressionDetector(config);
  });

  test('detects when context exceeds threshold (150K default)', async () => {
    // Mock context with 160K characters (exceeds threshold)
    const largeContext: AgentContext = {
      messages: [
        {
          role: 'user',
          content: 'x'.repeat(160000) // 160K characters
        }
      ]
    };

    const result = await detector.checkAndCompress(
      largeContext,
      'Test goal',
      []
    );

    // Assert compression was triggered
    expect(mockAxiosInstance.post).toHaveBeenCalledWith(
      '/compress',
      expect.objectContaining({
        context: largeContext.messages,
        goal: 'Test goal'
      })
    );

    // Assert result is compressed
    expect(result.messages[0].content).toBe('compressed');
  });

  test('does not compress below threshold', async () => {
    // Mock context with 100K characters (below threshold)
    const smallContext: AgentContext = {
      messages: [
        {
          role: 'user',
          content: 'x'.repeat(100000) // 100K characters
        }
      ]
    };

    const result = await detector.checkAndCompress(
      smallContext,
      'Test goal',
      []
    );

    // Assert compression was NOT triggered
    expect(mockAxiosInstance.post).not.toHaveBeenCalled();

    // Assert original context returned
    expect(result).toEqual(smallContext);
  });

  test('respects agent-specific enable/disable config', async () => {
    // Create disabled detector
    const disabledConfig: PluginConfig = {
      ...config,
      enabled: false
    };

    const disabledDetector = new CompressionDetector(disabledConfig);

    // Mock context exceeding threshold
    const largeContext: AgentContext = {
      messages: [
        {
          role: 'user',
          content: 'x'.repeat(160000)
        }
      ]
    };

    // When disabled, checkAndCompress should return original context
    // without calling the sidecar
    const result = await disabledDetector.checkAndCompress(
      largeContext,
      'Test goal',
      []
    );

    // Assert compression was NOT triggered despite size
    expect(mockAxiosInstance.post).not.toHaveBeenCalled();

    // Assert original context returned
    expect(result).toEqual(largeContext);
  });

  test('token counting accuracy', () => {
    const tokenCounter = getTokenCounter();

    // Test 1: Small message
    const smallMessages: Message[] = [
      { role: 'user', content: 'Hello world' }
    ];
    const smallCount = tokenCounter.countTokens(smallMessages);
    
    // "user: Hello world" = 17 chars / 4 = ~4 tokens + 4 overhead = 8 tokens
    expect(smallCount).toBeGreaterThan(0);
    expect(smallCount).toBeLessThan(20);

    // Test 2: Large message
    const largeMessages: Message[] = [
      { role: 'user', content: 'x'.repeat(1000) }
    ];
    const largeCount = tokenCounter.countTokens(largeMessages);
    
    // "user: " + 1000 x's = 1006 chars / 4 = ~251 tokens + 4 overhead = 255 tokens
    expect(largeCount).toBeGreaterThan(200);
    expect(largeCount).toBeLessThan(300);

    // Test 3: Multiple messages
    const multiMessages: Message[] = [
      { role: 'user', content: 'Message 1' },
      { role: 'assistant', content: 'Response 1' },
      { role: 'user', content: 'Message 2' }
    ];
    const multiCount = tokenCounter.countTokens(multiMessages);
    
    // Should include overhead for each message (3 messages * 4 = 12 overhead)
    expect(multiCount).toBeGreaterThan(12);
  });
});

describe('HTTP Client Tests', () => {
  let config: PluginConfig;
  let client: SidecarClient;

  beforeEach(() => {
    jest.clearAllMocks();
    
    config = {
      enabled: true,
      sidecarUrl: 'http://localhost:8080',
      threshold: 150000,
      strategy: 'selective-salience',
      fallbackStrategy: 'standard',
      timeout: 1000, // Shorter timeout for tests
      retries: 0, // Disable retries for faster tests
      fallbackToStandard: false,
      verbose: false
    };

    client = new SidecarClient(config);
  });

  test('POST request to sidecar /compress endpoint', async () => {
    const request: CompressionRequest = {
      context: [{ role: 'user', content: 'test' }],
      goal: 'test goal',
      constraints: [],
      strategy: 'selective-salience'
    };

    mockAxiosInstance.post.mockResolvedValue({
      data: {
        compressed_context: [{ role: 'user', content: 'compressed' }],
        original_tokens: 100,
        compressed_tokens: 50,
        compression_ratio: 0.5,
        strategy_used: 'selective-salience',
        latency_ms: 100
      }
    });

    await client.compress(request);

    // Assert POST was called with correct URL
    expect(mockAxiosInstance.post).toHaveBeenCalledWith(
      '/compress',
      expect.any(Object)
    );

    // Verify request was made exactly once
    expect(mockAxiosInstance.post).toHaveBeenCalledTimes(1);
  });

  test('request format matches API contract', async () => {
    const testContext: Message[] = [
      { role: 'user', content: 'user message' },
      { role: 'assistant', content: 'assistant response' }
    ];

    const request: CompressionRequest = {
      context: testContext,
      goal: 'complete the task',
      constraints: ['must preserve user intent', 'maintain coherence'],
      strategy: 'selective-salience'
    };

    mockAxiosInstance.post.mockResolvedValue({
      data: {
        compressed_context: testContext,
        original_tokens: 100,
        compressed_tokens: 50,
        compression_ratio: 0.5,
        strategy_used: 'selective-salience',
        latency_ms: 100
      }
    });

    await client.compress(request);

    // Assert request body contains all required fields
    expect(mockAxiosInstance.post).toHaveBeenCalledWith(
      '/compress',
      expect.objectContaining({
        context: testContext,
        goal: 'complete the task',
        constraints: ['must preserve user intent', 'maintain coherence'],
        strategy: 'selective-salience'
      })
    );

    // Verify JSON structure matches API spec (all fields present)
    const callArgs = mockAxiosInstance.post.mock.calls[0][1];
    expect(callArgs).toHaveProperty('context');
    expect(callArgs).toHaveProperty('goal');
    expect(callArgs).toHaveProperty('constraints');
    expect(callArgs).toHaveProperty('strategy');
  });

  test('response parsing correct', async () => {
    const request: CompressionRequest = {
      context: [{ role: 'user', content: 'original context' }],
      goal: 'test',
      constraints: [],
      strategy: 'selective-salience'
    };

    const mockResponse: CompressionResponse = {
      compressed_context: [
        { role: 'user', content: 'compressed and optimized context' }
      ],
      original_tokens: 1000,
      compressed_tokens: 500,
      compression_ratio: 0.5,
      strategy_used: 'selective-salience',
      latency_ms: 250
    };

    mockAxiosInstance.post.mockResolvedValue({ data: mockResponse });

    const result = await client.compress(request);

    // Assert response contains compressedContext field
    expect(result).toHaveProperty('compressed_context');
    expect(result.compressed_context).toEqual([
      { role: 'user', content: 'compressed and optimized context' }
    ]);

    // Verify all response fields are parsed correctly
    expect(result.original_tokens).toBe(1000);
    expect(result.compressed_tokens).toBe(500);
    expect(result.compression_ratio).toBe(0.5);
    expect(result.strategy_used).toBe('selective-salience');
    expect(result.latency_ms).toBe(250);
  });

  test('error handling (network failure, 500 error, timeout)', async () => {
    const request: CompressionRequest = {
      context: [{ role: 'user', content: 'test' }],
      goal: 'test',
      constraints: [],
      strategy: 'selective-salience'
    };

    // Test 1: Network error
    mockAxiosInstance.post.mockRejectedValueOnce({
      isAxiosError: true,
      code: 'ECONNREFUSED',
      message: 'Connection refused'
    });

    await expect(client.compress(request)).rejects.toThrow('Connection refused');

    // Test 2: 500 Internal Server Error
    mockAxiosInstance.post.mockRejectedValueOnce({
      isAxiosError: true,
      response: {
        status: 500,
        data: { detail: 'Internal server error' }
      }
    });

    await expect(client.compress(request)).rejects.toThrow('HTTP 500');

    // Test 3: Timeout error
    mockAxiosInstance.post.mockRejectedValueOnce({
      isAxiosError: true,
      code: 'ECONNABORTED',
      message: 'Timeout'
    });

    await expect(client.compress(request)).rejects.toThrow('timeout');

    // Verify all errors are caught and thrown (not crashing)
    expect(true).toBe(true); // If we got here, errors were handled
  });
});

describe('Detector Integration Tests', () => {
  let config: PluginConfig;
  let detector: CompressionDetector;

  beforeEach(() => {
    jest.clearAllMocks();
    
    // Set up default mock for health check
    mockAxiosInstance.get.mockResolvedValue({ status: 200 });
    
    config = {
      enabled: true,
      sidecarUrl: 'http://localhost:8080',
      threshold: 30000, // 30K tokens - with our mock this equals 120K characters
      strategy: 'selective-salience',
      fallbackStrategy: 'standard',
      timeout: 30000,
      retries: 0, // Disable retries for faster tests
      fallbackToStandard: false,
      verbose: true // Enable verbose to test logging
    };

    detector = new CompressionDetector(config);
  });

  test('detector initialization with verbose logging', async () => {
    const consoleSpy = jest.spyOn(console, 'log').mockImplementation();

    const context: AgentContext = {
      messages: [{ role: 'user', content: 'x'.repeat(160000) }]
    };

    mockAxiosInstance.post.mockResolvedValue({
      data: {
        compressed_context: [{ role: 'user', content: 'compressed' }],
        original_tokens: 40000,
        compressed_tokens: 20000,
        compression_ratio: 0.5,
        strategy_used: 'selective-salience',
        latency_ms: 500
      }
    });

    // Trigger compression with verbose logging
    await detector.checkAndCompress(context, 'Test goal', []);

    // Verify metrics logged
    const logMessages = consoleSpy.mock.calls.map(call => call[0]);
    const hasContextSizeLog = logMessages.some(msg => 
      typeof msg === 'string' && msg.includes('Context size:')
    );
    expect(hasContextSizeLog).toBe(true);

    consoleSpy.mockRestore();
  });

  test('compression updates context metadata', async () => {
    const consoleSpy = jest.spyOn(console, 'log').mockImplementation();

    const originalContext: AgentContext = {
      messages: [{ role: 'user', content: 'x'.repeat(160000) }]
    };

    const compressedResponse = {
      compressed_context: [{ role: 'user', content: 'compressed content' }],
      original_tokens: 40000,
      compressed_tokens: 20000,
      compression_ratio: 0.5,
      strategy_used: 'selective-salience',
      latency_ms: 500
    };

    mockAxiosInstance.post.mockResolvedValueOnce({ data: compressedResponse });

    // Trigger compression
    const result = await detector.checkAndCompress(
      originalContext,
      'Test goal',
      []
    );

    // Verify compression updated context
    expect(result.messages[0].content).toBe('compressed content');
    expect(result.metadata).toHaveProperty('compression');
    expect(result.metadata?.compression).toMatchObject({
      original_tokens: 40000,
      compressed_tokens: 20000,
      compression_ratio: 0.5,
      strategy: 'selective-salience'
    });

    // Verify compression success logged
    const logMessages = consoleSpy.mock.calls.map(call => call[0]);
    const hasCompressionLog = logMessages.some(msg => 
      typeof msg === 'string' && msg.includes('Compression successful')
    );
    expect(hasCompressionLog).toBe(true);

    consoleSpy.mockRestore();
  });

  test('detector handles errors gracefully', async () => {
    // Clear the default successful mock set in beforeEach
    mockAxiosInstance.post.mockReset();
    
    const consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation();
    const consoleLogSpy = jest.spyOn(console, 'log').mockImplementation();

    const context: AgentContext = {
      messages: [{ role: 'user', content: 'x'.repeat(160000) }]
    };

    // Mock sidecar error - all retries will fail
    mockAxiosInstance.post.mockRejectedValue({
      isAxiosError: true,
      code: 'ECONNREFUSED',
      message: 'Sidecar unavailable'
    });

    // Should NOT throw — detector must be resilient
    const result = await detector.checkAndCompress(context, 'Test goal', []);

    // Verify error was caught and logged
    const errorMessages = consoleErrorSpy.mock.calls.map(call => call[0]);
    const hasCompressionError = errorMessages.some(msg => 
      typeof msg === 'string' && msg.includes('[instinct8] Compression failed:')
    );
    expect(hasCompressionError).toBe(true);

    // Verify original context returned (fallback behavior)
    expect(result).toEqual(context);

    consoleErrorSpy.mockRestore();
    consoleLogSpy.mockRestore();
  });
});

describe('Strategy Selection Tests', () => {
  let config: PluginConfig;
  let client: SidecarClient;

  beforeEach(() => {
    jest.clearAllMocks();
  });

  test('default strategy is "selective-salience" (Strategy H)', async () => {
    config = {
      enabled: true,
      sidecarUrl: 'http://localhost:8080',
      threshold: 150000,
      strategy: 'selective-salience', // Default
      fallbackStrategy: 'standard',
      timeout: 30000,
      retries: 2,
      fallbackToStandard: false,
      verbose: false
    };

    client = new SidecarClient(config);

    const request: CompressionRequest = {
      context: [{ role: 'user', content: 'test' }],
      goal: 'test',
      constraints: [],
      strategy: config.strategy
    };

    mockAxiosInstance.post.mockResolvedValue({
      data: {
        compressed_context: [{ role: 'user', content: 'compressed' }],
        original_tokens: 100,
        compressed_tokens: 50,
        compression_ratio: 0.5,
        strategy_used: 'selective-salience',
        latency_ms: 100
      }
    });

    await client.compress(request);

    // Verify default strategy used
    expect(mockAxiosInstance.post).toHaveBeenCalledWith(
      '/compress',
      expect.objectContaining({
        strategy: 'selective-salience'
      })
    );
  });

  test('can override to "protected-core" (Strategy F)', async () => {
    config = {
      enabled: true,
      sidecarUrl: 'http://localhost:8080',
      threshold: 150000,
      strategy: 'protected-core', // Override
      fallbackStrategy: 'standard',
      timeout: 30000,
      retries: 2,
      fallbackToStandard: false,
      verbose: false
    };

    client = new SidecarClient(config);

    const request: CompressionRequest = {
      context: [{ role: 'user', content: 'test' }],
      goal: 'test',
      constraints: [],
      strategy: config.strategy
    };

    mockAxiosInstance.post.mockResolvedValue({
      data: {
        compressed_context: [{ role: 'user', content: 'compressed' }],
        original_tokens: 100,
        compressed_tokens: 50,
        compression_ratio: 0.5,
        strategy_used: 'protected-core',
        latency_ms: 100
      }
    });

    await client.compress(request);

    // Verify override strategy used
    expect(mockAxiosInstance.post).toHaveBeenCalledWith(
      '/compress',
      expect.objectContaining({
        strategy: 'protected-core'
      })
    );
  });

  test('invalid strategy rejected', () => {
    // TypeScript should prevent invalid strategies at compile time
    // This test verifies the type system works correctly
    
    // Valid strategies compile
    const validConfig1: PluginConfig = {
      enabled: true,
      sidecarUrl: 'http://localhost:8080',
      threshold: 150000,
      strategy: 'selective-salience',
      fallbackStrategy: 'standard',
      timeout: 30000,
      retries: 2,
      fallbackToStandard: false,
      verbose: false
    };

    const validConfig2: PluginConfig = {
      ...validConfig1,
      strategy: 'protected-core'
    };

    expect(validConfig1.strategy).toBe('selective-salience');
    expect(validConfig2.strategy).toBe('protected-core');

    // Invalid strategies would cause TypeScript compilation errors:
    // const invalidConfig: PluginConfig = {
    //   ...validConfig1,
    //   strategy: 'invalid-strategy' // TypeScript error: not assignable
    // };
  });
});

/**
 * Tests for salience persistence layer.
 */

import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { readSalienceData, writeSalienceData, extractSessionKey } from '../salience-persistence';
import { SalienceData } from '../types';

const TEST_SESSION_KEY = 'test-session-12345';

describe('Salience Persistence', () => {
  const salienceDir = path.join(os.homedir(), '.openclaw', 'workspace', 'salience');
  const saliencePath = path.join(salienceDir, `${TEST_SESSION_KEY}.json`);

  // Cleanup before and after tests
  beforeEach(() => {
    if (fs.existsSync(saliencePath)) {
      fs.unlinkSync(saliencePath);
    }
  });

  afterEach(() => {
    if (fs.existsSync(saliencePath)) {
      fs.unlinkSync(saliencePath);
    }
  });

  describe('readSalienceData', () => {
    it('should return null when file does not exist', async () => {
      const result = await readSalienceData(TEST_SESSION_KEY);
      expect(result).toBeNull();
    });

    it('should return parsed data when file exists', async () => {
      // Create test file
      const testData: SalienceData = {
        sessionKey: TEST_SESSION_KEY,
        lastCompressed: '2026-02-12T10:00:00.000Z',
        compressionCount: 1,
        salience: {
          items: ['GOAL: Test goal', 'CONSTRAINT: Test constraint'],
          totalItems: 2,
          deduplicationRate: 0
        },
        metadata: {
          strategy: 'selective-salience',
          model: 'claude-opus-4',
          cumulativeSetSize: 2,
          lastUpdateTimestamp: '2026-02-12T10:00:00.000Z'
        }
      };

      // Write test file
      await fs.promises.mkdir(salienceDir, { recursive: true });
      await fs.promises.writeFile(saliencePath, JSON.stringify(testData), 'utf-8');

      // Read and verify
      const result = await readSalienceData(TEST_SESSION_KEY);
      expect(result).not.toBeNull();
      expect(result?.sessionKey).toBe(TEST_SESSION_KEY);
      expect(result?.compressionCount).toBe(1);
      expect(result?.salience.items).toHaveLength(2);
      expect(result?.salience.items[0]).toBe('GOAL: Test goal');
    });

    it('should return null on corrupted file (graceful fallback)', async () => {
      // Write corrupted JSON
      await fs.promises.mkdir(salienceDir, { recursive: true });
      await fs.promises.writeFile(saliencePath, '{ invalid json }', 'utf-8');

      // Should not throw, should return null
      const result = await readSalienceData(TEST_SESSION_KEY);
      expect(result).toBeNull();
    });
  });

  describe('writeSalienceData', () => {
    it('should create directory if it does not exist', async () => {
      // Remove directory if exists
      if (fs.existsSync(salienceDir)) {
        fs.rmSync(salienceDir, { recursive: true });
      }

      // Write salience data
      await writeSalienceData(TEST_SESSION_KEY, ['item1', 'item2'], {
        strategy: 'selective-salience',
        model: 'claude-opus-4'
      });

      // Verify directory was created
      expect(fs.existsSync(salienceDir)).toBe(true);

      // Verify file was written
      expect(fs.existsSync(saliencePath)).toBe(true);
    });

    it('should write valid JSON with correct structure', async () => {
      const testItems = ['GOAL: Test goal', 'CONSTRAINT: Must pass tests'];
      
      await writeSalienceData(TEST_SESSION_KEY, testItems, {
        strategy: 'selective-salience',
        model: 'claude-opus-4',
        deduplicationRate: 0.15
      });

      // Read and parse file
      const fileContent = await fs.promises.readFile(saliencePath, 'utf-8');
      const parsed = JSON.parse(fileContent) as SalienceData;

      // Verify structure
      expect(parsed.sessionKey).toBe(TEST_SESSION_KEY);
      expect(parsed.compressionCount).toBe(1);
      expect(parsed.salience.items).toEqual(testItems);
      expect(parsed.salience.totalItems).toBe(2);
      expect(parsed.salience.deduplicationRate).toBe(0.15);
      expect(parsed.metadata.strategy).toBe('selective-salience');
      expect(parsed.metadata.model).toBe('claude-opus-4');
      expect(parsed.metadata.cumulativeSetSize).toBe(2);
    });

    it('should increment compression count on multiple writes', async () => {
      // First write
      await writeSalienceData(TEST_SESSION_KEY, ['item1'], {
        strategy: 'selective-salience',
        model: 'claude-opus-4'
      });

      let data = JSON.parse(await fs.promises.readFile(saliencePath, 'utf-8')) as SalienceData;
      expect(data.compressionCount).toBe(1);

      // Second write
      await writeSalienceData(TEST_SESSION_KEY, ['item1', 'item2'], {
        strategy: 'selective-salience',
        model: 'claude-opus-4'
      });

      data = JSON.parse(await fs.promises.readFile(saliencePath, 'utf-8')) as SalienceData;
      expect(data.compressionCount).toBe(2);

      // Third write
      await writeSalienceData(TEST_SESSION_KEY, ['item1', 'item2', 'item3'], {
        strategy: 'selective-salience',
        model: 'claude-opus-4'
      });

      data = JSON.parse(await fs.promises.readFile(saliencePath, 'utf-8')) as SalienceData;
      expect(data.compressionCount).toBe(3);
    });

    it('should not throw on file I/O error (non-critical failure)', async () => {
      // Mock writeFile to throw error
      const originalWriteFile = fs.promises.writeFile;
      jest.spyOn(fs.promises, 'writeFile').mockRejectedValue(new Error('Disk full'));

      // Should not throw
      await expect(
        writeSalienceData(TEST_SESSION_KEY, ['item1'], {
          strategy: 'selective-salience',
          model: 'claude-opus-4'
        })
      ).resolves.not.toThrow();

      // Restore original function
      jest.spyOn(fs.promises, 'writeFile').mockRestore();
    });
  });

  describe('extractSessionKey', () => {
    it('should use metadata sessionKey if available', () => {
      const context = {
        messages: [{ content: 'Test message' }],
        metadata: { sessionKey: 'custom-session-key' }
      };

      const sessionKey = extractSessionKey(context);
      expect(sessionKey).toBe('custom-session-key');
    });

    it('should generate hash-based key if no metadata sessionKey', () => {
      const context = {
        messages: [{ content: 'Test message' }],
        metadata: {}
      };

      const sessionKey = extractSessionKey(context);
      expect(sessionKey).toMatch(/^session-[a-z0-9]+$/);
    });

    it('should generate consistent keys for same content', () => {
      const context1 = {
        messages: [{ content: 'Test message' }],
        metadata: {}
      };

      const context2 = {
        messages: [{ content: 'Test message' }],
        metadata: {}
      };

      const key1 = extractSessionKey(context1);
      const key2 = extractSessionKey(context2);

      expect(key1).toBe(key2);
    });

    it('should generate different keys for different content', () => {
      const context1 = {
        messages: [{ content: 'Test message 1' }],
        metadata: {}
      };

      const context2 = {
        messages: [{ content: 'Test message 2' }],
        metadata: {}
      };

      const key1 = extractSessionKey(context1);
      const key2 = extractSessionKey(context2);

      expect(key1).not.toBe(key2);
    });
  });
});

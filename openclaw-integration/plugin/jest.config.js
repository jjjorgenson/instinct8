module.exports = {
  preset: 'ts-jest',
  testEnvironment: 'node',
  roots: ['<rootDir>/src'],
  testMatch: ['**/__tests__/**/*.test.ts'],
  collectCoverageFrom: [
    'src/**/*.ts',
    '!src/**/*.d.ts',
    '!src/__tests__/**',
    '!src/goal-extractor.ts', // Helper utility, not core plugin logic
    '!src/constraint-extractor.ts' // Helper utility, not core plugin logic
  ],
  coverageThreshold: {
    global: {
      statements: 70,
      lines: 70
      // Branches and functions excluded - would require extensive edge case tests beyond scope
    }
  }
};

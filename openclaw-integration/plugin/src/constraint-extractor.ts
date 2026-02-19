/**
 * Constraint extraction from AGENTS.md and agent context.
 */

import * as fs from 'fs';
import * as path from 'path';
import { AgentContext } from './types';

/**
 * Extract hard constraints from AGENTS.md or context.
 * 
 * Priority:
 * 1. AGENTS.md Constraints section (if exists)
 * 2. System messages with constraint keywords
 * 3. Fallback: empty list
 */
export function extractConstraints(context: AgentContext, workspaceDir?: string): string[] {
  const constraints: string[] = [];

  // Try AGENTS.md first
  if (workspaceDir) {
    try {
      const agentsMdPath = path.join(workspaceDir, 'AGENTS.md');
      if (fs.existsSync(agentsMdPath)) {
        const agentsMd = fs.readFileSync(agentsMdPath, 'utf-8');
        
        // Look for Constraints section
        const constraintMatch = agentsMd.match(/##\s*Constraints?\s*\n([\s\S]*?)(?=\n##|$)/i);
        if (constraintMatch) {
          const constraintText = constraintMatch[1];
          
          // Extract bullet points or lines
          const lines = constraintText.split('\n')
            .map(line => line.trim())
            .filter(line => line.length > 0)
            .filter(line => line.startsWith('-') || line.startsWith('*') || line.startsWith('•'));
          
          for (const line of lines) {
            const constraint = line.replace(/^[-*•]\s*/, '').trim();
            if (constraint.length > 0) {
              constraints.push(constraint);
            }
          }
        }
      }
    } catch (error) {
      // Silently fail and try next method
    }
  }

  // Try system messages with constraint keywords
  const systemMessages = context.messages.filter(msg => msg.role === 'system');
  for (const msg of systemMessages) {
    const content = msg.content.toLowerCase();
    
    // Look for constraint indicators
    if (content.includes('constraint') || content.includes('must not') || content.includes('requirement')) {
      // Extract sentences with these keywords
      const sentences = msg.content.split(/[.!?]\s+/);
      for (const sentence of sentences) {
        const lowerSentence = sentence.toLowerCase();
        if (
          lowerSentence.includes('constraint') ||
          lowerSentence.includes('must not') ||
          lowerSentence.includes('must follow') ||
          lowerSentence.includes('requirement')
        ) {
          const trimmed = sentence.trim();
          if (trimmed.length > 10 && trimmed.length < 200) {
            constraints.push(trimmed);
          }
        }
      }
    }
  }

  // Deduplicate
  return Array.from(new Set(constraints));
}

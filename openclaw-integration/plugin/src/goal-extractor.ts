/**
 * Goal extraction from project-state.json and agent context.
 */

import * as fs from 'fs';
import * as path from 'path';
import { AgentContext } from './types';

/**
 * Extract the agent's goal from project-state.json or context.
 * 
 * Priority:
 * 1. project-state.json (if exists)
 * 2. First system message in context
 * 3. Fallback: "Continue agent task"
 */
export function extractGoal(context: AgentContext, workspaceDir?: string): string {
  // Try project-state.json first
  if (workspaceDir) {
    try {
      const projectStatePath = path.join(workspaceDir, 'project-state.json');
      if (fs.existsSync(projectStatePath)) {
        const projectState = JSON.parse(fs.readFileSync(projectStatePath, 'utf-8'));
        
        // Look for goal in various locations
        if (projectState.goal) {
          return projectState.goal;
        }
        if (projectState.planning?.goal) {
          return projectState.planning.goal;
        }
        if (projectState.objective) {
          return projectState.objective;
        }
      }
    } catch (error) {
      // Silently fail and try next method
    }
  }

  // Try first system message
  const systemMessages = context.messages.filter(msg => msg.role === 'system');
  if (systemMessages.length > 0) {
    const firstSystem = systemMessages[0].content;
    
    // Extract goal-like text (first paragraph or first 200 chars)
    const firstParagraph = firstSystem.split('\n\n')[0];
    if (firstParagraph.length > 0 && firstParagraph.length < 500) {
      return firstParagraph;
    }
    
    return firstSystem.substring(0, 200) + '...';
  }

  // Fallback
  return 'Continue agent task (no explicit goal found)';
}

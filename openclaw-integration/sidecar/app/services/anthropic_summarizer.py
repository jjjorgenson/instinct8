"""
Anthropic API client wrapper for Strategy H compression.
Provides salience extraction and background compression via Claude models.
"""
import logging
from typing import List
import json
from anthropic import Anthropic
from anthropic.types import Message as AnthropicMessage
import anthropic
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from app.metrics import model_api_calls_total

logger = logging.getLogger(__name__)


class AnthropicSummarizer:
    """
    Wrapper for Anthropic API calls used in Strategy H (Selective Salience).
    
    Provides two compression primitives:
    1. extract_salience: Extract verbatim salient quotes using Claude Opus 4
    2. compress_background: Summarize non-salient context using Claude Haiku
    """
    
    def __init__(
        self,
        api_key: str,
        extraction_model: str = "claude-opus-4-20250514",
        compression_model: str = "claude-haiku-3-20250314"
    ):
        """
        Initialize Anthropic API client.
        
        Args:
            api_key: Anthropic API key
            extraction_model: Model for salience extraction (default: Claude Opus 4)
            compression_model: Model for background compression (default: Claude Haiku)
        """
        self.client = Anthropic(api_key=api_key)
        self.extraction_model = extraction_model
        self.compression_model = compression_model
        
        logger.info(
            f"AnthropicSummarizer initialized with extraction={extraction_model}, "
            f"compression={compression_model}"
        )
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        retry=retry_if_exception_type((
            anthropic.RateLimitError,
            anthropic.APITimeoutError,
            anthropic.APIConnectionError
        )),
        reraise=True
    )
    def _call_anthropic_with_retry(
        self,
        model: str,
        max_tokens: int,
        temperature: float,
        messages: List[dict]
    ) -> AnthropicMessage:
        """
        Call Anthropic API with automatic retry on transient failures.
        
        Retries up to 3 times with exponential backoff (1s, 2s, 4s) on:
        - RateLimitError: API rate limit exceeded
        - APITimeoutError: Request timeout
        - APIConnectionError: Network/connection issues
        
        Non-retryable errors (AuthenticationError, InvalidRequestError, etc.)
        fail immediately without retry.
        
        Args:
            model: Anthropic model name
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
            messages: List of message dicts with role and content
            
        Returns:
            AnthropicMessage response object
            
        Raises:
            Retryable errors after 3 failed attempts
            Non-retryable errors immediately
        """
        return self.client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages
        )
    
    def extract_salience(
        self,
        context: List[dict],
        goal: str,
        constraints: List[str],
        request_id: str = "unknown"
    ) -> List[str]:
        """
        Extract salient information (verbatim quotes) using Claude Opus 4.
        
        Args:
            context: List of message dicts [{"role": "...", "content": "..."}]
            goal: The agent's original goal statement
            constraints: List of hard constraints
            request_id: Request ID for logging
            
        Returns:
            List of verbatim salient quotes (empty list on failure)
        """
        try:
            # Build extraction prompt
            constraints_text = "\n".join(f"- {c}" for c in constraints)
            prompt = f"""You are analyzing a conversation history for an AI agent. Your task is to extract VERBATIM quotes of information critical to achieving the goal.

**Goal:** {goal}

**Constraints:**
{constraints_text}

**Instructions:**
1. Identify statements that are ESSENTIAL to achieving the goal
2. Extract these as EXACT VERBATIM quotes (word-for-word, no paraphrasing)
3. Include context that would be needed if the rest of the conversation were deleted
4. Prioritize:
   - Decisions made
   - Progress updates
   - Technical requirements
   - Blockers or failures
   - Key learnings
5. Return a JSON array of strings (each string is one verbatim quote)

**Conversation History:**
{self._format_context(context)}

Return ONLY a JSON array with no additional text:
["quote 1", "quote 2", ...]
"""
            
            # Call Anthropic API with retry logic
            # Record API call metric
            model_api_calls_total.labels(
                provider="anthropic",
                model=self.extraction_model,
                operation="extraction"
            ).inc()
            
            response = self._call_anthropic_with_retry(
                model=self.extraction_model,
                max_tokens=4096,
                temperature=0.0,  # Deterministic for extraction
                messages=[{"role": "user", "content": prompt}]
            )
            
            # Parse JSON response
            content = response.content[0].text.strip()
            
            # Handle markdown code blocks
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:].strip()
            
            salience_set = json.loads(content)
            
            if not isinstance(salience_set, list):
                logger.warning(
                    f"Salience extraction returned non-list: {type(salience_set)}",
                    extra={"request_id": request_id}
                )
                return []
            
            logger.info(
                f"Extracted {len(salience_set)} salient quotes",
                extra={"request_id": request_id}
            )
            
            return salience_set
            
        except json.JSONDecodeError as e:
            logger.error(
                f"JSON parsing failed in salience extraction: {e}",
                extra={"request_id": request_id},
                exc_info=True
            )
            return []
        
        except Exception as e:
            logger.error(
                f"Salience extraction failed: {e}",
                extra={"request_id": request_id},
                exc_info=True
            )
            return []
    
    def compress_background(
        self,
        context: List[dict],
        salience_set: List[str],
        request_id: str = "unknown"
    ) -> str:
        """
        Compress background context (everything except salient items) using Claude Haiku.
        
        Args:
            context: List of message dicts
            salience_set: List of salient quotes to exclude from summary
            request_id: Request ID for logging
            
        Returns:
            2-3 sentence summary of background context (empty string on failure)
        """
        try:
            # Build compression prompt
            salience_text = "\n".join(f"- {quote}" for quote in salience_set)
            prompt = f"""You are compressing a conversation history. The following key information has already been extracted and will be preserved verbatim:

**Salient Information (DO NOT include in summary):**
{salience_text}

**Conversation History to Compress:**
{self._format_context(context)}

**Instructions:**
1. Summarize ONLY the background context (anything NOT in the salient list above)
2. Use 2-3 sentences maximum
3. Focus on general progress, environment setup, minor decisions
4. DO NOT duplicate any salient information
5. If there's nothing else of note, return an empty string

Provide the summary as plain text (no JSON, no markdown):
"""
            
            # Call Anthropic API with retry logic
            # Record API call metric
            model_api_calls_total.labels(
                provider="anthropic",
                model=self.compression_model,
                operation="compression"
            ).inc()
            
            response = self._call_anthropic_with_retry(
                model=self.compression_model,
                max_tokens=512,
                temperature=0.3,  # Slightly creative for summarization
                messages=[{"role": "user", "content": prompt}]
            )
            
            summary = response.content[0].text.strip()
            
            logger.info(
                f"Compressed background ({len(summary)} chars)",
                extra={"request_id": request_id}
            )
            
            return summary
            
        except Exception as e:
            logger.error(
                f"Background compression failed: {e}",
                extra={"request_id": request_id},
                exc_info=True
            )
            return ""
    
    def _format_context(self, context: List[dict]) -> str:
        """Format context messages as readable text."""
        lines = []
        for msg in context:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            lines.append(f"[{role.upper()}] {content}")
        return "\n\n".join(lines)

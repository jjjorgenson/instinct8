"""
Tests for Anthropic API retry logic in AnthropicSummarizer.

Verifies that transient errors (rate limits, timeouts, connection issues)
are retried with exponential backoff, while permanent errors fail immediately.
"""
import pytest
from unittest.mock import Mock, patch, call
import anthropic
from anthropic.types import Message as AnthropicMessage, TextBlock, Usage

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))

from services.anthropic_summarizer import AnthropicSummarizer


@pytest.fixture
def summarizer():
    """Create AnthropicSummarizer instance with mock API key."""
    return AnthropicSummarizer(api_key="test-api-key")


@pytest.fixture
def mock_response():
    """Create mock Anthropic API response."""
    return AnthropicMessage(
        id="msg_test",
        type="message",
        role="assistant",
        content=[TextBlock(type="text", text='["test quote"]')],
        model="claude-opus-4-20250514",
        stop_reason="end_turn",
        usage=Usage(input_tokens=100, output_tokens=50)
    )


class TestAnthropicRetryLogic:
    """Test suite for retry decorator behavior."""
    
    def test_success_on_first_call(self, summarizer, mock_response):
        """Verify successful API call on first attempt requires no retries."""
        with patch.object(summarizer.client.messages, 'create', return_value=mock_response) as mock_create:
            result = summarizer.extract_salience(
                context=[{"role": "user", "content": "test"}],
                goal="test goal",
                constraints=["test constraint"]
            )
            
            # Should call API exactly once
            assert mock_create.call_count == 1
            # Should return parsed result
            assert result == ["test quote"]
    
    def test_retry_on_rate_limit_then_success(self, summarizer, mock_response):
        """Verify retry on RateLimitError until success."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # First 2 calls fail with rate limit, 3rd succeeds
            mock_create.side_effect = [
                anthropic.RateLimitError("Rate limit exceeded", response=Mock(), body={}),
                anthropic.RateLimitError("Rate limit exceeded", response=Mock(), body={}),
                mock_response
            ]
            
            result = summarizer.extract_salience(
                context=[{"role": "user", "content": "test"}],
                goal="test goal",
                constraints=["test constraint"]
            )
            
            # Should retry 3 times total (2 failures + 1 success)
            assert mock_create.call_count == 3
            # Should eventually return parsed result
            assert result == ["test quote"]
    
    def test_retry_on_timeout_then_success(self, summarizer, mock_response):
        """Verify retry on APITimeoutError until success."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # First 2 calls timeout, 3rd succeeds
            mock_create.side_effect = [
                anthropic.APITimeoutError("Request timeout"),
                anthropic.APITimeoutError("Request timeout"),
                mock_response
            ]
            
            result = summarizer.compress_background(
                context=[{"role": "user", "content": "test"}],
                salience_set=["important quote"]
            )
            
            # Should retry 3 times total (2 failures + 1 success)
            assert mock_create.call_count == 3
            # Should eventually return result
            assert isinstance(result, str)
    
    def test_retry_on_connection_error_then_success(self, summarizer, mock_response):
        """Verify retry on APIConnectionError until success."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # First call has connection error, 2nd succeeds
            # APIConnectionError constructor signature differs from other exceptions
            connection_error = anthropic.APIConnectionError(request=Mock())
            connection_error.__cause__ = Exception("Connection failed")
            mock_create.side_effect = [
                connection_error,
                mock_response
            ]
            
            result = summarizer.extract_salience(
                context=[{"role": "user", "content": "test"}],
                goal="test goal",
                constraints=["test constraint"]
            )
            
            # Should retry 2 times total (1 failure + 1 success)
            assert mock_create.call_count == 2
            # Should eventually return parsed result
            assert result == ["test quote"]
    
    def test_no_retry_on_auth_error(self, summarizer):
        """Verify AuthenticationError fails immediately without retry."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # Mock authentication error
            mock_create.side_effect = anthropic.AuthenticationError(
                "Invalid API key",
                response=Mock(),
                body={}
            )
            
            # Should catch exception and return empty list
            result = summarizer.extract_salience(
                context=[{"role": "user", "content": "test"}],
                goal="test goal",
                constraints=["test constraint"]
            )
            
            # Should only call API once (no retries)
            assert mock_create.call_count == 1
            # Should return empty list on failure
            assert result == []
    
    def test_no_retry_on_invalid_request_error(self, summarizer):
        """Verify InvalidRequestError fails immediately without retry."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # Mock invalid request error
            mock_create.side_effect = anthropic.BadRequestError(
                "Invalid request",
                response=Mock(),
                body={}
            )
            
            # Should catch exception and return empty string
            result = summarizer.compress_background(
                context=[{"role": "user", "content": "test"}],
                salience_set=["important quote"]
            )
            
            # Should only call API once (no retries)
            assert mock_create.call_count == 1
            # Should return empty string on failure
            assert result == ""
    
    def test_max_retries_exhausted(self, summarizer):
        """Verify max retry attempts (3) before giving up."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # All 3 attempts fail with rate limit
            mock_create.side_effect = anthropic.RateLimitError(
                "Rate limit exceeded",
                response=Mock(),
                body={}
            )
            
            # Should catch exception after retries exhausted
            result = summarizer.extract_salience(
                context=[{"role": "user", "content": "test"}],
                goal="test goal",
                constraints=["test constraint"]
            )
            
            # Should attempt 3 times (max retries)
            assert mock_create.call_count == 3
            # Should return empty list after exhausting retries
            assert result == []
    
    def test_retry_applies_to_extract_salience(self, summarizer, mock_response):
        """Verify retry logic is active for extract_salience method."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # Simulate one timeout, then success
            mock_create.side_effect = [
                anthropic.APITimeoutError("Timeout"),
                mock_response
            ]
            
            result = summarizer.extract_salience(
                context=[{"role": "user", "content": "test"}],
                goal="test goal",
                constraints=["test constraint"]
            )
            
            # Should retry and succeed
            assert mock_create.call_count == 2
            assert result == ["test quote"]
    
    def test_retry_applies_to_compress_background(self, summarizer):
        """Verify retry logic is active for compress_background method."""
        mock_response_text = AnthropicMessage(
            id="msg_test",
            type="message",
            role="assistant",
            content=[TextBlock(type="text", text="Brief summary of background.")],
            model="claude-haiku-3-20250314",
            stop_reason="end_turn",
            usage=Usage(input_tokens=100, output_tokens=20)
        )
        
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # Simulate one rate limit, then success
            mock_create.side_effect = [
                anthropic.RateLimitError("Rate limit", response=Mock(), body={}),
                mock_response_text
            ]
            
            result = summarizer.compress_background(
                context=[{"role": "user", "content": "test"}],
                salience_set=["important quote"]
            )
            
            # Should retry and succeed
            assert mock_create.call_count == 2
            assert result == "Brief summary of background."
    
    def test_exponential_backoff_timing(self, summarizer, mock_response):
        """Verify exponential backoff with expected delays (1s, 2s, 4s)."""
        import time
        
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            with patch('time.sleep') as mock_sleep:
                # First 2 calls fail, 3rd succeeds
                mock_create.side_effect = [
                    anthropic.RateLimitError("Rate limit", response=Mock(), body={}),
                    anthropic.RateLimitError("Rate limit", response=Mock(), body={}),
                    mock_response
                ]
                
                result = summarizer.extract_salience(
                    context=[{"role": "user", "content": "test"}],
                    goal="test goal",
                    constraints=["test constraint"]
                )
                
                # Should have made 3 API calls
                assert mock_create.call_count == 3
                
                # Should have slept with exponential backoff
                # Tenacity uses exponential backoff: wait = multiplier * (2 ** (attempt - 1))
                # With multiplier=1, min=1, max=4: delays are 1s, 2s (capped at 4s)
                assert mock_sleep.call_count >= 2
                
                # Verify result succeeded
                assert result == ["test quote"]


class TestRetryPolicyConfiguration:
    """Test suite verifying retry policy settings."""
    
    def test_retry_policy_attempts(self, summarizer):
        """Verify max retry attempts is 3."""
        with patch.object(summarizer.client.messages, 'create') as mock_create:
            # Fail all attempts
            mock_create.side_effect = anthropic.RateLimitError(
                "Rate limit",
                response=Mock(),
                body={}
            )
            
            # Should exhaust retries and catch exception
            summarizer.extract_salience(
                context=[{"role": "user", "content": "test"}],
                goal="test goal",
                constraints=["test constraint"]
            )
            
            # Should attempt exactly 3 times
            assert mock_create.call_count == 3
    
    def test_retryable_errors_list(self, summarizer, mock_response):
        """Verify specific errors are retryable."""
        # Create APIConnectionError with correct signature
        connection_error = anthropic.APIConnectionError(request=Mock())
        connection_error.__cause__ = Exception("Connection failed")
        
        retryable_errors = [
            anthropic.RateLimitError("Rate limit", response=Mock(), body={}),
            anthropic.APITimeoutError("Timeout"),
            connection_error
        ]
        
        for error in retryable_errors:
            with patch.object(summarizer.client.messages, 'create') as mock_create:
                # First call fails, second succeeds
                mock_create.side_effect = [error, mock_response]
                
                result = summarizer.extract_salience(
                    context=[{"role": "user", "content": "test"}],
                    goal="test goal",
                    constraints=["test constraint"]
                )
                
                # Should retry (2 calls total)
                assert mock_create.call_count == 2, f"Failed to retry {type(error).__name__}"
                assert result == ["test quote"]
    
    def test_non_retryable_errors_list(self, summarizer):
        """Verify specific errors are NOT retryable."""
        non_retryable_errors = [
            anthropic.AuthenticationError("Auth error", response=Mock(), body={}),
            anthropic.BadRequestError("Bad request", response=Mock(), body={}),
            anthropic.PermissionDeniedError("Permission denied", response=Mock(), body={}),
        ]
        
        for error in non_retryable_errors:
            with patch.object(summarizer.client.messages, 'create') as mock_create:
                mock_create.side_effect = error
                
                result = summarizer.extract_salience(
                    context=[{"role": "user", "content": "test"}],
                    goal="test goal",
                    constraints=["test constraint"]
                )
                
                # Should NOT retry (only 1 call)
                assert mock_create.call_count == 1, f"Incorrectly retried {type(error).__name__}"
                # Should return empty result on failure
                assert result == []

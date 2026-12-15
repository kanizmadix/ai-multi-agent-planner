"""Tests for the retry helper."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import anthropic
import pytest


def test_retry_success_first_attempt():
    from retry import with_retry
    fn = MagicMock(return_value="ok")
    out = with_retry(fn, max_retries=3, base_delay=0.001)()
    assert out == "ok"
    assert fn.call_count == 1


def test_retry_on_rate_limit_then_succeeds():
    from retry import with_retry

    err = anthropic.RateLimitError(
        message="rate", response=MagicMock(status_code=429), body=None
    )
    fn = MagicMock(side_effect=[err, err, "ok"])
    with patch("retry.time.sleep"):
        out = with_retry(fn, max_retries=3, base_delay=0.001)()
    assert out == "ok"
    assert fn.call_count == 3


def test_retry_gives_up():
    from exceptions import MaxRetriesExceeded
    from retry import with_retry

    err = anthropic.APIConnectionError(request=MagicMock())
    fn = MagicMock(side_effect=err)
    with patch("retry.time.sleep"):
        with pytest.raises(MaxRetriesExceeded):
            with_retry(fn, max_retries=2, base_delay=0.001)()


def test_non_retryable_error_raises():
    from retry import with_retry

    fn = MagicMock(side_effect=ValueError("boom"))
    with pytest.raises(ValueError):
        with_retry(fn, max_retries=3, base_delay=0.001)()
    assert fn.call_count == 1

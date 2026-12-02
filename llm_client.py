"""llm_client.py -- Resilient chat-completion client for mock_llm and live OpenRouter-compatible APIs."""
import os
import time
import requests
import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"

# Simple counters so scripts can report finish_reason and recovered 429 retries
STATS = {
    "rate_limit_retries": 0,
    "last_finish_reason": None,
}


def reset_stats():
    """Reset client-side telemetry counters before an independent run."""
    STATS["rate_limit_retries"] = 0
    STATS["last_finish_reason"] = None


def call_llm(messages, temperature=0.0, max_tokens=300, url=None, api_key=None):
    """Send chat messages to mock_llm (or a live endpoint when LLM_MODE=live) with 429 retry logic.

    Args:
        messages: List of dicts, each with 'role' and 'content'.
        temperature: Sampling temperature (default 0.0).
        max_tokens: Maximum tokens to generate (default 300).
        url: Optional override URL (used to test 404 handling).
        api_key: Optional override Bearer token (used to test 401 handling).

    Returns:
        The assistant's generated text string on HTTP 200.

    Raises:
        RuntimeError: On 400, 401, 404, unexpected HTTP codes, or exhausted 429 retries.
    """
    live_mode = os.getenv("LLM_MODE", "").strip().lower() == "live"

    if live_mode:
        target_url = url or os.getenv("LLM_API_URL", mock_llm.URL)
        token = os.getenv("LLM_API_KEY", "") if api_key is None else api_key
        post_fn = requests.post
    else:
        target_url = url or mock_llm.URL
        token = "mock-local-key" if api_key is None else api_key
        post_fn = mock_llm.post

    headers = {
        "Authorization": f"Bearer {token}" if token else "",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        resp = post_fn(target_url, headers=headers, json=payload)
        code = resp.status_code

        if code == 200:
            data = resp.json()
            choice = data["choices"][0]
            finish_reason = choice.get("finish_reason", "stop")
            STATS["last_finish_reason"] = finish_reason
            if finish_reason == "length":
                print("[Notice] Response truncated because finish_reason='length'.")
            return choice["message"]["content"]

        if code == 429:
            if attempt < MAX_RETRIES:
                STATS["rate_limit_retries"] += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError("HTTP 429: Rate limit exceeded after maximum retries.")

        if code in (400, 401, 404):
            err_msg = resp.json().get("error", {}).get("message", "Request rejected")
            raise RuntimeError(f"HTTP {code}: {err_msg}")

        raise RuntimeError(f"Unexpected HTTP status {code}: {resp.text}")

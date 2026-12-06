
"""Reliable chat-completion client for offline and optional live use."""

import os
import time
import warnings

import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
RATE_LIMIT_RECOVERIES = 0

LIVE_URL = "https://openrouter.ai/api/v1/chat/completions"


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send messages to the configured chat endpoint.

    Uses the offline mock by default. Set LLM_MODE=live and
    OPENROUTER_API_KEY to use the live OpenRouter endpoint.

    Retries HTTP 429 responses up to three times.

    Returns:
        str: Assistant response text.
    """
    global RATE_LIMIT_RECOVERIES

    mode = os.getenv("LLM_MODE", "mock").lower()

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    headers = {
        "Content-Type": "application/json",
    }

    if mode == "mock":
        headers["Authorization"] = "Bearer offline-test-token"
        post_function = mock_llm.post
        endpoint = mock_llm.URL

    elif mode == "live":
        api_key = os.getenv("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError(
                "LLM_MODE is live, but OPENROUTER_API_KEY "
                "is not set in the environment."
            )

        headers["Authorization"] = f"Bearer {api_key}"

        import requests

        post_function = requests.post
        endpoint = LIVE_URL

    else:
        raise ValueError("Invalid LLM_MODE. Use 'mock' or 'live'.")

    recovered_429_count = 0

    for retry_number in range(MAX_RETRIES + 1):
        response = post_function(
            endpoint,
            headers=headers,
            json=payload,
            timeout=30,
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "The model response was truncated because "
                    "the maximum token limit was reached.",
                    RuntimeWarning,
                )

            RATE_LIMIT_RECOVERIES += recovered_429_count

            return choice["message"]["content"]

        if response.status_code == 429:
            if retry_number < MAX_RETRIES:
                recovered_429_count += 1

                delay = BASE_DELAY * (2 ** retry_number)
                time.sleep(delay)

                continue

            raise RuntimeError(
                f"Rate limit persisted after {MAX_RETRIES} retries."
            )

        if response.status_code in (400, 401, 404):
            try:
                detail = response.json().get(
                    "error", {}
                ).get("message", response.text)
            except (ValueError, AttributeError):
                detail = response.text

            raise RuntimeError(
                f"Chat API request failed with HTTP "
                f"{response.status_code}: {detail}"
            )

        raise RuntimeError(
            f"Chat API request failed with HTTP "
            f"{response.status_code}: {response.text}"
        )

    raise RuntimeError("Unexpected request failure.")

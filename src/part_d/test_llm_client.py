
"""Tests for the reliable offline LLM client."""

import llm_client
import mock_llm
import sys
from pathlib import Path
import warnings

# --------------------------------------------------
# 1. Locate the project root BEFORE importing modules
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

# Import project modules after setting the path.


# --------------------------------------------------
# 2. Authentication and incorrect URL tests
# --------------------------------------------------

print("\n========== AUTHENTICATION TESTS ==========")

# Test 401: Missing Authorization header.
mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    },
)

print("Missing Authorization status:", response.status_code)
assert response.status_code == 401


# Test 404: Incorrect URL.
mock_llm.reset()

response = mock_llm.post(
    "https://wrong-url.example.com",
    headers={
        "Authorization": "Bearer test-token",
        "Content-Type": "application/json",
    },
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    },
)

print("Wrong URL status:", response.status_code)
assert response.status_code == 404


# --------------------------------------------------
# 3. Maximum token limit test
# --------------------------------------------------

print("\n========== TOKEN LIMIT TEST ==========")

mock_llm.reset()

response = mock_llm.post(
    mock_llm.URL,
    headers={
        "Authorization": "Bearer test-token",
        "Content-Type": "application/json",
    },
    json={
        "model": "openai/gpt-4o-mini",
        "messages": [
            {"role": "user", "content": "What is my name?"}
        ],
        "temperature": 0.0,
        "max_tokens": 3,
    },
)

finish_reason = response.json()["choices"][0]["finish_reason"]

print("Direct mock finish_reason:", finish_reason)
assert finish_reason == "length"


# Verify that llm_client detects truncation.
mock_llm.reset()

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")

    llm_client.call_llm(
        [{"role": "user", "content": "What is my name?"}],
        max_tokens=3,
    )

    length_warnings = [
        warning
        for warning in caught
        if "truncated" in str(warning.message)
    ]

assert length_warnings
print("Client truncation warning: detected")


# --------------------------------------------------
# 4. Conversation memory tests
# --------------------------------------------------

print("\n========== MEMORY TEST ==========")

# Without conversation history.
mock_llm.reset()

answer_without_history = llm_client.call_llm(
    [{"role": "user", "content": "What is my name?"}]
)

print("Without conversation history:", answer_without_history)

assert answer_without_history == "I do not know your name."


# With conversation history.
mock_llm.reset()

answer_with_history = llm_client.call_llm(
    [
        {"role": "user", "content": "My name is Asha."},
        {
            "role": "assistant",
            "content": "Nice to meet you, Asha."
        },
        {"role": "user", "content": "What is my name?"},
    ]
)

print("With conversation history:", answer_with_history)

assert answer_with_history == "Your name is Asha."


# --------------------------------------------------
# 5. Rate-limit recovery test
# --------------------------------------------------

print("\n========== RATE LIMIT TEST ==========")

mock_llm.reset()
llm_client.RATE_LIMIT_RECOVERIES = 0

successful_responses = 0

for i in range(30):
    answer = llm_client.call_llm(
        [
            {
                "role": "user",
                "content": f"Simple test call {i + 1}"
            }
        ]
    )

    assert answer
    successful_responses += 1

total_mock_calls = mock_llm._state["calls"]

print("Successful responses:", successful_responses)
print("Recovered rate limits:", llm_client.RATE_LIMIT_RECOVERIES)
print("Total calls to mock_llm.post:", total_mock_calls)

assert successful_responses == 30
assert llm_client.RATE_LIMIT_RECOVERIES == 3
assert total_mock_calls == 33

print("\nAll LLM client tests passed!")

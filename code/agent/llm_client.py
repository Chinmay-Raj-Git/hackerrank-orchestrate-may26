"""
llm_client.py — Thin wrapper around the OpenRouter API (Llama 3.2 3B Instruct).

Rules:
  • API key is ALWAYS read from the environment variable OPENROUTER_API_KEY.
  • On any failure (network error, API error, missing key), this module returns
    None so the caller can fall back to the plain-text path gracefully.
  • The LLM is NEVER allowed to introduce new facts — prompts must enforce
    "only rewrite/summarise the provided context".
"""

import os
import json
import logging
from typing import Optional

import urllib.request
import urllib.error
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL   = "meta-llama/llama-3.2-3b-instruct"
MAX_TOKENS         = 400          # Keep responses concise
TEMPERATURE        = 0.2          # Low temperature → more deterministic output
REQUEST_TIMEOUT    = 20           # Seconds before we give up and fall back

logger = logging.getLogger("triage.llm")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_completion(system_prompt: str, user_prompt: str) -> Optional[str]:
    """
    Call the OpenRouter API and return the assistant's reply as a string.

    Parameters
    ----------
    system_prompt : Instruction context (role + constraints).
    user_prompt   : The actual request (ticket + retrieved context).

    Returns
    -------
    Generated text string, or None if the API call fails for any reason.
    The caller must implement a fallback when None is returned.
    """
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        logger.warning("OPENROUTER_API_KEY not set — skipping LLM call.")
        return None

    # Build the request payload
    payload = json.dumps({
        "model":       OPENROUTER_MODEL,
        "max_tokens":  MAX_TOKENS,
        "temperature": TEMPERATURE,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    }).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }

    req = urllib.request.Request(
        OPENROUTER_API_URL,
        data=payload,
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        logger.error("OpenRouter HTTP %s: %s", exc.code, exc.reason)
        return None
    except urllib.error.URLError as exc:
        logger.error("OpenRouter connection error: %s", exc.reason)
        return None
    except Exception as exc:
        logger.error("Unexpected LLM error: %s", exc)
        return None

    # Parse the JSON response
    try:
        data = json.loads(body)
        text = data["choices"][0]["message"]["content"].strip()
        return text if text else None
    except (KeyError, IndexError, json.JSONDecodeError) as exc:
        logger.error("Failed to parse OpenRouter response: %s — body: %s", exc, body[:300])
        return None

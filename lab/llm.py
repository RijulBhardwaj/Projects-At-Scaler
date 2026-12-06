"""Key-optional LLM calls over plain HTTPS (Anthropic or OpenAI). Keys are never stored or logged."""
from __future__ import annotations

import requests

PROVIDERS = {
    "Anthropic": {"models": ["claude-sonnet-5-5", "claude-haiku-5-5"], "url": "https://api.anthropic.com/v1/messages"},
    "OpenAI": {"models": ["gpt-4o-mini", "gpt-4o"], "url": "https://api.openai.com/v1/chat/completions"},
}


class LLMError(RuntimeError):
    pass


def complete(provider: str, api_key: str, model: str, system: str, user: str,
             max_tokens: int = 700, timeout: int = 60) -> str:
    if not api_key:
        raise LLMError("No API key set.")
    try:
        if provider == "Anthropic":
            r = requests.post(PROVIDERS[provider]["url"], timeout=timeout, headers={
                "x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                json={"model": model, "max_tokens": max_tokens, "system": system,
                      "messages": [{"role": "user", "content": user}]})
            r.raise_for_status()
            return "".join(b.get("text", "") for b in r.json()["content"] if b.get("type") == "text").strip()
        if provider == "OpenAI":
            r = requests.post(PROVIDERS[provider]["url"], timeout=timeout, headers={
                "authorization": f"Bearer {api_key}", "content-type": "application/json"},
                json={"model": model, "max_tokens": max_tokens,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        raise LLMError(f"{provider} returned HTTP {code}. Check the key, model name and quota.") from None
    except (requests.RequestException, KeyError, ValueError) as e:
        raise LLMError(f"{provider} call failed ({type(e).__name__}).") from None
    raise LLMError(f"Unknown provider {provider!r}.")

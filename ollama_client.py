"""Minimal HTTP client for a local Ollama server (100% offline)."""

from __future__ import annotations

import json
from typing import Generator, List, Tuple

import requests

from config import CHAT_MODEL, EMBED_MODEL, OLLAMA_BASE_URL


class OllamaError(RuntimeError):
    """Raised when Ollama is unreachable or returns an error."""


def check_health(base_url: str = OLLAMA_BASE_URL) -> Tuple[bool, List[str], str]:
    """Check if Ollama is running and return (is_ok, installed_models, message)."""
    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=3)
        resp.raise_for_status()
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        return True, models, "Ollama is running locally."
    except requests.RequestException:
        return (
            False,
            [],
            f"Cannot connect to Ollama at {base_url}. Run `ollama serve` in a terminal.",
        )


def embed_texts(
    texts: List[str],
    model: str = EMBED_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    batch_size: int = 32,
) -> List[List[float]]:
    """Generate embeddings for a list of strings via Ollama's /api/embed endpoint."""
    if not texts:
        return []

    all_embeddings: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        try:
            resp = requests.post(
                f"{base_url}/api/embed",
                json={"model": model, "input": batch},
                timeout=120,
            )
            if resp.status_code == 404:
                raise OllamaError(
                    f"Embedding model '{model}' not found. Run: ollama pull {model}"
                )
            resp.raise_for_status()
            data = resp.json()
            embeddings = data.get("embeddings")
            if not embeddings:
                raise OllamaError(f"Unexpected response from Ollama /api/embed: {data}")
            all_embeddings.extend(embeddings)
        except requests.ConnectionError as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {base_url}. Start it with `ollama serve`."
            ) from exc
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama embedding request failed: {exc}") from exc

    return all_embeddings


def chat_stream(
    messages: List[dict],
    model: str = CHAT_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    temperature: float = 0.2,
) -> Generator[str, None, None]:
    """Stream assistant tokens from Ollama's /api/chat endpoint."""
    try:
        with requests.post(
            f"{base_url}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "options": {"temperature": temperature},
            },
            stream=True,
            timeout=300,
        ) as resp:
            if resp.status_code == 404:
                raise OllamaError(
                    f"Chat model '{model}' not found. Run: ollama pull {model}"
                )
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                payload = json.loads(line)
                token = payload.get("message", {}).get("content", "")
                if token:
                    yield token
                if payload.get("done"):
                    break
    except requests.ConnectionError as exc:
        raise OllamaError(
            f"Cannot reach Ollama at {base_url}. Start it with `ollama serve`."
        ) from exc
    except requests.RequestException as exc:
        raise OllamaError(f"Ollama chat request failed: {exc}") from exc


def chat(
    messages: List[dict],
    model: str = CHAT_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    temperature: float = 0.2,
) -> str:
    """Non-streaming chat helper returning the full assistant response."""
    return "".join(
        chat_stream(
            messages=messages,
            model=model,
            base_url=base_url,
            temperature=temperature,
        )
    )

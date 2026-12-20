"""Thin wrapper around the Gemini API: one place for calls, retries and errors."""

import logging
import queue
import re
import threading
import time
from collections.abc import Callable
from typing import TypeVar

import httpx2
from google import genai
from google.genai import errors, types

logger = logging.getLogger(__name__)
T = TypeVar("T")

_RETRYABLE = {429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 4
_MAX_WAIT_SECONDS = 65
_EMBED_BATCH = 50
_TIMEOUT_SECONDS = 45


class LLMError(Exception):
    """Gemini could not answer. The message is safe to show to the user."""


class ModelOverloaded(LLMError):
    """The model is too busy or its quota is used up; another model may work."""


class ModelSwitched(Exception):
    """The backup model took over mid-conversation, so the question must restart.

    Earlier turns carry thought signatures that belong to the first model.
    """


def _suggested_wait(error: errors.APIError) -> float | None:
    """Seconds Google asks us to wait, if it said so."""
    match = re.search(r"retryDelay'?\"?: ?'?\"?([\d.]+)s", str(error.details))
    return float(match[1]) if match else None


def _explain(error: errors.APIError) -> str:
    message = error.message or str(error)
    if error.code in (401, 403) or "API key not valid" in message:
        return "Gemini rejected the API key. Check GEMINI_API_KEY in .env."
    if error.code == 404:
        return f"Gemini model not found. Check GEMINI_MODEL and EMBEDDING_MODEL in .env. ({message})"
    if error.code == 429:
        return "Gemini's rate limit or daily quota is used up. Wait and try again."
    if error.code in (503, 504):
        return "Gemini is overloaded at the moment. Try again in a few minutes."
    return f"Gemini request failed ({error.code}): {message}"


def _with_deadline(call: Callable[[], T], seconds: float) -> T:
    """Run a call with a hard time limit.

    The SDK's timeout only limits each wait on the network, and a stalled
    connection was seen to hang for minutes. The abandoned thread is a daemon,
    so it cannot keep the program alive.
    """
    outcome: queue.Queue[tuple[bool, object]] = queue.Queue()

    def work() -> None:
        try:
            outcome.put((True, call()))
        except Exception as error:  # handed to the caller below
            outcome.put((False, error))

    threading.Thread(target=work, daemon=True).start()
    try:
        succeeded, value = outcome.get(timeout=seconds)
    except queue.Empty:
        raise TimeoutError(f"no reply within {seconds:.0f} seconds") from None
    if not succeeded:
        raise value  # type: ignore[misc]
    return value  # type: ignore[return-value]


class GeminiClient:
    """Text generation and embeddings with retries."""

    def __init__(self, api_key: str, model: str, embedding_model: str, fallback_model: str = "",
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if not api_key:
            raise LLMError("GEMINI_API_KEY is missing. Copy .env.example to .env and add your key.")
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=_TIMEOUT_SECONDS * 1000))
        self._model = model
        self._fallback_model = fallback_model if fallback_model != model else ""
        self._embedding_model = embedding_model
        self._sleep = sleep

    def generate(self, contents: list[types.Content],
                 config: types.GenerateContentConfig) -> types.GenerateContentResponse:
        """Ask the model, moving to the backup model if the main one is unavailable."""
        def call() -> types.GenerateContentResponse:
            return self._client.models.generate_content(
                model=self._model, contents=contents, config=config)

        if not self._fallback_model:
            return self._with_retries(call)
        try:
            # With a backup at hand, do not wait long for a busy model.
            return self._with_retries(call, max_attempts=2)
        except ModelOverloaded as error:
            logger.warning("%s is unavailable (%s) Switching to %s.",
                           self._model, error, self._fallback_model)
            self._model, self._fallback_model = self._fallback_model, ""
        if any(part.thought_signature for c in contents for part in c.parts or []):
            raise ModelSwitched
        return self._with_retries(call)

    def embed_documents(self, items: list[tuple[str, str]]) -> list[list[float]]:
        """Embed (title, text) pairs."""
        texts = [f"title: {title or 'none'} | text: {text}" for title, text in items]
        return self._embed(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._embed([f"task: search result | query: {query}"])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _EMBED_BATCH):
            # One Content per text: a plain list of strings would be merged
            # into a single embedding by gemini-embedding-2.
            batch = [types.Content(parts=[types.Part(text=t)])
                     for t in texts[start:start + _EMBED_BATCH]]
            response = self._with_retries(lambda: self._client.models.embed_content(
                model=self._embedding_model, contents=batch,
                config=types.EmbedContentConfig(output_dimensionality=768)))
            found = [e.values for e in response.embeddings or [] if e.values]
            if len(found) != len(batch):
                raise LLMError(f"Expected {len(batch)} embeddings from Gemini but got {len(found)}.")
            vectors.extend(found)
        return vectors

    def _with_retries(self, call: Callable[[], T], max_attempts: int = _MAX_ATTEMPTS) -> T:
        for attempt in range(1, max_attempts + 1):
            try:
                return _with_deadline(call, _TIMEOUT_SECONDS + 5)
            except errors.APIError as error:
                wait = _suggested_wait(error) or 2 ** attempt
                daily = "PerDay" in str(error.details)
                # A 504 already cost the full timeout, so a backup model is the better bet.
                slow = error.code == 504 and max_attempts < _MAX_ATTEMPTS
                if error.code not in _RETRYABLE:
                    raise LLMError(_explain(error)) from error
                if daily or slow or wait > _MAX_WAIT_SECONDS or attempt == max_attempts:
                    raise ModelOverloaded(_explain(error)) from error
                reason = f"Gemini returned {error.code}"
            except (httpx2.HTTPError, TimeoutError) as error:
                slow = isinstance(error, (TimeoutError, httpx2.TimeoutException))
                if attempt == max_attempts or (slow and max_attempts < _MAX_ATTEMPTS):
                    raise ModelOverloaded(f"Could not reach Gemini: {error}") from error
                wait, reason = 2 ** attempt, "Connection problem"
            logger.warning("%s; retrying in %.0f s", reason, wait)
            self._sleep(wait)
        raise AssertionError("unreachable")

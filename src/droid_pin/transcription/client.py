"""Groq Whisper API client."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from groq import Groq
from groq._exceptions import APIError, RateLimitError

from ..config import settings

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    """Result from a single transcription request."""

    text: str
    language: str | None = None
    duration: float | None = None
    segments: list | None = field(default_factory=list)
    words: list | None = field(default_factory=list)


class GroqWhisperClient:
    """Wrapper for the Groq Whisper API with retry logic."""

    def __init__(self, api_key: str | None = None) -> None:
        """Initialize the Groq Whisper client.

        Args:
            api_key: Groq API key. Defaults to the configured value.

        Raises:
            ValueError: If no API key is available.
        """
        self.api_key = api_key or settings.groq_api_key
        if not self.api_key:
            raise ValueError("Groq API key not provided (set GROQ_API_KEY in your .env)")
        self.client = Groq(api_key=self.api_key)
        self.config = settings.transcription

    def transcribe(
        self,
        audio_path: Path,
        model: str | None = None,
        language: str | None = None,
        temperature: float | None = None,
        response_format: str | None = None,
        prompt: str | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file using the Groq Whisper API.

        Args:
            audio_path: Path to audio file.
            model: Whisper model id. Defaults to the default preset's model.
            language: ISO-639-1 language code (optional, auto-detect if None).
            temperature: Sampling temperature. Defaults to config value.
            response_format: One of ``json``/``text``/``verbose_json``.
            prompt: Context prompt for transcription style.
            max_retries: Maximum retry attempts on failure.
            retry_delay: Base delay (seconds) for exponential backoff.

        Returns:
            TranscriptionResult with text and metadata.

        Raises:
            APIError: If transcription fails after retries.
        """
        model = model or self.config.get_preset().model
        response_format = response_format or self.config.response_format
        temperature = 0.0 if temperature is None else temperature
        language = language or self.config.language
        max_retries = max_retries if max_retries is not None else self.config.max_retries
        retry_delay = retry_delay if retry_delay is not None else self.config.retry_delay

        last_error: Exception | None = None

        for attempt in range(max_retries):
            try:
                with open(audio_path, "rb") as audio_file:
                    response = self.client.audio.transcriptions.create(
                        file=(audio_path.name, audio_file),
                        model=model,
                        language=language,
                        response_format=response_format,
                        temperature=temperature,
                        prompt=prompt,
                    )

                return self._parse_response(response, response_format)

            except RateLimitError as e:
                last_error = e
                wait_time = retry_delay * (2**attempt)  # exponential backoff
                logger.warning("Rate limited on %s; retrying in %.1fs", audio_path.name, wait_time)
                time.sleep(wait_time)

            except APIError as e:
                last_error = e
                if attempt < max_retries - 1:
                    logger.warning("API error on %s (%s); retrying", audio_path.name, e)
                    time.sleep(retry_delay)

        raise last_error or RuntimeError("Transcription failed after retries")

    @staticmethod
    def _parse_response(response: object, response_format: str) -> TranscriptionResult:
        """Convert a Groq response into a TranscriptionResult."""
        if response_format == "text":
            return TranscriptionResult(text=str(response))
        if response_format == "verbose_json":
            return TranscriptionResult(
                text=getattr(response, "text", "") or "",
                language=getattr(response, "language", None),
                duration=getattr(response, "duration", None),
                segments=getattr(response, "segments", None),
                words=getattr(response, "words", None),
            )
        # plain json
        return TranscriptionResult(text=getattr(response, "text", "") or "")

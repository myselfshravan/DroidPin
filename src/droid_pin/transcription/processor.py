"""Transcription orchestration."""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..audio.chunker import AudioChunk, AudioChunker
from ..audio.extractor import AudioExtractor
from ..config import settings
from .client import GroqWhisperClient, TranscriptionResult

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Complete processing result."""

    text: str
    language: str | None = None
    total_duration_ms: int = 0
    chunk_count: int = 1
    segments: list = field(default_factory=list)
    words: list = field(default_factory=list)
    source_file: str = ""
    was_video: bool = False
    model: str = ""


class TranscriptionProcessor:
    """Orchestrates the complete transcription workflow."""

    def __init__(
        self,
        api_key: str | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> None:
        """Initialize the transcription processor.

        Args:
            api_key: Groq API key.
            progress_callback: Callback(current, total, message) for progress updates.
        """
        self.extractor = AudioExtractor()
        self.chunker = AudioChunker()
        self.client = GroqWhisperClient(api_key)
        self.progress_callback = progress_callback
        logger.info("TranscriptionProcessor initialized")

    def _report_progress(self, current: int, total: int, message: str) -> None:
        """Report progress if callback is set."""
        logger.info("[%s/%s] %s", current, total, message)
        if self.progress_callback:
            self.progress_callback(current, total, message)

    @staticmethod
    def _shift_timestamps(items: list | None, offset_s: float) -> list:
        """Move chunk-relative segment/word timestamps onto the source file's timeline.

        Whisper times every chunk from zero, so without this a 3-chunk file's SRT/VTT
        restarts at 00:00:00 twice. Dicts are shifted in a copy; objects keep their
        ``start``/``end`` attributes updated on a shallow copy.
        """
        if not items:
            return []
        if not offset_s:
            return list(items)
        shifted = []
        for item in items:
            if isinstance(item, dict):
                item = dict(item)
                for key in ("start", "end"):
                    if item.get(key) is not None:
                        item[key] = float(item[key]) + offset_s
            else:
                item = copy.copy(item)
                for key in ("start", "end"):
                    value = getattr(item, key, None)
                    if value is not None:
                        setattr(item, key, float(value) + offset_s)
            shifted.append(item)
        return shifted

    @staticmethod
    def _combine_transcriptions(results: list[TranscriptionResult]) -> str:
        """Combine chunk transcriptions."""
        texts = [r.text.strip() for r in results if r.text]
        return " ".join(texts)

    def process(
        self,
        file_path: Path,
        preset_name: str | None = None,
        model: str | None = None,
        language: str | None = None,
        temperature: float | None = None,
        prompt: str | None = None,
    ) -> ProcessingResult:
        """Process an audio or video file for transcription.

        Args:
            file_path: Path to audio or video file.
            preset_name: Config preset name (overrides model/language/temperature defaults).
            model: Explicit model id (overrides preset model).
            language: ISO-639-1 language code (optional).
            temperature: Sampling temperature (optional).
            prompt: Context prompt for transcription.

        Returns:
            ProcessingResult with combined transcription.
        """
        # Resolve the effective model/language/temperature from preset + overrides.
        resolved_model, preset_language, preset_temperature = settings.transcription.resolve(
            preset_name
        )
        model = model or resolved_model
        language = language if language is not None else preset_language
        temperature = temperature if temperature is not None else preset_temperature

        logger.info("Starting processing: %s (model=%s)", file_path.name, model)
        audio_path = file_path
        was_video = False
        temp_audio_path: Path | None = None
        chunks: list[AudioChunk] = []

        try:
            # Step 1: extract audio if video.
            if self.extractor.is_video_file(file_path):
                self._report_progress(0, 100, "Extracting audio from video...")
                audio_path = self.extractor.extract(file_path)
                temp_audio_path = audio_path
                was_video = True
                self._report_progress(10, 100, "Audio extracted")

            # Step 2: chunk audio if needed.
            self._report_progress(15, 100, "Loading and analyzing audio file...")

            def chunk_progress(msg: str) -> None:
                self._report_progress(15, 100, msg)

            chunks = self.chunker.chunk_audio(audio_path, progress_callback=chunk_progress)
            chunk_count = len(chunks)
            self._report_progress(20, 100, f"Ready to transcribe {chunk_count} chunk(s)")

            # Step 3: transcribe each chunk.
            results: list[TranscriptionResult] = []
            for i, chunk in enumerate(chunks):
                progress = 20 + int(((i + 1) / chunk_count) * 70)
                self._report_progress(
                    progress,
                    100,
                    f"Transcribing chunk {i + 1}/{chunk_count}...",
                )

                logger.info("Sending chunk %d to Groq API: %s", i + 1, chunk.path.name)
                result = self.client.transcribe(
                    audio_path=chunk.path,
                    model=model,
                    language=language,
                    temperature=temperature,
                    prompt=prompt,
                )
                logger.info("Chunk %d transcribed: %d chars", i + 1, len(result.text))
                results.append(result)

            # Step 4: combine results.
            self._report_progress(95, 100, "Combining transcriptions...")
            combined_text = self._combine_transcriptions(results)

            total_duration = sum(c.duration_ms for c in chunks)
            detected_language = results[0].language if results else None
            all_segments: list = []
            all_words: list = []
            for chunk, result in zip(chunks, results, strict=True):
                offset_s = chunk.start_ms / 1000
                all_segments.extend(self._shift_timestamps(result.segments, offset_s))
                all_words.extend(self._shift_timestamps(result.words, offset_s))

            self._report_progress(100, 100, "Transcription complete!")
            logger.info("Processing complete: %d chars total", len(combined_text))

            return ProcessingResult(
                text=combined_text,
                language=detected_language,
                total_duration_ms=total_duration,
                chunk_count=chunk_count,
                segments=all_segments,
                words=all_words,
                source_file=file_path.name,
                was_video=was_video,
                model=model,
            )

        except Exception as e:
            logger.error("Processing failed: %s", e, exc_info=True)
            raise

        finally:
            # Cleanup temporary files.
            logger.info("Cleaning up temporary files...")
            self.chunker.cleanup_chunks(chunks)
            if temp_audio_path:
                self.extractor.cleanup(temp_audio_path)

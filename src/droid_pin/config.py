"""Application configuration.

Responsibilities are split cleanly:

* **Non-secret runtime parameters** (model presets, chunk sizes, storage paths,
  log level, ...) are loaded from ``config.yaml`` at the project root.
* **Secrets** (currently just the Groq API key) are loaded from a ``.env`` file
  via ``python-dotenv`` and never written into ``config.yaml``.

The config file path can be overridden with the ``DROID_PIN_CONFIG`` environment
variable. All storage paths are resolved relative to the project root so the app
is self-contained (no data in ``/tmp`` or the user's home directory).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# src/droid_pin/config.py -> parents[0]=droid_pin, [1]=src, [2]=project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config.yaml"
DEFAULT_ENV_PATH = _PROJECT_ROOT / ".env"

SupportedModel = Literal[
    "whisper-large-v3",
    "whisper-large-v3-turbo",
    "distil-whisper-large-v3-en",
]
ResponseFormat = Literal["json", "text", "verbose_json"]


@dataclass(frozen=True)
class Preset:
    """A named, user-editable transcription model configuration."""

    name: str
    model: str
    language: str | None = None
    temperature: float | None = None


@dataclass(frozen=True)
class TranscriptionConfig:
    """Groq Whisper transcription settings."""

    default_preset: str
    response_format: ResponseFormat
    temperature: float
    language: str | None
    max_retries: int
    retry_delay: float
    presets: tuple[Preset, ...]

    def get_preset(self, name: str | None = None) -> Preset:
        """Return the named preset (falling back gracefully)."""
        target = name or self.default_preset
        for preset in self.presets:
            if preset.name == target:
                return preset
        logger.warning("Preset %r not found; using first preset", target)
        return self.presets[0]

    def resolve(
        self,
        preset_name: str | None = None,
        language: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, str | None, float]:
        """Resolve (model, language, temperature) for a call.

        Precedence: explicit argument > preset override > global default.
        """
        preset = self.get_preset(preset_name)
        model = preset.model
        lang = language if language is not None else (preset.language or self.language)
        temp = (
            temperature
            if temperature is not None
            else (preset.temperature if preset.temperature is not None else self.temperature)
        )
        return model, lang, temp


@dataclass(frozen=True)
class AudioConfig:
    """Audio processing configuration."""

    max_chunk_size_mb: float
    sample_rate: int
    channels: int
    export_format: str
    chunk_duration_min: int

    @property
    def max_chunk_size_bytes(self) -> int:
        """Maximum chunk size in bytes."""
        return int(self.max_chunk_size_mb * 1024 * 1024)

    @property
    def chunk_duration_ms(self) -> int:
        """Chunk duration in milliseconds."""
        return self.chunk_duration_min * 60 * 1000


@dataclass(frozen=True)
class FileConfig:
    """Supported file formats."""

    audio_extensions: tuple[str, ...]
    video_extensions: tuple[str, ...]

    @property
    def all_extensions(self) -> tuple[str, ...]:
        """All supported file extensions."""
        return self.audio_extensions + self.video_extensions


@dataclass(frozen=True)
class StorageConfig:
    """Project-local storage layout."""

    data_dir: str
    subdirs: dict[str, str]

    @property
    def data_root(self) -> Path:
        """Absolute path to the data root (resolved from the project root)."""
        return _PROJECT_ROOT / self.data_dir

    def _sub(self, key: str) -> Path:
        return self.data_root / self.subdirs.get(key, key)

    @property
    def db_path(self) -> Path:
        """SQLite database file path."""
        return self._sub("db") / "transcriptions.db"

    @property
    def tmp_dir(self) -> Path:
        """Scratch directory for audio extraction/chunking."""
        return self._sub("tmp")

    @property
    def exports_dir(self) -> Path:
        """Directory for CLI / bulk exports."""
        return self._sub("exports")

    def ensure_dirs(self) -> None:
        """Create the data directory tree if it does not exist."""
        for path in (self.data_root, self.db_path.parent, self.tmp_dir, self.exports_dir):
            path.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# YAML -> dataclass builders (with defaults so partial configs are tolerated) #
# --------------------------------------------------------------------------- #

_DEFAULT_PRESETS = (
    Preset("large-v3", "whisper-large-v3"),
    Preset("turbo", "whisper-large-v3-turbo"),
)


def _build_audio(raw: dict[str, Any]) -> AudioConfig:
    return AudioConfig(
        max_chunk_size_mb=float(raw.get("max_chunk_size_mb", 15.0)),
        sample_rate=int(raw.get("sample_rate", 16000)),
        channels=int(raw.get("channels", 1)),
        export_format=str(raw.get("export_format", "mp3")),
        chunk_duration_min=int(raw.get("chunk_duration_min", 5)),
    )


def _build_files(raw: dict[str, Any]) -> FileConfig:
    audio = tuple(raw.get("audio_extensions") or ())
    video = tuple(raw.get("video_extensions") or ())
    if not audio:
        audio = (".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm")
    if not video:
        video = (".mp4", ".webm", ".mkv", ".avi", ".mov", ".wmv")
    return FileConfig(audio_extensions=audio, video_extensions=video)


def _build_transcription(raw: dict[str, Any]) -> TranscriptionConfig:
    presets_raw = raw.get("presets") or []
    presets = (
        tuple(
            Preset(
                name=p["name"],
                model=p["model"],
                language=p.get("language"),
                temperature=float(p["temperature"]) if p.get("temperature") is not None else None,
            )
            for p in presets_raw
        )
        or _DEFAULT_PRESETS
    )

    return TranscriptionConfig(
        default_preset=str(raw.get("default_preset", presets[0].name)),
        response_format=raw.get("response_format", "verbose_json"),
        temperature=float(raw.get("temperature", 0.0)),
        language=raw.get("language"),
        max_retries=int(raw.get("max_retries", 3)),
        retry_delay=float(raw.get("retry_delay", 1.0)),
        presets=presets,
    )


def _build_storage(raw: dict[str, Any]) -> StorageConfig:
    subdirs = raw.get("subdirs") or {}
    subdirs = {k: str(v) for k, v in subdirs.items()}
    for key, default in (("db", "db"), ("tmp", "tmp"), ("exports", "exports")):
        subdirs.setdefault(key, default)
    return StorageConfig(data_dir=str(raw.get("data_dir", "data")), subdirs=subdirs)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        logger.warning("Config file not found at %s; using built-in defaults", path)
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


class Settings:
    """Application settings, hydrated from ``config.yaml`` + ``.env``."""

    def __init__(self, config_path: Path | None = None) -> None:
        load_dotenv(DEFAULT_ENV_PATH)
        self.config_path = config_path or Path(
            os.getenv("DROID_PIN_CONFIG", str(DEFAULT_CONFIG_PATH))
        )

        raw = _load_yaml(self.config_path)
        app = raw.get("app") or {}

        self.log_level: str = str(app.get("log_level", "INFO"))
        self.groq_api_key: str = os.getenv("GROQ_API_KEY", "")

        self.audio = _build_audio(raw.get("audio") or {})
        self.files = _build_files(raw.get("files") or {})
        self.transcription = _build_transcription(raw.get("transcription") or {})
        self.storage = _build_storage(raw.get("storage") or {})

    def validate(self) -> list[str]:
        """Return a list of human-readable configuration errors (empty if OK)."""
        errors: list[str] = []
        if not self.groq_api_key:
            errors.append("GROQ_API_KEY is not set. Add it to your .env file (see .env.example).")
        return errors


# A module-level singleton; import this everywhere config is needed.
settings = Settings()

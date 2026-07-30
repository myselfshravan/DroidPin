"""Transcription exporters: TXT, JSON, SRT, VTT.

These helpers turn a :class:`~droid_pin.transcription.processor.ProcessingResult`
(which carries the ``verbose_json`` segments returned by Groq) into the common
transcription/subtitle formats. They are reused by both the UI and the CLI.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

SUPPORTED_FORMATS = ("txt", "json", "srt", "vtt")


def _segment_fields(seg: Any) -> tuple[float, float, str]:
    """Extract (start, end, text) from a segment that is a dict or an object."""
    if isinstance(seg, dict):
        return (
            float(seg.get("start", 0.0)),
            float(seg.get("end", 0.0)),
            str(seg.get("text", "")).strip(),
        )
    return (
        float(getattr(seg, "start", 0.0) or 0.0),
        float(getattr(seg, "end", 0.0) or 0.0),
        str(getattr(seg, "text", "") or "").strip(),
    )


def _format_timestamp(seconds: float, separator: str) -> str:
    """Format seconds as ``HH:MM:SS<sep>mmm`` (separator is ``,`` for SRT, ``.`` for VTT)."""
    if seconds < 0:
        seconds = 0.0
    millis = int(round((seconds - int(seconds)) * 1000))
    total_seconds = int(seconds)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def to_txt(result) -> str:
    """Plain text transcription."""
    return result.text.strip() + "\n"


def to_json(result) -> str:
    """Full result as pretty-printed JSON (segments + words included)."""
    try:
        payload = asdict(result)
    except TypeError:
        payload = {
            "text": result.text,
            "language": result.language,
            "total_duration_ms": result.total_duration_ms,
            "chunk_count": result.chunk_count,
            "segments": result.segments,
            "words": result.words,
            "source_file": result.source_file,
            "was_video": result.was_video,
            "model": result.model,
        }
    return json.dumps(payload, indent=2, default=str) + "\n"


def to_srt(result) -> str:
    """SubRip (SRT) subtitles built from segments."""
    lines: list[str] = []
    for index, seg in enumerate(result.segments or [], start=1):
        start, end, text = _segment_fields(seg)
        if not text:
            continue
        lines.append(str(index))
        lines.append(f"{_format_timestamp(start, ',')} --> {_format_timestamp(end, ',')}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip() + "\n" if lines else to_txt(result)


def to_vtt(result) -> str:
    """WebVTT subtitles built from segments."""
    lines: list[str] = ["WEBVTT", ""]
    for seg in result.segments or []:
        start, end, text = _segment_fields(seg)
        if not text:
            continue
        lines.append(f"{_format_timestamp(start, '.')} --> {_format_timestamp(end, '.')}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


_RENDERERS = {
    "txt": to_txt,
    "json": to_json,
    "srt": to_srt,
    "vtt": to_vtt,
}

_EXTENSIONS = {"txt": ".txt", "json": ".json", "srt": ".srt", "vtt": ".vtt"}


def render(result, fmt: str) -> tuple[str, str]:
    """Render ``result`` to ``(content, file_extension)`` for the given format.

    Raises:
        ValueError: if ``fmt`` is not a supported format.
    """
    fmt = fmt.lower()
    if fmt not in _RENDERERS:
        raise ValueError(f"Unsupported format '{fmt}'. Supported: {', '.join(SUPPORTED_FORMATS)}")
    return _RENDERERS[fmt](result), _EXTENSIONS[fmt]


def export_to_file(result, fmt: str, out_dir: Path, base_name: str | None = None) -> Path:
    """Write a rendered transcription to ``out_dir`` and return the file path.

    Args:
        result: The processing result to export.
        fmt: One of :data:`SUPPORTED_FORMATS`.
        out_dir: Directory to write into (created if missing).
        base_name: File stem. Defaults to the source file's stem.
    """
    content, ext = render(result, fmt)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = base_name or Path(result.source_file or "transcription").stem
    out_path = out_dir / f"{stem}{ext}"
    out_path.write_text(content, encoding="utf-8")
    return out_path

"""Tests for the transcription exporters."""

import json

import pytest

from droid_pin.transcription.exporters import (
    SUPPORTED_FORMATS,
    export_to_file,
    render,
    to_json,
    to_srt,
    to_txt,
    to_vtt,
)
from droid_pin.transcription.processor import ProcessingResult


def _sample_result() -> ProcessingResult:
    return ProcessingResult(
        text="Hello world. ",
        language="en",
        total_duration_ms=3000,
        chunk_count=1,
        segments=[
            {"start": 0.0, "end": 1.5, "text": "Hello"},
            {"start": 1.5, "end": 3.0, "text": "world"},
        ],
        source_file="meeting.mp3",
        model="whisper-large-v3",
    )


def test_txt_contains_text():
    assert "Hello world" in to_txt(_sample_result())


def test_srt_format_uses_commas_and_indices():
    out = to_srt(_sample_result())
    assert "1\n" in out
    assert "2\n" in out
    assert "00:00:00,000 --> 00:00:01,500" in out
    assert "00:00:01,500 --> 00:00:03,000" in out
    assert "Hello" in out and "world" in out


def test_vtt_starts_with_header_and_uses_dots():
    out = to_vtt(_sample_result())
    assert out.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.500" in out
    assert "00:00:01.500 --> 00:00:03.000" in out


def test_json_is_valid_and_contains_text():
    payload = json.loads(to_json(_sample_result()))
    assert payload["text"] == "Hello world. "
    assert payload["language"] == "en"
    assert payload["model"] == "whisper-large-v3"
    assert len(payload["segments"]) == 2


def test_render_returns_content_and_extension():
    for fmt in SUPPORTED_FORMATS:
        content, ext = render(_sample_result(), fmt)
        assert isinstance(content, str)
        assert ext == f".{fmt}"


def test_render_rejects_unknown_format():
    with pytest.raises(ValueError):
        render(_sample_result(), "pdf")


def test_export_to_file_writes_correct_extension(tmp_path):
    out = export_to_file(_sample_result(), "srt", tmp_path)
    assert out.suffix == ".srt"
    assert out.exists()
    assert "00:00:00,000" in out.read_text(encoding="utf-8")

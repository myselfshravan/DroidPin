"""Tests for multi-chunk timestamp stitching in the processor."""

from types import SimpleNamespace

from droid_pin.transcription.processor import TranscriptionProcessor

shift = TranscriptionProcessor._shift_timestamps


def test_dict_segments_are_offset_onto_file_timeline():
    segments = [{"start": 0.0, "end": 2.5, "text": "second chunk"}]
    shifted = shift(segments, 300.0)
    assert shifted == [{"start": 300.0, "end": 302.5, "text": "second chunk"}]
    # The original chunk result is left untouched.
    assert segments[0]["start"] == 0.0


def test_object_segments_are_offset_without_mutating_input():
    word = SimpleNamespace(start=1.0, end=1.4, word="hi")
    (shifted,) = shift([word], 600.0)
    assert (shifted.start, shifted.end, shifted.word) == (601.0, 601.4, "hi")
    assert word.start == 1.0


def test_zero_offset_and_empty_inputs():
    assert shift(None, 300.0) == []
    assert shift([], 300.0) == []
    segs = [{"start": 1.0, "end": 2.0}]
    assert shift(segs, 0.0) == segs

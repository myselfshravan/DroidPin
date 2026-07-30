"""Tests for the SQLite transcription store."""

from droid_pin.storage.database import TranscriptionDB


def _db(tmp_path):
    return TranscriptionDB(db_path=tmp_path / "test.db")


def test_save_and_get_round_trip(tmp_path):
    db = _db(tmp_path)
    rid = db.save(
        filename="clip.mp3",
        text="hello world",
        language="en",
        duration_ms=1500,
        chunk_count=1,
        segments=[{"start": 0.0, "end": 1.5, "text": "hello world"}],
    )
    record = db.get(rid)
    assert record is not None
    assert record.id == rid
    assert record.text == "hello world"
    assert record.language == "en"
    assert record.duration_ms == 1500
    assert record.segments == [{"start": 0.0, "end": 1.5, "text": "hello world"}]


def test_get_recent_orders_newest_first(tmp_path):
    db = _db(tmp_path)
    first = db.save(filename="a.mp3", text="aaa")
    second = db.save(filename="b.mp3", text="bbb")
    recent = db.get_recent(limit=10)
    assert recent[0].id == second
    assert recent[1].id == first


def test_search_matches_text_and_filename(tmp_path):
    db = _db(tmp_path)
    db.save(filename="invoice-call.mp3", text="the invoice is due")
    db.save(filename="chat.mp3", text="nothing relevant here")
    hits = db.search("invoice")
    assert len(hits) == 1
    assert hits[0].filename == "invoice-call.mp3"


def test_delete(tmp_path):
    db = _db(tmp_path)
    rid = db.save(filename="x.mp3", text="bye")
    assert db.delete(rid) is True
    assert db.get(rid) is None
    assert db.delete(rid) is False  # already gone


def test_stats(tmp_path):
    db = _db(tmp_path)
    db.save(filename="a.mp3", text="hello world", duration_ms=2000)
    stats = db.get_stats()
    assert stats["count"] == 1
    assert stats["total_duration_ms"] == 2000
    assert stats["total_chars"] == len("hello world")

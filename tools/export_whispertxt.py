"""Export saved transcripts as a WhisperTxt backup, repairing multi-chunk timestamps.

Older runs saved each chunk's segments with times restarting at zero. Each restart is one
5 minute chunk, so adding 300s per restart puts them back on the file's timeline.

Run with: uv run python tools/export_whispertxt.py
"""

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data/db/transcriptions.db"
OUT_PATH = ROOT / "data/exports/whispertxt-backup.json"
CHUNK_SECONDS = 300


def repair(segments: list[dict]) -> list[dict]:
    offset = 0
    previous = -1.0
    repaired = []
    for segment in segments:
        if segment["start"] < previous:
            offset += CHUNK_SECONDS
        previous = segment["start"]
        repaired.append(
            {
                "text": segment["text"],
                "start": segment["start"] + offset,
                "end": segment["end"] + offset,
            }
        )
    return repaired


def main() -> None:
    connection = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    transcripts = []
    for row in connection.execute("SELECT * FROM transcriptions ORDER BY id"):
        created = datetime.fromisoformat(row["created_at"]).replace(tzinfo=UTC)
        transcripts.append(
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"droid-pin/{row['id']}")),
                "name": row["filename"],
                "createdAt": int(created.timestamp() * 1000),
                "fingerprint": f"droid-pin:{row['id']}",
                "size": 0,
                "mimeType": "",
                "status": "done",
                "model": "whisper-large-v3-turbo",
                "detectedLanguage": row["language"],
                "duration": (row["duration_ms"] or 0) / 1000,
                "peaks": [],
                "text": row["text"],
                "segments": repair(json.loads(row["segments"] or "[]")),
                "words": [],
            }
        )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    backup = {"format": "whispertxt-backup", "version": 1, "transcripts": transcripts}
    OUT_PATH.write_text(json.dumps(backup), encoding="utf-8")
    print(f"Wrote {len(transcripts)} transcripts to {OUT_PATH}")


if __name__ == "__main__":
    main()

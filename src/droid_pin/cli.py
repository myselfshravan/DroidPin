"""Command-line interface for droid-pin.

This is the single entry point exposed as the ``droid-pin`` console script.
It provides a headless transcription workflow plus helpers, and can also
launch the Streamlit UI::

    droid-pin ui                         # launch the web UI
    droid-pin transcribe meeting.mp3     # transcribe a file from the terminal
    droid-pin history                    # show recent transcriptions
    droid-pin search "invoice"           # search stored transcriptions
    droid-pin config                     # show effective configuration
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import settings
from .logging_setup import setup_logging
from .storage.database import TranscriptionDB
from .transcription.exporters import SUPPORTED_FORMATS, render
from .transcription.processor import TranscriptionProcessor

logger = setup_logging(settings.log_level)


def _format_record(record: TranscriptionDB, index: int | None = None) -> str:
    prefix = f"{index}. " if index is not None else ""
    preview = record.text.replace("\n", " ").strip()
    if len(preview) > 120:
        preview = preview[:117] + "..."
    return (
        f"{prefix}#{record.id}  {record.filename}  "
        f"[{record.duration_formatted}, {record.chunk_count} chunk(s), "
        f"{(record.language or '?').upper()}]  {record.created_at:%Y-%m-%d %H:%M}\n"
        f"    {preview}"
    )


def _require_api_key() -> None:
    errors = settings.validate()
    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(2)


def _resolve_model_arg(value: str | None) -> tuple[str | None, str | None]:
    """Turn the ``--model`` flag into ``(preset_name, model_id)``.

    A value matching a configured preset name selects that preset; anything else
    is treated as a literal model id.
    """
    if value is None:
        return None, None
    preset_names = {p.name for p in settings.transcription.presets}
    if value in preset_names:
        return value, None
    return None, value


# --------------------------------------------------------------------------- #
# Subcommands                                                                  #
# --------------------------------------------------------------------------- #


def cmd_ui(args: argparse.Namespace) -> int:
    """Launch the Streamlit web UI."""
    app_path = Path(__file__).resolve().parent / "ui" / "app.py"
    if not app_path.exists():
        print(f"ERROR: UI entry not found at {app_path}", file=sys.stderr)
        return 1
    streamlit = shutil.which("streamlit")
    cmd = [streamlit or sys.executable] + ([] if streamlit else ["-m", "streamlit"])
    cmd += ["run", str(app_path)] + args.streamlit_args
    logger.info("Launching UI: %s", " ".join(cmd))
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    """Transcribe a single file from the terminal."""
    _require_api_key()
    settings.storage.ensure_dirs()

    file_path = Path(args.file).expanduser().resolve()
    if not file_path.exists():
        print(f"ERROR: file not found: {file_path}", file=sys.stderr)
        return 1

    preset_name, explicit_model = _resolve_model_arg(args.model)

    def progress(current: int, total: int, message: str) -> None:
        print(f"  [{current}/{total}] {message}", file=sys.stderr)

    processor = TranscriptionProcessor(progress_callback=progress)
    result = processor.process(
        file_path=file_path,
        preset_name=preset_name,
        model=explicit_model,
        language=args.lang,
        temperature=args.temperature,
        prompt=args.prompt,
    )

    db = TranscriptionDB()
    record_id = db.save(
        filename=result.source_file,
        text=result.text,
        language=result.language,
        duration_ms=result.total_duration_ms,
        chunk_count=result.chunk_count,
        segments=result.segments,
    )

    content, _ext = render(result, args.format)

    if args.output == "-":
        # Write transcription to stdout, logs/summary to stderr.
        print(content, end="")
        print(
            f"\n[saved as record #{record_id} | {result.model} | "
            f"{result.chunk_count} chunk(s) | {result.total_duration_ms / 1000:.1f}s]",
            file=sys.stderr,
        )
    else:
        out_dir = (
            Path(args.output).expanduser().resolve()
            if args.output
            else settings.storage.exports_dir
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{file_path.stem}.{args.format}"
        out_path.write_text(content, encoding="utf-8")
        print(f"Transcribed {file_path.name} -> {out_path} (record #{record_id})", file=sys.stderr)

    return 0


def cmd_history(args: argparse.Namespace) -> int:
    """List recent transcriptions."""
    db = TranscriptionDB()
    records = db.get_recent(limit=args.limit)
    if not records:
        print("No transcriptions yet.")
        return 0
    stats = db.get_stats()
    print(
        f"{stats['count']} transcription(s) | {stats['total_duration_ms'] / 3_600_000:.1f}h total\n"
    )
    for i, record in enumerate(records, start=1):
        print(_format_record(record, i))
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Search stored transcriptions."""
    db = TranscriptionDB()
    records = db.search(args.query, limit=args.limit)
    if not records:
        print(f"No matches for {args.query!r}.")
        return 0
    print(f"{len(records)} match(es) for {args.query!r}:\n")
    for record in records:
        print(_format_record(record))
    return 0


def cmd_config(_args: argparse.Namespace) -> int:
    """Print the effective configuration (paths + presets). No secrets shown."""
    print(f"droid-pin v{__version__}")
    print(f"config file : {settings.config_path}")
    print(f"log level   : {settings.log_level}")
    print(f"data root   : {settings.storage.data_root}")
    print(f"  db        : {settings.storage.db_path}")
    print(f"  tmp       : {settings.storage.tmp_dir}")
    print(f"  exports   : {settings.storage.exports_dir}")
    print(f"groq key    : {'set' if settings.groq_api_key else 'NOT SET'}")
    print()
    print("transcription:")
    print(f"  response_format : {settings.transcription.response_format}")
    print(f"  default_preset  : {settings.transcription.default_preset}")
    print(f"  temperature     : {settings.transcription.temperature}")
    print(f"  language        : {settings.transcription.language or 'auto'}")
    print(f"  retries         : {settings.transcription.max_retries}")
    print("  presets:")
    for preset in settings.transcription.presets:
        extra = []
        if preset.language:
            extra.append(f"lang={preset.language}")
        if preset.temperature is not None:
            extra.append(f"temp={preset.temperature}")
        suffix = f" ({', '.join(extra)})" if extra else ""
        print(f"    - {preset.name}: {preset.model}{suffix}")
    print()
    print(
        f"audio: max_chunk={settings.audio.max_chunk_size_mb}MB, "
        f"chunk={settings.audio.chunk_duration_min}min, "
        f"sr={settings.audio.sample_rate}"
    )
    return 0


# --------------------------------------------------------------------------- #
# Argument parsing                                                             #
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="droid-pin",
        description="Audio/video transcription with the Groq Whisper API.",
    )
    parser.add_argument("--version", action="version", version=f"droid-pin {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<command>")

    # ui
    p_ui = sub.add_parser("ui", help="launch the Streamlit web UI")
    p_ui.add_argument(
        "streamlit_args", nargs=argparse.REMAINDER, help="extra args passed to streamlit run"
    )
    p_ui.set_defaults(func=cmd_ui)

    # transcribe
    p_t = sub.add_parser("transcribe", help="transcribe a file from the terminal")
    p_t.add_argument("file", help="path to an audio or video file")
    p_t.add_argument("-l", "--lang", help="ISO-639-1 language code (default: auto-detect)")
    p_t.add_argument(
        "-m",
        "--model",
        help="preset name (e.g. large-v3, turbo) or a literal model id",
    )
    p_t.add_argument("--temperature", type=float, help="sampling temperature")
    p_t.add_argument("--prompt", help="context prompt for transcription accuracy")
    p_t.add_argument(
        "-f",
        "--format",
        choices=SUPPORTED_FORMATS,
        default="txt",
        help="output format (default: txt)",
    )
    p_t.add_argument(
        "-o",
        "--output",
        help="output directory, or '-' for stdout (default: ./data/exports)",
    )
    p_t.set_defaults(func=cmd_transcribe)

    # history
    p_h = sub.add_parser("history", help="list recent transcriptions")
    p_h.add_argument("--limit", type=int, default=20, help="number of records (default: 20)")
    p_h.set_defaults(func=cmd_history)

    # search
    p_s = sub.add_parser("search", help="search stored transcriptions")
    p_s.add_argument("query", help="search term")
    p_s.add_argument("--limit", type=int, default=50, help="max results (default: 50)")
    p_s.set_defaults(func=cmd_search)

    # config
    p_c = sub.add_parser("config", help="show effective configuration")
    p_c.set_defaults(func=cmd_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())

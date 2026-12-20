# droid-pin

**Drop in an hour of audio or video, get a timestamped transcript in under a minute: Groq Whisper speed, from a web UI or one terminal command.**

[![CI](https://github.com/myselfshravan/DroidPin/actions/workflows/ci.yml/badge.svg)](https://github.com/myselfshravan/DroidPin/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue)
![Groq Whisper](https://img.shields.io/badge/Groq-whisper--large--v3-orange)

droid-pin turns any recording (a podcast, a meeting, a lecture, a screen capture) into
clean text and ready-to-use subtitles. It pulls the audio out of video, slices long files
into API-sized chunks, fans them through Groq's Whisper at LPU speed, and stitches the
result back into one transcript on the original timeline, with SRT/VTT captions that line
up to the second.

## What it does

- 🎙️ **Audio and video in.** MP3, WAV, M4A, FLAC, OGG, WebM, MP4, MKV, MOV, AVI: video is demuxed to audio automatically.
- 🧩 **No file-size ceiling.** Long recordings are cut into 5-minute chunks (and split again if a chunk is still too big) to stay under Groq's upload limit.
- ⏱️ **One continuous timeline.** Segment and word timestamps from every chunk are shifted back onto the source file, so captions for minute 47 say minute 47.
- 🏷️ **Export anywhere.** TXT, JSON, SRT and VTT, from the UI or the CLI.
- 💾 **Searchable history.** Every transcript lands in a local SQLite DB you can `history` and `search` from the terminal.
- ⚙️ **Presets, not flags.** Model presets live in `config.yaml`; add one and it shows up in the UI dropdown and as `-m <name>` in the CLI.

## Why it's cool

Groq runs Whisper large-v3 at hundreds of times real time, but the API caps uploads and
times every request from zero. droid-pin removes both limits: you hand it a 2-hour MKV,
it hands back one transcript and subtitles that are correct end to end. Same engine
behind a point-and-click Streamlit app and a scriptable CLI, so it fits a quick one-off
and a batch job alike.

## How it works

```mermaid
flowchart LR
    A[Audio / video file] --> B{Video?}
    B -- yes --> C[moviepy: extract audio]
    B -- no --> D
    C --> D[pydub: chunk to 5 min / under 15 MB]
    D --> E[Groq Whisper API<br/>retries + backoff]
    E --> F[Stitch: shift each chunk's<br/>timestamps by its offset]
    F --> G[(SQLite history)]
    F --> H[TXT / JSON / SRT / VTT]
    G --> I[Streamlit UI]
    G --> J[CLI: history / search]
```

## Quickstart

```bash
git clone https://github.com/myselfshravan/DroidPin.git droid-pin && cd droid-pin
make setup                       # checks ffmpeg + uv, installs deps, creates .env
echo "GROQ_API_KEY=gsk_..." > .env   # key from https://console.groq.com/keys
uv run droid-pin transcribe talk.mp4 -f srt   # -> data/exports/talk.srt
make run                         # or open the web UI at http://localhost:8501
```

## Tech stack

Python 3.13 · [Groq](https://groq.com) Whisper (`whisper-large-v3`, `whisper-large-v3-turbo`) ·
Streamlit · pydub + ffmpeg · moviepy · SQLite · uv · ruff · pytest · GitHub Actions

---

## First-time setup (do this once)

```bash
make setup
```

This checks ffmpeg + uv, installs dependencies, and creates a `.env` from the
template. Then add your Groq key:

```bash
# .env
GROQ_API_KEY=gsk_...        # get one at https://console.groq.com/keys
```

---

## ▶️ Run the web UI

```bash
make run
```

(or directly: `uv run droid-pin ui` / `streamlit run src/droid_pin/ui/app.py`)

Open the URL it prints — usually **http://localhost:8501**. Upload a file, pick a
model preset + language in the sidebar, click **Transcribe**, then export.

To stop it: press `Ctrl+C` in the terminal.

---

## ⌨️ Run the CLI (headless)

`droid-pin` is the single command. Most common:

```bash
# Transcribe a file -> ./data/exports/meeting.txt (also saved to the DB)
droid-pin transcribe meeting.mp3

# Choose a model preset and an export format
droid-pin transcribe meeting.mp3 -m turbo -f srt

# Print the transcription straight to your terminal
droid-pin transcribe meeting.mp3 -o -

# List / search what you've transcribed
droid-pin history
droid-pin search "invoice"

# Show effective config (paths + presets, no secrets)
droid-pin config
```

| Flag              | Meaning                                                       |
| ----------------- | ------------------------------------------------------------- |
| `-m, --model`     | preset name (`turbo`, `large-v3`) or a literal model id       |
| `-f, --format`    | `txt` \| `json` \| `srt` \| `vtt` (default `txt`)             |
| `-l, --lang`      | ISO language code, e.g. `en` (default: auto-detect)           |
| `-o, --output`    | output dir, or `-` for stdout (default: `./data/exports`)     |
| `--temperature`   | sampling temperature                                          |
| `--prompt`        | context prompt for accuracy                                   |

You can do the same via Make: `make transcribe FILE=meeting.mp3 FMT=srt`.

---

## Requirements

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)** — `make setup` checks for it
- **ffmpeg** — for audio extraction & chunking
  - macOS: `brew install ffmpeg`
  - Ubuntu: `sudo apt install ffmpeg`

---

## Configuration

Config is split: **no secrets in version control**.

**`.env`** — secrets only:
```env
GROQ_API_KEY=gsk_...
```

**`config.yaml`** — everything else (committed). Edit the model presets here:
```yaml
transcription:
  default_preset: turbo        # the preset used by default (UI + CLI)
  response_format: verbose_json # enables segments -> SRT/VTT export
  temperature: 0.0
  language: null               # null = auto-detect
  presets:
    - name: large-v3
      model: whisper-large-v3
    - name: turbo
      model: whisper-large-v3-turbo
    - name: large-v3-en
      model: whisper-large-v3
      language: en
```

Add a preset and it appears automatically in the UI dropdown and is usable as
`-m <name>` in the CLI. Change the default by editing `default_preset`. Override
the config file location with the `DROID_PIN_CONFIG` env var. Run
`droid-pin config` to see the effective setup.

---

## Storage

All runtime data lives under `./data/` (gitignored), relative to the project root
— nothing is written to `/tmp` or your home directory:

```
data/
├── db/transcriptions.db   # SQLite history
├── tmp/                   # audio extraction / chunking scratch (cleaned up)
└── exports/               # CLI / bulk exports
```

Move it via `storage.data_dir` in `config.yaml`. `make data` shows the locations.

---

## Development

```bash
make test      # pytest
make lint      # ruff check
make format    # ruff format
make clean     # remove caches + tmp scratch (keeps the DB)
```

---

## Project structure

```
droid-pin/
├── config.yaml                # runtime config (committed)
├── .env                       # secrets (gitignored)
├── Makefile                   # setup / run / test / lint
├── pyproject.toml             # package + deps + tooling
├── data/                      # runtime data (gitignored)
├── src/droid_pin/
│   ├── cli.py                 # headless CLI + `ui` launcher
│   ├── config.py              # YAML + .env settings, presets
│   ├── logging_setup.py       # centralized logging
│   ├── audio/                 # extraction (moviepy) + chunking (pydub)
│   ├── transcription/         # Groq client, processor, exporters
│   ├── storage/               # SQLite persistence
│   └── ui/                    # Streamlit app, pages, components
├── tools/export_whispertxt.py # backup export of saved transcripts
└── tests/                     # exporters, storage, timestamp stitching
```

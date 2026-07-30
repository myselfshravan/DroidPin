# droid-pin

Audio/video transcription powered by the **Groq Whisper API**. Use it through a
**web UI** or a **headless CLI**, with model presets and TXT/JSON/SRT/VTT export.

- 🎙️ Transcribe audio **and** video (audio is extracted automatically)
- 🧩 Large files are auto-chunked to stay under Groq's size limit
- ⚙️ Configurable via `config.yaml` (params) + `.env` (secrets)
- 🏷️ Export to **TXT / JSON / SRT / VTT**
- 💾 All data stored locally inside the project (`./data/`), never `/tmp`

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
└── tests/                     # exporters + storage tests
```

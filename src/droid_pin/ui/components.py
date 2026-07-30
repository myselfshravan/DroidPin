"""Reusable Streamlit UI components."""

from collections.abc import Callable
from pathlib import Path

import streamlit as st

from ..config import settings
from ..transcription.exporters import SUPPORTED_FORMATS, render
from ..transcription.processor import ProcessingResult


def file_uploader() -> Path | None:
    """File uploader component for audio/video files.

    Returns:
        Path to the uploaded file in the project tmp dir, or None.
    """
    all_extensions = [ext.lstrip(".") for ext in settings.files.all_extensions]

    uploaded_file = st.file_uploader(
        "Upload an audio or video file",
        type=all_extensions,
        help=f"Supported formats: {', '.join(all_extensions)}",
    )

    if uploaded_file is None:
        return None

    # Persist to the project tmp dir (pydub/moviepy need a real file path).
    tmp_dir = settings.storage.tmp_dir
    tmp_dir.mkdir(parents=True, exist_ok=True)

    tmp_path = tmp_dir / uploaded_file.name
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return tmp_path


def transcription_options() -> dict:
    """Sidebar options for transcription configuration.

    Returns:
        Dict with preset, language, prompt, and temperature selections.
    """
    presets = settings.transcription.presets
    preset_names = [p.name for p in presets]
    default_index = (
        preset_names.index(settings.transcription.default_preset)
        if settings.transcription.default_preset in preset_names
        else 0
    )

    with st.sidebar:
        st.header("Options")

        preset_name = st.selectbox(
            "Model preset",
            options=preset_names,
            index=default_index,
            format_func=lambda name: (
                f"{name} ({next((p.model for p in presets if p.name == name), name)})"
            ),
            help="Choose a model preset. Add/edit presets in config.yaml.",
        )

        language = st.selectbox(
            "Language",
            options=[None, "en", "es", "fr", "de", "it", "pt", "zh", "ja", "ko", "hi"],
            format_func=lambda x: "Auto-detect" if x is None else x.upper(),
            help="Select language or auto-detect",
        )

        prompt = st.text_area(
            "Context prompt (optional)",
            placeholder="E.g., technical terms, speaker names...",
            help="Provide context for better transcription accuracy",
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.transcription.temperature),
            step=0.1,
            help="0 = deterministic, higher = more varied",
        )

        st.divider()
        st.caption(f"Default preset: **{settings.transcription.default_preset}**")
        st.caption(f"Max chunk size: {settings.audio.max_chunk_size_mb}MB")
        st.caption(f"Data dir: `{settings.storage.data_root}`")

    return {
        "preset": preset_name,
        "language": language,
        "prompt": prompt if prompt else None,
        "temperature": temperature,
    }


def progress_indicator() -> tuple[
    Callable[[int, int, str], None],
    st.delta_generator.DeltaGenerator,
    st.delta_generator.DeltaGenerator,
]:
    """Create a progress indicator that can be updated.

    Returns:
        Tuple of (update_function, progress_bar, status_text).
    """
    progress_bar = st.progress(0, text="Starting...")
    status_text = st.empty()

    def update(current: int, total: int, message: str) -> None:
        progress_bar.progress(current / total, text=message)
        status_text.text(message)

    return update, progress_bar, status_text


def display_result(result: ProcessingResult) -> None:
    """Display a transcription result with metadata and export buttons.

    Args:
        result: The processing result to display.
    """
    st.success("Transcription Complete!")

    # Metadata
    col1, col2, col3 = st.columns(3)
    with col1:
        duration_sec = result.total_duration_ms / 1000
        if duration_sec >= 60:
            st.metric("Duration", f"{duration_sec / 60:.1f} min")
        else:
            st.metric("Duration", f"{duration_sec:.1f} sec")
    with col2:
        st.metric("Chunks", result.chunk_count)
    with col3:
        st.metric("Language", (result.language or "N/A").upper())

    st.caption(f"Model: `{result.model}`")

    # Transcription text
    st.subheader("Transcription")
    st.text_area(
        "Result",
        value=result.text,
        height=300,
        label_visibility="collapsed",
    )

    # Export buttons (one per format)
    st.markdown("**Export**")
    export_cols = st.columns(len(SUPPORTED_FORMATS))
    base_name = Path(result.source_file or "transcription").stem
    for col, fmt in zip(export_cols, SUPPORTED_FORMATS, strict=False):
        with col:
            content, ext = render(result, fmt)
            st.download_button(
                label=fmt.upper(),
                data=content,
                file_name=f"{base_name}{ext}",
                mime="application/octet-stream",
                key=f"export_{fmt}_{base_name}",
            )

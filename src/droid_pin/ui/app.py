"""Streamlit application entry point.

Run with::

    droid-pin ui
    # or directly:
    streamlit run src/droid_pin/ui/app.py

Uses absolute imports because Streamlit executes this file as a top-level
script (so package-relative imports would not resolve here).
"""

import streamlit as st

from droid_pin.config import settings
from droid_pin.logging_setup import setup_logging
from droid_pin.ui.pages import main_page

setup_logging(settings.log_level)

# Page configuration - must be the first Streamlit command.
st.set_page_config(
    page_title="Droid-Pin Transcription",
    page_icon="🎙️",
    layout="centered",
    initial_sidebar_state="auto",
)


def main() -> None:
    """Run the Streamlit application."""
    main_page()


if __name__ == "__main__":
    main()

"""Application configuration settings for the RAG Observatory backend."""

import os
from pathlib import Path


class Settings:
    app_name: str = "RAG Observatory"
    environment: str = "development"
    debug: bool = True
    base_dir: Path = Path(__file__).resolve().parents[2]  # the backend folder
    upload_dir: Path = Path(__file__).resolve().parents[1] / ".." / "uploads"
    # Grade retrieved chunks and answer "I don't know" if none is relevant. Off by
    # default: it did not clearly help when measured (see eval/README.md).
    grading_enabled: bool = os.getenv("GRADING_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


settings = Settings()

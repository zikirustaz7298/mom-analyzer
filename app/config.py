"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    inbox_dir: Path
    work_dir: Path
    reports_dir: Path
    db_path: Path
    app_port: int
    ollama_url: str
    ollama_model: str
    ollama_num_ctx: int
    whisper_model: str
    default_language: str
    enable_diarization: bool
    diarization_threshold: float
    diarization_cache_dir: Path
    cpu_threads: int
    sample_fps: float
    max_keyframes: int
    admin_user: str
    admin_password: str
    session_secret: str
    max_upload_mb: int


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings() -> Settings:
    data_dir = Path(os.getenv("DATA_DIR", "/data"))
    return Settings(
        data_dir=data_dir,
        inbox_dir=data_dir / "inbox",
        work_dir=data_dir / "work",
        reports_dir=data_dir / "reports",
        db_path=data_dir / "jobs.db",
        app_port=int(os.getenv("APP_PORT", "8081")),
        ollama_url=os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:4b"),
        ollama_num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "4096")),
        whisper_model=os.getenv("WHISPER_MODEL", "base"),
        default_language=os.getenv("DEFAULT_LANGUAGE", "auto"),
        enable_diarization=_env_bool("ENABLE_DIARIZATION", True),
        diarization_threshold=float(os.getenv("DIARIZATION_THRESHOLD", "0.5")),
        diarization_cache_dir=Path(os.getenv("DIARIZATION_CACHE_DIR", "/root/.cache/sherpa-onnx")),
        cpu_threads=max(1, int(os.getenv("CPU_THREADS", "4"))),
        sample_fps=float(os.getenv("SAMPLE_FPS", "0.5")),
        max_keyframes=max(10, int(os.getenv("MAX_KEYFRAMES", "180"))),
        admin_user=os.getenv("ADMIN_USER", "admin"),
        admin_password=os.getenv("ADMIN_PASSWORD", "admin"),
        session_secret=os.getenv("SESSION_SECRET", "dev-insecure-secret"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "8192")),
    )


def ensure_data_dirs(settings: Settings) -> None:
    for path in (settings.data_dir, settings.inbox_dir, settings.work_dir, settings.reports_dir):
        path.mkdir(parents=True, exist_ok=True)

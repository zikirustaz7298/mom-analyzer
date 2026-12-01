"""Orchestrates a single MoM job by running each pipeline stage in an isolated subprocess."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from app.config import Settings
from app.db import update_job_progress


def _run_stage(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stdout:
        print(proc.stdout.strip())
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Unknown error").strip()
        raise RuntimeError(f"Stage failed ({' '.join(cmd[:3])}): {err[-1000:]}")


def execute_job_pipeline(settings: Settings, job: dict) -> None:
    job_id = job["id"]
    video_path = Path(job["video_path"])
    work_dir = settings.work_dir / job_id
    report_dir = settings.reports_dir / job_id
    work_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Stage 1: Audio & Slide/Screen Extraction
        update_job_progress(
            settings.db_path,
            job_id,
            stage="extracting",
            progress=15,
            message="Extracting normalized audio & slide keyframes",
        )
        _run_stage(
            [
                sys.executable,
                "-m",
                "app.pipeline.extract",
                "--video",
                str(video_path),
                "--work-dir",
                str(work_dir),
                "--sample-fps",
                str(settings.sample_fps),
                "--max-keyframes",
                str(settings.max_keyframes),
            ]
        )

        manifest_path = work_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            update_job_progress(
                settings.db_path,
                job_id,
                duration_sec=float(manifest.get("duration_sec") or 0.0),
            )

        # Stage 2: Whisper Speech-to-Text
        update_job_progress(
            settings.db_path,
            job_id,
            stage="transcribing",
            progress=35,
            message=f"Transcribing speech ({settings.whisper_model}, INT8)",
        )
        _run_stage(
            [
                sys.executable,
                "-m",
                "app.pipeline.transcribe",
                "--work-dir",
                str(work_dir),
                "--model",
                settings.whisper_model,
                "--cpu-threads",
                str(settings.cpu_threads),
                "--language",
                job.get("language") or settings.default_language,
                "--meeting-title",
                job.get("meeting_title") or "",
                "--attendees",
                job.get("attendees") or "",
                "--agenda",
                job.get("agenda") or "",
            ]
        )

        # Stage 2.5: Lightweight Speaker Diarization (sherpa-onnx)
        update_job_progress(
            settings.db_path,
            job_id,
            stage="diarizing",
            progress=48,
            message="Identifying speakers (sherpa-onnx CPU diarization)",
        )
        diarize_cmd = [
            sys.executable,
            "-m",
            "app.pipeline.diarize",
            "--work-dir",
            str(work_dir),
            "--cache-dir",
            str(settings.diarization_cache_dir),
            "--cpu-threads",
            str(settings.cpu_threads),
            "--expected-speakers",
            str(int(job.get("expected_speakers") or 0)),
            "--threshold",
            str(settings.diarization_threshold),
            "--attendees",
            job.get("attendees") or "",
        ]
        if not settings.enable_diarization:
            diarize_cmd.append("--disabled")
        _run_stage(diarize_cmd)

        # Stage 3: RapidOCR on slide/screen changes
        update_job_progress(
            settings.db_path,
            job_id,
            stage="ocr",
            progress=65,
            message="Extracting slide & screen text via RapidOCR",
        )
        _run_stage(
            [
                sys.executable,
                "-m",
                "app.pipeline.ocr",
                "--work-dir",
                str(work_dir),
            ]
        )

        # Stage 4: Ollama MoM Summarizer
        update_job_progress(
            settings.db_path,
            job_id,
            stage="summarizing",
            progress=80,
            message=f"Drafting Minutes of Meeting via {settings.ollama_model}",
        )
        _run_stage(
            [
                sys.executable,
                "-m",
                "app.pipeline.summarize",
                "--work-dir",
                str(work_dir),
                "--report-dir",
                str(report_dir),
                "--job-id",
                job_id,
                "--video-name",
                job["filename"],
                "--ollama-url",
                settings.ollama_url,
                "--model",
                settings.ollama_model,
                "--num-ctx",
                str(settings.ollama_num_ctx),
                "--cpu-threads",
                str(settings.cpu_threads),
                "--meeting-title",
                job.get("meeting_title") or "",
                "--meeting-date",
                job.get("meeting_date") or "",
                "--attendees",
                job.get("attendees") or "",
                "--agenda",
                job.get("agenda") or "",
            ]
        )

        # Preserve keyframes and verbatim transcript in report_dir before deleting work_dir
        src_frames = work_dir / "frames"
        dst_frames = report_dir / "frames"
        if src_frames.exists():
            if dst_frames.exists():
                shutil.rmtree(dst_frames)
            shutil.copytree(src_frames, dst_frames)

        src_txt = work_dir / "transcript.txt"
        dst_txt = report_dir / "transcript.txt"
        if src_txt.is_file():
            shutil.copy2(src_txt, dst_txt)

        shutil.rmtree(work_dir, ignore_errors=True)

        final_message = "MoM ready"
        status_path = report_dir / "summary_status.json"
        if status_path.is_file():
            summary_status = json.loads(status_path.read_text(encoding="utf-8"))
            failed_chunks = int(summary_status.get("failed_chunks", 0))
            total_chunks = int(summary_status.get("total_chunks", 0))
            if failed_chunks > 0:
                final_message = f"MoM ready with warnings ({failed_chunks}/{total_chunks} chunk(s) failed)"

        update_job_progress(
            settings.db_path,
            job_id,
            status="done",
            stage="done",
            progress=100,
            message=final_message,
            report_md_path=str(report_dir / "mom.md"),
            report_html_path=str(report_dir / "mom.html"),
            report_json_path=str(report_dir / "mom.json"),
            transcript_txt_path=str(dst_txt) if dst_txt.is_file() else None,
        )
    except Exception as exc:
        update_job_progress(
            settings.db_path,
            job_id,
            status="failed",
            stage="failed",
            message="Processing failed",
            error=str(exc),
        )

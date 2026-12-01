"""Unit tests for Meeting MoM Analyzer auth, DB queue, Whisper hints, OCR filters, MoM synthesis & UI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from app.auth import create_session_token, verify_credentials, verify_session_token
from app.config import Settings
from app.db import claim_next_queued_job, create_job, get_job, init_db, update_job_progress
from app.main import create_app, sanitize_filename
from app.pipeline.diarize import (
    apply_speaker_map,
    assign_speakers_to_segments,
    infer_speaker_names,
    run_diarization,
)
from app.pipeline.ocr import compute_line_delta, group_ocr_lines, match_window_key
from app.pipeline.summarize import (
    build_timeline_entries,
    chunk_timeline_entries,
    format_timeline_entry,
    render_html_mom,
    render_markdown_mom,
    run_summarization,
)
from app.pipeline.transcribe import build_whisper_prompt, format_transcript_text


class MomAnalyzerTests(unittest.TestCase):
    def test_auth_tokens_and_credentials(self) -> None:
        self.assertTrue(verify_credentials("admin", "s3cr3t", "admin", "s3cr3t"))
        self.assertFalse(verify_credentials("admin", "wrong", "admin", "s3cr3t"))

        token = create_session_token("admin", "secret-key", now=1000)
        self.assertTrue(verify_session_token(token, "secret-key", "admin", now=1050))
        self.assertFalse(verify_session_token(token, "wrong-key", "admin", now=1050))
        self.assertFalse(verify_session_token(token, "secret-key", "other", now=1050))

    def test_db_queue_and_meeting_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "jobs.db"
            init_db(db_path)
            create_job(
                db_path,
                "job1",
                "weekly.mp4",
                "/data/uploads/weekly.mp4",
                meeting_title="Weekly Engineering Sync",
                meeting_date="2026-12-01",
                attendees="Aisyah, Zul",
                agenda="API migration",
                language="en",
            )

            claimed = claim_next_queued_job(db_path)
            self.assertIsNotNone(claimed)
            assert claimed is not None
            self.assertEqual(claimed["meeting_title"], "Weekly Engineering Sync")
            self.assertEqual(claimed["attendees"], "Aisyah, Zul")
            self.assertEqual(claimed["language"], "en")
            self.assertEqual(claimed["status"], "running")

            # Restart recovery resets running -> queued
            init_db(db_path)
            requeued = get_job(db_path, "job1")
            assert requeued is not None
            self.assertEqual(requeued["status"], "queued")

            update_job_progress(db_path, "job1", status="done", progress=100, message="MoM ready")
            done = get_job(db_path, "job1")
            assert done is not None
            self.assertEqual(done["status"], "done")

    def test_whisper_prompt_and_transcript_format(self) -> None:
        prompt = build_whisper_prompt("Sprint Planning", "Zul, Amir", "Backlog triage\nQ4 goals")
        self.assertIn("Sprint Planning", prompt)
        self.assertIn("Zul, Amir", prompt)
        self.assertIn("Backlog triage Q4 goals", prompt)

        txt = format_transcript_text(
            [
                {
                    "start_str": "00:00:05",
                    "end_str": "00:00:10",
                    "speaker": "Zul (Speaker 1)",
                    "text": "Let's finalize the release date.",
                }
            ]
        )
        self.assertIn("[00:00:05 - 00:00:10] Zul (Speaker 1): Let's finalize the release date.", txt)

    def test_diarization_alignment_and_name_inference(self) -> None:
        asr_segments = [
            {"start": 0.0, "end": 4.0, "start_str": "00:00:00", "end_str": "00:00:04", "text": "Hi everyone, this is Zul."},
            {"start": 5.0, "end": 9.0, "start_str": "00:00:05", "end_str": "00:00:09", "text": "Let us review the Q4 budget."},
            {"start": 10.5, "end": 12.0, "start_str": "00:00:10", "end_str": "00:00:12", "text": "Sounds good."},
        ]
        turns = [
            {"start": 0.2, "end": 4.2, "speaker": "Speaker 1"},
            {"start": 4.8, "end": 9.5, "speaker": "Speaker 2"},
        ]
        aligned = assign_speakers_to_segments(asr_segments, turns, gap_tolerance_sec=1.5)
        self.assertEqual(aligned[0]["speaker"], "Speaker 1")
        self.assertEqual(aligned[1]["speaker"], "Speaker 2")
        self.assertEqual(aligned[2]["speaker"], "Speaker 2")  # nearest within 1.5s gap

        spk_map = infer_speaker_names(aligned, "Aisyah, Zul")
        self.assertEqual(spk_map, {"Speaker 1": "Zul (Speaker 1)"})

        mapped = apply_speaker_map(aligned, spk_map)
        self.assertEqual(mapped[0]["speaker"], "Zul (Speaker 1)")
        self.assertEqual(mapped[1]["speaker"], "Speaker 2")

        speech_entry = format_timeline_entry(
            {
                "kind": "speech",
                "ts_str": "00:00:00",
                "end_str": "00:00:04",
                "speaker": mapped[0]["speaker"],
                "text": mapped[0]["text"],
            }
        )
        self.assertIn("SPEECH (Zul (Speaker 1)):", speech_entry)

    def test_diarization_skips_cleanly_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            transcript = root / "transcript.json"
            txt = root / "transcript.txt"
            out = root / "diarization.json"
            manifest.write_text(json.dumps({"has_audio": True, "audio_path": str(root / "audio.wav")}), encoding="utf-8")
            transcript.write_text(json.dumps({"segments": [{"start": 0.0, "end": 1.0, "text": "Hi"}]}), encoding="utf-8")
            res = run_diarization(manifest, transcript, txt, out, root / "cache", enabled=False)
            self.assertTrue(res["skipped"])

    def test_ocr_grouping_and_clock_filtering(self) -> None:
        raw = [
            [[[100, 10], [200, 10], [200, 30], [100, 30]], "Roadmap 2027", 0.95],
            [[[10, 12], [90, 12], [90, 32], [10, 32]], "Q1", 0.96],
            [[[10, 50], [120, 50], [120, 70], [10, 70]], "14:25:09", 0.92],
        ]
        lines = group_ocr_lines(raw)
        self.assertEqual(lines, ["Q1 Roadmap 2027", "14:25:09"])

        delta = compute_line_delta([], lines)
        # Pure meeting clock strings are filtered out
        self.assertEqual(delta, ["Q1 Roadmap 2027"])

        matched = match_window_key("Zoom Meeting - Q1 R0admap", ["zoom meeting - q1 roadmap", "slack"])
        self.assertEqual(matched, "zoom meeting - q1 roadmap")

    def test_mom_timeline_and_report_rendering(self) -> None:
        transcript = {
            "language": "en",
            "segments": [
                {
                    "start": 12.0,
                    "end": 18.0,
                    "start_str": "00:00:12",
                    "end_str": "00:00:18",
                    "text": "Zul will migrate the auth service by Friday.",
                }
            ],
        }
        ocr = {
            "frames": [
                {
                    "index": 1,
                    "timestamp_sec": 5.0,
                    "timestamp_str": "00:00:05",
                    "image_file": "frame_00001_00-00-05.png",
                    "window_header": "Architecture Deck.pptx",
                    "delta_lines": ["Auth Service Migration Plan"],
                    "visual_change_no_text": False,
                },
                {
                    "index": 2,
                    "timestamp_sec": 20.0,
                    "timestamp_str": "00:00:20",
                    "image_file": "frame_00002_00-00-20.png",
                    "window_header": "Architecture Deck.pptx",
                    "delta_lines": [],
                    "visual_change_no_text": True,
                    "changed_ratio": 0.15,
                },
            ]
        }
        entries = build_timeline_entries(transcript, ocr)
        self.assertEqual(len(entries), 3)
        chunks = chunk_timeline_entries(entries, max_chars=800)
        self.assertEqual(len(chunks), 1)
        self.assertIn("SPEECH: Zul will migrate", chunks[0])

        topics = [
            {
                "start_time": "00:00:05",
                "end_time": "00:00:18",
                "topic": "Auth Service Migration",
                "discussion_points": ["Reviewed migration timeline."],
                "decisions": ["Proceed with JWT migration on Friday."],
                "action_items": [
                    {"task": "Migrate auth service", "owner": "Zul", "due_date": "Friday", "priority": "High"}
                ],
                "open_questions": ["Do we need a maintenance window?"],
                "evidence_frame": "frame_00001_00-00-05.png",
            }
        ]
        mom_summary = {
            "meeting_overview": "Aligned on Friday auth migration.",
            "attendees_identified": ["Aisyah", "Zul"],
            "agenda_coverage": ["Auth Service Migration"],
            "key_decisions": [
                {"decision": "Proceed with JWT migration on Friday", "context": "Auth sync", "timestamp": "00:00:15"}
            ],
            "action_items": [
                {
                    "task": "Migrate auth service",
                    "owner": "Zul",
                    "due_date": "Friday",
                    "priority": "High",
                    "notes": "Auth Service Migration",
                }
            ],
            "risks_and_open_questions": ["Do we need a maintenance window?"],
            "next_steps": ["Confirm maintenance window in Slack."],
        }
        meta = {"meeting_title": "Architecture Sync", "meeting_date": "2026-12-01", "attendees": "Aisyah, Zul"}
        md = render_markdown_mom(
            "sync.mp4", meta, "00:25:00", True, "en", mom_summary, topics, [ocr["frames"][1]]
        )
        self.assertIn("# Minutes of Meeting: Architecture Sync", md)
        self.assertIn("| 1 | Migrate auth service | Zul | Friday | High |", md)

        html_out = render_html_mom(
            "job1",
            "sync.mp4",
            meta,
            "00:25:00",
            True,
            "en",
            mom_summary,
            topics,
            [ocr["frames"][1]],
            transcript["segments"],
        )
        self.assertIn("Architecture Sync", html_out)
        self.assertIn("frame_00001_00-00-05.png", html_out)
        self.assertIn("Full Verbatim Transcript", html_out)

    def test_web_auth_inbox_and_port_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                data_dir=root,
                inbox_dir=root / "inbox",
                work_dir=root / "work",
                reports_dir=root / "reports",
                db_path=root / "jobs.db",
                app_port=8081,
                ollama_url="http://localhost:11434",
                ollama_model="qwen3:4b",
                ollama_num_ctx=4096,
                whisper_model="base",
                default_language="auto",
                enable_diarization=True,
                diarization_threshold=0.5,
                diarization_cache_dir=root / "cache",
                cpu_threads=4,
                sample_fps=0.5,
                max_keyframes=180,
                admin_user="admin",
                admin_password="pw",
                session_secret="test-secret",
                max_upload_mb=100,
            )
            app = create_app(custom_settings=settings, start_worker=False)
            client = TestClient(app)

            r = client.get("/", follow_redirects=False)
            self.assertEqual(r.status_code, 303)
            self.assertEqual(r.headers["location"], "/login")

            r_login = client.post("/login", data={"username": "admin", "password": "pw"}, follow_redirects=False)
            self.assertEqual(r_login.status_code, 303)

            (root / "inbox" / "standup.mp4").write_bytes(b"fakevideo")
            r_inbox = client.post(
                "/api/jobs/from-inbox",
                data={
                    "filename": "standup.mp4",
                    "meeting_title": "Daily Standup",
                    "attendees": "Ali, Mei",
                    "language": "en",
                    "expected_speakers": "2",
                },
            )
            self.assertEqual(r_inbox.status_code, 200)
            job_id = r_inbox.json()["job_id"]
            job = get_job(settings.db_path, job_id)
            assert job is not None
            self.assertEqual(job["meeting_title"], "Daily Standup")
            self.assertEqual(job["attendees"], "Ali, Mei")
            self.assertEqual(job["expected_speakers"], 2)

            self.assertEqual(sanitize_filename("../../evil meeting!.mkv"), "evil_meeting_.mkv")

    def test_summarization_raises_when_all_chunks_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp) / "work"
            report_dir = Path(tmp) / "report"
            work_dir.mkdir()
            (work_dir / "manifest.json").write_text(
                json.dumps({"has_audio": True, "duration_str": "00:05:00"}), encoding="utf-8"
            )
            (work_dir / "transcript.json").write_text(
                json.dumps(
                    {
                        "language": "en",
                        "segments": [
                            {
                                "start": 1.0,
                                "end": 4.0,
                                "start_str": "00:00:01",
                                "end_str": "00:00:04",
                                "text": "Let us review the Q4 release checklist.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (work_dir / "ocr.json").write_text(json.dumps({"frames": []}), encoding="utf-8")

            with mock.patch("app.pipeline.summarize.call_ollama_json", side_effect=RuntimeError("Connection refused")):
                with self.assertRaises(RuntimeError):
                    run_summarization(
                        work_dir=work_dir,
                        report_dir=report_dir,
                        job_id="job1",
                        video_name="demo.mp4",
                        ollama_url="http://localhost:11434",
                        model="qwen3:4b",
                        num_ctx=4096,
                        cpu_threads=4,
                    )


if __name__ == "__main__":
    unittest.main()

"""Stage 2: Speech-to-text via faster-whisper INT8 + VAD with meeting vocabulary hints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.pipeline.extract import format_timestamp


def build_whisper_prompt(meeting_title: str = "", attendees: str = "", agenda: str = "") -> str:
    """Create a concise initial_prompt for Whisper so names and project terms transcribe accurately."""
    parts: list[str] = []
    if meeting_title.strip():
        parts.append(f"Meeting: {meeting_title.strip()}.")
    if attendees.strip():
        parts.append(f"Participants: {attendees.strip()}.")
    if agenda.strip():
        compact_agenda = " ".join(agenda.strip().split())[:240]
        parts.append(f"Topics: {compact_agenda}.")
    return " ".join(parts)


def format_transcript_text(segments: list[dict]) -> str:
    if not segments:
        return "No speech detected in the recording.\n"
    lines: list[str] = []
    for seg in segments:
        spk = (seg.get("speaker") or "").strip()
        prefix = f"[{seg['start_str']} - {seg['end_str']}]"
        if spk:
            lines.append(f"{prefix} {spk}: {seg['text']}")
        else:
            lines.append(f"{prefix} {seg['text']}")
    return "\n".join(lines) + "\n"


def transcribe_audio(
    manifest_path: Path,
    out_path: Path,
    txt_out_path: Path | None = None,
    model_size: str = "base",
    cpu_threads: int = 4,
    language: str = "auto",
    initial_prompt: str = "",
) -> list[dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("has_audio") or not manifest.get("audio_path"):
        payload = {
            "skipped": True,
            "reason": manifest.get("audio_note", "No audio"),
            "language": "none",
            "segments": [],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if txt_out_path:
            txt_out_path.write_text(format_transcript_text([]), encoding="utf-8")
        print(f"[transcribe] Skipped: {manifest.get('audio_note')}")
        return []

    audio_path = Path(manifest["audio_path"])
    if not audio_path.exists():
        payload = {"skipped": True, "reason": "Audio file missing", "language": "none", "segments": []}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if txt_out_path:
            txt_out_path.write_text(format_transcript_text([]), encoding="utf-8")
        return []

    from faster_whisper import WhisperModel

    model = WhisperModel(
        model_size,
        device="cpu",
        compute_type="int8",
        cpu_threads=cpu_threads,
    )
    lang_arg = None if not language or language.lower() == "auto" else language.lower()
    transcribe_kwargs: dict = {
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 600},
        "beam_size": 1,
    }
    if lang_arg:
        transcribe_kwargs["language"] = lang_arg
    if initial_prompt.strip():
        transcribe_kwargs["initial_prompt"] = initial_prompt.strip()

    segments_iter, info = model.transcribe(str(audio_path), **transcribe_kwargs)

    segments: list[dict] = []
    for seg in segments_iter:
        text = seg.text.strip()
        if not text:
            continue
        segments.append(
            {
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "start_str": format_timestamp(seg.start),
                "end_str": format_timestamp(seg.end),
                "text": text,
            }
        )

    detected_lang = getattr(info, "language", lang_arg or "unknown")
    payload = {
        "skipped": False,
        "language": detected_lang,
        "segment_count": len(segments),
        "segments": segments,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if txt_out_path:
        txt_out_path.write_text(format_transcript_text(segments), encoding="utf-8")
    print(f"[transcribe] Captured {len(segments)} speech segments (lang={detected_lang})")
    return segments


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe meeting audio using faster-whisper.")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--model", default="base")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--language", default="auto")
    parser.add_argument("--meeting-title", default="")
    parser.add_argument("--attendees", default="")
    parser.add_argument("--agenda", default="")
    args = parser.parse_args()

    prompt = build_whisper_prompt(args.meeting_title, args.attendees, args.agenda)
    transcribe_audio(
        manifest_path=args.work_dir / "manifest.json",
        out_path=args.work_dir / "transcript.json",
        txt_out_path=args.work_dir / "transcript.txt",
        model_size=args.model,
        cpu_threads=args.cpu_threads,
        language=args.language,
        initial_prompt=prompt,
    )


if __name__ == "__main__":
    main()

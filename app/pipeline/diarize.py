"""Stage 2.5: Lightweight CPU speaker diarization via sherpa-onnx (8 GB RAM safe)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import tarfile
import wave
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from app.pipeline.extract import format_timestamp
from app.pipeline.transcribe import format_transcript_text

SEGMENTATION_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
EMBEDDING_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/nemo_en_titanet_small.onnx"
)

SELF_INTRO_RE = re.compile(
    r"\b(?:i\s+am|i'm|this\s+is|my\s+name\s+is|speaking\s+is)\s+([A-Za-z][A-Za-z0-9_-]{1,30})\b"
    r"|\b([A-Za-z][A-Za-z0-9_-]{1,30})\s+here\b",
    re.IGNORECASE,
)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 64):
                        if chunk:
                            fh.write(chunk)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def ensure_diarization_models(cache_dir: Path) -> tuple[Path, Path]:
    """Ensure Pyannote ONNX segmentation & NeMo TitaNet-Small ONNX embedding models exist locally."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = cache_dir / "sherpa-onnx-pyannote-segmentation-3-0"
    seg_int8 = seg_dir / "model.int8.onnx"
    seg_fp32 = seg_dir / "model.onnx"

    if not seg_int8.is_file() and not seg_fp32.is_file():
        archive_path = cache_dir / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
        print("[diarize] Downloading Pyannote ONNX segmentation model (~6 MB)...")
        _download_file(SEGMENTATION_URL, archive_path)
        with tarfile.open(archive_path, "r:bz2") as tf:
            tf.extractall(cache_dir)
        archive_path.unlink(missing_ok=True)

    seg_model = seg_int8 if seg_int8.is_file() else seg_fp32
    if not seg_model.is_file():
        raise FileNotFoundError(f"Segmentation model not found in {seg_dir}")

    emb_model = cache_dir / "nemo_en_titanet_small.onnx"
    if not emb_model.is_file():
        print("[diarize] Downloading NeMo TitaNet-Small ONNX speaker embedding model (~39 MB)...")
        _download_file(EMBEDDING_URL, emb_model)

    return seg_model, emb_model


def load_mono_16k_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file into a mono float32 numpy array without extra audio deps."""
    with wave.open(str(wav_path), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sample width {sampwidth} bytes")
        raw = wf.readframes(wf.getnframes())

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, sample_rate


def assign_speakers_to_segments(
    transcript_segments: list[dict[str, Any]],
    speaker_turns: list[dict[str, Any]],
    gap_tolerance_sec: float = 1.5,
) -> list[dict[str, Any]]:
    """Align each ASR transcript segment with the dominant speaker turn by time overlap."""
    if not transcript_segments or not speaker_turns:
        return transcript_segments

    enriched: list[dict[str, Any]] = []
    for seg in transcript_segments:
        s_start = float(seg["start"])
        s_end = max(s_start + 0.05, float(seg["end"]))

        overlap_by_speaker: dict[str, float] = {}
        nearest_speaker = ""
        nearest_dist = gap_tolerance_sec + 1.0

        for turn in speaker_turns:
            t_start = float(turn["start"])
            t_end = float(turn["end"])
            spk = str(turn["speaker"])

            overlap = min(s_end, t_end) - max(s_start, t_start)
            if overlap > 0:
                overlap_by_speaker[spk] = overlap_by_speaker.get(spk, 0.0) + overlap
            else:
                dist = min(abs(s_start - t_end), abs(t_start - s_end))
                if dist <= gap_tolerance_sec and dist < nearest_dist:
                    nearest_dist = dist
                    nearest_speaker = spk

        chosen = (
            max(overlap_by_speaker.items(), key=lambda kv: kv[1])[0]
            if overlap_by_speaker
            else nearest_speaker
        )
        updated = dict(seg)
        if chosen:
            updated["speaker"] = chosen
        enriched.append(updated)
    return enriched


def infer_speaker_names(segments: list[dict[str, Any]], attendees_csv: str) -> dict[str, str]:
    """Conservatively map canonical 'Speaker N' labels to supplied attendees on explicit self-intros."""
    attendees = [part.strip() for part in re.split(r"[,;\n]+", attendees_csv or "") if part.strip()]
    if not attendees or not segments:
        return {}

    # Index attendees by lowercase full name and unique first token
    token_to_attendee: dict[str, str] = {}
    ambiguous_tokens: set[str] = set()
    for att in attendees:
        first_tok = att.split()[0].lower()
        if first_tok in token_to_attendee and token_to_attendee[first_tok] != att:
            ambiguous_tokens.add(first_tok)
        else:
            token_to_attendee[first_tok] = att
        token_to_attendee[att.lower()] = att
    for tok in ambiguous_tokens:
        token_to_attendee.pop(tok, None)

    candidates_per_speaker: dict[str, set[str]] = {}
    for seg in segments:
        spk = seg.get("speaker")
        if not spk:
            continue
        text = seg.get("text", "")
        for m in SELF_INTRO_RE.finditer(text):
            raw_name = (m.group(1) or m.group(2) or "").strip().lower()
            matched = token_to_attendee.get(raw_name)
            if matched:
                candidates_per_speaker.setdefault(spk, set()).add(matched)

    mapping: dict[str, str] = {}
    claimed_names: set[str] = set()
    for spk, names in candidates_per_speaker.items():
        if len(names) == 1:
            name = next(iter(names))
            if name not in claimed_names:
                mapping[spk] = f"{name} ({spk})"
                claimed_names.add(name)
    return mapping


def apply_speaker_map(segments: list[dict[str, Any]], speaker_map: dict[str, str]) -> list[dict[str, Any]]:
    if not speaker_map:
        return segments
    out: list[dict[str, Any]] = []
    for seg in segments:
        updated = dict(seg)
        spk = updated.get("speaker")
        if spk and spk in speaker_map:
            updated["speaker"] = speaker_map[spk]
        out.append(updated)
    return out


def run_diarization(
    manifest_path: Path,
    transcript_path: Path,
    transcript_txt_path: Path,
    out_path: Path,
    cache_dir: Path,
    *,
    enabled: bool = True,
    cpu_threads: int = 4,
    expected_speakers: int = 0,
    cluster_threshold: float = 0.5,
    attendees: str = "",
) -> dict[str, Any]:
    if not enabled:
        payload = {"skipped": True, "reason": "Diarization disabled via ENABLE_DIARIZATION=false", "turns": []}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("[diarize] Skipped: disabled by configuration")
        return payload

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    segments = transcript.get("segments") or []

    if not manifest.get("has_audio") or not manifest.get("audio_path") or not segments:
        payload = {"skipped": True, "reason": "No speech segments to diarize", "turns": []}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("[diarize] Skipped: no speech segments")
        return payload

    audio_path = Path(manifest["audio_path"])
    if not audio_path.is_file():
        payload = {"skipped": True, "reason": "Audio file missing", "turns": []}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # Cap BLAS/OMP threads before importing sherpa_onnx to stay within 4 CPU / 8 GB RAM
    thread_str = str(max(1, cpu_threads))
    for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_var, thread_str)

    try:
        import sherpa_onnx

        seg_model, emb_model = ensure_diarization_models(cache_dir)
        samples, sample_rate = load_mono_16k_float32(audio_path)

        num_clusters = int(expected_speakers) if expected_speakers and int(expected_speakers) > 0 else -1
        config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model)),
                num_threads=max(1, cpu_threads),
            ),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(emb_model),
                num_threads=max(1, cpu_threads),
            ),
            clustering=sherpa_onnx.FastClusteringConfig(
                num_clusters=num_clusters,
                threshold=float(cluster_threshold),
            ),
            min_duration_on=0.3,
            min_duration_off=0.5,
        )
        if not config.validate():
            raise ValueError("Invalid sherpa-onnx OfflineSpeakerDiarizationConfig")

        diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
        if sample_rate != diarizer.sample_rate:
            raise ValueError(f"Expected {diarizer.sample_rate} Hz audio, got {sample_rate} Hz")

        result = diarizer.process(samples)
        raw_turns = result.sort_by_start_time()
        turns = [
            {
                "start": round(float(t.start), 2),
                "end": round(float(t.end), 2),
                "start_str": format_timestamp(float(t.start)),
                "end_str": format_timestamp(float(t.end)),
                "speaker": f"Speaker {int(t.speaker) + 1}",
            }
            for t in raw_turns
        ]

        del samples, diarizer
        gc.collect()

        aligned = assign_speakers_to_segments(segments, turns)
        speaker_map = infer_speaker_names(aligned, attendees)
        final_segments = apply_speaker_map(aligned, speaker_map)
        unique_speakers = sorted({s["speaker"] for s in final_segments if s.get("speaker")})

        transcript["segments"] = final_segments
        transcript["diarized"] = True
        transcript["speaker_count"] = len(unique_speakers)
        transcript["speaker_map"] = speaker_map
        transcript_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
        transcript_txt_path.write_text(format_transcript_text(final_segments), encoding="utf-8")

        payload = {
            "skipped": False,
            "speaker_count": len(unique_speakers),
            "speakers": unique_speakers,
            "speaker_map": speaker_map,
            "turn_count": len(turns),
            "turns": turns,
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[diarize] Identified {len(unique_speakers)} speaker(s) across {len(turns)} turns")
        return payload

    except Exception as exc:
        # Non-fatal fallback: keep plain Whisper transcript if diarization fails or offline without models
        payload = {"skipped": True, "reason": f"Diarization fallback: {exc}", "turns": []}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[diarize] Warning - skipped due to error: {exc}")
        return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight CPU speaker diarization via sherpa-onnx.")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path, default=Path("/root/.cache/sherpa-onnx"))
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--expected-speakers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--attendees", default="")
    parser.add_argument("--disabled", action="store_true")
    args = parser.parse_args()

    run_diarization(
        manifest_path=args.work_dir / "manifest.json",
        transcript_path=args.work_dir / "transcript.json",
        transcript_txt_path=args.work_dir / "transcript.txt",
        out_path=args.work_dir / "diarization.json",
        cache_dir=args.cache_dir,
        enabled=not args.disabled,
        cpu_threads=args.cpu_threads,
        expected_speakers=args.expected_speakers,
        cluster_threshold=args.threshold,
        attendees=args.attendees,
    )


if __name__ == "__main__":
    main()

"""Stage 1: Extract normalized audio (if non-silent) and deduplicated slide/screen keyframes."""

from __future__ import annotations

import argparse
import json
import subprocess
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def format_timestamp(seconds: float) -> str:
    total_sec = max(0, int(round(seconds)))
    h = total_sec // 3600
    m = (total_sec % 3600) // 60
    s = total_sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def probe_video(video_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def extract_audio_if_present(video_path: Path, audio_out: Path, info: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Extract 16kHz mono WAV with speech dynamic-range normalization if non-silent."""
    info = info or probe_video(video_path)
    streams = info.get("streams", [])
    has_audio_stream = any(s.get("codec_type") == "audio" for s in streams)
    if not has_audio_stream:
        return False, "No audio stream in media"

    # Normalize quiet vs loud meeting speakers via highpass + dynaudnorm
    cmd_norm = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-af",
        "highpass=f=80,dynaudnorm=f=150:g=15",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_out),
    ]
    res = subprocess.run(cmd_norm, capture_output=True, text=True)
    if res.returncode != 0:
        # Fallback to plain PCM extraction if filter fails on unusual stream
        cmd_plain = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(audio_out),
        ]
        subprocess.run(cmd_plain, capture_output=True, text=True, check=True)

    if not audio_out.exists() or audio_out.stat().st_size < 1024:
        return False, "Audio stream empty"

    # Quick RMS energy check across sampled windows so pure silence skips Whisper
    rms_values: list[float] = []
    with wave.open(str(audio_out), "rb") as wf:
        n_frames = wf.getnframes()
        sample_rate = wf.getframerate() or 16000
        step_frames = sample_rate * 2
        total_chunks = max(1, n_frames // step_frames)
        stride = max(1, total_chunks // 60)
        for chunk_idx in range(0, total_chunks, stride):
            wf.setpos(min(chunk_idx * step_frames, max(0, n_frames - 1)))
            raw = wf.readframes(step_frames)
            if not raw:
                continue
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            if samples.size > 0:
                rms_values.append(float(np.sqrt(np.mean(samples * samples))))

    max_rms = max(rms_values) if rms_values else 0.0
    if max_rms < 1e-4:
        audio_out.unlink(missing_ok=True)
        return False, "Audio track is silent"

    return True, f"Audio extracted & normalized (peak RMS={max_rms:.4f})"


def _downscale_gray(frame: np.ndarray, target_width: int = 360) -> np.ndarray:
    h, w = frame.shape[:2]
    scale = target_width / max(1, w)
    target_h = max(1, int(h * scale))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (target_width, target_h), interpolation=cv2.INTER_AREA)


def compute_diff_stats(
    prev_small: np.ndarray,
    curr_small: np.ndarray,
    full_width: int,
    full_height: int,
    pixel_thresh: int = 20,
) -> tuple[float, list[list[int]]]:
    """Return (changed_pixel_ratio, merged_full_res_bounding_boxes)."""
    diff = cv2.absdiff(prev_small, curr_small)
    _, mask = cv2.threshold(diff, pixel_thresh, 255, cv2.THRESH_BINARY)
    changed_ratio = float(np.count_nonzero(mask)) / float(mask.size)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    dilated = cv2.dilate(mask, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    sh, sw = prev_small.shape[:2]
    sx = full_width / float(sw)
    sy = full_height / float(sh)
    pad = 16

    boxes: list[list[int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh < 16:
            continue
        x1 = max(0, int(x * sx) - pad)
        y1 = max(0, int(y * sy) - pad)
        x2 = min(full_width, int((x + bw) * sx) + pad)
        y2 = min(full_height, int((y + bh) * sy) + pad)
        boxes.append([x1, y1, x2, y2])

    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return changed_ratio, boxes[:8]


def extract_keyframes(
    video_path: Path,
    frames_dir: Path,
    sample_fps: float = 0.5,
    settle_ratio: float = 0.012,
    jump_ratio: float = 0.25,
    max_motion_gap_sec: float = 20.0,
    min_save_gap_sec: float = 2.5,
    max_keyframes: int = 180,
) -> list[dict[str, Any]]:
    """Sample frames and save settled slide/screen transitions without webcam noise."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if native_fps <= 0 or native_fps > 240:
        native_fps = 30.0
    sample_interval_ms = 1000.0 / max(0.1, sample_fps)

    keyframes: list[dict[str, Any]] = []
    saved_idx = 0

    last_saved_small: np.ndarray | None = None
    last_saved_ts: float = -999.0
    prev_frame: np.ndarray | None = None
    prev_small: np.ndarray | None = None
    prev_ts: float = 0.0
    prev_was_saved = False

    dirty_since_save = False
    last_sample_ms = -sample_interval_ms
    frame_num = 0

    def save_frame(
        frame_img: np.ndarray,
        small_img: np.ndarray,
        ts_sec: float,
        reason: str,
        ratio: float,
        boxes: list[list[int]],
    ) -> None:
        nonlocal saved_idx, last_saved_small, last_saved_ts, dirty_since_save
        if saved_idx >= max_keyframes:
            return
        saved_idx += 1
        ts_str = format_timestamp(ts_sec)
        fname = f"frame_{saved_idx:05d}_{ts_str.replace(':', '-')}.png"
        cv2.imwrite(str(frames_dir / fname), frame_img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        keyframes.append(
            {
                "index": saved_idx,
                "timestamp_sec": round(ts_sec, 2),
                "timestamp_str": ts_str,
                "image_file": fname,
                "reason": reason,
                "changed_ratio": round(ratio, 4),
                "diff_boxes": boxes,
                "width": int(frame_img.shape[1]),
                "height": int(frame_img.shape[0]),
            }
        )
        last_saved_small = small_img
        last_saved_ts = ts_sec
        dirty_since_save = False

    try:
        while True:
            if saved_idx >= max_keyframes:
                break
            ok = cap.grab()
            if not ok:
                break

            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_ms <= 0 and frame_num > 0:
                pos_ms = (frame_num / native_fps) * 1000.0
            frame_num += 1

            if pos_ms - last_sample_ms < sample_interval_ms:
                continue
            last_sample_ms = pos_ms

            ok_ret, frame = cap.retrieve()
            if not ok_ret or frame is None:
                continue

            ts_sec = pos_ms / 1000.0
            h, w = frame.shape[:2]
            curr_small = _downscale_gray(frame)

            if last_saved_small is None:
                save_frame(frame, curr_small, ts_sec, "initial", 1.0, [[0, 0, w, h]])
                prev_frame, prev_small, prev_ts, prev_was_saved = frame, curr_small, ts_sec, True
                continue

            step_ratio, _ = compute_diff_stats(prev_small, curr_small, w, h)  # type: ignore[arg-type]
            saved_ratio, saved_boxes = compute_diff_stats(last_saved_small, curr_small, w, h)

            # Capture frame right before a sudden slide/window switch
            if (
                step_ratio >= jump_ratio
                and not prev_was_saved
                and prev_frame is not None
                and prev_small is not None
                and (prev_ts - last_saved_ts >= min_save_gap_sec)
            ):
                p_ratio, p_boxes = compute_diff_stats(last_saved_small, prev_small, w, h)
                if p_ratio >= settle_ratio:
                    save_frame(prev_frame, prev_small, prev_ts, "pre_jump", p_ratio, p_boxes)
                    saved_ratio, saved_boxes = compute_diff_stats(last_saved_small, curr_small, w, h)

            if saved_ratio >= settle_ratio:
                dirty_since_save = True

            cooldown_ok = (ts_sec - last_saved_ts) >= min_save_gap_sec
            settled = cooldown_ok and dirty_since_save and step_ratio < settle_ratio and saved_ratio >= settle_ratio
            periodic = cooldown_ok and dirty_since_save and (ts_sec - last_saved_ts >= max_motion_gap_sec) and saved_ratio >= settle_ratio
            jumped = cooldown_ok and step_ratio >= jump_ratio and saved_ratio >= settle_ratio

            if settled or periodic or jumped:
                reason = "jump" if jumped else ("settled" if settled else "periodic_motion")
                save_frame(frame, curr_small, ts_sec, reason, saved_ratio, saved_boxes)
                prev_was_saved = True
            else:
                prev_was_saved = False

            prev_frame = frame
            prev_small = curr_small
            prev_ts = ts_sec

        if (
            saved_idx < max_keyframes
            and dirty_since_save
            and prev_frame is not None
            and prev_small is not None
            and last_saved_small is not None
            and not prev_was_saved
        ):
            h, w = prev_frame.shape[:2]
            f_ratio, f_boxes = compute_diff_stats(last_saved_small, prev_small, w, h)
            if f_ratio >= settle_ratio:
                save_frame(prev_frame, prev_small, prev_ts, "final", f_ratio, f_boxes)
    finally:
        cap.release()

    return keyframes


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract normalized audio and slide keyframes from meeting video.")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--sample-fps", type=float, default=0.5)
    parser.add_argument("--max-keyframes", type=int, default=180)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    audio_out = args.work_dir / "audio.wav"
    frames_dir = args.work_dir / "frames"

    info = probe_video(args.video)
    streams = info.get("streams", [])
    has_video_stream = any(s.get("codec_type") == "video" for s in streams)
    duration_sec = float(info.get("format", {}).get("duration") or 0.0)

    has_audio, audio_note = extract_audio_if_present(args.video, audio_out, info=info)
    if has_video_stream:
        keyframes = extract_keyframes(
            args.video,
            frames_dir,
            sample_fps=args.sample_fps,
            max_keyframes=args.max_keyframes,
        )
    else:
        frames_dir.mkdir(parents=True, exist_ok=True)
        keyframes = []

    manifest = {
        "video_path": str(args.video),
        "duration_sec": round(duration_sec, 2),
        "duration_str": format_timestamp(duration_sec),
        "has_video": has_video_stream,
        "has_audio": has_audio,
        "audio_note": audio_note,
        "audio_path": str(audio_out) if has_audio else None,
        "keyframe_count": len(keyframes),
        "keyframes": keyframes,
    }
    (args.work_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[extract] duration={manifest['duration_str']} | {audio_note} | keyframes={len(keyframes)}")


if __name__ == "__main__":
    main()

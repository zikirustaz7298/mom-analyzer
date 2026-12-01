"""Stage 3: Fast CPU OCR on slide headers & changed screen regions, filtering meeting timer noise."""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path
from typing import Any

import cv2

CLOCK_ONLY_RE = re.compile(r"^\s*\d{1,2}:\d{2}(:\d{2})?(\s*(AM|PM|am|pm))?\s*$")


def group_ocr_lines(raw_items: list[Any] | None, y_tolerance: int = 12, min_conf: float = 0.45) -> list[str]:
    """Sort RapidOCR detections top-to-bottom and merge tokens on the same visual row."""
    if not raw_items:
        return []

    parsed: list[tuple[float, float, str]] = []
    for item in raw_items:
        if not item or len(item) < 3:
            continue
        box, text, conf = item[0], str(item[1]).strip(), float(item[2])
        if not text or conf < min_conf:
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        cy = sum(ys) / len(ys)
        x_left = min(xs)
        parsed.append((cy, x_left, text))

    if not parsed:
        return []

    parsed.sort(key=lambda t: (t[0], t[1]))
    rows: list[list[tuple[float, float, str]]] = []
    for entry in parsed:
        if not rows or abs(entry[0] - rows[-1][0][0]) > y_tolerance:
            rows.append([entry])
        else:
            rows[-1].append(entry)

    lines: list[str] = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        joined = " ".join(t[2] for t in row).strip()
        if joined:
            lines.append(joined)
    return lines


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()


def _is_near_duplicate(norm_line: str, reference_norms: list[str], reference_set: set[str], threshold: float) -> bool:
    if norm_line in reference_set:
        return True
    if len(norm_line) < 8:
        return False
    max_len_diff = max(2, int(len(norm_line) * 0.25))
    for ref in reference_norms:
        if len(ref) < 8 or abs(len(norm_line) - len(ref)) > max_len_diff:
            continue
        if difflib.SequenceMatcher(None, norm_line, ref).ratio() >= threshold:
            return True
    return False


def compute_line_delta(
    prev_lines: list[str],
    curr_lines: list[str],
    fuzzy_threshold: float = 0.90,
) -> list[str]:
    """Return new meaningful lines in curr_lines not present in prev_lines, filtering clock noise."""
    prev_norms = [_normalize_line(line) for line in prev_lines if line.strip()]
    prev_set = set(prev_norms)
    delta: list[str] = []
    seen_norms: list[str] = []
    seen_set: set[str] = set()

    for line in curr_lines:
        norm = _normalize_line(line)
        if not norm or CLOCK_ONLY_RE.match(norm):
            continue
        if _is_near_duplicate(norm, prev_norms, prev_set, fuzzy_threshold):
            continue
        if _is_near_duplicate(norm, seen_norms, seen_set, fuzzy_threshold):
            continue
        delta.append(line.strip())
        seen_norms.append(norm)
        seen_set.add(norm)
    return delta


def match_window_key(window_header: str, known_keys: list[str]) -> str:
    """Normalize slide/window header and match minor OCR jitter against previously seen keys."""
    norm = re.sub(r"\s+", " ", window_header).strip().lower()
    if not norm:
        return "__default__"
    for existing in known_keys:
        if existing == norm:
            return existing
        if len(norm) >= 6 and len(existing) >= 6:
            if difflib.SequenceMatcher(None, norm, existing).ratio() >= 0.82:
                return existing
    return norm


def run_ocr_on_keyframes(manifest_path: Path, frames_dir: Path, out_path: Path) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    keyframes = manifest.get("keyframes", [])
    if not keyframes:
        out_path.write_text(json.dumps({"frames": []}, indent=2), encoding="utf-8")
        print("[ocr] No keyframes to process (audio-only mode)")
        return []

    from rapidocr_onnxruntime import RapidOCR

    ocr_engine = RapidOCR()
    results: list[dict[str, Any]] = []
    prev_full_lines: list[str] = []
    window_memory: dict[str, list[str]] = {}
    last_window_header = ""

    for kf in keyframes:
        img_path = frames_dir / kf["image_file"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        h, w = img.shape[:2]
        header_h = max(40, int(h * 0.14))
        header_crop = img[0:header_h, 0:w]
        header_raw, _ = ocr_engine(header_crop)
        header_lines = group_ocr_lines(header_raw)
        window_header = " | ".join(header_lines[:3]) if header_lines else last_window_header
        if window_header:
            last_window_header = window_header

        win_key = match_window_key(window_header, list(window_memory.keys()))
        comparison_lines = list(dict.fromkeys(prev_full_lines + window_memory.get(win_key, [])))

        changed_ratio = float(kf.get("changed_ratio", 1.0))
        diff_boxes = kf.get("diff_boxes") or []

        if changed_ratio >= 0.30 or not prev_full_lines or not diff_boxes:
            full_raw, _ = ocr_engine(img)
            curr_lines = group_ocr_lines(full_raw)
            delta_lines = compute_line_delta(comparison_lines, curr_lines)
            prev_full_lines = curr_lines
            window_memory[win_key] = curr_lines[-300:]
            ocr_mode = "full"
        else:
            crop_lines: list[str] = []
            for box in diff_boxes:
                x1, y1, x2, y2 = [int(v) for v in box]
                if x2 - x1 < 16 or y2 - y1 < 12:
                    continue
                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                c_raw, _ = ocr_engine(crop)
                crop_lines.extend(group_ocr_lines(c_raw))

            delta_lines = compute_line_delta(comparison_lines, crop_lines)
            merged = list(dict.fromkeys(prev_full_lines + delta_lines))
            prev_full_lines = merged[-250:]
            win_merged = list(dict.fromkeys(window_memory.get(win_key, []) + delta_lines))
            window_memory[win_key] = win_merged[-300:]
            ocr_mode = "diff_crop"

        if len(window_memory) > 20:
            oldest_key = next(iter(window_memory))
            window_memory.pop(oldest_key, None)

        delta_lines = delta_lines[:60]
        visual_change_no_text = changed_ratio >= 0.04 and len(delta_lines) == 0

        results.append(
            {
                "index": kf["index"],
                "timestamp_sec": kf["timestamp_sec"],
                "timestamp_str": kf["timestamp_str"],
                "image_file": kf["image_file"],
                "reason": kf.get("reason", ""),
                "changed_ratio": changed_ratio,
                "ocr_mode": ocr_mode,
                "window_header": window_header,
                "delta_lines": delta_lines,
                "visual_change_no_text": visual_change_no_text,
            }
        )

    out_path.write_text(json.dumps({"frames": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ocr] Processed {len(results)} keyframes")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cropped/full RapidOCR on extracted slide/screen keyframes.")
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()

    run_ocr_on_keyframes(
        manifest_path=args.work_dir / "manifest.json",
        frames_dir=args.work_dir / "frames",
        out_path=args.work_dir / "ocr.json",
    )


if __name__ == "__main__":
    main()

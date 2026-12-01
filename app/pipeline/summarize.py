"""Stage 4: Merge meeting transcript + slide/screen OCR, extract MoM via Ollama, and render outputs."""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

import httpx

CHUNK_SCHEMA = {
    "type": "object",
    "properties": {
        "topics": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_time": {"type": "string"},
                    "end_time": {"type": "string"},
                    "topic": {"type": "string"},
                    "discussion_points": {"type": "array", "items": {"type": "string"}},
                    "decisions": {"type": "array", "items": {"type": "string"}},
                    "action_items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "task": {"type": "string"},
                                "owner": {"type": "string"},
                                "due_date": {"type": "string"},
                                "priority": {"type": "string"},
                            },
                            "required": ["task", "owner", "due_date", "priority"],
                        },
                    },
                    "open_questions": {"type": "array", "items": {"type": "string"}},
                    "evidence_frame": {"type": "string"},
                },
                "required": [
                    "start_time",
                    "end_time",
                    "topic",
                    "discussion_points",
                    "decisions",
                    "action_items",
                    "open_questions",
                ],
            },
        },
        "participants_mentioned": {"type": "array", "items": {"type": "string"}},
        "chunk_carryover_summary": {"type": "string"},
    },
    "required": ["topics", "participants_mentioned", "chunk_carryover_summary"],
}

MOM_SCHEMA = {
    "type": "object",
    "properties": {
        "meeting_overview": {"type": "string"},
        "attendees_identified": {"type": "array", "items": {"type": "string"}},
        "agenda_coverage": {"type": "array", "items": {"type": "string"}},
        "key_decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "decision": {"type": "string"},
                    "context": {"type": "string"},
                    "timestamp": {"type": "string"},
                },
                "required": ["decision", "context", "timestamp"],
            },
        },
        "action_items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "task": {"type": "string"},
                    "owner": {"type": "string"},
                    "due_date": {"type": "string"},
                    "priority": {"type": "string"},
                    "notes": {"type": "string"},
                },
                "required": ["task", "owner", "due_date", "priority", "notes"],
            },
        },
        "risks_and_open_questions": {"type": "array", "items": {"type": "string"}},
        "next_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "meeting_overview",
        "attendees_identified",
        "agenda_coverage",
        "key_decisions",
        "action_items",
        "risks_and_open_questions",
        "next_steps",
    ],
}


def build_timeline_entries(transcript_data: dict[str, Any], ocr_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Merge speech segments and slide/screen OCR deltas into a single chronological timeline."""
    entries: list[dict[str, Any]] = []

    for seg in transcript_data.get("segments", []):
        entries.append(
            {
                "kind": "speech",
                "ts": float(seg["start"]),
                "ts_str": seg["start_str"],
                "end_str": seg["end_str"],
                "speaker": seg.get("speaker", ""),
                "text": seg["text"],
            }
        )

    for frame in ocr_data.get("frames", []):
        delta = frame.get("delta_lines") or []
        visual_only = bool(frame.get("visual_change_no_text"))
        if not delta and not visual_only and frame.get("index", 0) != 1:
            continue
        entries.append(
            {
                "kind": "screen",
                "ts": float(frame["timestamp_sec"]),
                "ts_str": frame["timestamp_str"],
                "image_file": frame["image_file"],
                "window_header": frame.get("window_header", ""),
                "delta_lines": delta,
                "visual_change_no_text": visual_only,
            }
        )

    entries.sort(key=lambda e: (e["ts"], 0 if e["kind"] == "screen" else 1))
    return entries


def format_timeline_entry(entry: dict[str, Any]) -> str:
    if entry["kind"] == "speech":
        spk = (entry.get("speaker") or "").strip()
        if spk:
            return f"[{entry['ts_str']}-{entry['end_str']}] SPEECH ({spk}): {entry['text']}"
        return f"[{entry['ts_str']}-{entry['end_str']}] SPEECH: {entry['text']}"

    lines = [f"[{entry['ts_str']}] SLIDE_OR_SCREEN: {entry['image_file']}"]
    if entry.get("window_header"):
        lines.append(f"[{entry['ts_str']}] WINDOW_TITLE: {entry['window_header']}")
    if entry.get("delta_lines"):
        body = "\n  ".join(entry["delta_lines"])
        lines.append(f"[{entry['ts_str']}] SCREEN_TEXT:\n  {body}")
    elif entry.get("visual_change_no_text"):
        lines.append(f"[{entry['ts_str']}] VISUAL_CHANGE: Slide/diagram changed without new OCR text")
    return "\n".join(lines)


def chunk_timeline_entries(entries: list[dict[str, Any]], max_chars: int = 4800) -> list[str]:
    """Group formatted timeline entries into prompt-sized chunks."""
    chunks: list[str] = []
    current_blocks: list[str] = []
    current_len = 0

    for entry in entries:
        block = format_timeline_entry(entry)
        block_len = len(block) + 2
        if current_blocks and current_len + block_len > max_chars:
            chunks.append("\n\n".join(current_blocks))
            current_blocks = [block]
            current_len = block_len
        else:
            current_blocks.append(block)
            current_len += block_len

    if current_blocks:
        chunks.append("\n\n".join(current_blocks))
    return chunks


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def call_ollama_json(
    ollama_url: str,
    model: str,
    prompt: str,
    schema: dict[str, Any],
    num_ctx: int = 4096,
    cpu_threads: int = 4,
    keep_alive: str | int = "60s",
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": False,
        "stream": False,
        "format": schema,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0.1,
            "num_ctx": num_ctx,
            "num_thread": cpu_threads,
        },
    }
    with httpx.Client(timeout=300.0) as client:
        resp = client.post(f"{ollama_url}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        return _extract_json_object(content)


def _format_meeting_context(metadata: dict[str, str]) -> str:
    lines: list[str] = []
    if metadata.get("meeting_title"):
        lines.append(f"Title: {metadata['meeting_title']}")
    if metadata.get("meeting_date"):
        lines.append(f"Date: {metadata['meeting_date']}")
    if metadata.get("attendees"):
        lines.append(f"Known Attendees: {metadata['attendees']}")
    if metadata.get("agenda"):
        lines.append(f"Agenda / Context: {metadata['agenda']}")
    return "\n".join(lines) if lines else "No pre-supplied metadata."


def summarize_chunk(
    chunk_text: str,
    prev_summary: str,
    metadata: dict[str, str],
    ollama_url: str,
    model: str,
    num_ctx: int,
    cpu_threads: int,
) -> dict[str, Any]:
    meta_block = _format_meeting_context(metadata)
    prompt = (
        "You are an expert executive assistant preparing structured Minutes of Meeting (MoM) "
        "from speech transcripts and shared slide/screen OCR.\n"
        f"Meeting Metadata:\n{meta_block}\n\n"
        f"Previous Discussion Context: {prev_summary or 'Meeting start'}\n\n"
        "Extract the distinct topics discussed in this segment along with discussion points, "
        "decisions made, action items, and open questions.\n"
        "Strict rules:\n"
        "1. ONLY include facts, decisions, dates, numbers, and names explicitly supported by SPEECH or SCREEN_TEXT.\n"
        "2. Use speaker labels (e.g. Speaker 1, Zul (Speaker 2)) when present to attribute action items and decisions accurately.\n"
        "3. For action_items: if owner or due_date is not stated, set it to 'Unassigned' or 'TBD' (never guess).\n"
        "4. Set priority to 'High', 'Medium', or 'Low' based on urgency expressed.\n"
        "5. Include the nearest relevant SLIDE_OR_SCREEN filename (e.g. frame_00005_00-02-10.png) as evidence_frame if applicable.\n"
        "6. If the chunk is only small talk or silence with no substance, return an empty topics list.\n\n"
        f"Timeline:\n{chunk_text}"
    )
    try:
        res = call_ollama_json(
            ollama_url=ollama_url,
            model=model,
            prompt=prompt,
            schema=CHUNK_SCHEMA,
            num_ctx=num_ctx,
            cpu_threads=cpu_threads,
            keep_alive="60s",
        )
        res["chunk_error"] = None
        return res
    except Exception as exc:
        return {
            "topics": [
                {
                    "start_time": "?",
                    "end_time": "?",
                    "topic": "Chunk Extraction Warning",
                    "discussion_points": [
                        f"Automatic LLM extraction failed for this segment ({exc}). Raw excerpt: {chunk_text[:350]}"
                    ],
                    "decisions": [],
                    "action_items": [],
                    "open_questions": [],
                    "evidence_frame": "",
                }
            ],
            "participants_mentioned": [],
            "chunk_carryover_summary": prev_summary,
            "chunk_error": str(exc),
        }


def _merge_attendees(user_attendees: str, mentioned: list[str], llm_attendees: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    raw_items: list[str] = []
    if user_attendees.strip():
        raw_items.extend(part.strip() for part in re.split(r"[,;\n]+", user_attendees) if part.strip())
    raw_items.extend(mentioned)
    raw_items.extend(llm_attendees)

    for name in raw_items:
        clean = " ".join(name.split()).strip()
        if not clean:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            merged.append(clean)
    return merged


def generate_mom_summary(
    topics: list[dict[str, Any]],
    mentioned_names: list[str],
    metadata: dict[str, str],
    ollama_url: str,
    model: str,
    num_ctx: int,
    cpu_threads: int,
) -> dict[str, Any]:
    if not topics:
        return {
            "meeting_overview": "No substantive meeting discussion or slide content was detected in this recording.",
            "attendees_identified": _merge_attendees(metadata.get("attendees", ""), mentioned_names, []),
            "agenda_coverage": [],
            "key_decisions": [],
            "action_items": [],
            "risks_and_open_questions": [],
            "next_steps": [],
        }

    condensed_lines: list[str] = []
    for t in topics[:100]:
        pts = "; ".join(t.get("discussion_points") or [])
        decs = "; ".join(t.get("decisions") or []) or "none"
        acts = "; ".join(
            f"{a.get('task')} (Owner: {a.get('owner')}, Due: {a.get('due_date')}, Prio: {a.get('priority')})"
            for a in (t.get("action_items") or [])
        ) or "none"
        qs = "; ".join(t.get("open_questions") or []) or "none"
        condensed_lines.append(
            f"- [{t.get('start_time')}-{t.get('end_time')}] {t.get('topic')}\n"
            f"  Points: {pts}\n"
            f"  Decisions: {decs}\n"
            f"  Actions: {acts}\n"
            f"  Open Questions: {qs}"
        )

    meta_block = _format_meeting_context(metadata)
    names_str = ", ".join(sorted(set(mentioned_names))) or "None detected"
    prompt = (
        "You are an executive secretary compiling the final formal Minutes of Meeting (MoM).\n"
        f"Meeting Metadata:\n{meta_block}\n"
        f"Names Mentioned/Visible: {names_str}\n\n"
        "Based ONLY on the chronological topic extractions below, produce a deduplicated, clear MoM.\n"
        "Rules:\n"
        "1. Consolidate duplicate action items and decisions across chunks.\n"
        "2. Keep owners as 'Unassigned' and due dates as 'TBD' if never explicitly stated.\n"
        "3. Write concise, professional bullet points suitable for sharing with stakeholders.\n\n"
        f"Extracted Topics:\n" + "\n".join(condensed_lines)
    )
    try:
        res = call_ollama_json(
            ollama_url=ollama_url,
            model=model,
            prompt=prompt,
            schema=MOM_SCHEMA,
            num_ctx=num_ctx,
            cpu_threads=cpu_threads,
            keep_alive=0,  # Unload model immediately after final call to free RAM
        )
        res["attendees_identified"] = _merge_attendees(
            metadata.get("attendees", ""),
            mentioned_names,
            res.get("attendees_identified") or [],
        )
        return res
    except Exception:
        # Deterministic fallback if final consolidation call fails
        fallback_decisions: list[dict[str, str]] = []
        fallback_actions: list[dict[str, str]] = []
        fallback_questions: list[str] = []
        for t in topics:
            for d in t.get("decisions") or []:
                fallback_decisions.append(
                    {"decision": d, "context": t.get("topic", ""), "timestamp": t.get("start_time", "?")}
                )
            for a in t.get("action_items") or []:
                fallback_actions.append(
                    {
                        "task": a.get("task", ""),
                        "owner": a.get("owner", "Unassigned"),
                        "due_date": a.get("due_date", "TBD"),
                        "priority": a.get("priority", "Medium"),
                        "notes": t.get("topic", ""),
                    }
                )
            fallback_questions.extend(t.get("open_questions") or [])

        return {
            "meeting_overview": f"Compiled minutes across {len(topics)} discussion segment(s).",
            "attendees_identified": _merge_attendees(metadata.get("attendees", ""), mentioned_names, []),
            "agenda_coverage": [t.get("topic", "") for t in topics[:12] if t.get("topic")],
            "key_decisions": fallback_decisions,
            "action_items": fallback_actions,
            "risks_and_open_questions": fallback_questions,
            "next_steps": [],
        }


def render_markdown_mom(
    video_name: str,
    metadata: dict[str, str],
    duration_str: str,
    has_audio: bool,
    language: str,
    mom_summary: dict[str, Any],
    topics: list[dict[str, Any]],
    visual_flags: list[dict[str, Any]],
    warning_banner: str = "",
) -> str:
    title = metadata.get("meeting_title") or Path(video_name).stem
    attendees = mom_summary.get("attendees_identified") or []
    attendees_str = ", ".join(attendees) if attendees else "Not specified"

    lines: list[str] = [
        f"# Minutes of Meeting: {title}",
        "",
        f"- **Date:** {metadata.get('meeting_date') or 'Not specified'}",
        f"- **Duration:** {duration_str or 'Unknown'}",
        f"- **Source Recording:** `{video_name}`",
        f"- **Audio / Language:** {'Transcribed (' + language + ')' if has_audio else 'Silent / Slide-only'}",
        f"- **Attendees:** {attendees_str}",
        "",
    ]
    if warning_banner:
        lines.extend([f"> **Warning:** {warning_banner}", ""])

    lines.extend([
        "## 1. Meeting Overview",
        mom_summary.get("meeting_overview", ""),
        "",
    ])

    agenda_cov = mom_summary.get("agenda_coverage") or []
    if agenda_cov:
        lines.append("## 2. Topics / Agenda Covered")
        for item in agenda_cov:
            lines.append(f"- {item}")
        lines.append("")

    lines.append("## 3. Key Decisions")
    decisions = mom_summary.get("key_decisions") or []
    if decisions:
        for d in decisions:
            ts = f" (`{d['timestamp']}`)" if d.get("timestamp") else ""
            ctx = f" — *{d['context']}*" if d.get("context") else ""
            lines.append(f"- **{d.get('decision', '')}**{ts}{ctx}")
    else:
        lines.append("- No formal decisions recorded.")
    lines.append("")

    lines.append("## 4. Action Items")
    actions = mom_summary.get("action_items") or []
    if actions:
        lines.append("| # | Action Item | Owner | Due Date | Priority | Notes |")
        lines.append("|---|---|---|---|---|---|")
        for idx, act in enumerate(actions, 1):
            row = [
                str(idx),
                str(act.get("task", "")).replace("|", "\\|"),
                str(act.get("owner", "Unassigned")).replace("|", "\\|"),
                str(act.get("due_date", "TBD")).replace("|", "\\|"),
                str(act.get("priority", "Medium")).replace("|", "\\|"),
                str(act.get("notes", "")).replace("|", "\\|"),
            ]
            lines.append("| " + " | ".join(row) + " |")
    else:
        lines.append("- No action items assigned.")
    lines.append("")

    risks = mom_summary.get("risks_and_open_questions") or []
    lines.append("## 5. Risks & Open Questions")
    if risks:
        for r in risks:
            lines.append(f"- {r}")
    else:
        lines.append("- None noted.")
    lines.append("")

    next_steps = mom_summary.get("next_steps") or []
    if next_steps:
        lines.append("## 6. Next Steps & Follow-Up")
        for ns in next_steps:
            lines.append(f"- {ns}")
        lines.append("")

    lines.extend(["## 7. Detailed Discussion Log", ""])
    for idx, t in enumerate(topics, 1):
        frame = t.get("evidence_frame") or ""
        frame_note = f" | Slide/Screen: `{frame}`" if frame else ""
        lines.append(
            f"### {idx}. [{t.get('start_time', '?')} - {t.get('end_time', '?')}] {t.get('topic', 'Discussion')}{frame_note}"
        )
        for pt in t.get("discussion_points") or []:
            lines.append(f"- {pt}")
        if t.get("decisions"):
            lines.append("- **Decisions:** " + "; ".join(t["decisions"]))
        if t.get("open_questions"):
            lines.append("- **Open Questions:** " + "; ".join(t["open_questions"]))
        lines.append("")

    if visual_flags:
        lines.extend(["## 8. Visual Slide / Diagram Transitions", ""])
        for vf in visual_flags[:30]:
            lines.append(f"- `{vf['timestamp_str']}` — `{vf['image_file']}` (changed {vf['changed_ratio']*100:.1f}%)")
        lines.append("")

    return "\n".join(lines)


def render_html_mom(
    job_id: str,
    video_name: str,
    metadata: dict[str, str],
    duration_str: str,
    has_audio: bool,
    language: str,
    mom_summary: dict[str, Any],
    topics: list[dict[str, Any]],
    visual_flags: list[dict[str, Any]],
    transcript_segments: list[dict[str, Any]],
    warning_banner: str = "",
) -> str:
    esc = html.escape
    title = metadata.get("meeting_title") or Path(video_name).stem
    attendees = mom_summary.get("attendees_identified") or []

    def ul_items(items: list[str], empty_msg: str = "None noted.") -> str:
        if not items:
            return f"<p class='muted'>{esc(empty_msg)}</p>"
        return "<ul>" + "".join(f"<li>{esc(str(i))}</li>" for i in items) + "</ul>"

    attendee_pills = (
        "".join(f"<span class='pill'>{esc(a)}</span>" for a in attendees)
        if attendees
        else "<span class='muted'>Not specified</span>"
    )

    decisions = mom_summary.get("key_decisions") or []
    decisions_html = (
        "<ul>"
        + "".join(
            f"<li><strong>{esc(str(d.get('decision', '')))}</strong>"
            + (f" <span class='time-chip'>{esc(str(d.get('timestamp', '')))}</span>" if d.get("timestamp") else "")
            + (f"<div class='muted'>{esc(str(d.get('context', '')))}</div>" if d.get("context") else "")
            + "</li>"
            for d in decisions
        )
        + "</ul>"
        if decisions
        else "<p class='muted'>No formal decisions recorded.</p>"
    )

    actions = mom_summary.get("action_items") or []
    if actions:
        action_rows = "".join(
            f"""
            <tr>
              <td>{idx}</td>
              <td><strong>{esc(str(a.get('task', '')))}</strong>{f"<div class='muted'>{esc(str(a.get('notes', '')))}</div>" if a.get('notes') else ''}</td>
              <td><span class="pill">{esc(str(a.get('owner', 'Unassigned')))}</span></td>
              <td class="mono">{esc(str(a.get('due_date', 'TBD')))}</td>
              <td><span class="badge prio-{esc(str(a.get('priority', 'medium')).lower())}">{esc(str(a.get('priority', 'Medium')))}</span></td>
            </tr>
            """
            for idx, a in enumerate(actions, 1)
        )
        actions_html = f"""
        <table>
          <thead>
            <tr><th>#</th><th>Action Item</th><th>Owner</th><th>Due Date</th><th>Priority</th></tr>
          </thead>
          <tbody>{action_rows}</tbody>
        </table>
        """
    else:
        actions_html = "<p class='muted'>No action items assigned.</p>"

    topic_cards: list[str] = []
    for idx, t in enumerate(topics, 1):
        pts_html = ul_items(t.get("discussion_points") or [], "No notes.")
        t_decs = t.get("decisions") or []
        t_qs = t.get("open_questions") or []
        extra_bits: list[str] = []
        if t_decs:
            extra_bits.append(f"<p><strong>Decisions:</strong> {esc('; '.join(t_decs))}</p>")
        if t_qs:
            extra_bits.append(f"<p><strong>Open Questions:</strong> {esc('; '.join(t_qs))}</p>")

        frame = t.get("evidence_frame") or ""
        thumb_html = (
            f"<a href='/reports/{esc(job_id)}/frames/{esc(frame)}' target='_blank'>"
            f"<img class='thumb' src='/reports/{esc(job_id)}/frames/{esc(frame)}' loading='lazy' alt='{esc(frame)}'/>"
            f"</a>"
            if frame
            else ""
        )
        topic_cards.append(
            f"""
            <div class="event-card">
              <div class="event-head">
                <span class="badge">#{idx}</span>
                <span class="time">{esc(str(t.get('start_time', '?')))} &rarr; {esc(str(t.get('end_time', '?')))}</span>
                <span class="target">{esc(str(t.get('topic', 'Discussion')))}</span>
              </div>
              <div class="event-body">
                <div class="event-text">
                  {pts_html}
                  {''.join(extra_bits)}
                </div>
                {f"<div class='event-thumb'>{thumb_html}</div>" if thumb_html else ""}
              </div>
            </div>
            """
        )

    visual_html = ""
    if visual_flags:
        thumbs = "".join(
            f"""
            <a class="vf-item" href="/reports/{esc(job_id)}/frames/{esc(vf['image_file'])}" target="_blank">
              <img src="/reports/{esc(job_id)}/frames/{esc(vf['image_file'])}" loading="lazy"/>
              <span>{esc(vf['timestamp_str'])}</span>
            </a>
            """
            for vf in visual_flags[:30]
        )
        visual_html = f"""
        <section class="panel">
          <h2>Visual Slide / Screen Transitions</h2>
          <div class="vf-grid">{thumbs}</div>
        </section>
        """

    if transcript_segments:
        transcript_rows = "".join(
            "<div class='tr-line' data-text='{text_attr}'>"
            "<span class='mono time-chip'>{ts}</span>"
            "{spk_badge}"
            "{body}</div>".format(
                text_attr=esc((f"{seg.get('speaker', '')} {seg['text']}").lower()),
                ts=esc(seg["start_str"]),
                spk_badge=f"<span class='speaker-tag'>{esc(seg['speaker'])}</span> " if seg.get("speaker") else "",
                body=esc(seg["text"]),
            )
            for seg in transcript_segments
        )
    else:
        transcript_rows = "<p class='muted'>No speech transcript captured.</p>"

    banner_html = (
        f"<section class='panel warning-banner'><strong>Partial LLM Warning:</strong> {esc(warning_banner)}</section>"
        if warning_banner
        else ""
    )

    return f"""
    <div class="report-wrap">
      <div class="report-top">
        <div>
          <h1>{esc(title)}</h1>
          <p class="muted">
            Date: {esc(metadata.get('meeting_date') or 'Not specified')} &bull;
            Duration: {esc(duration_str or 'Unknown')} &bull;
            Source: <code>{esc(video_name)}</code> &bull;
            Audio: {'Transcribed (' + esc(language) + ')' if has_audio else 'Silent / Slide-only'}
          </p>
        </div>
        <div class="toolbar no-print">
          <button class="btn" type="button" onclick="copyMarkdown('{esc(job_id)}')">Copy Markdown</button>
          <a class="btn btn-ghost" href="/api/jobs/{esc(job_id)}/report.md">Download .md</a>
          <a class="btn btn-ghost" href="/api/jobs/{esc(job_id)}/report.json">Download .json</a>
          <a class="btn btn-ghost" href="/api/jobs/{esc(job_id)}/transcript.txt">Transcript .txt</a>
          <button class="btn btn-ghost" type="button" onclick="window.print()">Print / PDF</button>
        </div>
      </div>
      {banner_html}

      <section class="panel">
        <h2>Meeting Overview &amp; Attendees</h2>
        <p>{esc(mom_summary.get('meeting_overview', ''))}</p>
        <div style="margin: 12px 0;"><strong>Attendees:</strong> {attendee_pills}</div>
        <div class="summary-grid">
          <div><h3>Topics Covered</h3>{ul_items(mom_summary.get('agenda_coverage') or [], 'No agenda items recorded.')}</div>
          <div><h3>Risks &amp; Open Questions</h3>{ul_items(mom_summary.get('risks_and_open_questions') or [], 'None noted.')}</div>
          <div><h3>Next Steps</h3>{ul_items(mom_summary.get('next_steps') or [], 'None noted.')}</div>
        </div>
      </section>

      <section class="panel">
        <h2>Action Items ({len(actions)})</h2>
        {actions_html}
      </section>

      <section class="panel">
        <h2>Key Decisions ({len(decisions)})</h2>
        {decisions_html}
      </section>

      <section class="panel">
        <h2>Discussion Log by Topic</h2>
        {''.join(topic_cards) if topic_cards else "<p class='muted'>No topics extracted.</p>"}
      </section>

      {visual_html}

      <section class="panel no-print">
        <details>
          <summary style="cursor:pointer;font-weight:600;font-size:1.05rem;">Full Verbatim Transcript ({len(transcript_segments)} segments)</summary>
          <input type="text" id="trSearch" placeholder="Filter transcript keywords..." oninput="filterTranscript(this.value)" style="margin-top:12px;" />
          <div id="trBox" class="tr-box">{transcript_rows}</div>
        </details>
      </section>
    </div>
    <script>
    async function copyMarkdown(jobId) {{
      const res = await fetch('/api/jobs/' + encodeURIComponent(jobId) + '/report.md');
      if (!res.ok) return alert('Could not fetch Markdown');
      const txt = await res.text();
      await navigator.clipboard.writeText(txt);
      alert('Minutes of Meeting Markdown copied to clipboard!');
    }}
    function filterTranscript(q) {{
      const needle = (q || '').trim().toLowerCase();
      document.querySelectorAll('#trBox .tr-line').forEach(el => {{
        el.style.display = !needle || el.dataset.text.includes(needle) ? '' : 'none';
      }});
    }}
    </script>
    """


def run_summarization(
    work_dir: Path,
    report_dir: Path,
    job_id: str,
    video_name: str,
    ollama_url: str,
    model: str,
    num_ctx: int,
    cpu_threads: int,
    meeting_title: str = "",
    meeting_date: str = "",
    attendees: str = "",
    agenda: str = "",
) -> tuple[Path, Path]:
    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    transcript = json.loads((work_dir / "transcript.json").read_text(encoding="utf-8"))
    ocr = json.loads((work_dir / "ocr.json").read_text(encoding="utf-8"))

    metadata = {
        "meeting_title": meeting_title,
        "meeting_date": meeting_date,
        "attendees": attendees,
        "agenda": agenda,
    }

    entries = build_timeline_entries(transcript, ocr)
    chunks = chunk_timeline_entries(entries, max_chars=4800)

    all_topics: list[dict[str, Any]] = []
    mentioned_names: list[str] = []
    carryover = ""
    chunk_errors: list[str] = []
    for i, chunk in enumerate(chunks, 1):
        print(f"[summarize] Processing MoM chunk {i}/{len(chunks)}")
        res = summarize_chunk(chunk, carryover, metadata, ollama_url, model, num_ctx, cpu_threads)
        all_topics.extend(res.get("topics") or [])
        mentioned_names.extend(res.get("participants_mentioned") or [])
        carryover = res.get("chunk_carryover_summary") or carryover
        if res.get("chunk_error"):
            chunk_errors.append(str(res["chunk_error"]))

    if chunks and len(chunk_errors) == len(chunks):
        raise RuntimeError(
            f"Ollama MoM summarization failed for all {len(chunks)} chunk(s): {chunk_errors[0]}"
        )

    warning_banner = ""
    if chunk_errors:
        warning_banner = (
            f"{len(chunk_errors)} of {len(chunks)} timeline chunk(s) failed LLM extraction "
            "and fell back to raw excerpts."
        )

    mom_summary = generate_mom_summary(
        all_topics,
        mentioned_names,
        metadata,
        ollama_url,
        model,
        num_ctx,
        cpu_threads,
    )
    visual_flags = [f for f in ocr.get("frames", []) if f.get("visual_change_no_text")]
    duration_str = manifest.get("duration_str", "")
    has_audio = bool(manifest.get("has_audio"))
    language = str(transcript.get("language") or "unknown")
    transcript_segments = transcript.get("segments") or []

    report_dir.mkdir(parents=True, exist_ok=True)
    md_text = render_markdown_mom(
        video_name=video_name,
        metadata=metadata,
        duration_str=duration_str,
        has_audio=has_audio,
        language=language,
        mom_summary=mom_summary,
        topics=all_topics,
        visual_flags=visual_flags,
        warning_banner=warning_banner,
    )
    html_text = render_html_mom(
        job_id=job_id,
        video_name=video_name,
        metadata=metadata,
        duration_str=duration_str,
        has_audio=has_audio,
        language=language,
        mom_summary=mom_summary,
        topics=all_topics,
        visual_flags=visual_flags,
        transcript_segments=transcript_segments,
        warning_banner=warning_banner,
    )

    md_path = report_dir / "mom.md"
    html_path = report_dir / "mom.html"
    json_path = report_dir / "mom.json"
    md_path.write_text(md_text, encoding="utf-8")
    html_path.write_text(html_text, encoding="utf-8")
    json_path.write_text(
        json.dumps(
            {
                "metadata": metadata,
                "duration_str": duration_str,
                "language": language,
                "mom_summary": mom_summary,
                "topics": all_topics,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (report_dir / "summary_status.json").write_text(
        json.dumps(
            {
                "total_chunks": len(chunks),
                "failed_chunks": len(chunk_errors),
                "errors": chunk_errors,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[summarize] Generated MoM with {len(all_topics)} topics, {len(mom_summary.get('action_items', []))} action items")
    return md_path, html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize meeting timeline via Ollama into MoM reports.")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--video-name", required=True)
    parser.add_argument("--ollama-url", default="http://ollama:11434")
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--meeting-title", default="")
    parser.add_argument("--meeting-date", default="")
    parser.add_argument("--attendees", default="")
    parser.add_argument("--agenda", default="")
    args = parser.parse_args()

    run_summarization(
        work_dir=args.work_dir,
        report_dir=args.report_dir,
        job_id=args.job_id,
        video_name=args.video_name,
        ollama_url=args.ollama_url,
        model=args.model,
        num_ctx=args.num_ctx,
        cpu_threads=args.cpu_threads,
        meeting_title=args.meeting_title,
        meeting_date=args.meeting_date,
        attendees=args.attendees,
        agenda=args.agenda,
    )


if __name__ == "__main__":
    main()

# Meeting MoM Analyzer (Local Video -> Minutes of Meeting)

Generate structured **Minutes of Meeting (MoM)** from uploaded meeting recordings (`.mp4`, `.mkv`, `.webm`, `.mov`, `.avi`, plus audio `.mp3`, `.wav`, `.m4a`)—100% locally on CPU-only hardware, specifically tuned for **4 CPU / 8 GB RAM** on CentOS 9 / Linux.

Runs on **port `8081`** by default (with isolated container names `mom-analyzer-*`, cookie `mom_session`, and dedicated Docker volumes) so it can run side-by-side with `session-analyzer` (`8080`) on the same server.

## Features
- **100% Local & Private:** Uses `ffmpeg` (audio dynamic-range normalization) + `faster-whisper` (`base` INT8 + VAD) + `sherpa-onnx` (lightweight speaker diarization) + `RapidOCR` (slide/screen text extraction) + `Ollama qwen3:4b` inside Docker.
- **Lightweight Speaker Diarization (`sherpa-onnx`):** Labels transcript turns (`Speaker 1`, `Speaker 2`, ...) using ONNX Runtime (~45 MB models, no PyTorch required), conservatively maps self-introductions (e.g., *"Hi, this is Zul"*) against supplied attendees, and passes speaker tags to the MoM summarizer for accurate action-item attribution.
- **Meeting Metadata Hints:** Optional Meeting Title, Date, Attendees, Agenda, Spoken Language, and Expected Speakers feed directly into Whisper's `initial_prompt`, diarization clustering, and MoM synthesis.
- **Structured MoM Outputs:**
  - Meeting Overview & Identified Attendees
  - Key Decisions (with timestamps & context)
  - Action Items Table (Task, Owner, Due Date, Priority, Notes)
  - Risks & Open Questions, Next Steps
  - Topic-by-Topic Discussion Log with slide/screen thumbnails
  - Searchable, speaker-labeled Verbatim Transcript + Copy Markdown / Download `.md`, `.json`, `.txt` / Print-to-PDF.
- **Memory-Safe for 4 CPU / 8 GB RAM:** Runs each stage sequentially in isolated subprocesses (`extract -> transcribe -> diarize -> ocr -> summarize`) so each model is freed before the next loads, and unloads Ollama (`keep_alive: 0`) on completion.

## Hardware Budget (4 CPU / 8 GB RAM)
All defaults are sized to stay safely inside **8 GB RAM / 4 CPU** without OOM kills:
- `CPU_THREADS=4` (bounds Whisper, ONNX Runtime, OpenBLAS, and Ollama threads)
- `WHISPER_MODEL=base` (INT8 CPU quantization, ~300–500 MB RAM)
- `ENABLE_DIARIZATION=true` (`sherpa-onnx` Pyannote segmentation + NeMo TitaNet-Small ONNX, ~250–450 MB RAM; no PyTorch)
- `OLLAMA_MODEL=qwen3:4b` with `OLLAMA_NUM_CTX=4096` (~3.2–3.8 GB RAM while summarizing, unloaded right after)

## Quick Deploy on CentOS 9 / Linux

```bash
cd mom-analyzer
chmod +x setup.sh
./setup.sh
```

`setup.sh` automatically checks Docker, prepares `./data` SELinux labels, generates `.env` credentials (`APP_PORT=8081`), starts the containers, pulls `qwen3:4b`, and pre-caches the `sherpa-onnx` diarization models.

## Large Recordings (1–4 Hours)
Upload through the Web GUI or copy via SCP into `data/inbox/` and click **Generate MoM from Inbox**:

```bash
scp meeting.mp4 user@your-linux-server:~/mom-analyzer/data/inbox/
```

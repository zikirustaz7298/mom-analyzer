"""FastAPI Web GUI and API for Meeting MoM Analyzer."""

from __future__ import annotations

import re
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app.auth import SESSION_COOKIE_NAME, create_session_token, is_authenticated, verify_credentials
from app.config import Settings, ensure_data_dirs, load_settings
from app.db import create_job, delete_job, get_job, init_db, list_jobs
from app.worker import JobWorker

ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v", ".mp3", ".wav", ".m4a"}
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def sanitize_filename(name: str) -> str:
    base = Path(name).name
    cleaned = SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or "meeting.mp4"


def create_app(custom_settings: Settings | None = None, start_worker: bool = True) -> FastAPI:
    settings = custom_settings or load_settings()
    ensure_data_dirs(settings)
    uploads_dir = settings.data_dir / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    init_db(settings.db_path)

    worker = JobWorker(settings)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if start_worker:
            worker.start()
        try:
            yield
        finally:
            if start_worker:
                worker.stop()

    app = FastAPI(title="Meeting MoM Analyzer", lifespan=lifespan)

    def require_page_auth(request: Request) -> RedirectResponse | None:
        if not is_authenticated(request, settings.session_secret, settings.admin_user):
            return RedirectResponse(url="/login", status_code=303)
        return None

    def require_api_auth(request: Request) -> None:
        if not is_authenticated(request, settings.session_secret, settings.admin_user):
            raise HTTPException(status_code=401, detail="Authentication required")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        if is_authenticated(request, settings.session_secret, settings.admin_user):
            return RedirectResponse(url="/", status_code=303)
        return templates.TemplateResponse(request, "login.html", {"error": None})

    @app.post("/login")
    def login_submit(request: Request, username: str = Form(...), password: str = Form(...)):
        if not verify_credentials(username, password, settings.admin_user, settings.admin_password):
            return templates.TemplateResponse(
                request,
                "login.html",
                {"error": "Invalid username or password."},
                status_code=401,
            )
        token = create_session_token(settings.admin_user, settings.session_secret)
        resp = RedirectResponse(url="/", status_code=303)
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24 * 7,
        )
        return resp

    @app.post("/logout")
    def logout():
        resp = RedirectResponse(url="/login", status_code=303)
        resp.delete_cookie(SESSION_COOKIE_NAME)
        return resp

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        redir = require_page_auth(request)
        if redir:
            return redir
        inbox_files = sorted(
            f.name
            for f in settings.inbox_dir.iterdir()
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS
        )
        jobs = list_jobs(settings.db_path)
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "user": settings.admin_user,
                "inbox_files": inbox_files,
                "jobs": jobs,
                "ollama_model": settings.ollama_model,
                "whisper_model": settings.whisper_model,
                "diarization_enabled": settings.enable_diarization,
                "app_port": settings.app_port,
            },
        )

    @app.get("/api/jobs")
    def api_list_jobs(request: Request):
        require_api_auth(request)
        return JSONResponse({"jobs": list_jobs(settings.db_path)})

    @app.get("/api/inbox")
    def api_list_inbox(request: Request):
        require_api_auth(request)
        files = []
        for f in sorted(settings.inbox_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED_EXTENSIONS:
                files.append({"name": f.name, "size_mb": round(f.stat().st_size / (1024 * 1024), 1)})
        return JSONResponse({"files": files})

    @app.post("/api/upload")
    async def api_upload_video(
        request: Request,
        file: UploadFile = File(...),
        meeting_title: str = Form(""),
        meeting_date: str = Form(""),
        attendees: str = Form(""),
        agenda: str = Form(""),
        language: str = Form("auto"),
        expected_speakers: int = Form(0),
    ):
        require_api_auth(request)
        safe_name = sanitize_filename(file.filename or "meeting.mp4")
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

        job_id = uuid.uuid4().hex[:12]
        dest = uploads_dir / f"{job_id}_{safe_name}"
        max_bytes = settings.max_upload_mb * 1024 * 1024
        written = 0

        try:
            with dest.open("wb") as out:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise HTTPException(status_code=413, detail="Upload exceeds MAX_UPLOAD_MB limit")
                    out.write(chunk)
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        create_job(
            settings.db_path,
            job_id,
            safe_name,
            str(dest),
            meeting_title=meeting_title,
            meeting_date=meeting_date,
            attendees=attendees,
            agenda=agenda,
            language=language,
            expected_speakers=expected_speakers,
        )
        return JSONResponse({"job_id": job_id, "filename": safe_name})

    @app.post("/api/jobs/from-inbox")
    def api_from_inbox(
        request: Request,
        filename: str = Form(...),
        meeting_title: str = Form(""),
        meeting_date: str = Form(""),
        attendees: str = Form(""),
        agenda: str = Form(""),
        language: str = Form("auto"),
        expected_speakers: int = Form(0),
    ):
        require_api_auth(request)
        safe_name = Path(filename).name
        candidate = (settings.inbox_dir / safe_name).resolve()
        if not candidate.is_file() or candidate.parent != settings.inbox_dir.resolve():
            raise HTTPException(status_code=404, detail="File not found in inbox")
        if candidate.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported video extension")

        job_id = uuid.uuid4().hex[:12]
        create_job(
            settings.db_path,
            job_id,
            safe_name,
            str(candidate),
            meeting_title=meeting_title,
            meeting_date=meeting_date,
            attendees=attendees,
            agenda=agenda,
            language=language,
            expected_speakers=expected_speakers,
        )
        return JSONResponse({"job_id": job_id, "filename": safe_name})

    @app.delete("/api/jobs/{job_id}")
    def api_delete_job(request: Request, job_id: str):
        require_api_auth(request)
        job = get_job(settings.db_path, job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] == "running":
            raise HTTPException(status_code=409, detail="Cannot delete a running job")

        video_path = Path(job["video_path"])
        if video_path.parent == uploads_dir and video_path.exists():
            video_path.unlink(missing_ok=True)
        shutil.rmtree(settings.reports_dir / job_id, ignore_errors=True)
        shutil.rmtree(settings.work_dir / job_id, ignore_errors=True)
        delete_job(settings.db_path, job_id)
        return JSONResponse({"deleted": job_id})

    @app.get("/reports/{job_id}", response_class=HTMLResponse)
    def view_report(request: Request, job_id: str):
        redir = require_page_auth(request)
        if redir:
            return redir
        job = get_job(settings.db_path, job_id)
        if not job or job["status"] != "done" or not job.get("report_html_path"):
            raise HTTPException(status_code=404, detail="MoM report not ready")
        html_path = Path(job["report_html_path"])
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="MoM HTML missing")
        return templates.TemplateResponse(
            request,
            "report.html",
            {"job": job, "report_body": html_path.read_text(encoding="utf-8")},
        )

    @app.get("/api/jobs/{job_id}/report.md")
    def download_markdown(request: Request, job_id: str):
        require_api_auth(request)
        job = get_job(settings.db_path, job_id)
        if not job or not job.get("report_md_path"):
            raise HTTPException(status_code=404, detail="Markdown MoM not found")
        md_path = Path(job["report_md_path"])
        if not md_path.is_file():
            raise HTTPException(status_code=404, detail="Markdown file missing")
        return FileResponse(path=md_path, filename=f"{Path(job['filename']).stem}_MoM.md", media_type="text/markdown")

    @app.get("/api/jobs/{job_id}/report.json")
    def download_json(request: Request, job_id: str):
        require_api_auth(request)
        job = get_job(settings.db_path, job_id)
        if not job or not job.get("report_json_path"):
            raise HTTPException(status_code=404, detail="JSON MoM not found")
        json_path = Path(job["report_json_path"])
        if not json_path.is_file():
            raise HTTPException(status_code=404, detail="JSON file missing")
        return FileResponse(path=json_path, filename=f"{Path(job['filename']).stem}_MoM.json", media_type="application/json")

    @app.get("/api/jobs/{job_id}/transcript.txt")
    def download_transcript(request: Request, job_id: str):
        require_api_auth(request)
        job = get_job(settings.db_path, job_id)
        if not job or not job.get("transcript_txt_path"):
            raise HTTPException(status_code=404, detail="Transcript not found")
        txt_path = Path(job["transcript_txt_path"])
        if not txt_path.is_file():
            raise HTTPException(status_code=404, detail="Transcript file missing")
        return FileResponse(path=txt_path, filename=f"{Path(job['filename']).stem}_transcript.txt", media_type="text/plain")

    @app.get("/reports/{job_id}/frames/{frame_name}")
    def serve_frame(request: Request, job_id: str, frame_name: str):
        require_api_auth(request)
        safe_frame = Path(frame_name).name
        frames_dir = (settings.reports_dir / job_id / "frames").resolve()
        frame_path = (frames_dir / safe_frame).resolve()
        if frame_path.parent != frames_dir or not frame_path.is_file():
            raise HTTPException(status_code=404, detail="Frame not found")
        return FileResponse(path=frame_path, media_type="image/png")

    return app

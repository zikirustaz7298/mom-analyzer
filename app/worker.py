"""Single-threaded background worker that processes queued MoM jobs sequentially."""

from __future__ import annotations

import threading

from app.config import Settings
from app.db import claim_next_queued_job
from app.pipeline.run_job import execute_job_pipeline


class JobWorker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run_loop, name="mom-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            job = claim_next_queued_job(self.settings.db_path)
            if job:
                execute_job_pipeline(self.settings, job)
            else:
                self._stop_event.wait(2.0)

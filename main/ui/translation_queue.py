"""
Translation queue for the Gradio UI.

Jobs (a raw-manga folder plus the pages to translate) run one at a time, in
the order they were added, on a single background worker thread. The next job
starts as soon as the previous one finishes.

The queue lives in memory: it is shared by every browser session of this
process and is lost when the process restarts. Raw pages are already in the
bucket, so a lost job is re-added from the Translate tab.
"""

from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from ..config import settings
from .pipeline_runner import TranslationResult, run_translation_pipeline

logger = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, FAILED, STOPPED = "queued", "running", "done", "failed", "stopped"
ACTIVE = {QUEUED, RUNNING}
# Finished jobs kept in the list (with their logs); older ones are dropped.
_MAX_FINISHED_JOBS = 50


@dataclass
class QueueJob:
    id: str
    folder_name: str
    pages: list[str]
    added_at: datetime
    status: str = QUEUED
    started_at: datetime | None = None
    finished_at: datetime | None = None
    done_pages: int = 0  # translated or failed so far
    succeeded: int = 0
    failed_images: list[str] = field(default_factory=list)
    # True once the run uploaded a CBZ to translated-manga/<folder>/.
    has_archive: bool = False
    log_lines: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.pages)

    @property
    def log_text(self) -> str:
        return "\n".join(self.log_lines)


class TranslationQueue:
    """Thread-safe FIFO of translation jobs with one worker thread."""

    def __init__(self) -> None:
        self._jobs: list[QueueJob] = []
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_requested: set[str] = set()
        self._worker: threading.Thread | None = None
        # Bumped on every change, so the UI can skip re-rendering when nothing moved.
        self.version = 0

    # ── Reading ────────────────────────────────────────

    def snapshot(self) -> list[QueueJob]:
        """Copies of every job, in the order they were added."""
        with self._lock:
            return [
                replace(job, pages=list(job.pages), failed_images=list(job.failed_images),
                        log_lines=list(job.log_lines))  # fmt: skip
                for job in self._jobs
            ]

    def has_active(self) -> bool:
        with self._lock:
            return any(job.status in ACTIVE for job in self._jobs)

    def is_folder_active(self, folder_name: str) -> bool:
        with self._lock:
            return any(
                job.folder_name == folder_name and job.status in ACTIVE for job in self._jobs
            )

    # ── Changing ───────────────────────────────────────

    def enqueue(self, folder_name: str, pages: list[str]) -> QueueJob:
        """Add a job. Raises ValueError if the folder is already queued or running."""
        if not pages:
            raise ValueError(f'"{folder_name}" has no pages to translate.')
        with self._lock:
            if any(j.folder_name == folder_name and j.status in ACTIVE for j in self._jobs):
                raise ValueError(f'"{folder_name}" is already in the queue.')
            job = QueueJob(
                id=uuid.uuid4().hex[:12],
                folder_name=folder_name,
                pages=list(pages),
                added_at=datetime.now(timezone.utc),
            )
            job.log_lines.append(f"⏳ Queued {job.total} page(s) from '{folder_name}'.")
            self._jobs.append(job)
            self._changed()
        self._ensure_worker()
        self._wakeup.set()
        logger.info("Queued %s (%d pages)", folder_name, job.total)
        return job

    def remove(self, job_id: str) -> None:
        """Drop a job that has not started yet, or a finished one."""
        with self._lock:
            job = self._find(job_id)
            if job is None:
                return
            if job.status == RUNNING:
                raise ValueError("This job is running. Stop it first.")
            self._jobs.remove(job)
            self._changed()

    def stop(self, job_id: str) -> None:
        """Ask a running job to stop after the pages it is working on."""
        with self._lock:
            job = self._find(job_id)
            if job is None or job.status != RUNNING:
                return
            self._stop_requested.add(job_id)
            job.log_lines.append("⏹ Stopping after the pages in progress…")
            self._changed()

    def clear_finished(self) -> None:
        with self._lock:
            self._jobs = [job for job in self._jobs if job.status in ACTIVE]
            self._changed()

    # ── Worker ─────────────────────────────────────────

    def _find(self, job_id: str) -> QueueJob | None:
        return next((job for job in self._jobs if job.id == job_id), None)

    def _changed(self) -> None:
        """Call with the lock held."""
        self.version += 1

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._loop, name="translation-queue", daemon=True
            )
            self._worker.start()

    def _next_job(self) -> QueueJob | None:
        with self._lock:
            job = next((j for j in self._jobs if j.status == QUEUED), None)
            if job is not None:
                job.status = RUNNING
                job.started_at = datetime.now(timezone.utc)
                job.log_lines.append(
                    f"🚀 Starting translation for {job.total} image(s) from '{job.folder_name}'...\n"
                )
                self._changed()
            return job

    def _loop(self) -> None:
        while True:
            job = self._next_job()
            if job is None:
                self._wakeup.wait()
                self._wakeup.clear()
                continue
            try:
                self._run(job)
            except Exception:  # never let one job kill the worker
                logger.exception("Queue job %s crashed", job.folder_name)

    def _log(self, job: QueueJob, line: str) -> None:
        with self._lock:
            job.log_lines.append(line)
            self._changed()

    def _set_progress(self, job: QueueJob, done_pages: int) -> None:
        with self._lock:
            job.done_pages = done_pages
            self._changed()

    def _run(self, job: QueueJob) -> None:
        result: TranslationResult | None = None
        status = FAILED
        try:
            for update in run_translation_pipeline(
                folder_name=job.folder_name,
                selected_images=job.pages,
                output_dir=settings.output_dir,
                config=settings,
                should_stop=lambda: job.id in self._stop_requested,
                on_progress=lambda done: self._set_progress(job, done),
            ):
                if isinstance(update, TranslationResult):
                    result = update
                    break
                self._log(job, update)

            result = result or TranslationResult(total=job.total)
            if result.error_message:
                self._log(job, f"❌ {result.error_message}")
            self._log(
                job,
                f"\n{'═' * 40}\n"
                f"🏁 Pipeline {'stopped' if result.stopped else 'complete'}: "
                f"{result.succeeded}/{result.total} images translated\n"
                f"{'═' * 40}",
            )
            if result.stopped:
                status = STOPPED
            elif result.succeeded:
                status = DONE
        except Exception as e:
            logger.exception("Translation job %s crashed", job.folder_name)
            self._log(job, f"\n❌ Pipeline crashed: {e}")
        finally:
            with self._lock:
                self._stop_requested.discard(job.id)
                job.status = status
                job.finished_at = datetime.now(timezone.utc)
                if result is not None:
                    job.succeeded = result.succeeded
                    job.failed_images = list(result.failed_images)
                    job.has_archive = bool(result.download_url)
                self._trim_finished()
                self._changed()

    def _trim_finished(self) -> None:
        """Call with the lock held."""
        finished = [job for job in self._jobs if job.status not in ACTIVE]
        for job in finished[: max(0, len(finished) - _MAX_FINISHED_JOBS)]:
            self._jobs.remove(job)


def _create_queue():
    if settings.translation_backend == "colab":
        from ..colab.queue import GCSTranslationQueue

        logger.info("Using GCS-backed translation queue (TRANSLATION_BACKEND=colab).")
        return GCSTranslationQueue(start_dispatcher=True)
    return TranslationQueue()


translation_queue = _create_queue()

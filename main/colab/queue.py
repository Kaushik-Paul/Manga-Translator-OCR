"""
GCS-backed translation queue used when `TRANSLATION_BACKEND=colab`.

Implements the exact same UI-facing interface as `TranslationQueue`
(`snapshot`, `has_active`, `is_folder_active`, `enqueue`, `remove`, `stop`,
`clear_finished`) so `gradio_app.py` needs no backend-specific branching.

Storage layout in GCS (isolated under `colab-queue/`):
- `colab-queue/jobs/<job_id>.json`: one JSON object per job (no cross-job races).
- `colab-queue/pending/<job_id>`: empty marker for queued jobs so the local
  watcher can check for work with a single `max_results=1` prefix listing.
- `colab-queue/stops/<job_id>`: empty marker created by `stop()` and read by
  the Colab worker without racing against job status writes.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from ..gcp_storage import get_bucket, get_gcs_client

logger = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, FAILED, STOPPED = "queued", "running", "done", "failed", "stopped"
ACTIVE = {QUEUED, RUNNING}


@dataclass
class QueueJob:
    """Mirror of `main.ui.translation_queue.QueueJob` without importing Gradio UI."""

    id: str
    folder_name: str
    pages: list[str]
    added_at: datetime
    status: str = QUEUED
    started_at: datetime | None = None
    finished_at: datetime | None = None
    done_pages: int = 0
    succeeded: int = 0
    failed_images: list[str] = field(default_factory=list)
    has_archive: bool = False
    log_lines: list[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.pages)

    @property
    def log_text(self) -> str:
        return "\n".join(self.log_lines)

_QUEUE_PREFIX = "colab-queue"
_JOBS_PREFIX = f"{_QUEUE_PREFIX}/jobs/"
_PENDING_PREFIX = f"{_QUEUE_PREFIX}/pending/"
_STOPS_PREFIX = f"{_QUEUE_PREFIX}/stops/"
_MAX_FINISHED_JOBS = 50
_SNAPSHOT_CACHE_TTL_SECONDS = 3.0
_STALE_RUNNING_SECONDS = 10 * 60


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _parse_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _job_to_dict(job: QueueJob, heartbeat_at: datetime | None = None) -> dict:
    return {
        "id": job.id,
        "folder_name": job.folder_name,
        "pages": list(job.pages),
        "added_at": _iso(job.added_at),
        "status": job.status,
        "started_at": _iso(job.started_at),
        "finished_at": _iso(job.finished_at),
        "done_pages": job.done_pages,
        "succeeded": job.succeeded,
        "failed_images": list(job.failed_images),
        "has_archive": job.has_archive,
        "log_lines": list(job.log_lines),
        "heartbeat_at": _iso(heartbeat_at),
    }


def _dict_to_job(data: dict) -> tuple[QueueJob, datetime | None]:
    job = QueueJob(
        id=str(data["id"]),
        folder_name=str(data["folder_name"]),
        pages=[str(p) for p in data.get("pages", [])],
        added_at=_parse_dt(data.get("added_at")) or datetime.now(timezone.utc),
        status=str(data.get("status", QUEUED)),
        started_at=_parse_dt(data.get("started_at")),
        finished_at=_parse_dt(data.get("finished_at")),
        done_pages=int(data.get("done_pages", 0)),
        succeeded=int(data.get("succeeded", 0)),
        failed_images=[str(x) for x in data.get("failed_images", [])],
        has_archive=bool(data.get("has_archive", False)),
        log_lines=[str(x) for x in data.get("log_lines", [])],
    )
    return job, _parse_dt(data.get("heartbeat_at"))


class GCSTranslationQueue:
    """Drop-in GCS-backed queue for Colab GPU workers."""

    def __init__(self, start_dispatcher: bool = False) -> None:
        self._lock = threading.Lock()
        self._cache: list[QueueJob] = []
        self._cache_at: float = 0.0
        self.version = 0
        self._dispatcher = None
        if start_dispatcher:
            from .pool import has_colab_oauth_token

            if has_colab_oauth_token():
                from .space_dispatcher import SpaceColabDispatcher

                self._dispatcher = SpaceColabDispatcher(self)
                self._dispatcher.ensure_started()

    # ── Helpers ────────────────────────────────────────

    def _job_blob_name(self, job_id: str) -> str:
        return f"{_JOBS_PREFIX}{job_id}.json"

    def _pending_blob_name(self, job_id: str) -> str:
        return f"{_PENDING_PREFIX}{job_id}"

    def _stop_blob_name(self, job_id: str) -> str:
        return f"{_STOPS_PREFIX}{job_id}"

    def _invalidate(self) -> None:
        with self._lock:
            self._cache_at = 0.0
            self.version += 1

    def _load_all_with_heartbeats(self) -> list[tuple[QueueJob, datetime | None]]:
        client = get_gcs_client()
        bucket = get_bucket()
        blobs = [
            b
            for b in client.list_blobs(bucket, prefix=_JOBS_PREFIX)
            if b.name.endswith(".json")
        ]
        if not blobs:
            return []

        def _read_one(blob) -> tuple[QueueJob, datetime | None] | None:
            try:
                raw = blob.download_as_text(encoding="utf-8")
                return _dict_to_job(json.loads(raw))
            except Exception as e:
                logger.warning("Skipping unreadable queue job %s: %s", blob.name, e)
                return None

        if len(blobs) == 1:
            loaded = [_read_one(blobs[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(8, len(blobs))) as pool:
                loaded = list(pool.map(_read_one, blobs))

        items = [item for item in loaded if item is not None]
        items.sort(key=lambda item: item[0].added_at)
        return items

    def _write_job(self, job: QueueJob, heartbeat_at: datetime | None = None) -> None:
        bucket = get_bucket()
        payload = json.dumps(_job_to_dict(job, heartbeat_at=heartbeat_at), ensure_ascii=False)
        bucket.blob(self._job_blob_name(job.id)).upload_from_string(
            payload, content_type="application/json"
        )

    def _delete_blob_quiet(self, blob_name: str) -> None:
        try:
            get_bucket().blob(blob_name).delete()
        except Exception:
            pass

    def _fetch_jobs(self, force: bool = False) -> list[QueueJob]:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._cache_at) < _SNAPSHOT_CACHE_TTL_SECONDS:
                return [
                    replace(
                        job,
                        pages=list(job.pages),
                        failed_images=list(job.failed_images),
                        log_lines=list(job.log_lines),
                    )
                    for job in self._cache
                ]
        items = self._load_all_with_heartbeats()
        jobs = [job for job, _ in items]
        with self._lock:
            self._cache = jobs
            self._cache_at = time.monotonic()
            return [
                replace(
                    job,
                    pages=list(job.pages),
                    failed_images=list(job.failed_images),
                    log_lines=list(job.log_lines),
                )
                for job in self._cache
            ]

    # ── UI-facing interface (matches TranslationQueue) ──

    def snapshot(self) -> list[QueueJob]:
        try:
            return self._fetch_jobs(force=False)
        except Exception as e:
            logger.error("Failed to load GCS queue snapshot: %s", e)
            with self._lock:
                return [
                    replace(
                        job,
                        pages=list(job.pages),
                        failed_images=list(job.failed_images),
                        log_lines=list(job.log_lines),
                    )
                    for job in self._cache
                ]

    def has_active(self) -> bool:
        return any(job.status in ACTIVE for job in self.snapshot())

    def is_folder_active(self, folder_name: str) -> bool:
        return any(
            job.folder_name == folder_name and job.status in ACTIVE
            for job in self.snapshot()
        )

    def enqueue(self, folder_name: str, pages: list[str]) -> QueueJob:
        if not pages:
            raise ValueError(f'"{folder_name}" has no pages to translate.')
        jobs = self._fetch_jobs(force=True)
        if any(j.folder_name == folder_name and j.status in ACTIVE for j in jobs):
            raise ValueError(f'"{folder_name}" is already in the queue.')

        job = QueueJob(
            id=uuid.uuid4().hex[:12],
            folder_name=folder_name,
            pages=list(pages),
            added_at=datetime.now(timezone.utc),
        )
        job.log_lines.append(
            f"⏳ Queued {job.total} page(s) from '{folder_name}' for Colab GPU worker."
        )
        self._write_job(job)
        get_bucket().blob(self._pending_blob_name(job.id)).upload_from_string(
            "", content_type="text/plain"
        )
        self._invalidate()
        logger.info("Queued %s (%d pages) in GCS for Colab", folder_name, job.total)
        if self._dispatcher is not None:
            self._dispatcher.notify()
        return job

    def remove(self, job_id: str) -> None:
        jobs = self._fetch_jobs(force=True)
        job = next((j for j in jobs if j.id == job_id), None)
        if job is None:
            return
        if job.status == RUNNING:
            raise ValueError("This job is running. Stop it first.")
        self._delete_blob_quiet(self._job_blob_name(job_id))
        self._delete_blob_quiet(self._pending_blob_name(job_id))
        self._delete_blob_quiet(self._stop_blob_name(job_id))
        self._invalidate()

    def stop(self, job_id: str) -> None:
        jobs = self._fetch_jobs(force=True)
        job = next((j for j in jobs if j.id == job_id), None)
        if job is None or job.status != RUNNING:
            return
        get_bucket().blob(self._stop_blob_name(job_id)).upload_from_string(
            "stop", content_type="text/plain"
        )
        self._invalidate()

    def dispatcher_pause_info(self) -> dict[str, str] | None:
        """Return pause metadata if the autonomous Space Colab dispatcher is paused."""
        if self._dispatcher is None:
            return None
        return self._dispatcher.pause_info

    def resume_dispatcher(self) -> None:
        """Unpause and wake the autonomous Space Colab dispatcher."""
        if self._dispatcher is not None:
            self._dispatcher.resume()

    def clear_finished(self) -> None:
        jobs = self._fetch_jobs(force=True)
        for job in jobs:
            if job.status not in ACTIVE:
                self._delete_blob_quiet(self._job_blob_name(job.id))
                self._delete_blob_quiet(self._pending_blob_name(job.id))
                self._delete_blob_quiet(self._stop_blob_name(job.id))
        self._invalidate()

    # ── Worker & watcher methods ───────────────────────

    def has_pending(self) -> bool:
        """Cheap single-call check used by the local Colab watcher."""
        client = get_gcs_client()
        bucket = get_bucket()
        return any(True for _ in client.list_blobs(bucket, prefix=_PENDING_PREFIX, max_results=1))

    def requeue_stale_jobs(self, stale_after_seconds: int = _STALE_RUNNING_SECONDS) -> int:
        """Re-queue any `running` job whose Colab worker stopped heartbeating."""
        now = datetime.now(timezone.utc)
        requeued = 0
        bucket = get_bucket()
        for job, heartbeat_at in self._load_all_with_heartbeats():
            if job.status != RUNNING:
                continue
            last_seen = heartbeat_at or job.started_at or job.added_at
            if (now - last_seen).total_seconds() < stale_after_seconds:
                continue
            job.status = QUEUED
            job.started_at = None
            job.done_pages = 0
            job.log_lines.append(
                "⚠️ Previous Colab session disconnected; re-queued automatically."
            )
            self._write_job(job, heartbeat_at=None)
            bucket.blob(self._pending_blob_name(job.id)).upload_from_string(
                "", content_type="text/plain"
            )
            requeued += 1
        if requeued:
            self._invalidate()
        return requeued

    def claim_next_job(self) -> QueueJob | None:
        """Atomically pick the oldest QUEUED job, mark it RUNNING, and claim its pending marker."""
        from google.api_core.exceptions import NotFound

        bucket = get_bucket()
        items = self._load_all_with_heartbeats()
        for job, _ in items:
            if job.status != QUEUED:
                continue
            # Atomic claim: deleting pending/<id> succeeds for only one worker/Space.
            try:
                bucket.blob(self._pending_blob_name(job.id)).delete()
            except NotFound:
                continue
            now = datetime.now(timezone.utc)
            job.status = RUNNING
            job.started_at = now
            job.done_pages = 0
            job.log_lines.append(
                f"🚀 Colab GPU worker starting {job.total} image(s) from '{job.folder_name}'...\n"
            )
            self._write_job(job, heartbeat_at=now)
            self._delete_blob_quiet(self._stop_blob_name(job.id))
            self._invalidate()
            return job
        return None

    def update_job(self, job: QueueJob) -> None:
        """Persist updated logs/progress and refresh the worker heartbeat."""
        self._write_job(job, heartbeat_at=datetime.now(timezone.utc))

    def is_stop_requested(self, job_id: str) -> bool:
        try:
            return get_bucket().blob(self._stop_blob_name(job_id)).exists()
        except Exception:
            return False

    def finish_job(
        self,
        job: QueueJob,
        status: str,
        succeeded: int = 0,
        failed_images: list[str] | None = None,
        has_archive: bool = False,
    ) -> None:
        if status not in {DONE, FAILED, STOPPED}:
            status = FAILED
        now = datetime.now(timezone.utc)
        job.status = status
        job.finished_at = now
        job.succeeded = succeeded
        job.failed_images = list(failed_images or [])
        job.has_archive = has_archive
        self._write_job(job, heartbeat_at=now)
        self._delete_blob_quiet(self._pending_blob_name(job.id))
        self._delete_blob_quiet(self._stop_blob_name(job.id))
        self._trim_finished()
        self._invalidate()

    def _trim_finished(self) -> None:
        items = self._load_all_with_heartbeats()
        finished = [job for job, _ in items if job.status not in ACTIVE]
        for job in finished[: max(0, len(finished) - _MAX_FINISHED_JOBS)]:
            self._delete_blob_quiet(self._job_blob_name(job.id))

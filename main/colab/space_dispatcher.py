"""
Autonomous Space-side Colab dispatcher (v2 — HF Space-to-Space contract).

Active only when `TRANSLATION_BACKEND=colab` AND `COLAB_OAUTH_TOKEN_JSON` is
set in Space secrets. Runs a single daemon thread inside the Space process:
- Wakes immediately when `GCSTranslationQueue.enqueue()` adds a job (and on
  startup if jobs are already pending in GCS).
- Discovers or provisions the shared managed Colab GPU VM via `main/colab/pool.py`.
- Streams `main/colab/worker.py` onto the VM (using a dedicated kernel and
  `/content/pool/` locks/leases so `translator` and `colorizer` share 1 GPU).
- Schedules a safe idle shutdown check after `COLAB_IDLE_STOP_SECONDS` (300s)
  that only calls `client.unassign(endpoint)` when `managed.json` exists,
  `gpu.lock` is free, 0 live leases remain, and the idle window has elapsed.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from ..config import settings
from ..gcp_storage import get_bucket
from .pool import (
    COLAB_BROWSER_URL,
    ColabRefusedError,
    ManualVMInUseError,
    build_colab_client,
    check_colab_refusal,
    current_space_id,
    discover_or_provision_vm,
    get_colab_refusal,
    has_colab_oauth_token,
    try_idle_shutdown,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"
_RUNTIME_PREFIX = "colab-queue/runtime"
_SKIP_FONTS = {
    "NotoSansCJK-Bold.ttc",
    "wqy-zenhei.ttc",
    "DroidSansFallbackFull.ttf",
}
_WORKER_ENV_KEYS = (
    "BASE_URL",
    "API_KEY",
    "MODEL",
    "TRANSLATION_MAX_CONCURRENT_CALLS",
    "GCP_SERVICE_ACCOUNT_BASE64",
    "GCP_BUCKET_NAME",
    "HF_TOKEN",
    "COLAB_PARALLEL_PAGES",
    "COLAB_PHASE1_WORKERS",
    "COLAB_PHASE2_WORKERS",
)
_DEFAULT_COLAB_LLM_CONCURRENCY = "12"
_MANUAL_VM_BACKOFF_SECONDS = 60.0
_ERROR_BACKOFF_SECONDS = 60.0
_IDLE_POLL_SECONDS = 30.0
_STALE_CHECK_SECONDS = 180.0


def _upload_code_bundle(bundle_id: str) -> str:
    blob_name = f"{_RUNTIME_PREFIX}/{bundle_id}.tar.gz"
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tar_path = Path(tmp.name)
    try:
        with tarfile.open(tar_path, "w:gz") as tf:
            for path in (_PROJECT_ROOT / "main").rglob("*"):
                if "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                if path.name in _SKIP_FONTS:
                    continue
                if path.is_file():
                    tf.add(path, arcname=str(path.relative_to(_PROJECT_ROOT)))
        get_bucket().blob(blob_name).upload_from_filename(str(tar_path))
        return blob_name
    finally:
        tar_path.unlink(missing_ok=True)


def _build_worker_payload_b64(bundle_blob: str) -> str:
    payload: dict[str, str] = {}
    for key in _WORKER_ENV_KEYS:
        val = os.getenv(key, "").strip()
        if val:
            payload[key] = val
    payload.setdefault("TRANSLATION_MAX_CONCURRENT_CALLS", _DEFAULT_COLAB_LLM_CONCURRENCY)
    payload["COLAB_BUNDLE_BLOB"] = bundle_blob
    payload["SPACE_ID"] = current_space_id()
    return base64.b64encode(json.dumps(payload).encode("utf-8")).decode("ascii")


def _stream_output(output: dict) -> None:
    otype = output.get("output_type")
    if otype == "stream":
        text = output.get("text", "")
        if isinstance(text, list):
            text = "".join(text)
        for line in text.splitlines():
            if line.strip():
                logger.info("Colab: %s", line)
    elif otype == "error":
        logger.error("Colab error: %s: %s", output.get("ename"), output.get("evalue"))


class SpaceColabDispatcher:
    """Background Colab dispatcher running inside the HF Space process."""

    def __init__(self, queue) -> None:
        self._queue = queue
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._next_idle_check: float | None = None
        self._last_stale_check: float = 0.0
        self._paused: bool = False

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def _pause_for_refusal(self, detail: str) -> None:
        with self._lock:
            self._paused = True
        self._next_idle_check = None
        hint = (
            ""
            if COLAB_BROWSER_URL in detail
            else f" Check {COLAB_BROWSER_URL} in your browser before resetting the lock."
        )
        logger.error("Colab dispatching PAUSED: %s%s", detail, hint)

    def ensure_started(self) -> None:
        if not has_colab_oauth_token():
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            self._thread = threading.Thread(
                target=self._loop, name="colab-space-dispatcher", daemon=True
            )
            self._thread.start()
            logger.info(
                "Started autonomous Space-to-Space Colab dispatcher (gpu=%s, idle_stop=%ds).",
                settings.colab_gpu,
                settings.colab_idle_stop_seconds,
            )

    def notify(self) -> None:
        self.ensure_started()
        self._wakeup.set()

    def resume(self) -> None:
        """Clear paused state after `colab-pool/refused.json` is reset and wake dispatcher."""
        with self._lock:
            self._paused = False
        self.ensure_started()
        self._wakeup.set()

    def stop(self) -> None:
        """Signal the background loop to exit cleanly."""
        self._stop.set()
        self._wakeup.set()

    def run_once(self) -> bool:
        """Synchronously drain pending jobs on the shared Colab VM (used by tests/CLI)."""
        if not self._queue.has_pending():
            return True
        return self._dispatch_pending()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if self.is_paused:
                    self._wakeup.wait()
                    self._wakeup.clear()
                    if self._stop.is_set():
                        return
                    if get_colab_refusal() is not None:
                        logger.info(
                            "Colab lock (colab-pool/refused.json) is still set; remaining paused. "
                            "Check %s in your browser before resetting.",
                            COLAB_BROWSER_URL,
                        )
                        continue
                    with self._lock:
                        self._paused = False
                    logger.info("Colab lock cleared; resuming autonomous Colab dispatcher.")

                now = time.monotonic()
                if (now - self._last_stale_check) >= _STALE_CHECK_SECONDS:
                    requeued = self._queue.requeue_stale_jobs()
                    if requeued:
                        logger.warning("Re-queued %d stale running job(s).", requeued)
                    self._last_stale_check = now

                if self._queue.has_pending():
                    ok = self._dispatch_pending()
                    if ok:
                        self._next_idle_check = (
                            time.monotonic() + settings.colab_idle_stop_seconds
                        )
                        continue
                    if self.is_paused:
                        continue
                    self._wakeup.wait(_ERROR_BACKOFF_SECONDS)
                    self._wakeup.clear()
                    continue

                if self._next_idle_check is not None and time.monotonic() >= self._next_idle_check:
                    self._run_idle_check()

                wait_for = _IDLE_POLL_SECONDS
                if self._next_idle_check is not None:
                    wait_for = max(2.0, min(wait_for, self._next_idle_check - time.monotonic()))
                self._wakeup.wait(wait_for)
                self._wakeup.clear()
            except Exception:
                logger.exception("Space Colab dispatcher loop error; retrying after backoff.")
                self._wakeup.wait(_ERROR_BACKOFF_SECONDS)
                self._wakeup.clear()

    def _dispatch_pending(self) -> bool:
        try:
            check_colab_refusal()
        except ColabRefusedError as e:
            self._pause_for_refusal(str(e))
            return False

        client = build_colab_client()
        bundle_id = uuid.uuid4().hex[:10]
        bundle_blob = _upload_code_bundle(bundle_id)
        vm = None
        try:
            vm = discover_or_provision_vm(
                client, gpu=settings.colab_gpu, high_mem=settings.colab_high_mem
            )
            payload_b64 = _build_worker_payload_b64(bundle_blob)
            worker_src = _WORKER_SCRIPT.read_text(encoding="utf-8")
            bootstrap = (
                "import os\n"
                f"os.environ['COLAB_WORKER_PAYLOAD_B64'] = {payload_b64!r}\n"
                + worker_src
            )
            outputs = vm.runtime.execute_code(
                bootstrap,
                output_hook=_stream_output,
                timeout=0,
            )
            errors = [o for o in outputs if o.get("output_type") == "error"]
            if errors:
                err = errors[0]
                logger.error(
                    "Colab worker failed on %s: %s: %s",
                    vm.endpoint,
                    err.get("ename"),
                    err.get("evalue"),
                )
                return False
            return True
        except ColabRefusedError as e:
            self._pause_for_refusal(str(e))
            return False
        except ManualVMInUseError as e:
            logger.warning("%s Backing off %.0fs.", e, _MANUAL_VM_BACKOFF_SECONDS)
            return False
        except Exception as e:
            logger.error("Colab dispatch failed: %s", e)
            return False
        finally:
            if vm is not None:
                vm.close()
            try:
                get_bucket().blob(bundle_blob).delete()
            except Exception:
                pass

    def _run_idle_check(self) -> None:
        if self.is_paused or get_colab_refusal() is not None:
            self._next_idle_check = None
            return
        try:
            client = build_colab_client()
            status, retry_after = try_idle_shutdown(
                client, idle_stop_seconds=settings.colab_idle_stop_seconds
            )
            if status in {"stopped", "no_vm", "unmanaged"}:
                self._next_idle_check = None
            else:
                self._next_idle_check = time.monotonic() + max(10.0, retry_after)
        except Exception as e:
            logger.warning("Colab idle shutdown check failed: %s", e)
            self._next_idle_check = time.monotonic() + 60.0

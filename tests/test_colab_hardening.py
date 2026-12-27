"""Unit tests for Colab circuit breaker, zero-retry allocation, dispatcher, runner, and UI."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import tempfile

from colab_cli.client import (
    AssignmentVariant,
    ColabRequestError,
    TooManyAssignmentsError,
)
from google.api_core.exceptions import NotFound

from main.colab import gpu_turn, pool, runner, space_dispatcher, worker
from main.colab.queue import DONE, FAILED, STOPPED, QueueJob
from main.config import Settings


class _FakeBlob:
    def __init__(self, store: dict[str, str], name: str) -> None:
        self._store = store
        self.name = name

    def exists(self) -> bool:
        return self.name in self._store

    def download_as_text(self, encoding: str = "utf-8") -> str:
        if self.name not in self._store:
            raise NotFound(f"Blob not found: {self.name}")
        return self._store[self.name]

    def upload_from_string(self, data: str, content_type: str = "application/json") -> None:
        self._store[self.name] = data

    def upload_from_filename(self, filename: str) -> None:
        self._store[self.name] = f"<file:{filename}>"

    def delete(self) -> None:
        if self.name not in self._store:
            raise NotFound(f"Blob not found: {self.name}")
        del self._store[self.name]


class _FakeBucket:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(self.store, name)


def _make_request_error(status_code: int, reason: str, body: str = "") -> ColabRequestError:
    resp = SimpleNamespace(status_code=status_code, reason=reason, text=body)
    req = SimpleNamespace(url="https://colab.research.google.com/tun/m/assign")
    return ColabRequestError(
        f"Failed to issue request POST /tun/m/assign: {reason}",
        request=req,
        response=resp,
        response_body=body,
    )


def _make_gpu_assignment(endpoint: str = "m-s-shared-gpu") -> SimpleNamespace:
    return SimpleNamespace(
        endpoint=endpoint,
        variant=AssignmentVariant.GPU,
        runtime_proxy_info=SimpleNamespace(url="https://runtime.example", token="tok"),
    )


class TestColabCircuitBreakerAndPool(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = _FakeBucket()
        self._saved_retries = os.environ.get("COLAB_CLI_ASSIGN_RETRIES")

    def tearDown(self) -> None:
        if self._saved_retries is None:
            os.environ.pop("COLAB_CLI_ASSIGN_RETRIES", None)
        else:
            os.environ["COLAB_CLI_ASSIGN_RETRIES"] = self._saved_retries

    def test_503_writes_refused_json_and_blocks_all_further_assigns(self) -> None:
        client = MagicMock()
        client.list_assignments.return_value = []
        client.assign.side_effect = _make_request_error(
            503, "Service Unavailable", '{"error": "capacity refused"}'
        )

        with patch.object(pool, "get_bucket", return_value=self.bucket):
            with self.assertRaises(pool.ColabRefusedError) as ctx:
                pool.discover_or_provision_vm(client, gpu="T4", high_mem=True)

            # Exactly one assign attempt (no 5x retry, no high_mem=False fallback).
            self.assertEqual(os.environ.get("COLAB_CLI_ASSIGN_RETRIES"), "0")
            self.assertEqual(client.assign.call_count, 1)
            self.assertEqual(client.list_assignments.call_count, 1)

            # Shared GCS circuit breaker written with expected schema.
            self.assertIn(pool.REFUSED_BLOB_PATH, self.bucket.store)
            record = json.loads(self.bucket.store[pool.REFUSED_BLOB_PATH])
            self.assertEqual(record["source"], "translator")
            self.assertEqual(record["status_code"], 503)
            self.assertTrue(record["timestamp"])
            self.assertIn("503" if "503" in record["reason"] else "Service Unavailable", record["reason"])
            self.assertEqual(ctx.exception.record["status_code"], 503)

            # All further calls are blocked with 0 assign() and 0 list_assignments() calls.
            with self.assertRaises(pool.ColabRefusedError):
                pool.discover_or_provision_vm(client, gpu="T4", high_mem=True)

            self.assertEqual(client.assign.call_count, 1)
            self.assertEqual(client.list_assignments.call_count, 1)

    def test_403_writes_refused_json_and_blocks_all_further_assigns(self) -> None:
        client = MagicMock()
        client.list_assignments.return_value = []
        client.assign.side_effect = _make_request_error(
            403, "Forbidden", '{"outcome": 5, "reason": "DENYLISTED"}'
        )

        with patch.object(pool, "get_bucket", return_value=self.bucket):
            with self.assertRaises(pool.ColabRefusedError):
                pool.discover_or_provision_vm(client, gpu="T4", high_mem=True)

            self.assertEqual(client.assign.call_count, 1)
            record = json.loads(self.bucket.store[pool.REFUSED_BLOB_PATH])
            self.assertEqual(record["source"], "translator")
            self.assertEqual(record["status_code"], 403)
            self.assertIn("DENYLISTED", record["reason"])

            with self.assertRaises(pool.ColabRefusedError):
                pool.discover_or_provision_vm(client, gpu="L4", high_mem=False)

            self.assertEqual(client.assign.call_count, 1)

    def test_outcome_5_validation_error_writes_refused_json(self) -> None:
        client = MagicMock()
        client.list_assignments.return_value = []
        client.assign.side_effect = ValueError(
            "Validation error: {'outcome': 5, 'status': 'DENYLISTED'}"
        )

        with patch.object(pool, "get_bucket", return_value=self.bucket):
            with self.assertRaises(pool.ColabRefusedError):
                pool.discover_or_provision_vm(client, gpu="T4", high_mem=True)

            self.assertEqual(client.assign.call_count, 1)
            record = json.loads(self.bucket.store[pool.REFUSED_BLOB_PATH])
            self.assertEqual(record["source"], "translator")
            self.assertIn("outcome", record["reason"])

    def test_412_rechecks_list_assignments_once_with_no_second_assign_and_attaches(self) -> None:
        existing_vm = _make_gpu_assignment("m-s-from-colorizer")
        client = MagicMock()
        client.list_assignments.side_effect = [[], [existing_vm]]
        client.assign.side_effect = TooManyAssignmentsError("HTTP 412 too many assignments")

        fake_runtime = MagicMock()
        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(pool.time, "sleep") as mock_sleep,
            patch("colab_cli.runtime.ColabRuntime", return_value=fake_runtime),
            patch.object(
                pool,
                "_inspect_vm_pool_state",
                return_value={"managed": True, "stopping": False},
            ),
        ):
            vm = pool.discover_or_provision_vm(client, gpu="T4", high_mem=True)

        self.assertEqual(vm.endpoint, "m-s-from-colorizer")
        self.assertFalse(vm.created)
        self.assertEqual(client.assign.call_count, 1)
        # Initial discovery + exactly one read-only recheck after 412.
        self.assertEqual(client.list_assignments.call_count, 2)
        mock_sleep.assert_called_once_with(5)
        self.assertNotIn(pool.REFUSED_BLOB_PATH, self.bucket.store)

    def test_412_without_existing_vm_raises_without_second_assign_or_refused_lock(self) -> None:
        client = MagicMock()
        client.list_assignments.side_effect = [[], []]
        client.assign.side_effect = TooManyAssignmentsError("HTTP 412 too many assignments")

        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(pool.time, "sleep") as mock_sleep,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                pool.discover_or_provision_vm(client, gpu="T4", high_mem=True)
            self.assertNotIsInstance(ctx.exception, pool.ColabRefusedError)

        self.assertEqual(client.assign.call_count, 1)
        self.assertEqual(client.list_assignments.call_count, 2)
        mock_sleep.assert_called_once_with(5)
        self.assertNotIn(pool.REFUSED_BLOB_PATH, self.bucket.store)


class TestSpaceColabDispatcher(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = _FakeBucket()

    def test_dispatcher_stops_looping_on_colab_refused_error(self) -> None:
        queue = MagicMock()
        queue.requeue_stale_jobs.return_value = 0
        queue.has_pending.return_value = True

        dispatcher = space_dispatcher.SpaceColabDispatcher(queue)
        dispatched_event = threading.Event()
        assign_client = MagicMock()
        assign_client.list_assignments.return_value = []

        def _refuse_once(*args, **kwargs):
            dispatched_event.set()
            raise _make_request_error(503, "Service Unavailable")

        assign_client.assign.side_effect = _refuse_once

        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(space_dispatcher, "get_bucket", return_value=self.bucket),
            patch.object(space_dispatcher, "has_colab_oauth_token", return_value=True),
            patch.object(space_dispatcher, "build_colab_client", return_value=assign_client),
            patch.object(space_dispatcher, "_upload_code_bundle", return_value="colab-queue/runtime/test.tar.gz"),
            patch.object(space_dispatcher, "_ERROR_BACKOFF_SECONDS", 0.01),
            patch.object(space_dispatcher, "_IDLE_POLL_SECONDS", 0.01),
        ):
            dispatcher.ensure_started()
            try:
                self.assertTrue(dispatched_event.wait(timeout=2.0))
                # Wait long enough that an unpaused 10ms backoff loop would retry many times.
                time.sleep(0.15)
                self.assertTrue(dispatcher.is_paused)
                self.assertEqual(assign_client.assign.call_count, 1)
                self.assertIn(pool.REFUSED_BLOB_PATH, self.bucket.store)
            finally:
                dispatcher.stop()
                if dispatcher._thread is not None:
                    dispatcher._thread.join(timeout=2.0)

    def test_clearing_lock_re_enables_dispatch(self) -> None:
        pending_flag = {"pending": True}
        queue = MagicMock()
        queue.requeue_stale_jobs.return_value = 0
        queue.has_pending.side_effect = lambda: pending_flag["pending"]

        dispatcher = space_dispatcher.SpaceColabDispatcher(queue)
        first_refusal = threading.Event()
        second_success = threading.Event()

        client = MagicMock()
        client.list_assignments.return_value = []
        call_num = {"n": 0}

        def _assign_side_effect(*args, **kwargs):
            call_num["n"] += 1
            if call_num["n"] == 1:
                first_refusal.set()
                raise _make_request_error(503, "Service Unavailable")
            return _make_gpu_assignment("m-s-recovered")

        client.assign.side_effect = _assign_side_effect

        fake_runtime = MagicMock()

        def _exec_worker(*args, **kwargs):
            pending_flag["pending"] = False
            second_success.set()
            return []

        fake_runtime.execute_code.side_effect = _exec_worker

        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(space_dispatcher, "get_bucket", return_value=self.bucket),
            patch.object(space_dispatcher, "has_colab_oauth_token", return_value=True),
            patch.object(space_dispatcher, "build_colab_client", return_value=client),
            patch.object(space_dispatcher, "_upload_code_bundle", return_value="colab-queue/runtime/test.tar.gz"),
            patch.object(space_dispatcher, "_ERROR_BACKOFF_SECONDS", 0.01),
            patch.object(space_dispatcher, "_IDLE_POLL_SECONDS", 0.02),
            patch("colab_cli.runtime.ColabRuntime", return_value=fake_runtime),
            patch.object(pool, "_write_managed_marker"),
        ):
            dispatcher.ensure_started()
            try:
                self.assertTrue(first_refusal.wait(timeout=2.0))
                time.sleep(0.08)
                self.assertTrue(dispatcher.is_paused)
                self.assertEqual(client.assign.call_count, 1)

                # Notifying while lock still exists does not call Colab.
                dispatcher.notify()
                time.sleep(0.08)
                self.assertTrue(dispatcher.is_paused)
                self.assertEqual(client.assign.call_count, 1)

                # Clearing the lock and resuming re-enables dispatch and completes the job.
                self.assertTrue(pool.clear_colab_refusal())
                self.assertIsNone(pool.get_colab_refusal())
                dispatcher.resume()
                self.assertTrue(second_success.wait(timeout=2.0))
                self.assertFalse(dispatcher.is_paused)
                self.assertEqual(client.assign.call_count, 2)
            finally:
                dispatcher.stop()
                if dispatcher._thread is not None:
                    dispatcher._thread.join(timeout=2.0)

    def test_idle_dispatcher_does_not_poll_colab_apis(self) -> None:
        queue = MagicMock()
        queue.requeue_stale_jobs.return_value = 0
        queue.has_pending.return_value = False

        dispatcher = space_dispatcher.SpaceColabDispatcher(queue)
        mock_build_client = MagicMock()

        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(space_dispatcher, "has_colab_oauth_token", return_value=True),
            patch.object(space_dispatcher, "build_colab_client", mock_build_client),
            patch.object(space_dispatcher, "_IDLE_POLL_SECONDS", 0.01),
        ):
            dispatcher.ensure_started()
            try:
                time.sleep(0.1)
                self.assertEqual(mock_build_client.call_count, 0)
            finally:
                dispatcher.stop()
                if dispatcher._thread is not None:
                    dispatcher._thread.join(timeout=2.0)


class TestRunnerHardening(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = _FakeBucket()

    def test_runner_single_gpu_sets_retries_zero_records_refusal_and_blocks_next_run(self) -> None:
        failed_proc = subprocess.CompletedProcess(
            args=["colab", "new"],
            returncode=1,
            stdout="",
            stderr="Error: HTTP 503 Service Unavailable (outcome: 5)",
        )
        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(runner, "get_bucket", return_value=self.bucket),
            patch.object(runner, "_find_colab_cli", return_value="/usr/bin/colab"),
            patch.object(runner, "_upload_code_bundle", return_value="colab-queue/runtime/s.tar.gz"),
            patch.object(runner.subprocess, "run", return_value=failed_proc) as mock_run,
        ):
            with self.assertRaises(pool.ColabRefusedError):
                runner.run_colab_session(gpu="T4")

            # Single GPU attempt only (no T4 -> L4 fallback), with COLAB_CLI_ASSIGN_RETRIES=0.
            self.assertEqual(mock_run.call_count, 1)
            call_kwargs = mock_run.call_args.kwargs
            self.assertEqual(call_kwargs["env"]["COLAB_CLI_ASSIGN_RETRIES"], "0")
            self.assertIn("T4", mock_run.call_args.args[0])

            # Lock written to GCS.
            record = json.loads(self.bucket.store[pool.REFUSED_BLOB_PATH])
            self.assertEqual(record["source"], "translator")
            self.assertEqual(record["status_code"], 503)

            # Next run fails immediately with 0 subprocess calls.
            with self.assertRaises(pool.ColabRefusedError):
                runner.run_colab_session(gpu="T4")
            self.assertEqual(mock_run.call_count, 1)

    def test_watch_queue_exits_on_refusal_and_reset_lock_cli_clears_it(self) -> None:
        fake_queue = MagicMock()
        fake_queue.requeue_stale_jobs.return_value = 0
        fake_queue.has_pending.return_value = True

        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(runner, "GCSTranslationQueue", return_value=fake_queue),
            patch.object(
                runner,
                "run_colab_session",
                side_effect=pool.ColabRefusedError("locked"),
            ) as mock_run_session,
            patch.object(runner.time, "sleep") as mock_sleep,
        ):
            runner.watch_queue(gpu="T4", poll_seconds=1)

        # Exited immediately on refusal instead of sleeping 60s and retrying.
        self.assertEqual(mock_run_session.call_count, 1)
        self.assertEqual(mock_sleep.call_count, 0)

        # CLI --reset-lock removes colab-pool/refused.json.
        with patch.object(pool, "get_bucket", return_value=self.bucket):
            pool.record_colab_refusal("HTTP 503 refused", status_code=503)
            self.assertIn(pool.REFUSED_BLOB_PATH, self.bucket.store)
            runner.main(["--reset-lock"])
            self.assertNotIn(pool.REFUSED_BLOB_PATH, self.bucket.store)


class TestUIRefusalBanner(unittest.TestCase):
    def test_banner_html_and_locked_job_status(self) -> None:
        from main.ui import gradio_app
        from main.ui.translation_queue import QUEUED, QueueJob

        self.assertEqual(gradio_app._colab_refused_banner_html(None), "")

        record = {
            "timestamp": "2026-12-25T13:00:00+00:00",
            "source": "colorizer",
            "status_code": 503,
            "reason": "Service Unavailable (DENYLISTED)",
        }
        banner = gradio_app._colab_refused_banner_html(record)
        self.assertIn("colorizer", banner)
        self.assertIn("2026-12-25T13:00:00+00:00", banner)
        self.assertIn("503", banner)
        self.assertIn("DENYLISTED", banner)
        self.assertIn("https://colab.research.google.com", banner)

        job = QueueJob(
            id="job1",
            folder_name="chapter-01",
            pages=["01.png"],
            added_at=datetime.now(timezone.utc),
            status=QUEUED,
        )
        locked_status = gradio_app._job_status_text(job, 1, colab_locked=True)
        self.assertIn("Colab paused after refusal", locked_status)
        self.assertIn("check Colab in browser", locked_status)

        normal_status = gradio_app._job_status_text(job, 1, colab_locked=False)
        self.assertEqual(normal_status, "⏳ Queued · #1")

        locked_ws = gradio_app._workspace_header([job], colab_locked=True)
        self.assertIn("Colab paused", locked_ws)

        locked_job_head = gradio_app._job_header(job, colab_locked=True)
        self.assertIn("Colab paused after refusal", locked_job_head)

    def test_gradio_app_builds_cleanly(self) -> None:
        from main.ui.gradio_app import create_app

        app, _theme, css = create_app()
        self.assertIsNotNone(app)
        self.assertIn("mt-colab-banner", css)

    def test_colab_refusal_state_and_password_gate(self) -> None:
        import gradio as gr
        from main.ui import gradio_app

        bucket = _FakeBucket()
        gradio_app._clear_colab_refusal_cache()

        with (
            patch.object(pool, "get_bucket", return_value=bucket),
            patch.object(gradio_app.settings, "translation_backend", "colab"),
        ):
            # Absent -> None (banner stays hidden).
            self.assertIsNone(gradio_app._get_colab_refusal_state(fresh=True))

            # Present -> returns record so banner shows.
            pool.record_colab_refusal("HTTP 503 refused", status_code=503)
            rec = gradio_app._get_colab_refusal_state(fresh=True)
            self.assertIsNotNone(rec)
            assert rec is not None
            self.assertEqual(rec["status_code"], 503)

            # Cleared -> None again (banner auto-hides).
            pool.clear_colab_refusal()
            self.assertIsNone(gradio_app._get_colab_refusal_state(fresh=True))

        # Verify `_require_unlocked` rejects locked sessions.
        guarded = gradio_app._require_unlocked(lambda: "ok")
        with self.assertRaises(gr.Error):
            guarded(False)
        self.assertEqual(guarded(True), "ok")


class TestGpuTurnFailureHandling(unittest.TestCase):
    def _make_job(self, pages: list[str]) -> QueueJob:
        return QueueJob(
            id="job-1",
            folder_name="chapter-01",
            pages=pages,
            added_at=datetime.now(timezone.utc),
        )

    def _make_queue(self, stop_requested: bool = False) -> MagicMock:
        queue = MagicMock()
        queue.is_stop_requested.return_value = stop_requested
        return queue

    def test_partial_page_failure_marks_failed_without_uploading_archive(self) -> None:
        job = self._make_job(["01.png", "02.png"])
        queue = self._make_queue()
        cfg = Settings(translation_max_concurrent_calls=1)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            p1 = out_dir / "raw" / "chapter-01" / "01.png"
            p2 = out_dir / "raw" / "chapter-01" / "02.png"
            p1.parent.mkdir(parents=True, exist_ok=True)
            p1.write_bytes(b"img1")
            p2.write_bytes(b"img2")

            def _fake_prepare(path: Path, config):
                return SimpleNamespace(image_path=path)

            def _fake_finish(prep, config, glossary=None):
                if prep.image_path.name == "02.png":
                    raise RuntimeError("LLM 500 error")
                out = config.output_dir / prep.image_path.name
                out.write_bytes(b"translated")
                return out

            with (
                patch.dict(os.environ, {"COLAB_PHASE1_WORKERS": "1", "COLAB_PHASE2_WORKERS": "1"}),
                patch("main.gcp_storage.download_images", return_value=[p1, p2]),
                patch("main.gcp_storage.upload_translated_images") as mock_upload,
                patch("main.gcp_storage.generate_download_url") as mock_url,
                patch("main.gcp_storage.cleanup_local_files"),
                patch("main.pipeline.prepare_page", side_effect=_fake_prepare),
                patch("main.pipeline.build_page_glossary", return_value=None),
                patch("main.pipeline.finish_page", side_effect=_fake_finish),
            ):
                status = gpu_turn._run_job(queue, job, cfg, out_dir)

        self.assertEqual(status, FAILED)
        mock_upload.assert_not_called()
        mock_url.assert_not_called()
        queue.finish_job.assert_called_once()
        finish_kwargs = queue.finish_job.call_args.kwargs
        self.assertEqual(finish_kwargs["status"], FAILED)
        self.assertEqual(finish_kwargs["succeeded"], 1)
        self.assertEqual(finish_kwargs["failed_images"], ["02.png"])
        self.assertFalse(finish_kwargs["has_archive"])
        self.assertIn("Skipping upload", job.log_text)
        self.assertIn("LLM 500 error", job.log_text)

    def test_consecutive_phase1_failures_abort_fast_without_running_remaining_pages(self) -> None:
        pages = [f"{i:02d}.png" for i in range(1, 7)]
        job = self._make_job(pages)
        queue = self._make_queue()
        cfg = Settings(translation_max_concurrent_calls=1)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            local_paths = []
            for name in pages:
                p = out_dir / "raw" / "chapter-01" / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"img")
                local_paths.append(p)

            prepare_mock = MagicMock(side_effect=RuntimeError("CUDA OOM"))

            with (
                patch.dict(os.environ, {"COLAB_PHASE1_WORKERS": "1", "COLAB_PHASE2_WORKERS": "1"}),
                patch("main.gcp_storage.download_images", return_value=local_paths),
                patch("main.gcp_storage.upload_translated_images") as mock_upload,
                patch("main.gcp_storage.generate_download_url") as mock_url,
                patch("main.gcp_storage.cleanup_local_files"),
                patch("main.pipeline.prepare_page", prepare_mock),
                patch("main.pipeline.build_page_glossary") as mock_glossary,
                patch("main.pipeline.finish_page") as mock_finish,
            ):
                status = gpu_turn._run_job(queue, job, cfg, out_dir)

        self.assertEqual(status, FAILED)
        self.assertEqual(prepare_mock.call_count, gpu_turn._MAX_CONSECUTIVE_FAILURES)
        mock_glossary.assert_not_called()
        mock_finish.assert_not_called()
        mock_upload.assert_not_called()
        mock_url.assert_not_called()
        self.assertIn("Aborting job after 3 consecutive Phase 1 failures", job.log_text)

    def test_stop_requested_still_marks_job_stopped_without_upload(self) -> None:
        job = self._make_job(["01.png", "02.png"])
        queue = self._make_queue(stop_requested=True)
        cfg = Settings(translation_max_concurrent_calls=1)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            p1 = out_dir / "raw" / "chapter-01" / "01.png"
            p2 = out_dir / "raw" / "chapter-01" / "02.png"
            p1.parent.mkdir(parents=True, exist_ok=True)
            p1.write_bytes(b"img1")
            p2.write_bytes(b"img2")

            with (
                patch.dict(os.environ, {"COLAB_PHASE1_WORKERS": "1", "COLAB_PHASE2_WORKERS": "1"}),
                patch("main.gcp_storage.download_images", return_value=[p1, p2]),
                patch("main.gcp_storage.upload_translated_images") as mock_upload,
                patch("main.gcp_storage.generate_download_url") as mock_url,
                patch("main.gcp_storage.cleanup_local_files"),
                patch("main.pipeline.prepare_page") as mock_prepare,
            ):
                status = gpu_turn._run_job(queue, job, cfg, out_dir)

        self.assertEqual(status, STOPPED)
        mock_prepare.assert_not_called()
        mock_upload.assert_not_called()
        mock_url.assert_not_called()
        self.assertEqual(queue.finish_job.call_args.kwargs["status"], STOPPED)

    def test_all_pages_succeed_uploads_and_marks_done(self) -> None:
        job = self._make_job(["01.png"])
        queue = self._make_queue()
        cfg = Settings(translation_max_concurrent_calls=1)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            p1 = out_dir / "raw" / "chapter-01" / "01.png"
            p1.parent.mkdir(parents=True, exist_ok=True)
            p1.write_bytes(b"img1")

            def _fake_finish(prep, config, glossary=None):
                out = config.output_dir / prep.image_path.name
                out.write_bytes(b"translated")
                return out

            with (
                patch.dict(os.environ, {"COLAB_PHASE1_WORKERS": "1", "COLAB_PHASE2_WORKERS": "1"}),
                patch("main.gcp_storage.download_images", return_value=[p1]),
                patch("main.gcp_storage.upload_translated_images") as mock_upload,
                patch("main.gcp_storage.generate_download_url", return_value="https://dl.example") as mock_url,
                patch("main.gcp_storage.cleanup_local_files"),
                patch("main.pipeline.prepare_page", side_effect=lambda p, config: SimpleNamespace(image_path=p)),
                patch("main.pipeline.build_page_glossary", return_value=None),
                patch("main.pipeline.finish_page", side_effect=_fake_finish),
            ):
                status = gpu_turn._run_job(queue, job, cfg, out_dir)

        self.assertEqual(status, DONE)
        mock_upload.assert_called_once()
        mock_url.assert_called_once()
        self.assertTrue(queue.finish_job.call_args.kwargs["has_archive"])


class TestWorkerOrphanAndKernelCleanup(unittest.TestCase):
    def test_start_gpu_subprocess_reaps_stale_own_worker_pid_before_spawn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pid_path = Path(tmp) / "worker.pid"
            pid_path.write_text("424242", encoding="utf-8")

            events: list[str] = []

            def _fake_kill(pid: int, label: str) -> None:
                events.append(f"kill:{pid}")

            fake_proc = MagicMock()
            fake_proc.pid = 515151
            fake_proc.stderr = None
            fake_proc.stdout.readline.return_value = '{"status": "ready"}\n'

            def _fake_popen(*args, **kwargs):
                events.append("popen")
                self.assertFalse(pid_path.exists())
                return fake_proc

            with (
                patch.object(worker, "_WORKER_PID_PATH", pid_path),
                patch.object(worker, "_PROJECT_DIR", Path(tmp)),
                patch.object(worker, "_pid_alive", return_value=True),
                patch.object(worker, "_kill_pid", side_effect=_fake_kill),
                patch.object(worker.subprocess, "Popen", side_effect=_fake_popen),
            ):
                proc = worker._start_gpu_subprocess(Path("/usr/bin/python3"), {})

            self.assertIs(proc, fake_proc)
            self.assertEqual(events, ["kill:424242", "popen"])
            self.assertEqual(pid_path.read_text(encoding="utf-8"), "515151")

    def test_managed_vm_close_and_idle_check_shutdown_ephemeral_kernels(self) -> None:
        rt = MagicMock()
        vm = pool.ManagedVM(endpoint="m-s-test", runtime=rt, created=False)
        vm.close()
        rt.stop.assert_called_once_with(shutdown_kernel=True)

        client = MagicMock()
        client.list_assignments.return_value = [_make_gpu_assignment("m-s-idle")]
        idle_rt = MagicMock()
        with (
            patch("colab_cli.runtime.ColabRuntime", return_value=idle_rt),
            patch.object(pool, "exec_json", return_value={"status": "cooling_down", "retry_after": 45}),
        ):
            status, retry_after = pool.try_idle_shutdown(client, idle_stop_seconds=300)

        self.assertEqual(status, "cooling_down")
        self.assertEqual(retry_after, 45.0)
        idle_rt.stop.assert_called_once_with(shutdown_kernel=True)


class TestStopQueueOnJobFailure(unittest.TestCase):
    def setUp(self) -> None:
        self.bucket = _FakeBucket()

    def test_worker_halts_immediately_on_failed_job_without_claiming_next(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_dir = root / "pool"
            leases_dir = pool_dir / "leases"
            project_dir = root / "translator"
            lock_path = pool_dir / "gpu.lock"
            state_path = pool_dir / "state.json"
            pid_path = project_dir / "worker.pid"
            lease_path = leases_dir / "translator.json"

            fake_proc = MagicMock()
            fake_proc.poll.return_value = None
            fake_proc.stdin = MagicMock()
            fake_proc.stdout = MagicMock()
            # Two jobs would be available, but the first fails -> must not claim the second.
            fake_proc.stdout.readline.side_effect = [
                json.dumps(
                    {
                        "status": "ran",
                        "job_id": "j1",
                        "folder": "chapter-01",
                        "result": "failed",
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "status": "ran",
                        "job_id": "j2",
                        "folder": "chapter-02",
                        "result": "done",
                    }
                )
                + "\n",
            ]

            with (
                patch.object(worker, "_POOL_DIR", pool_dir),
                patch.object(worker, "_LEASES_DIR", leases_dir),
                patch.object(worker, "_PROJECT_DIR", project_dir),
                patch.object(worker, "_LOCK_PATH", lock_path),
                patch.object(worker, "_STATE_PATH", state_path),
                patch.object(worker, "_WORKER_PID_PATH", pid_path),
                patch.object(worker, "_LEASE_PATH", lease_path),
                patch.object(worker, "_load_runtime_env", return_value={"SPACE_ID": "test"}),
                patch.object(worker, "_sync_code_bundle"),
                patch.object(worker, "_ensure_venv", return_value=Path("/usr/bin/python3")),
                patch.object(worker, "_start_gpu_subprocess", return_value=fake_proc),
                patch.object(worker, "_stop_gpu_subprocess") as mock_stop,
            ):
                with self.assertRaises(worker.ColabJobFailedError) as ctx:
                    worker.main()

            self.assertIn("chapter-01", str(ctx.exception))
            self.assertEqual(fake_proc.stdin.write.call_count, 1)
            mock_stop.assert_called_once_with(fake_proc)
            self.assertFalse(lease_path.exists())

    def test_space_dispatcher_pauses_on_job_failure_until_explicit_resume(self) -> None:
        pending_flag = {"pending": True}
        queue = MagicMock()
        queue.requeue_stale_jobs.return_value = 0
        queue.has_pending.side_effect = lambda: pending_flag["pending"]

        dispatcher = space_dispatcher.SpaceColabDispatcher(queue)
        first_failed = threading.Event()
        resumed_ok = threading.Event()

        client = MagicMock()
        client.list_assignments.return_value = [_make_gpu_assignment("m-s-shared")]

        exec_calls = {"n": 0}
        fake_runtime = MagicMock()

        def _exec_worker(*args, **kwargs):
            exec_calls["n"] += 1
            if exec_calls["n"] == 1:
                first_failed.set()
                return [
                    {
                        "output_type": "error",
                        "ename": "ColabJobFailedError",
                        "evalue": "Job 'chapter-01' failed; halting queue drain for manual inspection.",
                    }
                ]
            pending_flag["pending"] = False
            resumed_ok.set()
            return []

        fake_runtime.execute_code.side_effect = _exec_worker

        with (
            patch.object(pool, "get_bucket", return_value=self.bucket),
            patch.object(space_dispatcher, "get_bucket", return_value=self.bucket),
            patch.object(space_dispatcher, "has_colab_oauth_token", return_value=True),
            patch.object(space_dispatcher, "build_colab_client", return_value=client),
            patch.object(
                space_dispatcher,
                "_upload_code_bundle",
                return_value="colab-queue/runtime/test.tar.gz",
            ),
            patch.object(space_dispatcher, "_ERROR_BACKOFF_SECONDS", 0.01),
            patch.object(space_dispatcher, "_IDLE_POLL_SECONDS", 0.02),
            patch("colab_cli.runtime.ColabRuntime", return_value=fake_runtime),
            patch.object(
                pool,
                "_inspect_vm_pool_state",
                return_value={"managed": True, "stopping": False},
            ),
        ):
            dispatcher.ensure_started()
            try:
                self.assertTrue(first_failed.wait(timeout=2.0))
                time.sleep(0.1)
                self.assertTrue(dispatcher.is_paused)
                info = dispatcher.pause_info
                self.assertIsNotNone(info)
                assert info is not None
                self.assertEqual(info["kind"], "job_failure")
                self.assertIn("chapter-01", info["detail"])
                # Must NOT trip the shared Colab refusal lock.
                self.assertNotIn(pool.REFUSED_BLOB_PATH, self.bucket.store)
                # Notifying (e.g. enqueueing another job) must NOT auto-resume.
                dispatcher.notify()
                time.sleep(0.08)
                self.assertEqual(exec_calls["n"], 1)
                self.assertTrue(dispatcher.is_paused)

                # Explicit resume unpauses and runs the next queued job.
                dispatcher.resume()
                self.assertTrue(resumed_ok.wait(timeout=2.0))
                self.assertFalse(dispatcher.is_paused)
                self.assertIsNone(dispatcher.pause_info)
                self.assertEqual(exec_calls["n"], 2)
            finally:
                dispatcher.stop()
                if dispatcher._thread is not None:
                    dispatcher._thread.join(timeout=2.0)

    def test_ui_job_failure_pause_banner_and_status(self) -> None:
        from main.ui import gradio_app
        from main.ui.translation_queue import QUEUED

        banner = gradio_app._colab_paused_banner_html(
            {"kind": "job_failure", "detail": "Job 'chapter-01' failed"}
        )
        self.assertIn("Paused After Job Failure", banner)
        self.assertIn("chapter-01", banner)
        self.assertIn("Resume Colab Queue", banner)

        job = QueueJob(
            id="j2",
            folder_name="chapter-02",
            pages=["01.png"],
            added_at=datetime.now(timezone.utc),
            status=QUEUED,
        )
        self.assertIn("Queue paused after job failure", gradio_app._job_status_text(job, 1, colab_paused=True))
        self.assertIn("Queue paused", gradio_app._workspace_header([job], colab_paused=True))
        self.assertIn("Paused — job failed", gradio_app._job_header(job, colab_paused=True))


if __name__ == "__main__":
    unittest.main()

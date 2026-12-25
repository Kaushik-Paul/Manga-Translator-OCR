"""
Local launcher and background watcher for the Google Colab GPU worker.

Usage:
    # Process all currently queued GCS jobs once on Colab GPU, then stop the VM
    uv run python -m main.colab.runner --once

    # Watch GCS continuously and auto-start Colab whenever the Space queues a job
    uv run python -m main.colab.runner --watch

    # Clear the shared Colab refusal circuit breaker after verifying Colab in browser
    uv run python -m main.colab.runner --reset-lock

    # Install / remove a systemd --user background service on Linux
    uv run python -m main.colab.runner --install-service
    uv run python -m main.colab.runner --uninstall-service

Environment variables (read from .env):
    COLAB_GPU                Configured Colab GPU (default: T4; L4 also supported)
    COLAB_IDLE_SECONDS       Seconds to keep models warm after queue empties (default: 120)
    COLAB_POLL_SECONDS       Watcher poll interval when idle (default: 20)
    COLAB_PARALLEL_PAGES     Concurrent pages inside Colab (default: 4)
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path

from ..config import settings
from ..gcp_storage import get_bucket
from .pool import (
    COLAB_BROWSER_URL,
    ColabRefusedError,
    check_colab_refusal,
    clear_colab_refusal,
    extract_refusal_details,
    format_refusal_message,
    record_colab_refusal,
)
from .queue import GCSTranslationQueue

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WORKER_SCRIPT = Path(__file__).resolve().parent / "worker.py"
_RUNTIME_PREFIX = "colab-queue/runtime"
# Large unused CJK fonts are excluded so the code bundle stays ~150 KB.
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
    "COLAB_IDLE_SECONDS",
    "COLAB_PARALLEL_PAGES",
)
_SERVICE_NAME = "manga-colab-watcher.service"


def _find_colab_cli() -> str:
    found = shutil.which("colab")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "colab"
    if local_bin.exists():
        return str(local_bin)
    raise FileNotFoundError(
        "google-colab-cli (`colab`) not found. Install it with: "
        "`uv tool install google-colab-cli`"
    )


def _configured_gpu(primary: str | None) -> str:
    return (primary or settings.colab_gpu or "T4").strip().upper() or "T4"


def _upload_code_bundle(session: str) -> str:
    blob_name = f"{_RUNTIME_PREFIX}/{session}.tar.gz"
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


def _build_worker_env_file(bundle_blob: str, idle_seconds: int | None) -> Path:
    lines: list[str] = []
    for key in _WORKER_ENV_KEYS:
        val = os.getenv(key, "").strip()
        if val:
            lines.append(f"{key}={val}")
    lines.append(f"COLAB_BUNDLE_BLOB={bundle_blob}")
    if idle_seconds is not None:
        lines.append(f"COLAB_IDLE_SECONDS={idle_seconds}")
    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False, encoding="utf-8") as tmp:
        tmp.write("\n".join(lines) + "\n")
        return Path(tmp.name)


def run_colab_session(
    gpu: str | None = None,
    idle_seconds: int | None = None,
) -> bool:
    """Allocate a Colab GPU VM once, drain the GCS queue, and always release the VM."""
    check_colab_refusal()
    colab_bin = _find_colab_cli()
    candidate = _configured_gpu(gpu)
    session = f"manga-{uuid.uuid4().hex[:8]}"
    bundle_blob = _upload_code_bundle(session)
    env_file = _build_worker_env_file(bundle_blob, idle_seconds)

    allocated = False
    try:
        logger.info("Allocating Colab %s session '%s' (retries disabled)...", candidate, session)
        colab_env = {**os.environ, "COLAB_CLI_ASSIGN_RETRIES": "0"}
        proc = subprocess.run(
            [colab_bin, "new", "-s", session, "--gpu", candidate],
            check=False,
            capture_output=True,
            text=True,
            env=colab_env,
        )
        if proc.returncode != 0:
            output_text = "\n".join(
                part.strip() for part in (proc.stderr or "", proc.stdout or "") if part.strip()
            )
            logger.error(
                "Colab %s allocation failed (exit %d): %s",
                candidate,
                proc.returncode,
                output_text or "(no output)",
            )
            status_code, reason = extract_refusal_details(
                output_text or f"colab new exited with status {proc.returncode}"
            )
            is_412_race = (
                status_code == 412 or "toomanyassignmentserror" in output_text.lower()
            ) and "denylisted" not in output_text.lower() and "outcome" not in output_text.lower()
            if is_412_race:
                return False
            record = record_colab_refusal(reason=reason, status_code=status_code)
            raise ColabRefusedError(format_refusal_message(record), record=record)

        allocated = True
        logger.info("Colab %s session '%s' ready.", candidate, session)

        subprocess.run(
            [colab_bin, "upload", "-s", session, str(env_file), "/content/worker.env"],
            check=True,
        )
        subprocess.run(
            [
                colab_bin,
                "exec",
                "-s",
                session,
                "--timeout",
                "0",
                "-f",
                str(_WORKER_SCRIPT),
            ],
            check=True,
        )
        return True
    except ColabRefusedError:
        raise
    except subprocess.CalledProcessError as e:
        logger.error("Colab session '%s' failed: %s", session, e)
        return False
    finally:
        if allocated:
            logger.info("Stopping Colab session '%s'...", session)
            subprocess.run([colab_bin, "stop", "-s", session], check=False)
        env_file.unlink(missing_ok=True)
        try:
            get_bucket().blob(bundle_blob).delete()
        except Exception:
            pass


def watch_queue(
    gpu: str | None = None,
    poll_seconds: int = 20,
    idle_seconds: int | None = None,
) -> None:
    """Poll GCS for pending jobs and launch Colab whenever work arrives."""
    queue = GCSTranslationQueue()
    stale_check_every = 180.0
    last_stale_check = 0.0
    logger.info(
        "Watching GCS queue (poll=%ds, gpu=%s, idle=%ss)...",
        poll_seconds,
        _configured_gpu(gpu),
        idle_seconds if idle_seconds is not None else os.getenv("COLAB_IDLE_SECONDS", "120"),
    )
    while True:
        try:
            now = time.monotonic()
            if (now - last_stale_check) >= stale_check_every:
                requeued = queue.requeue_stale_jobs()
                if requeued:
                    logger.warning("Re-queued %d stale running job(s).", requeued)
                last_stale_check = now

            if queue.has_pending():
                logger.info("Pending job(s) detected in GCS; starting Colab GPU worker.")
                ok = run_colab_session(gpu=gpu, idle_seconds=idle_seconds)
                if not ok:
                    logger.warning("Colab run failed; backing off 60s before retry.")
                    time.sleep(60)
                    continue
        except ColabRefusedError as e:
            logger.error(
                "Exiting --watch because Colab is locked: %s "
                "Verify %s in your browser, then run `uv run python -m main.colab.runner --reset-lock`.",
                e,
                COLAB_BROWSER_URL,
            )
            return
        except KeyboardInterrupt:
            logger.info("Watcher stopped.")
            return
        except Exception:
            logger.exception("Watcher loop error; continuing after poll interval.")
        time.sleep(poll_seconds)


def _service_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / _SERVICE_NAME


def _install_service(gpu: str | None, poll_seconds: int, idle_seconds: int | None) -> None:
    uv_bin = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    cmd_parts = [
        uv_bin,
        "run",
        "python",
        "-m",
        "main.colab.runner",
        "--watch",
        "--poll-seconds",
        str(poll_seconds),
    ]
    if gpu:
        cmd_parts.extend(["--gpu", gpu])
    if idle_seconds is not None:
        cmd_parts.extend(["--idle-seconds", str(idle_seconds)])

    unit = (
        "[Unit]\n"
        "Description=Manga Translator OCR Colab GPU Queue Watcher\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"WorkingDirectory={_PROJECT_ROOT}\n"
        f"ExecStart={' '.join(cmd_parts)}\n"
        "Restart=on-failure\n"
        "RestartSec=15\n"
        f"Environment=PATH={Path.home() / '.local' / 'bin'}:/usr/local/bin:/usr/bin:/bin\n\n"
        "[Install]\n"
        "WantedBy=default.target\n"
    )
    path = _service_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(unit, encoding="utf-8")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", _SERVICE_NAME], check=True)
    logger.info("Installed and started %s (%s).", _SERVICE_NAME, path)


def _uninstall_service() -> None:
    subprocess.run(["systemctl", "--user", "disable", "--now", _SERVICE_NAME], check=False)
    path = _service_path()
    path.unlink(missing_ok=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    logger.info("Removed %s.", _SERVICE_NAME)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="manga-colab-runner",
        description="Run or watch the GCS translation queue using Google Colab GPUs.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--once",
        action="store_true",
        help="Start Colab once if jobs are pending, drain the queue, then exit.",
    )
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Continuously poll GCS and start Colab whenever jobs are queued.",
    )
    mode.add_argument(
        "--reset-lock",
        action="store_true",
        help=(
            "Delete colab-pool/refused.json in GCS to re-enable Colab after "
            "verifying https://colab.research.google.com in your browser."
        ),
    )
    mode.add_argument(
        "--install-service",
        action="store_true",
        help="Install and start a systemd --user watcher service on this machine.",
    )
    mode.add_argument(
        "--uninstall-service",
        action="store_true",
        help="Stop and remove the systemd --user watcher service.",
    )
    parser.add_argument(
        "--gpu",
        default=None,
        help="Primary Colab GPU (e.g. T4, L4). Defaults to COLAB_GPU env var or T4.",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=int(os.getenv("COLAB_POLL_SECONDS", "20")),
        help="Seconds between GCS checks in --watch mode (default: 20).",
    )
    parser.add_argument(
        "--idle-seconds",
        type=int,
        default=None,
        help="Seconds Colab stays warm after draining the queue (default: 120).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    if args.install_service:
        _install_service(args.gpu, args.poll_seconds, args.idle_seconds)
        return
    if args.uninstall_service:
        _uninstall_service()
        return
    if args.reset_lock:
        if clear_colab_refusal():
            logger.info(
                "Cleared colab-pool/refused.json. Make sure you verified %s in your browser first.",
                COLAB_BROWSER_URL,
            )
        else:
            logger.info("No colab-pool/refused.json lock was present in GCS.")
        return
    if args.once:
        queue = GCSTranslationQueue()
        queue.requeue_stale_jobs()
        if not queue.has_pending():
            logger.info("No pending jobs in GCS queue.")
            return
        try:
            ok = run_colab_session(gpu=args.gpu, idle_seconds=args.idle_seconds)
        except ColabRefusedError as e:
            logger.error("%s", e)
            sys.exit(1)
        sys.exit(0 if ok else 1)
    watch_queue(gpu=args.gpu, poll_seconds=args.poll_seconds, idle_seconds=args.idle_seconds)


if __name__ == "__main__":
    main()

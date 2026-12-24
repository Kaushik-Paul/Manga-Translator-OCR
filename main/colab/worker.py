"""
Remote worker script executed inside a Google Colab GPU VM.

Launched by `main/colab/runner.py` via `colab exec -f main/colab/worker.py`.
Bootstraps the runtime environment, loads detector + OCR + LaMa once into GPU
VRAM, drains every queued job in GCS (`GCSTranslationQueue`), waits briefly
for follow-up jobs while models remain warm, then exits so the caller stops
the VM and billing stops immediately.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

_WORK_DIR = Path("/tmp/manga_colab_worker")
_ENV_FILE = Path("/content/worker.env")
_DEFAULT_IDLE_SECONDS = 120
_DEFAULT_COLAB_PARALLEL_PAGES = 4
_LOG_FLUSH_INTERVAL_SECONDS = 3.0
_STOP_CHECK_INTERVAL_SECONDS = 3.0


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip()


def _bootstrap_code() -> None:
    """Download the repo code tarball from GCS and extract into _WORK_DIR."""
    from google.cloud import storage
    from google.oauth2 import service_account

    _WORK_DIR.mkdir(parents=True, exist_ok=True)
    bundle_blob = os.environ.get("COLAB_BUNDLE_BLOB", "").strip()
    if not bundle_blob:
        raise RuntimeError("COLAB_BUNDLE_BLOB is not set in /content/worker.env.")

    sa_info = json.loads(base64.b64decode(os.environ["GCP_SERVICE_ACCOUNT_BASE64"]))
    creds = service_account.Credentials.from_service_account_info(sa_info)
    client = storage.Client(credentials=creds, project=creds.project_id)
    bucket_name = os.environ.get("GCP_BUCKET_NAME", "").strip() or "manga-ocr-translation"
    bucket = client.bucket(bucket_name)

    tar_path = _WORK_DIR / "bundle.tar.gz"
    t0 = time.monotonic()
    bucket.blob(bundle_blob).download_to_filename(str(tar_path))
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(_WORK_DIR, filter="data")
    tar_path.unlink(missing_ok=True)
    print(f"[worker] Code bundle ready in {time.monotonic() - t0:.1f}s.", flush=True)

    os.chdir(_WORK_DIR)
    if str(_WORK_DIR) not in sys.path:
        sys.path.insert(0, str(_WORK_DIR))


def _ensure_dependencies() -> None:
    """Install the small set of packages missing from stock Colab VMs."""
    missing: list[str] = []
    for mod, pkg in (
        ("onnxruntime", "onnxruntime-gpu"),
        ("jaconv", "jaconv"),
        ("fugashi", "fugashi"),
        ("unidic_lite", "unidic-lite"),
    ):
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if not missing:
        return
    t0 = time.monotonic()
    print(f"[worker] Installing {', '.join(missing)}...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *missing],
        check=True,
    )
    print(f"[worker] Packages installed in {time.monotonic() - t0:.1f}s.", flush=True)


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
        return value if value >= 0 else default
    except ValueError:
        return default


def _run_job(queue, job, cfg, out_dir: Path) -> None:
    import traceback

    from main.colab.queue import DONE, FAILED, STOPPED
    from main.config import Settings
    from main.gcp_storage import (
        cleanup_local_files,
        download_images,
        generate_download_url,
        upload_translated_images,
    )
    from main.pipeline import (
        PreparedPage,
        build_page_glossary,
        finish_page,
        map_pages,
        prepare_page,
    )

    last_flush = 0.0
    last_stop_check = 0.0
    stop_cached = False

    def should_stop() -> bool:
        nonlocal last_stop_check, stop_cached
        if stop_cached:
            return True
        now = time.monotonic()
        if (now - last_stop_check) >= _STOP_CHECK_INTERVAL_SECONDS:
            last_stop_check = now
            stop_cached = queue.is_stop_requested(job.id)
        return stop_cached

    def flush(force: bool = False) -> None:
        nonlocal last_flush
        now = time.monotonic()
        if force or (now - last_flush) >= _LOG_FLUSH_INTERVAL_SECONDS:
            queue.update_job(job)
            last_flush = now

    def emit(line: str, force: bool = False) -> None:
        job.log_lines.append(line)
        print(f"[worker:{job.folder_name}] {line}", flush=True)
        flush(force=force)

    succeeded = 0
    failed_images: list[str] = []
    has_archive = False
    stopped = False
    status = FAILED

    def _fail(image_name: str, error: Exception) -> None:
        failed_images.append(image_name)
        tb = "".join(traceback.format_exception(error))
        logging.error("Failed to translate %s: %s\n%s", image_name, error, tb)
        job.done_pages = succeeded + len(failed_images)
        emit(f"❌ {image_name} FAILED: {error}", force=True)

    try:
        folder_name = job.folder_name
        total = job.total
        emit(f"📥 Downloading {total} image(s) from GCS...", force=True)
        local_paths = download_images(folder_name, job.pages, out_dir)
        if not local_paths:
            emit("❌ No images were downloaded successfully.", force=True)
            return
        emit(f"✅ Downloaded {len(local_paths)} image(s). Starting translation...\n")

        translated_dir = out_dir / "translated" / folder_name
        translated_dir.mkdir(parents=True, exist_ok=True)
        translate_cfg = Settings(
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            model=cfg.model,
            translation_max_concurrent_calls=cfg.translation_max_concurrent_calls,
            source_lang=cfg.source_lang,
            model_backend="local",
            translation_backend="colab",
            colab_gpu=cfg.colab_gpu,
            modal_max_parallel_pages=cfg.modal_max_parallel_pages,
            gradio_action_password=cfg.gradio_action_password,
            output_dir=translated_dir,
        )

        # Phase 1: detection + batched GPU OCR (sequential page feed avoids GPU lock thrash).
        prepared_pages: list[PreparedPage] = []
        for idx, local_path in enumerate(local_paths, start=1):
            if should_stop():
                stopped = True
                break
            try:
                prepared_pages.append(prepare_page(local_path, config=translate_cfg))
            except Exception as e:
                _fail(local_path.name, e)
            if idx % 2 == 0 or idx == len(local_paths):
                emit(f"📖 Read {idx}/{len(local_paths)} page(s)")

        glossary: str | None = None
        if prepared_pages and not stopped and not should_stop():
            if len(prepared_pages) > 1:
                emit("🧾 Writing character notes for the chapter...")
            glossary = build_page_glossary(prepared_pages, translate_cfg)

        # Phase 2: parallel LLM translation + GPU LaMa + rendering.
        translated_paths: list[Path] = []
        if prepared_pages and not stopped:

            def _finish_one(
                prep: PreparedPage,
            ) -> tuple[Path, Path | None, Exception | None]:
                nonlocal stopped
                if should_stop():
                    stopped = True
                    return prep.image_path, None, None
                try:
                    return (
                        prep.image_path,
                        finish_page(prep, config=translate_cfg, glossary=glossary),
                        None,
                    )
                except Exception as e:
                    return prep.image_path, None, e

            workers = max(1, min(cfg.modal_max_parallel_pages, len(prepared_pages)))
            for local_path, out_path, err in map_pages(_finish_one, prepared_pages, workers):
                if out_path is not None:
                    translated_paths.append(out_path)
                    succeeded += 1
                    job.done_pages = succeeded + len(failed_images)
                    emit(f"✅ {local_path.name} translated ({succeeded}/{total} done)", force=True)
                elif err is not None:
                    _fail(local_path.name, err)

        if stopped:
            emit("⏹ Stopped. Nothing was uploaded.", force=True)
        elif translated_paths:
            emit(f"\n📤 Uploading {len(translated_paths)} translated image(s) to GCS...")
            upload_translated_images(folder_name, translated_paths)
            emit("✅ Upload complete!")
            emit("🔗 Generating download link...")
            url = generate_download_url(folder_name, translated_paths)
            has_archive = bool(url)
            emit("✅ Download link generated!")

        emit("🧹 Cleaning up local files...")
        cleanup_local_files(out_dir, folder_name)

        emit(
            f"\n{'═' * 40}\n"
            f"🏁 Pipeline {'stopped' if stopped else 'complete'}: "
            f"{succeeded}/{total} images translated\n"
            f"{'═' * 40}",
            force=True,
        )
        if stopped:
            status = STOPPED
        elif succeeded:
            status = DONE
    except Exception as e:
        logging.exception("Colab worker job %s crashed", job.folder_name)
        job.log_lines.append(f"\n❌ Pipeline crashed: {e}")
    finally:
        queue.finish_job(
            job,
            status=status,
            succeeded=succeeded,
            failed_images=failed_images,
            has_archive=has_archive,
        )
        print(f"[worker] Finished '{job.folder_name}' -> {status}", flush=True)


def main() -> None:
    _load_env_file(_ENV_FILE)
    os.environ["MODEL_BACKEND"] = "local"
    os.environ["TRANSLATION_BACKEND"] = "colab"
    if not os.environ.get("HF_TOKEN"):
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    _bootstrap_code()
    _ensure_dependencies()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for lib in ("httpx", "httpcore", "h2", "hpack", "PIL", "urllib3", "transformers"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    from main.colab.local_models import preload_models
    from main.colab.queue import GCSTranslationQueue
    from main.config import Settings, settings

    t_load = time.monotonic()
    devices = preload_models()
    print(
        f"[worker] Models loaded into memory in {time.monotonic() - t_load:.1f}s: {devices}",
        flush=True,
    )

    parallel_pages = max(1, _int_env("COLAB_PARALLEL_PAGES", _DEFAULT_COLAB_PARALLEL_PAGES))
    idle_seconds = _int_env("COLAB_IDLE_SECONDS", _DEFAULT_IDLE_SECONDS)
    out_dir = _WORK_DIR / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = Settings(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.model,
        translation_max_concurrent_calls=settings.translation_max_concurrent_calls,
        source_lang=settings.source_lang,
        model_backend="local",
        translation_backend="colab",
        colab_gpu=settings.colab_gpu,
        modal_max_parallel_pages=parallel_pages,
        gradio_action_password=settings.gradio_action_password,
        output_dir=out_dir,
    )
    cfg.validate()

    queue = GCSTranslationQueue()
    requeued = queue.requeue_stale_jobs()
    if requeued:
        print(f"[worker] Re-queued {requeued} stale job(s).", flush=True)

    idle_since: float | None = None
    processed = 0
    while True:
        job = queue.claim_next_job()
        if job is not None:
            idle_since = None
            _run_job(queue, job, cfg, out_dir)
            processed += 1
            continue

        if idle_seconds <= 0:
            break
        if idle_since is None:
            idle_since = time.monotonic()
            print(
                f"[worker] Queue empty after {processed} job(s). "
                f"Keeping models warm for {idle_seconds}s...",
                flush=True,
            )
        elif (time.monotonic() - idle_since) >= idle_seconds:
            print("[worker] Idle window elapsed; shutting down VM.", flush=True)
            break
        time.sleep(5)


if __name__ == "__main__":
    main()

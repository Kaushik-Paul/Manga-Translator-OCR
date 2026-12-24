"""
Child GPU worker subprocess executed inside `/content/venvs/translator`.

Launched by `main/colab/worker.py` with its PID stored in
`/content/translator/worker.pid`. Keeps detector, OCR, and LaMa loaded in GPU
VRAM across turns, and exits cleanly when the coordinator requests a VRAM
handoff (guaranteeing 100% T4 VRAM reclamation for the other HF Space).

Protocol (newline-delimited JSON on stdin/stdout; logs go to stderr):
  -> {"cmd": "run_next_job"}
  <- {"status": "ran", "job_id": "...", "folder": "...", "result": "done"}
  <- {"status": "empty"}
  -> {"cmd": "quit"}
  <- {"status": "bye"}
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

_DEFAULT_COLAB_PHASE2_WORKERS = 12
_LOG_FLUSH_INTERVAL_SECONDS = 3.0
_STOP_CHECK_INTERVAL_SECONDS = 3.0
_OUT_DIR = Path("/content/translator/output")


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
        return value if value >= 1 else default
    except ValueError:
        return default


def _emit_reply(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _run_job(queue, job, cfg, out_dir: Path) -> str:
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
        print(f"[translator:{job.folder_name}] {line}", file=sys.stderr, flush=True)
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
            return status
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
            colab_idle_stop_seconds=cfg.colab_idle_stop_seconds,
            modal_max_parallel_pages=cfg.modal_max_parallel_pages,
            gradio_action_password=cfg.gradio_action_password,
            output_dir=translated_dir,
        )

        # Phase 1: overlap CPU layout/flood-fill with T4 GPU detection + batched OCR.
        cpu_count = os.cpu_count() or 2
        default_p1 = max(2, min(4, cpu_count))
        p1_workers = min(
            len(local_paths),
            _int_env("COLAB_PHASE1_WORKERS", default_p1),
        )

        def _prepare_one(
            task: tuple[int, Path],
        ) -> tuple[int, Path, PreparedPage | None, Exception | None]:
            nonlocal stopped
            index, local_path = task
            if should_stop():
                stopped = True
                return index, local_path, None, None
            try:
                return index, local_path, prepare_page(local_path, config=translate_cfg), None
            except Exception as e:
                return index, local_path, None, e

        prepared_by_index: dict[int, PreparedPage] = {}
        read_tasks = list(enumerate(local_paths))
        for read_count, (index, local_path, prepared, err) in enumerate(
            map_pages(_prepare_one, read_tasks, p1_workers), start=1
        ):
            if prepared is not None:
                prepared_by_index[index] = prepared
            elif err is not None:
                _fail(local_path.name, err)
            if not stopped and (read_count % max(2, p1_workers) == 0 or read_count == len(local_paths)):
                emit(f"📖 Read {read_count}/{len(local_paths)} page(s)")
        prepared_pages = [prepared_by_index[idx] for idx in sorted(prepared_by_index)]
        prepared_by_index.clear()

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

            default_p2 = max(_DEFAULT_COLAB_PHASE2_WORKERS, cfg.translation_max_concurrent_calls)
            p2_workers = min(
                len(prepared_pages),
                _int_env("COLAB_PHASE2_WORKERS", default_p2),
            )
            for local_path, out_path, err in map_pages(_finish_one, prepared_pages, p2_workers):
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
        logging.exception("Colab GPU subprocess job %s crashed", job.folder_name)
        job.log_lines.append(f"\n❌ Pipeline crashed: {e}")
    finally:
        queue.finish_job(
            job,
            status=status,
            succeeded=succeeded,
            failed_images=failed_images,
            has_archive=has_archive,
        )
        print(f"[translator] Finished '{job.folder_name}' -> {status}", file=sys.stderr, flush=True)
    return status


def main() -> None:
    os.environ["MODEL_BACKEND"] = "local"
    os.environ["TRANSLATION_BACKEND"] = "colab"
    if not os.environ.get("HF_TOKEN"):
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    for lib in ("httpx", "httpcore", "h2", "hpack", "PIL", "urllib3", "transformers"):
        logging.getLogger(lib).setLevel(logging.WARNING)

    from main.colab.local_models import preload_models
    from main.colab.queue import GCSTranslationQueue
    from main.config import Settings, settings

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    parallel_pages = _int_env(
        "COLAB_PHASE2_WORKERS",
        max(_DEFAULT_COLAB_PHASE2_WORKERS, settings.translation_max_concurrent_calls),
    )
    cfg = Settings(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model=settings.model,
        translation_max_concurrent_calls=settings.translation_max_concurrent_calls,
        source_lang=settings.source_lang,
        model_backend="local",
        translation_backend="colab",
        colab_gpu=settings.colab_gpu,
        colab_idle_stop_seconds=settings.colab_idle_stop_seconds,
        modal_max_parallel_pages=parallel_pages,
        gradio_action_password=settings.gradio_action_password,
        output_dir=_OUT_DIR,
    )
    cfg.validate()

    t_load = time.monotonic()
    devices = preload_models()
    print(
        f"[translator] Ready on {os.cpu_count() or 1} CPU(s) in "
        f"{time.monotonic() - t_load:.1f}s: {devices}",
        file=sys.stderr,
        flush=True,
    )
    _emit_reply({"status": "ready", "devices": devices})

    queue = GCSTranslationQueue()
    queue.requeue_stale_jobs()

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError:
            _emit_reply({"status": "error", "error": "invalid_json"})
            continue

        cmd = req.get("cmd")
        if cmd == "quit":
            _emit_reply({"status": "bye"})
            return
        if cmd == "run_next_job":
            job = queue.claim_next_job()
            if job is None:
                _emit_reply({"status": "empty"})
                continue
            result = _run_job(queue, job, cfg, _OUT_DIR)
            _emit_reply(
                {
                    "status": "ran",
                    "job_id": job.id,
                    "folder": job.folder_name,
                    "result": result,
                }
            )
        else:
            _emit_reply({"status": "error", "error": f"unknown_cmd:{cmd}"})


if __name__ == "__main__":
    main()

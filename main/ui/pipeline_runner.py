"""
Pipeline runner for the Gradio UI.

Wraps the core translation pipeline with:
- GCS download/upload
- Per-image error handling (never stops on failure)
- Batch parallel processing when Modal is enabled
- Progress reporting via generator yields
- Local file cleanup after upload
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Settings, settings
from ..gcp_storage import (
    cleanup_local_files,
    download_images,
    generate_download_url,
    upload_translated_images,
)
from ..pipeline import PreparedPage, build_page_glossary, finish_page, prepare_page

logger = logging.getLogger(__name__)


@dataclass
class TranslationResult:
    """Result of a full pipeline run."""

    total: int = 0
    succeeded: int = 0
    failed_images: list[str] = field(default_factory=list)
    download_url: str = ""
    error_message: str = ""
    # True when `should_stop` ended the run early. Nothing is uploaded then.
    stopped: bool = False


def run_translation_pipeline(
    folder_name: str,
    selected_images: list[str],
    output_dir: Path | None = None,
    config: Settings | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[int], None] | None = None,
):
    """
    Generator that runs the translation pipeline for selected images.

    Yields progress strings like "Downloading images...", "2/20 images translated".
    The final yield is a TranslationResult.

    `should_stop` is checked before each batch (or page): when it returns True
    the remaining pages are skipped and nothing is uploaded. `on_progress`
    receives the number of pages finished (translated or failed) so far.
    """
    cfg = config or settings
    out_dir = output_dir or cfg.output_dir
    result = TranslationResult(total=len(selected_images))

    # ── Step 1: Download images from GCS ───────────────
    yield f"📥 Downloading {len(selected_images)} image(s) from GCS..."

    try:
        local_paths = download_images(folder_name, selected_images, out_dir)
    except Exception as e:
        result.error_message = f"Failed to download images: {e}"
        logger.error(result.error_message)
        yield result
        return

    if not local_paths:
        result.error_message = "No images were downloaded successfully."
        yield result
        return

    yield f"✅ Downloaded {len(local_paths)} image(s). Starting translation...\n"

    # ── Step 2: Translate images ───────────────────────
    # Output goes to output/translated/folder_name
    translated_dir = out_dir / "translated" / folder_name
    translated_dir.mkdir(parents=True, exist_ok=True)

    # Config override pointing output to the translated dir
    translate_cfg = Settings(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=cfg.model,
        translation_max_concurrent_calls=cfg.translation_max_concurrent_calls,
        source_lang=cfg.source_lang,
        modal_max_parallel_pages=cfg.modal_max_parallel_pages,
        gradio_action_password=cfg.gradio_action_password,
        output_dir=translated_dir,
    )

    translated_paths: list[Path] = []
    total = result.total

    def _stop_requested() -> bool:
        if should_stop is not None and should_stop():
            result.stopped = True
        return result.stopped

    def _report_progress() -> None:
        if on_progress is not None:
            on_progress(result.succeeded + len(result.failed_images))

    def _fail(image_name: str, error: Exception) -> str:
        result.failed_images.append(image_name)
        tb = "".join(traceback.format_exception(error))
        logger.error("Failed to translate %s: %s\n%s", image_name, error, tb)
        _report_progress()
        return f"❌ {image_name} FAILED: {error}"

    def _prepare_one(local_path: Path) -> tuple[Path, PreparedPage | None, Exception | None]:
        try:
            return local_path, prepare_page(local_path, config=translate_cfg), None
        except Exception as e:
            return local_path, None, e

    def _finish_one(
        task: tuple[PreparedPage, str | None],
    ) -> tuple[Path, Path | None, Exception | None]:
        prepared, notes = task
        try:
            return prepared.image_path, finish_page(prepared, config=translate_cfg, glossary=notes), None
        except Exception as e:
            return prepared.image_path, None, e

    max_workers = max(1, min(cfg.modal_max_parallel_pages, total))
    if max_workers > 1:
        yield f"⚡ Using batched parallel processing ({max_workers} workers per batch)\n"

    # Phase 1: detection and OCR of every page.
    prepared_pages: list[PreparedPage] = []
    for start in range(0, len(local_paths), max_workers):
        if _stop_requested():
            break
        batch = local_paths[start : start + max_workers]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            batch_results = list(pool.map(_prepare_one, batch))
        for local_path, prepared, error in batch_results:
            if prepared is not None:
                prepared_pages.append(prepared)
            elif error is not None:
                yield _fail(local_path.name, error)
        yield f"📖 Read {min(start + len(batch), len(local_paths))}/{len(local_paths)} page(s)"

    # One model call for character notes, so every page agrees on who is who.
    glossary: str | None = None
    if prepared_pages and not _stop_requested():
        if len(prepared_pages) > 1:
            yield "🧾 Writing character notes for the chapter..."
        glossary = build_page_glossary(prepared_pages, translate_cfg)

    # Phase 2: translation and rendering.
    while prepared_pages and not _stop_requested():
        # Finished pages leave the list, so their images can be freed.
        batch, prepared_pages = prepared_pages[:max_workers], prepared_pages[max_workers:]
        with ThreadPoolExecutor(max_workers=len(batch)) as pool:
            batch_results = list(pool.map(_finish_one, [(page, glossary) for page in batch]))
        for local_path, out, error in batch_results:
            if out is not None:
                translated_paths.append(out)
                result.succeeded += 1
                _report_progress()
                yield (
                    f"✅ {local_path.name} translated "
                    f"({result.succeeded}/{total} done)"
                )
            elif error is not None:
                yield _fail(local_path.name, error)

    if result.stopped:
        yield "⏹ Stopped. Nothing was uploaded."

    # ── Step 3: Upload translated images to GCS ────────
    if translated_paths and not result.stopped:
        yield f"\n📤 Uploading {len(translated_paths)} translated image(s) to GCS..."
        try:
            upload_translated_images(folder_name, translated_paths)
            yield "✅ Upload complete!"
        except Exception as e:
            err = f"Failed to upload translated images: {e}"
            logger.error(err)
            yield f"❌ {err}"

        # ── Step 4: Generate download URL ──────────────
        yield "🔗 Generating download link..."
        try:
            result.download_url = generate_download_url(folder_name, translated_paths)
            yield "✅ Download link generated!"
        except Exception as e:
            err = f"Failed to generate download URL: {e}"
            logger.error(err)
            yield f"⚠️ {err}"

    # ── Step 5: Cleanup local files ────────────────────
    yield "🧹 Cleaning up local files..."
    try:
        cleanup_local_files(out_dir, folder_name)
    except Exception as e:
        logger.warning("Cleanup warning: %s", e)

    yield result

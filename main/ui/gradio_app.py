"""
Gradio UI for the Manga Translator.

Provides a web interface to:
1. Load manga folders from GCP Cloud Storage (or upload ZIPs into it)
2. Select images for translation
3. Queue translations; they run one after another with live progress
4. Download translated results
"""

from __future__ import annotations

import hashlib
import hmac
import html
import inspect
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import pandas as pd
from gradio.data_classes import FileData, ListFiles

from ..config import settings
from ..gcp_storage import (
    TranslatedArchive,
    archive_download_url,
    delete_manga_folder,
    delete_translated_folder,
    folder_exists,
    list_images_in_folder,
    list_translated_archives,
    translated_page_urls,
    upload_raw_manga_zip,
)
from .styles import CUSTOM_CSS, build_theme
from .translation_queue import (
    ACTIVE,
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    QueueJob,
    translation_queue,
)

logger = logging.getLogger(__name__)

# The workspace (loaded folder and picked pages), shared across all tabs/users.
# Translation jobs and their logs live in `translation_queue`.
GLOBAL_STATE = {
    "folder_name": "",
    "loaded_images": [],
    "selected_images": [],
}


def _keep_original_filename(component: gr.File) -> gr.File:
    """Make a `gr.File` hand back the filenames the user picked.

    Gradio strips characters such as `[`, `]` and `&` from the temp file it
    stores, but the browser still sends the untouched name as `orig_name`.
    It is attached to each returned path as `.orig_name`.

    This wraps the instance's `preprocess` instead of subclassing `gr.File`,
    because every Component subclass makes Gradio write a `.pyi` stub of the
    whole defining module at import time.
    """
    preprocess = component.preprocess

    def preprocess_with_original_name(payload):
        processed = preprocess(payload)
        files = payload.root if isinstance(payload, ListFiles) else [payload]
        paths = processed if isinstance(processed, list) else [processed]
        for data, path in zip(files, paths):
            if isinstance(data, FileData) and isinstance(path, str):
                path.orig_name = data.orig_name  # type: ignore[attr-defined]
        return processed

    component.preprocess = preprocess_with_original_name  # type: ignore[method-assign]
    return component


# ── Access control ─────────────────────────────────────
# The whole UI sits behind one password (GRADIO_ACTION_PASSWORD). Unlocking
# marks the session as unlocked server-side and stores a device token in the
# browser's localStorage, so the same device skips the lock screen next time.
#
# The token is an HMAC of the password, never the password itself. It changes
# when the password changes, which logs every remembered device out.
# BrowserState encrypts in the browser, so its secret is public. It is fixed
# only so stored tokens stay readable across app restarts.
# The stored value is {"token": ...}. BrowserState skips saving falsy values,
# so logging out has to write {"token": ""} rather than "".
_DEVICE_TOKEN_STORAGE_KEY = "manga-translator-ocr-device-token"
_DEVICE_TOKEN_STORAGE_SECRET = "manga-translator-ocr-browser-state-v1"
_DEVICE_TOKEN_CONTEXT = b"manga-translator-ocr/device-token/v1"
_FAILED_UNLOCK_DELAY_SECONDS = 1.0
_MISSING_PASSWORD_MESSAGE = (
    "⚠️ GRADIO_ACTION_PASSWORD is not configured in .env. Set it and restart the app."
)


def _configured_password() -> str:
    return settings.gradio_action_password.strip()


def _device_token(password: str) -> str:
    return hmac.new(
        password.encode("utf-8"), _DEVICE_TOKEN_CONTEXT, hashlib.sha256
    ).hexdigest()


def _check_password(password: str) -> tuple[bool, str]:
    configured_password = _configured_password()
    if not configured_password:
        return False, _MISSING_PASSWORD_MESSAGE
    if not password:
        return False, "⚠️ Password is required."
    if not hmac.compare_digest(password.encode("utf-8"), configured_password.encode("utf-8")):
        return False, "❌ Incorrect password."
    return True, ""


def _stored_device(token: str = "") -> dict[str, str]:
    return {"token": token}


def _device_token_is_valid(stored: object) -> bool:
    token = stored.get("token") if isinstance(stored, dict) else None
    configured_password = _configured_password()
    if not configured_password or not isinstance(token, str) or not token:
        return False
    return hmac.compare_digest(token, _device_token(configured_password))


def _ensure_unlocked(is_unlocked: object) -> None:
    if is_unlocked is not True:
        raise gr.Error("🔒 This session is locked. Reload the page and enter the password.")


def _require_unlocked(fn):
    """Wrap an event handler so it only runs for an unlocked session.

    The wrapped handler takes the session's `unlocked` State as its first
    input, followed by the handler's own inputs. Hiding the UI is not enough on
    its own, because Gradio event endpoints can be called directly.
    """
    if inspect.isgeneratorfunction(fn):

        def guarded_generator(is_unlocked, *args):
            _ensure_unlocked(is_unlocked)
            yield from fn(*args)

        return _copy_signature(guarded_generator, fn)

    def guarded(is_unlocked, *args):
        _ensure_unlocked(is_unlocked)
        return fn(*args)

    return _copy_signature(guarded, fn)


def _copy_signature(guarded, fn):
    """Give `guarded` the signature of `fn` with `is_unlocked` in front.

    Gradio reads a handler's signature and type hints to inject special
    arguments such as `gr.SelectData`. Without this, a guarded handler would
    never receive them.
    """
    signature = inspect.signature(fn)
    unlocked_param = inspect.Parameter("is_unlocked", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    guarded.__signature__ = signature.replace(
        parameters=[unlocked_param, *signature.parameters.values()]
    )
    guarded.__annotations__ = dict(getattr(fn, "__annotations__", {}))
    return guarded


_HEADER_HTML = """
<header class="mt-hero">
    <div class="mt-brand">
        <div class="mt-logo" aria-hidden="true">訳</div>
        <div>
            <h1>Manga Translator <span>OCR</span></h1>
            <p>Japanese manga pages to clean English lettering, straight from Cloud Storage.</p>
        </div>
    </div>
    <ol class="mt-pipeline" aria-label="Pipeline stages">
        <li>Detect</li>
        <li>OCR</li>
        <li>Translate</li>
        <li>Inpaint</li>
        <li>Render</li>
    </ol>
</header>
"""


def _card_header(step: str, title: str, subtitle: str) -> str:
    """HTML for a numbered step card's heading."""
    return (
        '<div class="mt-card-head">'
        f'<span class="mt-step" aria-hidden="true">{step}</span>'
        f"<div><h3>{title}</h3><p>{subtitle}</p></div>"
        "</div>"
    )


def _workspace_header(jobs: list[QueueJob] | None = None) -> str:
    """HTML for the toolbar's title, description and queue status badge."""
    jobs = jobs or []
    waiting = sum(1 for job in jobs if job.status == QUEUED)
    if any(job.status == RUNNING for job in jobs):
        modifier, label = "running", "Translating…"
        if waiting:
            label += f" · {waiting} waiting"
    elif jobs:
        modifier, label = "finished", "Queue finished"
    else:
        modifier, label = "idle", "Ready"
    return (
        '<div class="mt-toolbar-title">'
        '<div class="mt-toolbar-row"><h2>Workspace</h2>'
        f'<span class="mt-badge mt-badge-{modifier}" role="status">'
        f'<span class="mt-badge-dot"></span>{label}</span></div>'
        "<p>Load a raw-manga folder, pick pages, add them to the queue.</p>"
        "</div>"
    )


# ── Translation queue ──────────────────────────────────
_QUEUE_COLUMNS = ("Chapter", "Pages", "Status", "Added")
# Badge per job status: (css modifier, label).
_JOB_BADGES = {
    QUEUED: ("idle", "Queued"),
    RUNNING: ("running", "Translating"),
    DONE: ("done", "Done"),
    FAILED: ("failed", "Failed"),
}
_STOPPED_BADGE = ("finished", "Stopped")


def _duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min"


def _job_status_text(job: QueueJob, position: int) -> str:
    """Short status for the queue table. `position` counts waiting jobs from 1."""
    if job.status == QUEUED:
        return f"⏳ Queued · #{position}"
    if job.status == RUNNING:
        return f"🔄 Translating {job.done_pages}/{job.total}"
    if job.status == DONE:
        return f"✅ Done · {len(job.failed_images)} failed" if job.failed_images else "✅ Done"
    if job.status == FAILED:
        return "❌ Failed"
    return "⏹ Stopped"


def _queue_frame(jobs: list[QueueJob]) -> pd.DataFrame:
    rows = []
    position = 0
    for job in jobs:
        if job.status == QUEUED:
            position += 1
        rows.append(
            [job.folder_name, job.total, _job_status_text(job, position), _relative_time(job.added_at)]
        )
    return pd.DataFrame(rows, columns=list(_QUEUE_COLUMNS))


def _shown_job(jobs: list[QueueJob], viewed_id: str) -> QueueJob | None:
    """The job whose log is shown: the one picked, else the running one, else the latest."""
    for job in jobs:
        if job.id == viewed_id:
            return job
    running = next((job for job in jobs if job.status == RUNNING), None)
    if running:
        return running
    finished = [job for job in jobs if job.finished_at]
    if finished:
        return max(finished, key=lambda job: job.finished_at)
    return jobs[0] if jobs else None


def _job_header(job: QueueJob) -> str:
    """HTML for the picked job: name, facts and status badge."""
    modifier, label = _JOB_BADGES.get(job.status, _STOPPED_BADGE)
    facts = [f"{job.total} pages"]
    if job.status == RUNNING and job.started_at:
        elapsed = (datetime.now(timezone.utc) - job.started_at).total_seconds()
        facts.append(f"{job.done_pages}/{job.total} finished · {_duration(elapsed)}")
    elif job.started_at and job.finished_at:
        facts.append(f"Took {_duration((job.finished_at - job.started_at).total_seconds())}")
    else:
        facts.append(f"Added {_relative_time(job.added_at)}")
    return (
        '<div class="mt-preview-head">'
        f"<h3>{html.escape(job.folder_name)}</h3>"
        '<div class="mt-meta">'
        + "".join(f"<span>{html.escape(fact)}</span>" for fact in facts)
        + f'<span class="mt-badge mt-badge-{modifier}"><span class="mt-badge-dot"></span>'
        f"{label}</span></div></div>"
    )


# ── Translated library ─────────────────────────────────
_LIBRARY_COLUMNS = (
    "Chapter", "Pages", "Size", "Translated", "Downloaded", "Preview", "Download", "Delete"
)
# The last three columns hold each row's actions, drawn as pill buttons.
# Clicking one runs that action; clicks on other cells do nothing.
_LIBRARY_PREVIEW_COLUMN = _LIBRARY_COLUMNS.index("Preview")
_LIBRARY_DOWNLOAD_COLUMN = _LIBRARY_COLUMNS.index("Download")
_LIBRARY_DELETE_COLUMN = _LIBRARY_COLUMNS.index("Delete")


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _relative_time(moment: datetime | None) -> str:
    """Describe a timestamp as "5 min ago", "3 days ago" or a date."""
    if moment is None:
        return "—"
    seconds = (datetime.now(timezone.utc) - moment).total_seconds()
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    if seconds < 30 * 86400:
        days = int(seconds // 86400)
        return f"{days} day{'s' if days != 1 else ''} ago"
    return moment.strftime("%d %b %Y")


def _library_frame(archives: list[TranslatedArchive]) -> pd.DataFrame:
    rows = [
        [
            archive.folder_name,
            archive.page_count,
            _human_size(archive.archive_size),
            _relative_time(archive.translated_at),
            f"✅ {_relative_time(archive.downloaded_at)}" if archive.downloaded_at else "Not yet",
            "👁️ Preview",
            "📥 Download",
            "🗑️ Delete",
        ]
        for archive in archives
    ]
    return pd.DataFrame(rows, columns=list(_LIBRARY_COLUMNS))


def _library_summary(archives: list[TranslatedArchive] | None) -> str:
    if archives is None:
        return '<p class="mt-library-count">Open this tab to load the library.</p>'
    total = sum(archive.archive_size for archive in archives)
    pending = sum(1 for archive in archives if archive.downloaded_at is None)
    count = f"{len(archives)} archive{'s' if len(archives) != 1 else ''}"
    return (
        '<p class="mt-library-count">'
        f"<b>{count}</b> · {_human_size(total)} · "
        f"<b>{pending}</b> not downloaded yet</p>"
    )


def _preview_header(archive: TranslatedArchive) -> str:
    """HTML for the preview card: name, facts and the downloaded badge."""
    if archive.downloaded_at:
        badge = (
            '<span class="mt-badge mt-badge-done"><span class="mt-badge-dot"></span>'
            f"Downloaded {_relative_time(archive.downloaded_at)}</span>"
        )
    else:
        badge = (
            '<span class="mt-badge mt-badge-finished"><span class="mt-badge-dot"></span>'
            "Not downloaded yet</span>"
        )
    return (
        '<div class="mt-preview-head">'
        f"<h3>{html.escape(archive.folder_name)}</h3>"
        '<div class="mt-meta">'
        f"<span>{archive.page_count} pages</span>"
        f"<span>{_human_size(archive.archive_size)}</span>"
        f"<span>Translated {_relative_time(archive.translated_at)}</span>"
        f"{badge}</div></div>"
    )


def _modal_header(icon: str, title: str, message: str, danger: bool = False) -> str:
    """HTML for a popup's icon, title and explanation."""
    tone = " mt-modal-icon-danger" if danger else ""
    return (
        '<div class="mt-modal-head">'
        f'<span class="mt-modal-icon{tone}" aria-hidden="true">{icon}</span>'
        f'<div><div class="auth-modal-title">{title}</div>'
        f'<div class="auth-modal-message">{message}</div></div>'
        "</div>"
    )


def create_app() -> tuple[gr.Blocks, gr.themes.Base, str]:
    """Build and return the Gradio Blocks application, theme, and CSS."""

    theme = build_theme()

    with gr.Blocks(
        title="Manga Translator OCR",
    ) as app:

        # Hidden state component to trigger auto-updates
        timer = gr.Timer(value=1.0, active=False)
        # Per-session flag, set only after the password or device token checks out.
        unlocked = gr.State(False)
        # Library rows for this session, and the folder picked for preview.
        library_archives = gr.State([])
        library_selected = gr.State("")
        # Queue view for this session: the job picked in the table ("" = follow the
        # running one), the job actually shown, the table's job ids by row, and
        # fingerprints of what was last rendered (so timer ticks skip unchanged parts).
        viewed_job = gr.State("")
        shown_job = gr.State("")
        queue_job_ids = gr.State([])
        queue_render_keys = gr.State({})
        remembered_token = gr.BrowserState(
            _stored_device(),
            storage_key=_DEVICE_TOKEN_STORAGE_KEY,
            secret=_DEVICE_TOKEN_STORAGE_SECRET,
        )

        # ── Header ─────────────────────────────────────
        gr.HTML(_HEADER_HTML, elem_classes=["mt-bare"])

        # ── Lock screen ────────────────────────────────
        # Both views start hidden; app.load shows one of them once the
        # remembered device token (if any) has been checked.
        checking_access = gr.HTML(
            '<div class="lock-checking"><span class="mt-spinner"></span>Checking access…</div>'
        )
        with gr.Column(visible=False, elem_classes=["lock-screen"]) as lock_screen:
            with gr.Column(elem_classes=["lock-card"]):
                gr.HTML(
                    """
                    <div class="lock-head">
                        <div class="lock-badge" aria-hidden="true">🔒</div>
                        <h2>Unlock the workspace</h2>
                        <p>Enter the access password. This device is remembered after you unlock.</p>
                    </div>
                    """,
                    elem_classes=["mt-bare"],
                )
                unlock_password = gr.Textbox(
                    label="Password",
                    type="password",
                    placeholder="Enter password",
                    interactive=True,
                )
                unlock_error = gr.HTML(visible=False)
                unlock_btn = gr.Button(
                    "Unlock",
                    variant="primary",
                    size="lg",
                )

        # ── Main view (only visible once unlocked) ─────
        with gr.Column(visible=False, elem_classes=["mt-main"]) as main_view:
            # ── Toolbar ────────────────────────────────────
            with gr.Row(elem_classes=["mt-toolbar"], equal_height=True):
                workspace_header = gr.HTML(
                    _workspace_header(),
                    elem_classes=["mt-bare", "mt-toolbar-head"],
                )
                with gr.Row(elem_classes=["mt-toolbar-actions"]):
                    upload_zip_btn = gr.Button(
                        "📤 Upload ZIP",
                        variant="secondary",
                        size="md",
                        scale=0,
                        min_width=0,
                    )
                    delete_folder_btn = gr.Button(
                        "🗑️ Delete folder",
                        variant="stop",
                        size="md",
                        scale=0,
                        min_width=0,
                    )
                    clear_btn = gr.Button(
                        "🧹 Clear",
                        variant="secondary",
                        size="md",
                        scale=0,
                        min_width=0,
                        interactive=True,
                    )
                    lock_btn = gr.Button(
                        "🔒 Log out",
                        variant="secondary",
                        size="md",
                        scale=0,
                        min_width=0,
                        elem_classes=["lock-btn"],
                    )

            with gr.Tabs(elem_classes=["mt-tabs"]):
                with gr.Tab("✨ Translate", id="translate", elem_classes=["mt-tab"]):
                    with gr.Row(elem_classes=["mt-columns"]):
                        with gr.Column(scale=5, min_width=320, elem_classes=["mt-stack"]):
                            # ── Step 1: Folder ─────────────────────────────
                            with gr.Column(elem_classes=["mt-card"]):
                                gr.HTML(
                                    _card_header(
                                        "1",
                                        "Choose a folder",
                                        "Name of a folder in the raw-manga bucket.",
                                    ),
                                    elem_classes=["mt-bare"],
                                )
                                with gr.Row(elem_classes=["mt-folder-row"], equal_height=True):
                                    folder_input = gr.Textbox(
                                        label="Folder name",
                                        show_label=False,
                                        placeholder="e.g. my-manga-chapter-01",
                                        scale=4,
                                        min_width=180,
                                        interactive=True,
                                        container=False,
                                    )
                                    load_btn = gr.Button(
                                        "🔍 Load",
                                        variant="primary",
                                        scale=0,
                                        min_width=110,
                                        interactive=True,
                                    )
                                folder_status = gr.HTML(visible=False, elem_classes=["mt-status"])

                            # ── Step 2: Pages ──────────────────────────────
                            with gr.Column(elem_classes=["mt-card"], visible=False) as image_section:
                                gr.HTML(
                                    _card_header(
                                        "2",
                                        "Pick pages",
                                        "Every page is selected. Untick the ones to skip, "
                                        "then add them to the queue.",
                                    ),
                                    elem_classes=["mt-bare"],
                                )
                                image_selector = gr.CheckboxGroup(
                                    label="Images to translate",
                                    show_label=False,
                                    choices=[],
                                    value=[],
                                    elem_classes=["image-selector"],
                                    interactive=True,
                                )
                                translate_btn = gr.Button(
                                    "🚀 Translate selected pages",
                                    variant="primary",
                                    size="lg",
                                    elem_classes=["translate-btn"],
                                    interactive=True,
                                )

                        # ── Step 3: Queue, progress & results ──────────
                        with gr.Column(
                            scale=6,
                            min_width=320,
                            visible=False,
                            elem_classes=["mt-card", "mt-results"],
                        ) as results_section:
                            gr.HTML(
                                _card_header(
                                    "3",
                                    "Queue & progress",
                                    "Jobs run one after another. Click a job to see its log.",
                                ),
                                elem_classes=["mt-bare"],
                            )
                            queue_table = gr.Dataframe(
                                value=_queue_frame([]),
                                headers=list(_QUEUE_COLUMNS),
                                datatype=["str", "number", "str", "str"],
                                interactive=False,
                                show_label=False,
                                wrap=True,
                                max_height=260,
                                column_widths=["46%", "12%", "24%", "18%"],
                                elem_classes=["mt-library-table", "mt-queue-table"],
                            )
                            with gr.Row(elem_classes=["mt-preview-bar"], equal_height=True):
                                job_header = gr.HTML(
                                    elem_classes=["mt-bare", "mt-preview-headblock"],
                                )
                                job_download_btn = gr.Button(
                                    "📥 Download CBZ",
                                    variant="primary",
                                    scale=0,
                                    min_width=170,
                                    visible=False,
                                    elem_classes=["download-btn"],
                                )
                                job_stop_btn = gr.Button(
                                    "⏹ Stop",
                                    variant="stop",
                                    scale=0,
                                    min_width=110,
                                    visible=False,
                                )
                                job_remove_btn = gr.Button(
                                    "✖ Remove",
                                    variant="secondary",
                                    scale=0,
                                    min_width=110,
                                    visible=False,
                                )
                            progress_log = gr.Textbox(
                                label="Pipeline log",
                                show_label=False,
                                lines=14,
                                max_lines=30,
                                interactive=False,
                                autoscroll=True,
                                elem_classes=["progress-box"],
                            )
                            failed_images_box = gr.Textbox(
                                label="Failed images",
                                lines=3,
                                interactive=False,
                                visible=False,
                                elem_classes=["failed-box"],
                            )

                with gr.Tab("📚 Library", id="library", elem_classes=["mt-tab"]) as library_tab:
                    with gr.Column(elem_classes=["mt-stack"]):
                        with gr.Column(elem_classes=["mt-card", "mt-library"]):
                            with gr.Row(elem_classes=["mt-library-bar"], equal_height=True):
                                gr.HTML(
                                    _card_header(
                                        "📚",
                                        "Translated library",
                                        "Every converted CBZ in translated-manga/. "
                                        "Preview, download or delete one from its row.",
                                    ),
                                    elem_classes=["mt-bare", "mt-library-head"],
                                )
                                library_refresh_btn = gr.Button(
                                    "🔄 Refresh",
                                    variant="secondary",
                                    size="sm",
                                    scale=0,
                                    min_width=0,
                                )
                            library_summary = gr.HTML(
                                _library_summary(None),
                                elem_classes=["mt-bare"],
                            )
                            library_table = gr.Dataframe(
                                value=_library_frame([]),
                                headers=list(_LIBRARY_COLUMNS),
                                datatype=["str", "number", "str", "str", "str", "str", "str", "str"],
                                interactive=False,
                                show_label=False,
                                show_search="search",
                                wrap=True,
                                max_height=440,
                                column_widths=["27%", "7%", "9%", "11%", "12%", "11%", "12%", "11%"],
                                elem_classes=["mt-library-table", "mt-library-actions"],
                            )
                            library_status = gr.HTML(visible=False, elem_classes=["mt-status"])

                        with gr.Column(
                            visible=False,
                            elem_classes=["mt-card", "mt-preview"],
                        ) as preview_section:
                            with gr.Row(elem_classes=["mt-preview-bar"], equal_height=True):
                                preview_header = gr.HTML(
                                    elem_classes=["mt-bare", "mt-preview-headblock"],
                                )
                                preview_download_btn = gr.Button(
                                    "📥 Download CBZ",
                                    variant="primary",
                                    scale=0,
                                    min_width=190,
                                    elem_classes=["download-btn"],
                                )
                                preview_delete_btn = gr.Button(
                                    "🗑️ Delete",
                                    variant="stop",
                                    scale=0,
                                    min_width=130,
                                )
                            preview_gallery = gr.Gallery(
                                label="Pages",
                                show_label=False,
                                columns=6,
                                height=620,
                                object_fit="contain",
                                allow_preview=True,
                                interactive=False,
                                elem_classes=["mt-preview-gallery"],
                            )

            # Hidden trigger value. JS listener opens this URL in a new tab.
            download_launch_url = gr.Textbox(value="", visible=False, interactive=False)
            # Hidden trigger value. Set to a folder name when a row click opened
            # its preview, so the page scrolls to it (action clicks don't scroll).
            preview_scroll_target = gr.Textbox(value="", visible=False, interactive=False)

            # ZIP upload popup.
            with gr.Column(visible=False, elem_classes=["auth-modal-overlay"]) as upload_modal:
                with gr.Column(elem_classes=["auth-modal-card"]):
                    gr.HTML(
                        _modal_header(
                            "📦",
                            "Upload manga ZIPs",
                            "Each ZIP's pages go to raw-manga/&lt;zip-name&gt;/. Queued "
                            "ZIPs are translated one after another, all pages each.",
                        ),
                        elem_classes=["mt-bare"],
                    )
                    upload_zip_file = _keep_original_filename(
                        gr.File(
                            label="ZIP files",
                            file_types=[".zip"],
                            file_count="multiple",
                            type="filepath",
                            height=180,
                            elem_classes=["mt-dropzone"],
                        )
                    )
                    upload_queue_checkbox = gr.Checkbox(
                        label="Add to the translation queue after upload",
                        info="Off: the pages are only uploaded, and the last ZIP is loaded to pick pages.",
                        value=True,
                    )
                    upload_status = gr.HTML(visible=False, elem_classes=["mt-status"])
                    upload_error = gr.HTML(visible=False, elem_classes=["mt-status"])
                    with gr.Row(elem_classes=["mt-modal-actions"]):
                        upload_close_btn = gr.Button("Close", variant="secondary")
                        upload_confirm_btn = gr.Button("Upload", variant="primary")

            # Folder deletion popup.
            with gr.Column(visible=False, elem_classes=["auth-modal-overlay"]) as delete_modal:
                with gr.Column(elem_classes=["auth-modal-card"]):
                    gr.HTML(
                        _modal_header(
                            "🗑️",
                            "Delete a manga folder",
                            "Removes the folder from both raw-manga/ and "
                            "translated-manga/. This cannot be undone.",
                            danger=True,
                        ),
                        elem_classes=["mt-bare"],
                    )
                    delete_folder_name = gr.Textbox(
                        label="Folder name",
                        placeholder="Enter folder name to delete",
                        interactive=True,
                    )
                    delete_status = gr.HTML(visible=False, elem_classes=["mt-status"])
                    delete_error = gr.HTML(visible=False, elem_classes=["mt-status"])
                    with gr.Row(elem_classes=["mt-modal-actions"]):
                        delete_close_btn = gr.Button("Close", variant="secondary")
                        delete_confirm_btn = gr.Button("Delete", variant="stop")

            # Library delete confirmation popup.
            library_delete_target = gr.State("")
            with gr.Column(
                visible=False, elem_classes=["auth-modal-overlay"]
            ) as library_delete_modal:
                with gr.Column(elem_classes=["auth-modal-card"]):
                    library_delete_header = gr.HTML(elem_classes=["mt-bare"])
                    library_delete_raw = gr.Checkbox(
                        label="Also delete the raw pages",
                        value=False,
                    )
                    library_delete_error = gr.HTML(visible=False, elem_classes=["mt-status"])
                    with gr.Row(elem_classes=["mt-modal-actions"]):
                        library_delete_cancel_btn = gr.Button("Cancel", variant="secondary")
                        library_delete_confirm_btn = gr.Button("Delete", variant="stop")


        def _close_upload_modal():
            return (
                gr.update(visible=False),
                gr.update(value=None),
                gr.update(visible=False, value=""),
                gr.update(visible=False, value=""),
            )

        def _open_upload_modal():
            return (
                gr.update(visible=True),
                gr.update(value=None),
                gr.update(visible=False, value=""),
                gr.update(visible=False, value=""),
            )

        def _close_delete_modal():
            return (
                gr.update(visible=False),
                gr.update(value=""),
                gr.update(visible=False, value=""),
                gr.update(visible=False, value=""),
            )

        def _open_delete_modal():
            default_folder = GLOBAL_STATE.get("folder_name", "")
            return (
                gr.update(visible=True),
                gr.update(value=default_folder),
                gr.update(visible=False, value=""),
                gr.update(visible=False, value=""),
            )

        def _library_delete_modal(folder_name: str = ""):
            """Open the library delete popup for `folder_name`, or close it when empty."""
            if not folder_name:
                return (
                    gr.update(visible=False),  # library_delete_modal
                    gr.skip(),  # library_delete_header
                    gr.skip(),  # library_delete_raw
                    gr.update(visible=False, value=""),  # library_delete_error
                    "",  # library_delete_target
                )
            name = html.escape(folder_name)
            return (
                gr.update(visible=True),
                _modal_header(
                    "🗑️",
                    f"Delete “{name}”?",
                    "Removes its translated pages and CBZ from translated-manga/. "
                    "This cannot be undone.",
                    danger=True,
                ),
                gr.update(
                    value=False,
                    info=f"Off: raw-manga/{folder_name}/ stays, so it can be translated again.",
                ),
                gr.update(visible=False, value=""),
                folder_name,
            )

        def _operation_controls(is_busy: bool):
            return (
                gr.update(interactive=not is_busy),  # upload_zip_btn
                gr.update(interactive=not is_busy),  # delete_folder_btn
                gr.update(interactive=not is_busy),  # upload_confirm_btn
                gr.update(interactive=not is_busy),  # delete_confirm_btn
                gr.update(interactive=not is_busy),  # clear_btn
            )

        def sync_workspace():
            """Reflect the shared workspace (folder and picked pages) in this session."""
            folder_name = GLOBAL_STATE.get("folder_name", "")
            loaded_imgs = GLOBAL_STATE.get("loaded_images", [])
            selected_imgs = GLOBAL_STATE.get("selected_images", [])
            choices = ["All"] + loaded_imgs if loaded_imgs else []
            return (
                gr.update(value=folder_name),  # folder_input
                gr.update(visible=bool(choices)),  # image_section
                gr.update(choices=choices, value=selected_imgs),  # image_selector
            )

        def render_queue(viewed_id: str, last_keys: dict | None, fresh: bool = False):
            """Render the queue card for this session.

            Parts that did not change since `last_keys` are skipped, so timer
            ticks don't redraw the table or the log for nothing. `fresh` redraws
            the table and the shown job even when they look unchanged.

            The card's visibility is only sent when it changes: in Gradio 6,
            sending `visible=True` to an already visible column stops its child
            buttons from hiding again.
            """
            last_keys = last_keys or {}
            jobs = translation_queue.snapshot()
            shown = _shown_job(jobs, viewed_id)
            active = any(job.status in ACTIVE for job in jobs)
            frame = _queue_frame(jobs)
            header = _workspace_header(jobs)

            has_jobs = bool(jobs)
            results = gr.skip() if has_jobs == last_keys.get("results") else gr.update(visible=has_jobs)
            overview_key = repr((frame.values.tolist(), active, header))
            if overview_key == last_keys.get("overview") and not fresh:
                overview = (results, *(gr.skip() for _ in range(5)))
            else:
                overview = (
                    results,  # results_section
                    frame,  # queue_table
                    [job.id for job in jobs],  # queue_job_ids
                    gr.update(value="➕ Add to queue" if active else "🚀 Translate selected pages"),
                    gr.update(active=active),  # timer
                    header,  # workspace_header
                )

            job_key = repr(
                (shown.id, shown.status, shown.done_pages, len(shown.log_lines), shown.has_archive)
                if shown
                else None
            )
            if job_key == last_keys.get("job") and not fresh:
                detail = tuple(gr.skip() for _ in range(7))
            elif shown is None:
                detail = (
                    "",  # job_header
                    "",  # progress_log
                    gr.update(visible=False, value=""),  # failed_images_box
                    gr.update(visible=False),  # job_download_btn
                    gr.update(visible=False),  # job_stop_btn
                    gr.update(visible=False),  # job_remove_btn
                    "",  # shown_job
                )
            else:
                failed = "\n".join(shown.failed_images)
                detail = (
                    _job_header(shown),
                    shown.log_text,
                    gr.update(visible=bool(failed), value=failed),
                    gr.update(visible=shown.has_archive),
                    gr.update(visible=shown.status == RUNNING),
                    gr.update(visible=shown.status != RUNNING),
                    shown.id,
                )
            keys = {"results": has_jobs, "overview": overview_key, "job": job_key}
            return (*overview, *detail, keys)


        def _queued_job(job_id: str) -> QueueJob:
            job = next((j for j in translation_queue.snapshot() if j.id == job_id), None)
            if job is None:
                raise gr.Error("That job is no longer in the queue.")
            return job

        def load_folder(folder_name: str):
            """Validate and load images from a GCS folder."""
            folder_name = folder_name.strip()
            if not folder_name:
                return (
                    gr.update(visible=True, value='<span class="result-error">⚠️ Please enter a folder name.</span>'),
                    gr.update(visible=False),
                    gr.update(choices=[], value=[]),
                )

            try:
                if not folder_exists(folder_name):
                    return (
                        gr.update(
                            visible=True,
                            value=f'<span class="result-error">❌ Folder "<b>{html.escape(folder_name)}</b>" not found in raw-manga/.</span>',
                        ),
                        gr.update(visible=False),
                        gr.update(choices=[], value=[]),
                    )

                images = list_images_in_folder(folder_name)
                if not images:
                    return (
                        gr.update(
                            visible=True,
                            value=f'<span class="result-error">⚠️ Folder "<b>{html.escape(folder_name)}</b>" has no images.</span>',
                        ),
                        gr.update(visible=False),
                        gr.update(choices=[], value=[]),
                    )

                # Build choices: "All" + numbered image names
                choices = ["All"] + images
                
                GLOBAL_STATE["folder_name"] = folder_name
                GLOBAL_STATE["loaded_images"] = images
                GLOBAL_STATE["selected_images"] = choices  # Select all by default
                
                return (
                    gr.update(
                        visible=True,
                        value=f'<span class="result-success">✅ Found {len(images)} image(s) in "<b>{html.escape(folder_name)}</b>"</span>',
                    ),
                    gr.update(visible=True),
                    gr.update(choices=choices, value=GLOBAL_STATE["selected_images"]),
                )
            except Exception as e:
                logger.error("Error loading folder: %s", e)
                return (
                    gr.update(
                        visible=True,
                        value=f'<span class="result-error">❌ Error: {e}</span>',
                    ),
                    gr.update(visible=False),
                    gr.update(choices=[], value=[]),
                )

        def on_image_selection_change(selected: list[str]):
            """Handle 'All' toggle logic in the checkbox group."""
            all_images = GLOBAL_STATE.get("loaded_images", [])
            prev_selected = GLOBAL_STATE.get("selected_images", [])
            
            if not all_images:
                GLOBAL_STATE["selected_images"] = selected
                return gr.update()

            prev_had_all = "All" in (prev_selected or [])
            curr_has_all = "All" in selected
            images_only = [s for s in selected if s != "All"]
            all_with_all = ["All"] + all_images

            # Case 1: User just checked "All"
            if curr_has_all and not prev_had_all:
                GLOBAL_STATE["selected_images"] = all_with_all
                return gr.update(value=all_with_all)

            # Case 2: User just unchecked "All"
            if not curr_has_all and prev_had_all:
                GLOBAL_STATE["selected_images"] = []
                return gr.update(value=[])

            # Case 3: User deselected an individual image (All was on)
            if prev_had_all and curr_has_all and len(images_only) < len(all_images):
                new_val = images_only  # drop "All"
                GLOBAL_STATE["selected_images"] = new_val
                return gr.update(value=new_val)

            # Case 4: User selected the last remaining image → auto-add "All"
            if not curr_has_all and set(images_only) == set(all_images):
                GLOBAL_STATE["selected_images"] = all_with_all
                return gr.update(value=all_with_all)

            # Default: no change needed
            GLOBAL_STATE["selected_images"] = selected
            return gr.update()

        def queue_selection(viewed_id: str):
            """Add the loaded folder's picked pages to the translation queue."""
            folder_name = GLOBAL_STATE.get("folder_name", "")
            selected_images = [s for s in GLOBAL_STATE.get("selected_images", []) if s != "All"]
            if not folder_name:
                raise gr.Error("Load a folder first.")
            if not selected_images:
                raise gr.Error("No images selected.")
            was_busy = translation_queue.has_active()
            try:
                job = translation_queue.enqueue(folder_name, selected_images)
            except ValueError as e:
                raise gr.Error(str(e)) from e
            if not was_busy:
                gr.Info(f"Translating {job.total} page(s) from \"{folder_name}\".")
                return ""  # follow the running job, also when the next one starts
            waiting = sum(1 for j in translation_queue.snapshot() if j.status == QUEUED)
            gr.Info(f"Added \"{folder_name}\" to the queue (#{waiting} waiting). It starts on its own.")
            return viewed_id

        def select_queue_job(job_ids: list, evt: gr.SelectData):
            """Show the clicked row's job."""
            row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
            if isinstance(row, int) and 0 <= row < len(job_ids or []):
                return job_ids[row]
            return gr.skip()

        def download_job(job_id: str) -> str:
            """Open the shown job's CBZ (marks it downloaded)."""
            job = _queued_job(job_id)
            try:
                return archive_download_url(job.folder_name)
            except Exception as e:
                logger.error("Error creating download link for %s: %s", job.folder_name, e)
                raise gr.Error(f"Could not create the download link: {e}") from e

        def stop_job(job_id: str) -> None:
            translation_queue.stop(_queued_job(job_id).id)
            gr.Info("Stopping after the pages being translated now. Nothing is uploaded.")

        def remove_job(job_id: str) -> str:
            job = _queued_job(job_id)
            try:
                translation_queue.remove(job.id)
            except ValueError as e:
                raise gr.Error(str(e)) from e
            return ""  # back to following the running job

        def _upload_view(
            status: str = "",
            error: str = "",
            busy: bool = False,
            reset_files: bool = False,
            workspace: tuple = (),
        ):
            """Outputs of confirm_zip_upload; `workspace` loads a folder into the workspace."""
            return (
                gr.update(visible=True),  # upload_modal
                gr.update(value=None) if reset_files else gr.update(),  # upload_zip_file
                gr.update(visible=bool(status), value=status),  # upload_status
                gr.update(visible=bool(error), value=error),  # upload_error
                *(workspace or (gr.update(),) * 4),  # folder_input + folder_load_outputs
                *_operation_controls(busy),
            )

        def confirm_zip_upload(zip_file_paths: list[str] | None, add_to_queue: bool):
            paths = list(zip_file_paths or [])
            if not paths:
                yield _upload_view(
                    error='<span class="result-error">⚠️ Please select at least one .zip file.</span>'
                )
                return

            uploaded: list[tuple[str, int]] = []
            queued: list[str] = []
            problems: list[str] = []
            for index, path in enumerate(paths, start=1):
                display_name = getattr(path, "orig_name", None) or Path(path).name
                yield _upload_view(
                    status=f"⏳ Uploading {index}/{len(paths)}: {html.escape(display_name)}…",
                    busy=True,
                )
                try:
                    folder_name, uploaded_count = upload_raw_manga_zip(
                        zip_path=Path(path),
                        local_dir=settings.output_dir,
                        original_filename=display_name,
                    )
                except Exception as e:
                    logger.error("Error uploading ZIP %s to raw-manga: %s", display_name, e)
                    problems.append(f"{html.escape(display_name)}: {html.escape(str(e))}")
                    continue
                uploaded.append((folder_name, uploaded_count))
                if not add_to_queue:
                    continue
                try:
                    translation_queue.enqueue(folder_name, list_images_in_folder(folder_name))
                    queued.append(folder_name)
                except Exception as e:
                    logger.error("Error queueing %s: %s", folder_name, e)
                    problems.append(
                        f"{html.escape(folder_name)}: uploaded, but not queued: {html.escape(str(e))}"
                    )

            lines = [
                f"✅ Uploaded {count} file(s) to raw-manga/<b>{html.escape(name)}</b>/"
                + (" and queued it." if name in queued else ".")
                for name, count in uploaded
            ]
            status = (
                '<span class="result-success">' + "<br>".join(lines) + "</span>" if lines else ""
            )
            error = (
                '<span class="result-error">❌ ' + "<br>❌ ".join(problems) + "</span>"
                if problems
                else ""
            )
            workspace: tuple = ()
            if uploaded and not add_to_queue:
                folder_name = uploaded[-1][0]
                workspace = (gr.update(value=folder_name), *load_folder(folder_name))
            yield _upload_view(status=status, error=error, reset_files=True, workspace=workspace)

        def confirm_delete_folder(folder_name: str):
            # Disable upload/delete/clear actions while delete is in progress.
            yield (
                gr.update(visible=True),
                gr.update(),
                gr.update(visible=True, value="⏳ Deleting folder..."),
                gr.update(visible=False, value=""),
                gr.update(),
                gr.update(),
                gr.update(),
                gr.update(),
                *_operation_controls(True),
            )

            normalized = (folder_name or "").strip().strip("/")
            if not normalized:
                yield (
                    gr.update(visible=True),
                    gr.update(),
                    gr.update(visible=False, value=""),
                    gr.update(
                        visible=True,
                        value='<span class="result-error">⚠️ Please enter a folder name.</span>',
                    ),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *_operation_controls(False),
                )
                return

            if translation_queue.is_folder_active(normalized):
                yield (
                    gr.update(visible=True),
                    gr.update(),
                    gr.update(visible=False, value=""),
                    gr.update(
                        visible=True,
                        value=(
                            '<span class="result-error">⚠️ '
                            f'"<b>{html.escape(normalized)}</b>" is queued or being translated. '
                            "Remove or stop its job first.</span>"
                        ),
                    ),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *_operation_controls(False),
                )
                return

            try:
                raw_deleted, translated_deleted = delete_manga_folder(normalized)
                total_deleted = raw_deleted + translated_deleted
                if total_deleted == 0:
                    yield (
                        gr.update(visible=True),
                        gr.update(value=normalized),
                        gr.update(visible=False, value=""),
                        gr.update(
                            visible=True,
                            value=(
                                '<span class="result-error">⚠️ Folder '
                                f'"<b>{html.escape(normalized)}</b>" was not found in raw-manga/ '
                                "or translated-manga/.</span>"
                            ),
                        ),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        *_operation_controls(False),
                    )
                    return

                if GLOBAL_STATE.get("folder_name") == normalized:
                    GLOBAL_STATE["folder_name"] = ""
                    GLOBAL_STATE["loaded_images"] = []
                    GLOBAL_STATE["selected_images"] = []
                    folder_input_update = gr.update(value="")
                    folder_status_update = gr.update(visible=False, value="")
                    image_section_update = gr.update(visible=False)
                    image_selector_update = gr.update(choices=[], value=[])
                else:
                    folder_input_update = gr.update()
                    folder_status_update = gr.update()
                    image_section_update = gr.update()
                    image_selector_update = gr.update()

                yield (
                    gr.update(visible=True),
                    gr.update(value=normalized),
                    gr.update(
                        visible=True,
                        value=(
                            '<span class="result-success">✅ Deleted '
                            f'{raw_deleted} file(s) from raw-manga/<b>{html.escape(normalized)}</b>/ and '
                            f'{translated_deleted} file(s) from translated-manga/<b>{html.escape(normalized)}</b>/.</span>'
                        ),
                    ),
                    gr.update(visible=False, value=""),
                    folder_input_update,
                    folder_status_update,
                    image_section_update,
                    image_selector_update,
                    *_operation_controls(False),
                )
            except Exception as e:
                logger.error("Error deleting folder from GCS: %s", e)
                yield (
                    gr.update(visible=True),
                    gr.update(value=normalized),
                    gr.update(visible=False, value=""),
                    gr.update(
                        visible=True,
                        value=f'<span class="result-error">❌ Delete failed: {e}</span>',
                    ),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *_operation_controls(False),
                )

        # ── Library handlers ───────────────────────────

        def _library_error(message: str):
            return gr.update(
                visible=True,
                value=f'<span class="result-error">{html.escape(message)}</span>',
            )

        def load_library():
            """List the converted CBZs in the bucket."""
            try:
                archives = list_translated_archives()
            except Exception as e:
                logger.error("Error listing translated archives: %s", e)
                return (
                    gr.update(),
                    gr.update(),
                    _library_error(f"❌ Could not load the library: {e}"),
                    gr.update(),
                )
            if archives:
                status = gr.update(visible=False, value="")
            else:
                status = gr.update(
                    visible=True,
                    value=(
                        '<span class="result-error">No converted CBZ in translated-manga/ '
                        "yet. Translate a folder and it shows up here.</span>"
                    ),
                )
            return _library_frame(archives), _library_summary(archives), status, archives

        def preview_archive(archives: list, folder_name: str):
            """Show the preview of one archive. Order matches library_click_outputs."""
            archive = next((a for a in archives or [] if a.folder_name == folder_name), None)
            if archive is None:
                return (
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    _library_error("⚠️ That archive is gone. Refresh the library."),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                )
            try:
                pages = translated_page_urls(folder_name)
            except Exception as e:
                logger.error("Error loading preview for %s: %s", folder_name, e)
                return (
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    _library_error(f"❌ Could not load the preview: {e}"),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                )
            return (
                folder_name,
                gr.update(visible=True),
                _preview_header(archive),
                [(url, name) for name, url in pages],
                gr.update(visible=False, value=""),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                gr.skip(),
                folder_name,  # preview_scroll_target
            )

        def download_archive(folder_name: str, previewed: str):
            """
            Open a folder's CBZ and refresh the library's downloaded marks.

            Returns the URL, the library outputs and the preview header, which
            only changes when `folder_name` is the previewed archive.
            """
            if not folder_name:
                raise gr.Error("Select an archive first.")
            try:
                url = archive_download_url(folder_name)
            except Exception as e:
                logger.error("Error creating download link for %s: %s", folder_name, e)
                raise gr.Error(f"Could not create the download link: {e}") from e

            frame, summary, status, archives = load_library()
            archive = next(
                (a for a in archives if a.folder_name == previewed), None
            ) if previewed == folder_name and isinstance(archives, list) else None
            header = _preview_header(archive) if archive else gr.skip()
            return url, frame, summary, status, archives, header

        def download_previewed_archive(folder_name: str):
            return download_archive(folder_name, folder_name)

        def click_library_cell(archives: list, previewed: str, evt: gr.SelectData):
            """
            A click on a row's Preview, Download or Delete cell runs that action.
            Clicks on other cells do nothing. Order matches library_click_outputs.
            """
            row = evt.row_value or []
            folder_name = str(row[0]) if row else ""
            column = evt.index[1] if isinstance(evt.index, (list, tuple)) else None
            if column == _LIBRARY_PREVIEW_COLUMN:
                return (*preview_archive(archives, folder_name), *[gr.skip()] * 5)
            if column == _LIBRARY_DELETE_COLUMN:
                return (*[gr.skip()] * 10, *_library_delete_modal(folder_name))
            if column != _LIBRARY_DOWNLOAD_COLUMN:
                return tuple(gr.skip() for _ in range(15))

            url, frame, summary, status, archives, header = download_archive(
                folder_name, previewed
            )
            return (
                gr.skip(),  # library_selected
                gr.skip(),  # preview_section
                header,
                gr.skip(),  # preview_gallery
                status,
                url,
                frame,
                summary,
                archives,
                "",  # preview_scroll_target
                *[gr.skip()] * 5,  # library delete popup
            )

        def open_previewed_delete(folder_name: str):
            if not folder_name:
                raise gr.Error("Select an archive first.")
            return _library_delete_modal(folder_name)

        def confirm_library_delete(folder_name: str, delete_raw: bool, previewed: str):
            """
            Delete a library entry: its translated output, plus its raw pages if asked.

            Order matches library_delete_outputs.
            """
            def view(
                *,
                busy: bool = False,
                error: str = "",
                close: bool = False,
                library: tuple = (),
                preview: tuple = (),
                workspace: tuple = (),
            ):
                if error:
                    error_update = gr.update(
                        visible=True,
                        value=f'<span class="result-error">{error}</span>',
                    )
                else:
                    error_update = gr.update(visible=False, value="")
                return (
                    gr.update(visible=False) if close else gr.skip(),  # library_delete_modal
                    error_update,  # library_delete_error
                    gr.update(
                        interactive=not busy,
                        value="⏳ Deleting..." if busy else "Delete",
                    ),  # library_delete_confirm_btn
                    gr.update(interactive=not busy),  # library_delete_cancel_btn
                    *(library or [gr.skip()] * 4),  # library_outputs
                    *(preview or [gr.skip()] * 2),  # library_selected, preview_section
                    *(workspace or [gr.skip()] * 4),  # folder_status, workspace_outputs
                )

            normalized = (folder_name or "").strip().strip("/")
            if not normalized:
                yield view(error="⚠️ No archive picked. Close this and pick one again.")
                return
            if translation_queue.is_folder_active(normalized):
                yield view(
                    error=(
                        f'⚠️ "<b>{html.escape(normalized)}</b>" is queued or being '
                        "translated. Remove or stop its job first."
                    )
                )
                return

            yield view(busy=True)
            try:
                if delete_raw:
                    raw_deleted, translated_deleted = delete_manga_folder(normalized)
                else:
                    raw_deleted, translated_deleted = 0, delete_translated_folder(normalized)
            except Exception as e:
                logger.error("Error deleting %s from the library: %s", normalized, e)
                yield view(error=f"❌ Delete failed: {html.escape(str(e))}")
                return

            workspace: tuple = ()
            if raw_deleted and GLOBAL_STATE.get("folder_name") == normalized:
                GLOBAL_STATE["folder_name"] = ""
                GLOBAL_STATE["loaded_images"] = []
                GLOBAL_STATE["selected_images"] = []
                workspace = (gr.update(visible=False, value=""), *sync_workspace())
            preview: tuple = ()
            if previewed == normalized:
                preview = ("", gr.update(visible=False))

            library = load_library()
            message = f'Deleted "{normalized}": {translated_deleted} translated file(s)'
            if delete_raw:
                message += f" and {raw_deleted} raw page(s)"
            gr.Info(message + ".")
            yield view(
                close=True,
                library=library,
                preview=preview,
                workspace=workspace,
            )

        def clear_all_ui():
            """Empty the workspace and drop finished jobs. Queued and running jobs stay."""
            GLOBAL_STATE["folder_name"] = ""
            GLOBAL_STATE["loaded_images"] = []
            GLOBAL_STATE["selected_images"] = []
            translation_queue.clear_finished()

            return (
                gr.update(visible=False, value=""),  # folder_status
                *_close_upload_modal(),
                *_close_delete_modal(),
                "",  # download_launch_url
                *sync_workspace(),
                "",  # viewed_job
            )

        # ── Lock screen handlers ───────────────────────

        def _access_views(is_unlocked: bool, error: str = ""):
            return (
                gr.update(visible=False),  # checking_access
                gr.update(visible=not is_unlocked),  # lock_screen
                gr.update(visible=is_unlocked),  # main_view
                gr.update(
                    visible=bool(error),
                    value=f'<span class="result-error">{error}</span>' if error else "",
                ),  # unlock_error
            )

        def restore_access(stored: dict):
            """On page load, unlock straight away if this device is remembered."""
            if _device_token_is_valid(stored):
                return (True, *_access_views(True))
            error = "" if _configured_password() else _MISSING_PASSWORD_MESSAGE
            return (False, *_access_views(False, error))

        def unlock(password: str):
            is_valid, error = _check_password(password)
            if not is_valid:
                if password and _configured_password():
                    # Slow down password guessing.
                    time.sleep(_FAILED_UNLOCK_DELAY_SECONDS)
                return (
                    False,
                    _stored_device(),
                    *_access_views(False, error),
                    gr.update(value=""),
                )
            token = _device_token(_configured_password())
            return (True, _stored_device(token), *_access_views(True), gr.update(value=""))

        def lock():
            """Lock this session and forget the device."""
            return (
                False,
                _stored_device(),
                *_access_views(False),
                gr.update(value=""),
                *_close_upload_modal(),
                *_close_delete_modal(),
                *_library_delete_modal(),
            )

        # Syncs also run from page load and timer ticks, so a locked session
        # is skipped quietly instead of raising.
        def sync_workspace_for_session(is_unlocked: bool):
            if is_unlocked is not True:
                return gr.skip()
            return sync_workspace()

        def render_queue_for_session(is_unlocked: bool, viewed_id: str, last_keys: dict):
            if is_unlocked is not True:
                return gr.skip()
            return render_queue(viewed_id, last_keys)

        def render_queue_fresh_for_session(is_unlocked: bool, viewed_id: str, last_keys: dict):
            """Redraw the queue card after an action changed it."""
            if is_unlocked is not True:
                return gr.skip()
            return render_queue(viewed_id, last_keys, fresh=True)

        def select_images_for_session(is_unlocked: bool, selected: list[str]):
            # Value changes made by syncs also fire `.change`, so a locked
            # session is skipped quietly here instead of raising.
            if is_unlocked is not True:
                return gr.update()
            return on_image_selection_change(selected)

        # ── Wire Events ────────────────────────────────

        workspace_outputs = [folder_input, image_section, image_selector]
        # Order matches render_queue's return value.
        queue_outputs = [
            results_section,
            queue_table,
            queue_job_ids,
            translate_btn,
            timer,
            workspace_header,
            job_header,
            progress_log,
            failed_images_box,
            job_download_btn,
            job_stop_btn,
            job_remove_btn,
            shown_job,
            queue_render_keys,
        ]
        refresh_queue = dict(
            fn=render_queue_fresh_for_session,
            inputs=[unlocked, viewed_job, queue_render_keys],
            outputs=queue_outputs,
            show_progress="hidden",
        )
        upload_modal_outputs = [
            upload_modal,
            upload_zip_file,
            upload_status,
            upload_error,
        ]
        delete_modal_outputs = [
            delete_modal,
            delete_folder_name,
            delete_status,
            delete_error,
        ]
        library_delete_modal_outputs = [
            library_delete_modal,
            library_delete_header,
            library_delete_raw,
            library_delete_error,
            library_delete_target,
        ]
        access_view_outputs = [
            checking_access,
            lock_screen,
            main_view,
            unlock_error,
        ]
        clear_outputs = [
            folder_status,
            *upload_modal_outputs,
            *delete_modal_outputs,
            download_launch_url,
            *workspace_outputs,
            viewed_job,
        ]
        folder_load_outputs = [
            folder_status,
            image_section,
            image_selector,
        ]

        app.load(
            fn=restore_access,
            inputs=[remembered_token],
            outputs=[unlocked, *access_view_outputs],
            queue=False,
        ).then(
            fn=sync_workspace_for_session,
            inputs=[unlocked],
            outputs=workspace_outputs,
        ).then(**refresh_queue)
        # While jobs are queued or running, the timer redraws the parts that changed.
        timer.tick(
            fn=render_queue_for_session,
            inputs=[unlocked, viewed_job, queue_render_keys],
            outputs=queue_outputs,
            show_progress="hidden",
        )

        unlock_outputs = [
            unlocked,
            remembered_token,
            *access_view_outputs,
            unlock_password,
        ]
        for unlock_trigger in (unlock_btn.click, unlock_password.submit):
            unlock_trigger(
                fn=unlock,
                inputs=[unlock_password],
                outputs=unlock_outputs,
            ).then(
                fn=sync_workspace_for_session,
                inputs=[unlocked],
                outputs=workspace_outputs,
            ).then(**refresh_queue)

        lock_btn.click(
            fn=lock,
            inputs=[],
            outputs=[
                *unlock_outputs,
                *upload_modal_outputs,
                *delete_modal_outputs,
                *library_delete_modal_outputs,
            ],
            queue=False,
        )

        # Also trigger load on Enter key
        for load_trigger in (load_btn.click, folder_input.submit):
            load_trigger(
                fn=_require_unlocked(load_folder),
                inputs=[unlocked, folder_input],
                outputs=folder_load_outputs,
            )

        image_selector.change(
            fn=select_images_for_session,
            inputs=[unlocked, image_selector],
            outputs=[image_selector],
        )

        translate_btn.click(
            fn=_require_unlocked(queue_selection),
            inputs=[unlocked, viewed_job],
            outputs=[viewed_job],
        ).then(**refresh_queue)

        queue_table.select(
            fn=_require_unlocked(select_queue_job),
            inputs=[unlocked, queue_job_ids],
            outputs=[viewed_job],
        ).then(**refresh_queue)

        job_download_btn.click(
            fn=_require_unlocked(download_job),
            inputs=[unlocked, shown_job],
            outputs=[download_launch_url],
        )

        job_stop_btn.click(
            fn=_require_unlocked(stop_job),
            inputs=[unlocked, shown_job],
            outputs=[],
        ).then(**refresh_queue)

        job_remove_btn.click(
            fn=_require_unlocked(remove_job),
            inputs=[unlocked, shown_job],
            outputs=[viewed_job],
        ).then(**refresh_queue)

        upload_zip_btn.click(
            fn=_require_unlocked(_open_upload_modal),
            inputs=[unlocked],
            outputs=upload_modal_outputs,
            queue=False,
        )

        delete_folder_btn.click(
            fn=_require_unlocked(_open_delete_modal),
            inputs=[unlocked],
            outputs=delete_modal_outputs,
            queue=False,
        )

        library_outputs = [library_table, library_summary, library_status, library_archives]
        # Order matches confirm_library_delete's view().
        library_delete_outputs = [
            library_delete_modal,
            library_delete_error,
            library_delete_confirm_btn,
            library_delete_cancel_btn,
            *library_outputs,
            library_selected,
            preview_section,
            folder_status,
            *workspace_outputs,
        ]
        for library_trigger in (library_tab.select, library_refresh_btn.click):
            library_trigger(
                fn=_require_unlocked(load_library),
                inputs=[unlocked],
                outputs=library_outputs,
            )

        # Order matches preview_archive's and click_library_cell's return values.
        library_click_outputs = [
            library_selected,
            preview_section,
            preview_header,
            preview_gallery,
            library_status,
            download_launch_url,
            library_table,
            library_summary,
            library_archives,
            preview_scroll_target,
            *library_delete_modal_outputs,
        ]
        library_table.select(
            fn=_require_unlocked(click_library_cell),
            inputs=[unlocked, library_archives, library_selected],
            outputs=library_click_outputs,
            # The table is an output only for downloads; a full overlay on
            # every row click would hide it while the preview loads.
            show_progress="minimal",
        )

        preview_scroll_target.change(
            fn=lambda _folder: "",
            inputs=[preview_scroll_target],
            outputs=[preview_scroll_target],
            js="""
                (folder) => {
                    if (folder) {
                        document.querySelector(".mt-preview")
                            ?.scrollIntoView({ behavior: "smooth", block: "start" });
                    }
                    return "";
                }
            """,
            queue=False,
        )

        preview_download_btn.click(
            fn=_require_unlocked(download_previewed_archive),
            inputs=[unlocked, library_selected],
            outputs=[download_launch_url, *library_outputs, preview_header],
        )

        preview_delete_btn.click(
            fn=_require_unlocked(open_previewed_delete),
            inputs=[unlocked, library_selected],
            outputs=library_delete_modal_outputs,
            queue=False,
        )

        library_delete_cancel_btn.click(
            fn=_library_delete_modal,
            inputs=[],
            outputs=library_delete_modal_outputs,
            queue=False,
        )

        library_delete_confirm_btn.click(
            fn=_require_unlocked(confirm_library_delete),
            inputs=[unlocked, library_delete_target, library_delete_raw, library_selected],
            outputs=library_delete_outputs,
            # The Delete button shows the progress.
            show_progress="hidden",
        )

        upload_close_btn.click(
            fn=_close_upload_modal,
            inputs=[],
            outputs=upload_modal_outputs,
            queue=False,
        )

        upload_confirm_btn.click(
            fn=_require_unlocked(confirm_zip_upload),
            inputs=[unlocked, upload_zip_file, upload_queue_checkbox],
            outputs=[
                *upload_modal_outputs,
                folder_input,
                folder_status,
                image_section,
                image_selector,
                upload_zip_btn,
                delete_folder_btn,
                upload_confirm_btn,
                delete_confirm_btn,
                clear_btn,
            ],
        ).then(**refresh_queue)

        delete_close_btn.click(
            fn=_close_delete_modal,
            inputs=[],
            outputs=delete_modal_outputs,
            queue=False,
        )

        delete_confirm_btn.click(
            fn=_require_unlocked(confirm_delete_folder),
            inputs=[unlocked, delete_folder_name],
            outputs=[
                *delete_modal_outputs,
                folder_input,
                folder_status,
                image_section,
                image_selector,
                upload_zip_btn,
                delete_folder_btn,
                upload_confirm_btn,
                delete_confirm_btn,
                clear_btn,
            ],
        )

        clear_btn.click(
            fn=_require_unlocked(clear_all_ui),
            inputs=[unlocked],
            outputs=clear_outputs,
            queue=False,
        ).then(**refresh_queue)

        download_launch_url.change(
            fn=lambda _url: "",
            inputs=[download_launch_url],
            outputs=[download_launch_url],
            js="""
                (url) => {
                    if (url) {
                        window.open(url, "_blank", "noopener");
                    }
                    return "";
                }
            """,
            queue=False,
        )

    return app, theme, CUSTOM_CSS

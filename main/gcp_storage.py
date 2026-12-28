"""
GCP Cloud Storage integration for the Manga Translator.

Handles authentication, listing folders/images, downloading,
uploading translated images, and generating presigned download URLs.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import shutil
import uuid
import zipfile
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypeVar
from urllib.parse import quote

from google.cloud import storage
from google.oauth2 import service_account

logger = logging.getLogger(__name__)

_DEFAULT_BUCKET_NAME = "manga-ocr-translation"
_RAW_PREFIX = "raw-manga"
_TRANSLATED_PREFIX = "translated-manga"
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
# Each translated folder gets one CBZ (CBZ is the popular manga archive format).
_ARCHIVE_NAME = "Chapter.cbz"
# The browser saves the CBZ as "<folder> - translated.zip" (see archive_download_name).
_DOWNLOAD_SUFFIX = " - translated"
# The CBZ is served as application/zip, so browsers add ".zip" to a ".cbz"
# name ("x.cbz.zip"). Downloading it as ".zip" gives one clean extension.
_DOWNLOAD_EXTENSION = ".zip"
# Custom object metadata key set on the CBZ when the app hands out its link.
_DOWNLOADED_AT_KEY = "downloaded-at"
# Files copied to or from the bucket at once. Kept under the client's pool of
# 10 connections, which the threads share.
_TRANSFER_WORKERS = 8

_T = TypeVar("_T")
_R = TypeVar("_R")


@dataclass
class TranslatedArchive:
    """A translated folder in translated-manga/ that has a CBZ."""

    folder_name: str
    page_count: int
    archive_size: int
    # When the CBZ was written. This is the object's creation time: marking a
    # download patches metadata, which moves `updated` but not this.
    translated_at: datetime | None
    downloaded_at: datetime | None


class FolderExistsError(ValueError):
    """A ZIP upload's raw-manga/ folder already exists."""

    def __init__(self, folder_name: str) -> None:
        super().__init__(
            f'Folder "{folder_name}" already exists in raw-manga/. '
            "Delete it first, then upload again."
        )
        self.folder_name = folder_name


def _get_credentials() -> service_account.Credentials:
    """Decode GCP_SERVICE_ACCOUNT_BASE64 env var into credentials."""
    b64 = os.getenv("GCP_SERVICE_ACCOUNT_BASE64", "")
    if not b64:
        raise ValueError(
            "GCP_SERVICE_ACCOUNT_BASE64 is not set. "
            "Please set it in your .env file."
        )
    try:
        sa_json = base64.b64decode(b64)
        sa_info = json.loads(sa_json)
    except Exception as e:
        raise ValueError(f"Failed to decode GCP_SERVICE_ACCOUNT_BASE64: {e}") from e
    return service_account.Credentials.from_service_account_info(sa_info)


def _get_bucket_name() -> str:
    """Return the configured bucket name or the default."""
    return os.getenv("GCP_BUCKET_NAME", "").strip() or _DEFAULT_BUCKET_NAME


def get_gcs_client() -> storage.Client:
    """Create an authenticated GCS client."""
    credentials = _get_credentials()
    return storage.Client(credentials=credentials, project=credentials.project_id)


def get_bucket() -> storage.Bucket:
    """Get the configured GCS bucket."""
    client = get_gcs_client()
    bucket_name = _get_bucket_name()
    return client.bucket(bucket_name)


def _transfer_all(transfer: Callable[[_T], _R], items: Iterable[_T]) -> list[_R]:
    """Run `transfer` on every item in parallel; results keep the items' order.

    The first error is raised, and transfers that have not started are dropped.
    """
    with ThreadPoolExecutor(max_workers=_TRANSFER_WORKERS) as pool:
        futures = [pool.submit(transfer, item) for item in items]
        try:
            return [future.result() for future in futures]
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def folder_exists(folder_name: str) -> bool:
    """Check if a manga folder exists under raw-manga/."""
    client = get_gcs_client()
    bucket_name = _get_bucket_name()
    bucket = client.bucket(bucket_name)

    prefix = f"{_RAW_PREFIX}/{folder_name}/"
    blobs = client.list_blobs(bucket, prefix=prefix, max_results=1)
    return any(True for _ in blobs)


def search_raw_folders(query: str) -> list[str]:
    """
    Folders under raw-manga/ whose name contains `query`, ignoring case.

    An exact match comes first, the rest follow in natural order. One
    delimiter listing of the prefix returns only folder names, not pages.
    """
    needle = query.strip().casefold()
    if not needle:
        return []
    client = get_gcs_client()
    bucket = client.bucket(_get_bucket_name())
    prefix = f"{_RAW_PREFIX}/"

    blobs = client.list_blobs(bucket, prefix=prefix, delimiter="/")
    for _ in blobs:  # folder prefixes are only filled in while iterating
        pass
    folders = [
        folder_prefix[len(prefix) :].rstrip("/") for folder_prefix in blobs.prefixes
    ]
    matches = [name for name in folders if name and needle in name.casefold()]
    exact = query.strip()
    matches.sort(key=lambda name: (name != exact, _natural_key(name)))
    return matches


def list_images_in_folder(folder_name: str) -> list[str]:
    """List image filenames in a raw-manga/<folder_name>/ directory."""
    client = get_gcs_client()
    bucket_name = _get_bucket_name()
    bucket = client.bucket(bucket_name)

    prefix = f"{_RAW_PREFIX}/{folder_name}/"
    blobs = client.list_blobs(bucket, prefix=prefix)

    images = []
    for blob in blobs:
        name = blob.name[len(prefix) :]
        # Skip subdirectories or empty names
        if not name or "/" in name:
            continue
        ext = Path(name).suffix.lower()
        if ext in _IMAGE_EXTENSIONS:
            images.append(name)

    return sorted(images)


def download_images(
    folder_name: str,
    filenames: list[str],
    local_dir: Path,
) -> list[Path]:
    """
    Download images from raw-manga/<folder_name>/ to a local directory.

    Returns list of local file paths for successfully downloaded images.
    """
    bucket = get_bucket()
    download_dir = local_dir / "raw" / folder_name
    download_dir.mkdir(parents=True, exist_ok=True)

    def _download(filename: str) -> Path | None:
        blob_path = f"{_RAW_PREFIX}/{folder_name}/{filename}"
        local_path = download_dir / filename
        try:
            bucket.blob(blob_path).download_to_filename(str(local_path))
        except Exception as e:
            logger.error("Failed to download %s: %s", blob_path, e)
            return None
        logger.info("Downloaded: %s", blob_path)
        return local_path

    return [path for path in _transfer_all(_download, filenames) if path is not None]


def upload_translated_images(
    folder_name: str,
    translated_paths: list[Path],
) -> None:
    """Upload translated images to translated-manga/<folder_name>/."""
    bucket = get_bucket()

    def _upload(local_path: Path) -> None:
        blob_path = f"{_TRANSLATED_PREFIX}/{folder_name}/{local_path.name}"
        bucket.blob(blob_path).upload_from_filename(str(local_path))
        logger.info("Uploaded: %s", blob_path)

    _transfer_all(_upload, translated_paths)


def zip_folder_name(filename: str) -> str:
    """
    Turn a ZIP filename into its raw-manga/ folder name.

    The name is kept exactly as the user wrote it (brackets, spaces, unicode
    and so on are all valid in GCS object names). Unsafe path components and
    control characters are rejected; percent-sequences (e.g. `%20`) and
    stripped encodings (e.g. `5B`) are never decoded or guessed.
    """
    if not isinstance(filename, str):
        raise ValueError("ZIP filename must be a string.")
    if any(ord(char) < 32 or ord(char) == 127 for char in filename):
        raise ValueError("ZIP filename must not contain control characters.")

    raw = filename.strip()
    if "/" in raw or "\\" in raw:
        raise ValueError("ZIP filename must not contain '/' or '\\'.")
    if raw in {".", ".."}:
        raise ValueError("ZIP filename must not be empty.")

    name = raw
    if name.lower().endswith(".zip"):
        name = name[: -len(".zip")]
    name = name.strip()

    if not name or name in {".", ".."}:
        raise ValueError("ZIP filename must not be empty.")
    return name


def upload_raw_manga_zip(
    zip_path: Path,
    local_dir: Path,
    original_filename: str | None = None,
    replace: bool = False,
) -> tuple[str, int]:
    """
    Upload ZIP contents to raw-manga/<zip-name>/ in GCS.

    If the folder already exists this raises FolderExistsError, unless
    `replace` is set: then the folder's raw pages and translated output are
    deleted first, once the ZIP has been extracted, so a bad ZIP never removes
    the old folder.

    `original_filename` is the name the user uploaded. Gradio strips characters
    such as `[` and `]` from the stored temp file, so the folder name comes from
    the original name when it is known, and from `zip_path` otherwise.

    The ZIP is copied into local_dir for extraction, then both the copied ZIP and
    extracted files are always cleaned up from local storage.

    Returns:
        tuple[str, int]: (folder_name, uploaded_file_count)
    """
    if zip_path.suffix.lower() != ".zip":
        raise ValueError("Only .zip files are allowed.")
    if not zip_path.exists() or not zip_path.is_file():
        raise ValueError("ZIP file was not found.")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("Uploaded file is not a valid ZIP archive.")

    if original_filename is not None:
        folder_name = zip_folder_name(original_filename)
    else:
        folder_name = zip_folder_name(zip_path.name)
    exists = folder_exists(folder_name)
    if exists and not replace:
        raise FolderExistsError(folder_name)

    # The local temp path never uses the folder name, so any character the
    # user's filename holds is safe here.
    upload_root = local_dir / "raw-upload-temp" / uuid.uuid4().hex
    extracted_dir = upload_root / "extracted"
    copied_zip_path = upload_root / "upload.zip"

    bucket = get_bucket()

    try:
        extracted_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zip_path, copied_zip_path)

        with zipfile.ZipFile(copied_zip_path, "r") as archive:
            for member in archive.infolist():
                member_path = Path(member.filename)

                if member.is_dir():
                    continue
                if member_path.is_absolute() or ".." in member_path.parts:
                    raise ValueError(
                        f"ZIP contains unsafe path: {member.filename}"
                    )

                destination = extracted_dir / member_path
                destination.parent.mkdir(parents=True, exist_ok=True)

                with archive.open(member, "r") as src, destination.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

        files_to_upload = [p for p in extracted_dir.rglob("*") if p.is_file()]
        if not files_to_upload:
            raise ValueError("ZIP archive does not contain any files.")

        if exists:
            raw_deleted, translated_deleted = delete_manga_folder(folder_name)
            logger.info(
                "Replacing %s: deleted %d raw and %d translated file(s)",
                folder_name, raw_deleted, translated_deleted,
            )

        def _upload(local_file: Path) -> None:
            relative_path = local_file.relative_to(extracted_dir).as_posix()
            blob_path = f"{_RAW_PREFIX}/{folder_name}/{relative_path}"
            bucket.blob(blob_path).upload_from_filename(str(local_file))
            logger.info("Uploaded raw file: %s", blob_path)

        _transfer_all(_upload, files_to_upload)
        return folder_name, len(files_to_upload)
    finally:
        if upload_root.exists():
            shutil.rmtree(upload_root, ignore_errors=True)
            logger.info("Cleaned up local upload temp directory: %s", upload_root)


def _delete_prefix(folder_name: str, prefix_root: str) -> int:
    """Delete all blobs under <prefix_root>/<folder_name>/ and return deleted count."""
    client = get_gcs_client()
    bucket_name = _get_bucket_name()
    bucket = client.bucket(bucket_name)

    prefix = f"{prefix_root}/{folder_name}/"
    deleted_count = 0
    for blob in client.list_blobs(bucket, prefix=prefix):
        blob.delete()
        deleted_count += 1

    logger.info("Deleted %d blob(s) from %s", deleted_count, prefix)
    return deleted_count


def _normalize_folder_name(folder_name: str) -> str:
    normalized = folder_name.strip().strip("/")
    if not normalized:
        raise ValueError("Folder name is required.")
    return normalized


def delete_manga_folder(folder_name: str) -> tuple[int, int]:
    """
    Delete manga folder from both raw-manga/ and translated-manga/ prefixes.

    Returns:
        tuple[int, int]: (raw_deleted_count, translated_deleted_count)
    """
    normalized = _normalize_folder_name(folder_name)
    raw_deleted = _delete_prefix(normalized, _RAW_PREFIX)
    translated_deleted = _delete_prefix(normalized, _TRANSLATED_PREFIX)
    return raw_deleted, translated_deleted


def delete_translated_folder(folder_name: str) -> int:
    """
    Delete a folder's translated pages and CBZ from translated-manga/.

    The raw pages stay, so the folder can be translated again.
    Returns the number of deleted files.
    """
    return _delete_prefix(_normalize_folder_name(folder_name), _TRANSLATED_PREFIX)


def archive_download_name(folder_name: str) -> str:
    """
    File name the browser saves a folder's CBZ under, e.g.
    `[Group] Title 01` -> `[Group] Title 01 - translated.zip`.

    Only the download name changes: the object stays
    translated-manga/<folder>/Chapter.cbz.
    """
    return f"{folder_name}{_DOWNLOAD_SUFFIX}{_DOWNLOAD_EXTENSION}"


def _content_disposition(file_name: str) -> str:
    """
    `attachment` header that keeps the exact name in every browser (RFC 6266):
    an ASCII fallback plus the UTF-8 `filename*` form modern browsers prefer.
    """
    fallback = "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else "_" for c in file_name)
    return f"attachment; filename=\"{fallback}\"; filename*=UTF-8''{quote(file_name, safe='')}"


def _signed_archive_url(blob: storage.Blob, folder_name: str, ttl_hours: int) -> str:
    """Signed GET URL for a folder's CBZ that downloads under its readable name."""
    return blob.generate_signed_url(
        version="v4",
        expiration=timedelta(hours=ttl_hours),
        method="GET",
        response_disposition=_content_disposition(archive_download_name(folder_name)),
    )


def generate_download_url(
    folder_name: str,
    local_pages: Iterable[Path] = (),
    ttl_hours: int = 24,
) -> str:
    """
    Generate a presigned download URL for translated manga.

    Zips all files in translated-manga/<folder_name>/, uploads the zip,
    and returns a signed URL valid for `ttl_hours`. `local_pages` are pages
    this run just uploaded: they are read from disk, and only the folder's
    other pages (from earlier runs) are downloaded.
    """
    client = get_gcs_client()
    bucket_name = _get_bucket_name()
    bucket = client.bucket(bucket_name)

    prefix = f"{_TRANSLATED_PREFIX}/{folder_name}/"
    blobs = list(client.list_blobs(bucket, prefix=prefix))
    image_blobs = []
    for blob in blobs:
        filename = blob.name[len(prefix) :]
        if not filename or "/" in filename:
            continue
        ext = Path(filename).suffix.lower()
        if ext in _IMAGE_EXTENSIONS:
            image_blobs.append(blob)

    if not image_blobs:
        raise ValueError(f"No translated images found for '{folder_name}'")

    local_by_name = {path.name: path for path in local_pages}

    def _read(blob: storage.Blob) -> bytes:
        local_path = local_by_name.get(blob.name[len(prefix) :])
        return local_path.read_bytes() if local_path else blob.download_as_bytes()

    pages = _transfer_all(_read, image_blobs)

    # Create zip in memory
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for blob, data in zip(image_blobs, pages):
            zf.writestr(blob.name[len(prefix) :], data)

    zip_buffer.seek(0)

    zip_blob_path = f"{_TRANSLATED_PREFIX}/{folder_name}/{_ARCHIVE_NAME}"
    zip_blob = bucket.blob(zip_blob_path)
    zip_blob.upload_from_file(zip_buffer, content_type="application/zip")
    logger.info("Uploaded cbz: %s", zip_blob_path)

    return _signed_archive_url(zip_blob, folder_name, ttl_hours)


def _natural_key(name: str) -> list[int | str]:
    """Sort key so that page 2 comes before page 10."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def list_translated_archives() -> list[TranslatedArchive]:
    """
    List every folder in translated-manga/ that has a CBZ, newest first.

    One listing of the prefix gives the page count, CBZ size, update time and
    the "downloaded" mark for every folder.
    """
    client = get_gcs_client()
    bucket = client.bucket(_get_bucket_name())
    prefix = f"{_TRANSLATED_PREFIX}/"

    page_counts: dict[str, int] = {}
    archives: dict[str, storage.Blob] = {}
    for blob in client.list_blobs(bucket, prefix=prefix):
        folder_name, _, filename = blob.name[len(prefix) :].partition("/")
        # Only files directly inside a folder count.
        if not folder_name or not filename or "/" in filename:
            continue
        if filename == _ARCHIVE_NAME:
            archives[folder_name] = blob
        elif Path(filename).suffix.lower() in _IMAGE_EXTENSIONS:
            page_counts[folder_name] = page_counts.get(folder_name, 0) + 1

    result = [
        TranslatedArchive(
            folder_name=folder_name,
            page_count=page_counts.get(folder_name, 0),
            archive_size=blob.size or 0,
            translated_at=blob.time_created,
            downloaded_at=_parse_timestamp((blob.metadata or {}).get(_DOWNLOADED_AT_KEY)),
        )
        for folder_name, blob in archives.items()
    ]
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    result.sort(key=lambda archive: archive.translated_at or oldest, reverse=True)
    return result


def translated_page_urls(folder_name: str, ttl_minutes: int = 60) -> list[tuple[str, str]]:
    """
    Return (filename, signed URL) for every translated page of a folder.

    Pages are in reading order. The URLs let the browser load the pages
    straight from the bucket for the preview.
    """
    client = get_gcs_client()
    bucket = client.bucket(_get_bucket_name())
    prefix = f"{_TRANSLATED_PREFIX}/{folder_name}/"

    pages: list[storage.Blob] = []
    for blob in client.list_blobs(bucket, prefix=prefix):
        filename = blob.name[len(prefix) :]
        if filename and "/" not in filename and Path(filename).suffix.lower() in _IMAGE_EXTENSIONS:
            pages.append(blob)
    pages.sort(key=lambda blob: _natural_key(blob.name[len(prefix) :]))

    expiration = timedelta(minutes=ttl_minutes)
    return [
        (
            blob.name[len(prefix) :],
            blob.generate_signed_url(version="v4", expiration=expiration, method="GET"),
        )
        for blob in pages
    ]


def mark_archive_downloaded(folder_name: str) -> None:
    """
    Record on the folder's CBZ that its download link was handed out.

    This is best effort: a failure is logged and never blocks the download.
    A new translation run replaces the CBZ, which clears the mark.
    """
    try:
        bucket = get_bucket()
        blob = bucket.get_blob(f"{_TRANSLATED_PREFIX}/{folder_name}/{_ARCHIVE_NAME}")
        if blob is None:
            return
        blob.metadata = {
            **(blob.metadata or {}),
            _DOWNLOADED_AT_KEY: datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        blob.patch()
    except Exception as e:
        logger.warning("Could not mark %s as downloaded: %s", folder_name, e)


def archive_download_url(folder_name: str, ttl_hours: int = 24) -> str:
    """
    Return a signed URL for a folder's existing CBZ and mark it downloaded.

    Unlike generate_download_url this does not rebuild the archive.
    """
    bucket = get_bucket()
    blob = bucket.get_blob(f"{_TRANSLATED_PREFIX}/{folder_name}/{_ARCHIVE_NAME}")
    if blob is None:
        raise ValueError(f'No CBZ found for "{folder_name}" in translated-manga/.')
    url = _signed_archive_url(blob, folder_name, ttl_hours)
    mark_archive_downloaded(folder_name)
    return url


def cleanup_local_files(local_dir: Path, folder_name: str) -> None:
    """Remove downloaded raw and translated local files after upload."""
    raw_dir = local_dir / "raw" / folder_name
    translated_dir = local_dir / "translated" / folder_name
    for d in [raw_dir, translated_dir]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
            logger.info("Cleaned up local directory: %s", d)

    # Also clean up empty parent dirs
    for parent in [local_dir / "raw", local_dir / "translated"]:
        if parent.exists() and not any(parent.iterdir()):
            parent.rmdir()

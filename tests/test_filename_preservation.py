"""Isolated regression tests for ZIP filename preservation across upload, queue, library, and download."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import gradio as gr
from gradio.data_classes import FileData, ListFiles
from gradio_client import utils as client_utils

from main import gcp_storage
from main.ui import gradio_app
from main.ui.translation_queue import TranslationQueue


def _make_synthetic_zip(path: Path, members: dict[str, bytes] | None = None) -> Path:
    """Create a tiny valid synthetic ZIP archive on disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = members or {"001.png": b"\x89PNG\r\n\x1a\nfake"}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in contents.items():
            zf.writestr(name, data)
    return path


class _FakeBlob:
    def __init__(self, bucket: _FakeBucket, name: str) -> None:
        self._bucket = bucket
        self.name = name

    @property
    def _record(self) -> dict | None:
        return self._bucket.blobs.get(self.name)

    @property
    def size(self) -> int:
        rec = self._record
        return len(rec["data"]) if rec else 0

    @property
    def time_created(self) -> datetime | None:
        rec = self._record
        return rec["created"] if rec else None

    @property
    def metadata(self) -> dict | None:
        rec = self._record
        return dict(rec["metadata"]) if rec and rec["metadata"] is not None else None

    @metadata.setter
    def metadata(self, value: dict | None) -> None:
        rec = self._record
        if rec is not None:
            rec["metadata"] = dict(value) if value is not None else {}

    def upload_from_filename(self, filename: str) -> None:
        self._bucket.blobs[self.name] = {
            "data": Path(filename).read_bytes(),
            "created": datetime.now(timezone.utc),
            "metadata": {},
            "content_type": None,
        }

    def upload_from_file(self, file_obj: io.BytesIO, content_type: str | None = None) -> None:
        self._bucket.blobs[self.name] = {
            "data": file_obj.read(),
            "created": datetime.now(timezone.utc),
            "metadata": {},
            "content_type": content_type,
        }

    def download_as_bytes(self) -> bytes:
        return self._bucket.blobs[self.name]["data"]

    def download_to_filename(self, filename: str) -> None:
        Path(filename).write_bytes(self._bucket.blobs[self.name]["data"])

    def delete(self) -> None:
        self._bucket.blobs.pop(self.name, None)

    def patch(self) -> None:
        pass

    def generate_signed_url(
        self,
        *,
        version: str,
        expiration,
        method: str,
        response_disposition: str | None = None,
    ) -> str:
        self._bucket.signed_requests.append(
            {
                "blob": self.name,
                "version": version,
                "method": method,
                "response_disposition": response_disposition,
            }
        )
        return f"https://fake-gcs.local/{self.name}?disposition={response_disposition or ''}"


class _FakeBlobList(list):
    def __init__(self, items, prefixes=()):
        super().__init__(items)
        self.prefixes = set(prefixes)


class _FakeBucket:
    def __init__(self) -> None:
        self.blobs: dict[str, dict] = {}
        self.signed_requests: list[dict] = []

    def blob(self, name: str) -> _FakeBlob:
        return _FakeBlob(self, name)

    def get_blob(self, name: str) -> _FakeBlob | None:
        if name not in self.blobs:
            return None
        return _FakeBlob(self, name)


class _FakeClient:
    def __init__(self, bucket: _FakeBucket) -> None:
        self._bucket = bucket

    def bucket(self, _name: str) -> _FakeBucket:
        return self._bucket

    def list_blobs(
        self,
        bucket: _FakeBucket,
        prefix: str = "",
        delimiter: str | None = None,
        max_results: int | None = None,
    ) -> _FakeBlobList:
        matched = []
        prefixes = set()
        for name in sorted(bucket.blobs):
            if not name.startswith(prefix):
                continue
            rest = name[len(prefix) :]
            if delimiter and delimiter in rest:
                folder = rest.split(delimiter, 1)[0]
                prefixes.add(f"{prefix}{folder}{delimiter}")
            else:
                matched.append(_FakeBlob(bucket, name))
        if max_results is not None:
            matched = matched[:max_results]
        return _FakeBlobList(matched, prefixes=prefixes)


class _NoStartQueue(TranslationQueue):
    """In-memory TranslationQueue that never spawns background translation threads."""

    def _ensure_worker(self) -> None:
        return


def _find_app_handlers(app: gr.Blocks):
    """Locate upload_zips, confirm_replace, and upload_zip_file on a fresh Blocks app."""
    upload_dep = next(
        dep for dep in app.fns.values() if any(isinstance(c, gr.File) for c in dep.inputs)
    )
    file_comp = next(c for c in upload_dep.inputs if isinstance(c, gr.File))
    replace_dep = next(
        dep
        for dep in app.fns.values()
        if dep._id != upload_dep._id
        and len(dep.outputs) == len(upload_dep.outputs)
        and dep.outputs[-1] is upload_dep.outputs[-1]
    )
    return file_comp, upload_dep, replace_dep


class TestZipFolderNameValidation(unittest.TestCase):
    def test_preserves_unicode_punctuation_and_literal_percent(self) -> None:
        name = "[Studio] 日本語 — A’s & B 100%20.zip"
        self.assertEqual(
            gcp_storage.zip_folder_name(name),
            "[Studio] 日本語 — A’s & B 100%20",
        )

    def test_never_decodes_legacy_stripped_or_percent_sequences(self) -> None:
        self.assertEqual(
            gcp_storage.zip_folder_name("5BStudio5D20Title.zip"),
            "5BStudio5D20Title",
        )
        self.assertEqual(
            gcp_storage.zip_folder_name("%5BStudio%5D%20Title.zip"),
            "%5BStudio%5D%20Title",
        )

    def test_rejects_unsafe_path_components_and_control_chars(self) -> None:
        bad_names = [
            "../evil.zip",
            "..\\evil.zip",
            "/etc/passwd.zip",
            "dir/sub.zip",
            "dir\\sub.zip",
            "a/../b.zip",
            "C:\\manga\\title.zip",
            ".",
            "..",
            ".zip",
            "..zip",
            "...zip",
            "",
            "   ",
            "bad\x00name.zip",
            "bad\nname.zip",
            "trailing.zip\r",
        ]
        for bad in bad_names:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    gcp_storage.zip_folder_name(bad)

    def test_upload_raw_manga_zip_rejects_explicit_empty_original_filename(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zip_path = _make_synthetic_zip(Path(td) / "valid.zip")
            with self.assertRaises(ValueError):
                gcp_storage.upload_raw_manga_zip(
                    zip_path=zip_path,
                    local_dir=Path(td),
                    original_filename="",
                )


class TestGradioFilenamePreservationEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.bucket = _FakeBucket()
        self.client = _FakeClient(self.bucket)
        self.queue = _NoStartQueue()

        self._patches = [
            patch.object(gcp_storage, "get_gcs_client", return_value=self.client),
            patch.object(gcp_storage, "get_bucket", return_value=self.bucket),
            patch.object(gradio_app, "translation_queue", self.queue),
            patch.object(gradio_app.settings, "output_dir", self.tmp_dir / "output"),
        ]
        for p in self._patches:
            p.start()

        self.app, _, _ = gradio_app.create_app()
        self.file_comp, self.upload_dep, self.replace_dep = _find_app_handlers(self.app)

    def tearDown(self) -> None:
        for p in reversed(self._patches):
            p.stop()
        self._tmp.cleanup()

    def _run_upload(self, file_entries: list[FileData], add_to_queue: bool = True):
        processed = self.file_comp.preprocess(ListFiles(root=file_entries))
        outputs = list(self.upload_dep.fn(True, processed, add_to_queue))
        self.assertTrue(outputs, "upload_zips should yield at least one update")
        return outputs[-1]

    def test_upload_result_output_is_appended_without_breaking_indices(self) -> None:
        self.assertEqual(len(self.upload_dep.outputs), 14)
        result_comp = self.upload_dep.outputs[13]
        self.assertIsInstance(result_comp, gr.JSON)
        self.assertEqual(result_comp.elem_id, "mt-upload-result")

    def test_unicode_brackets_punctuation_and_literal_percent_full_lifecycle(self) -> None:
        orig_name = "[Studio] 日本語 — A’s & B 100%20.zip"
        expected_folder = "[Studio] 日本語 — A’s & B 100%20"
        sanitized = client_utils.strip_invalid_filename_characters(orig_name)
        self.assertNotEqual(sanitized, orig_name)
        cache_path = _make_synthetic_zip(self.tmp_dir / "cache" / "h1" / sanitized)

        final = self._run_upload(
            [FileData(path=str(cache_path), orig_name=orig_name)],
            add_to_queue=True,
        )

        # Backwards-compatible HTML status (escaped) and separate error output.
        status_html = final[1]["value"]
        error_html = final[2]["value"]
        self.assertIn(
            "raw-manga/<b>[Studio] 日本語 — A’s &amp; B 100%20</b>/",
            status_html,
        )
        self.assertIn("and queued it.", status_html)
        self.assertEqual(error_html, "")

        # Machine-readable JSON output exposes exact unescaped folder.
        result_json = final[13]
        self.assertEqual(result_json["replace"], False)
        self.assertEqual(result_json["conflicts"], [])
        self.assertEqual(result_json["failures"], [])
        self.assertEqual(
            result_json["accepted"],
            [
                {
                    "original_filename": orig_name,
                    "folder": expected_folder,
                    "file_count": 1,
                    "queued": True,
                    "replaced": False,
                    "name_source": "orig_name",
                }
            ],
        )

        # Raw upload in GCS uses the exact folder name.
        self.assertIn(f"raw-manga/{expected_folder}/001.png", self.bucket.blobs)

        # Queue job uses the exact folder name.
        jobs = self.queue.snapshot()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].folder_name, expected_folder)
        self.assertEqual(jobs[0].pages, ["001.png"])

        # Translated upload, CBZ creation, library listing, and download all use the exact folder.
        translated_page = self.tmp_dir / "translated_001.png"
        translated_page.write_bytes(b"\x89PNG\r\n\x1a\ntranslated")
        gcp_storage.upload_translated_images(expected_folder, [translated_page])
        gcp_storage.generate_download_url(expected_folder, [translated_page])

        self.assertIn(f"translated-manga/{expected_folder}/Chapter.cbz", self.bucket.blobs)

        archives = gcp_storage.list_translated_archives()
        self.assertEqual([a.folder_name for a in archives], [expected_folder])

        gcp_storage.archive_download_url(expected_folder)
        last_signed = self.bucket.signed_requests[-1]
        self.assertEqual(last_signed["blob"], f"translated-manga/{expected_folder}/Chapter.cbz")
        disposition = last_signed["response_disposition"]
        self.assertIn("filename*=UTF-8''", disposition)
        encoded_utf8 = disposition.split("filename*=UTF-8''", 1)[1]
        self.assertEqual(
            unquote(encoded_utf8),
            f"{expected_folder} - translated.zip",
        )

    def test_two_different_names_sharing_sanitized_basename_and_even_same_cache_path(self) -> None:
        name_a = "[Studio] Title.zip"
        name_b = "(Studio) Title.zip"
        sanitized_a = client_utils.strip_invalid_filename_characters(name_a)
        sanitized_b = client_utils.strip_invalid_filename_characters(name_b)
        self.assertEqual(sanitized_a, sanitized_b)

        # Identical bytes -> Gradio caches both at the exact same path.
        shared_cache = _make_synthetic_zip(self.tmp_dir / "cache" / "samehash" / sanitized_a)

        final = self._run_upload(
            [
                FileData(path=str(shared_cache), orig_name=name_a),
                FileData(path=str(shared_cache), orig_name=name_b),
            ],
            add_to_queue=True,
        )

        result_json = final[13]
        self.assertEqual(result_json["conflicts"], [])
        self.assertEqual(result_json["failures"], [])
        self.assertEqual(
            [item["folder"] for item in result_json["accepted"]],
            ["[Studio] Title", "(Studio) Title"],
        )
        self.assertIn("raw-manga/[Studio] Title/001.png", self.bucket.blobs)
        self.assertIn("raw-manga/(Studio) Title/001.png", self.bucket.blobs)
        self.assertEqual(
            [job.folder_name for job in self.queue.snapshot()],
            ["[Studio] Title", "(Studio) Title"],
        )

    def test_missing_orig_name_is_rejected_explicitly_before_any_collision(self) -> None:
        cache_a = _make_synthetic_zip(self.tmp_dir / "cache" / "h1" / "Studio Title.zip")
        cache_b = _make_synthetic_zip(self.tmp_dir / "cache" / "h2" / "Studio Title.zip")
        valid_cache = _make_synthetic_zip(self.tmp_dir / "cache" / "h3" / "Valid Title.zip")

        final = self._run_upload(
            [
                FileData(path=str(cache_a), orig_name=None),
                FileData(path=str(cache_b), orig_name="   "),
                FileData(path=str(valid_cache), orig_name="[Valid] Title.zip"),
            ],
            add_to_queue=True,
        )

        # Valid file still succeeds; missing-metadata files fail explicitly and separately.
        self.assertIn("raw-manga/<b>[Valid] Title</b>/", final[1]["value"])
        self.assertIn("missing original filename metadata", final[2]["value"].lower())
        self.assertNotIn("raw-manga/Studio Title/001.png", self.bucket.blobs)

        result_json = final[13]
        self.assertEqual([a["folder"] for a in result_json["accepted"]], ["[Valid] Title"])
        self.assertEqual(result_json["conflicts"], [])
        self.assertEqual(len(result_json["failures"]), 2)
        self.assertTrue(all(f["code"] == "missing_orig_name" for f in result_json["failures"]))
        self.assertTrue(all(f["folder"] is None for f in result_json["failures"]))

    def test_legacy_encoded_cache_path_uses_orig_name_or_rejects_without_guessing(self) -> None:
        legacy_sanitized = client_utils.strip_invalid_filename_characters(
            "%5BStudio%5D%20Title.zip"
        )
        self.assertEqual(legacy_sanitized, "5BStudio5D20Title.zip")
        legacy_cache = _make_synthetic_zip(self.tmp_dir / "cache" / "legacy" / legacy_sanitized)

        # Case 1: intact orig_name overrides the mangled cache path.
        final_ok = self._run_upload(
            [FileData(path=str(legacy_cache), orig_name="[Studio] Title.zip")],
            add_to_queue=True,
        )
        self.assertEqual(
            [a["folder"] for a in final_ok[13]["accepted"]],
            ["[Studio] Title"],
        )
        self.assertNotIn("raw-manga/5BStudio5D20Title/001.png", self.bucket.blobs)

        # Case 2: missing orig_name is rejected explicitly; never guesses/decodes 5B or uploads 5B...
        final_missing = self._run_upload(
            [FileData(path=str(legacy_cache), orig_name=None)],
            add_to_queue=True,
        )
        self.assertEqual(final_missing[13]["accepted"], [])
        self.assertEqual(len(final_missing[13]["failures"]), 1)
        self.assertEqual(final_missing[13]["failures"][0]["code"], "missing_orig_name")
        self.assertEqual(final_missing[13]["failures"][0]["cache_name"], "5BStudio5D20Title.zip")
        self.assertNotIn("raw-manga/5BStudio5D20Title/001.png", self.bucket.blobs)

    def test_unsafe_orig_name_and_intra_batch_duplicate_are_rejected_separately(self) -> None:
        z1 = _make_synthetic_zip(self.tmp_dir / "cache" / "u1" / "evil.zip")
        z2 = _make_synthetic_zip(self.tmp_dir / "cache" / "u2" / "Dup.zip")
        z3 = _make_synthetic_zip(self.tmp_dir / "cache" / "u3" / "Dup.zip")

        final = self._run_upload(
            [
                FileData(path=str(z1), orig_name="../evil.zip"),
                FileData(path=str(z2), orig_name="[Studio] Dup.zip"),
                FileData(path=str(z3), orig_name="[Studio] Dup.ZIP"),
            ],
            add_to_queue=False,
        )

        result_json = final[13]
        self.assertEqual(result_json["accepted"], [])
        self.assertEqual(result_json["conflicts"], [])
        self.assertEqual(
            [f["code"] for f in result_json["failures"]],
            ["invalid_filename", "duplicate_in_batch", "duplicate_in_batch"],
        )
        self.assertEqual(self.bucket.blobs, {})

    def test_replace_confirmation_preserves_exact_original_filename(self) -> None:
        orig_name = "[Studio] 日本語 — Replace & Test.zip"
        expected_folder = "[Studio] 日本語 — Replace & Test"
        sanitized = client_utils.strip_invalid_filename_characters(orig_name)
        zip_v1 = _make_synthetic_zip(
            self.tmp_dir / "cache" / "v1" / sanitized,
            {"001.png": b"v1"},
        )
        zip_v2 = _make_synthetic_zip(
            self.tmp_dir / "cache" / "v2" / sanitized,
            {"001.png": b"v2", "002.png": b"v2"},
        )

        # Initial upload (not queued so replace is allowed).
        first = self._run_upload(
            [FileData(path=str(zip_v1), orig_name=orig_name)],
            add_to_queue=False,
        )
        self.assertEqual([a["folder"] for a in first[13]["accepted"]], [expected_folder])

        # Second upload triggers the existing replace popup with preserved orig_name.
        conflict = self._run_upload(
            [FileData(path=str(zip_v2), orig_name=orig_name)],
            add_to_queue=True,
        )
        replace_modal_update = conflict[10]
        replace_pending = conflict[12]
        self.assertTrue(replace_modal_update["visible"])
        self.assertEqual(replace_pending["files"], [[str(zip_v2), orig_name, expected_folder]])
        self.assertEqual(
            conflict[13]["conflicts"],
            [
                {
                    "original_filename": orig_name,
                    "cache_name": sanitized,
                    "folder": expected_folder,
                    "name_source": "orig_name",
                }
            ],
        )

        # Confirming replace uses the preserved orig_name, replaces files, and queues it.
        replaced = list(self.replace_dep.fn(True, replace_pending))[-1]
        self.assertIn(
            "Replaced raw-manga/<b>[Studio] 日本語 — Replace &amp; Test</b>/ with 2 file(s) and queued it.",
            replaced[1]["value"],
        )
        self.assertEqual(
            replaced[13]["accepted"],
            [
                {
                    "original_filename": orig_name,
                    "folder": expected_folder,
                    "file_count": 2,
                    "queued": True,
                    "replaced": True,
                    "name_source": "orig_name",
                }
            ],
        )
        self.assertEqual(self.bucket.blobs[f"raw-manga/{expected_folder}/001.png"]["data"], b"v2")
        self.assertIn(f"raw-manga/{expected_folder}/002.png", self.bucket.blobs)
        self.assertEqual([j.folder_name for j in self.queue.snapshot()], [expected_folder])

    def test_keep_original_filename_single_listfiles_none_and_blocks_preprocess_data(self) -> None:
        import asyncio
        from gradio.state_holder import SessionState

        z1 = _make_synthetic_zip(self.tmp_dir / "cache" / "d1" / "Studio.zip")
        z2 = _make_synthetic_zip(self.tmp_dir / "cache" / "d2" / "Studio.zip")

        # Single FileData, ListFiles, and None directly on component.preprocess
        single = self.file_comp.preprocess(FileData(path=str(z1), orig_name="[A] One.zip"))
        self.assertEqual([p.orig_name for p in single], ["[A] One.zip"])

        multiple = self.file_comp.preprocess(
            ListFiles(
                root=[
                    FileData(path=str(z1), orig_name="[A] One.zip"),
                    FileData(path=str(z2), orig_name="(B) Two.zip"),
                ]
            )
        )
        self.assertEqual([p.orig_name for p in multiple], ["[A] One.zip", "(B) Two.zip"])
        self.assertIsNone(self.file_comp.preprocess(None))

        # Full Gradio Blocks.preprocess_data with raw wire-format FileData dicts
        state = SessionState(self.app)
        wire_files = [
            {
                "path": str(z1),
                "orig_name": "[Studio] 日本語 — A’s & B 100%20.zip",
                "meta": {"_type": "gradio.FileData"},
            },
            {
                "path": str(z2),
                "orig_name": None,
                "meta": {"_type": "gradio.FileData"},
            },
        ]
        processed_inputs = asyncio.run(
            self.app.preprocess_data(
                self.upload_dep,
                [True, wire_files, True],
                state=state,
                explicit_call=True,
            )
        )
        preprocessed_files = processed_inputs[1]
        self.assertEqual(
            [getattr(p, "orig_name", None) for p in preprocessed_files],
            ["[Studio] 日本語 — A’s & B 100%20.zip", None],
        )


if __name__ == "__main__":
    unittest.main()

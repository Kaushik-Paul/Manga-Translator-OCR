# Product Overview

Manga Translator OCR is an end-to-end pipeline that translates Japanese manga/doujinshi pages into English. It detects speech bubbles, extracts Japanese text via OCR, translates it using an LLM, inpaints the original text, and renders the English translation back onto the page.

## Core Pipeline (in order)
1. **Detection** — `comic-text-detector` ONNX model (on Modal) finds text regions and produces a pixel-level mask; in the same Modal call an RT-DETR-v2 bubble detector (`ogkalu/comic-text-and-bubble-detector`, as in comic-translate) returns speech balloon boxes
2. **OCR** — `manga-ocr` (on Modal) extracts Japanese text from each region (supports vertical text, furigana, varied fonts)
3. **Translation** — Batch call to an OpenAI-compatible LLM endpoint; includes a repair pass for broken outputs
4. **Inpainting** — the ML mask's text is erased with a paper fill plus OpenCV Telea; lettering drawn over the art (no balloon) is then rebuilt with LaMa (on Modal)
5. **Rendering** — PIL renders translated English text into the cleaned bubble using comic fonts

## Entry Points
- **Gradio Web UI** — `main/app.py` — translation with GCP Cloud Storage integration. Folders (or uploaded ZIPs) go into a translation queue that runs one job after another (see "Translation Queue" below). The whole UI sits behind a lock screen (see "Lock Screen" below). A "Library" tab lists every converted CBZ in the bucket with a page preview (see "Translated Library" below)
- **CLI** — `main/cli.py` — batch translation of files or directories

## Deployment Targets
- Hugging Face Spaces (Gradio deploy) or a local run of the UI/CLI
- By default (`TRANSLATION_BACKEND=modal`, `MODEL_BACKEND=modal`), Modal.com runs detection, OCR and LaMa inpainting
- Optional Colab GPU mode (`main/colab/`): set `TRANSLATION_BACKEND=colab` and `COLAB_OAUTH_TOKEN_JSON` in Space secrets so the Space runs autonomously against a shared Colab GPU VM (`/content/pool/` contract shared with `colorizer`, no laptop daemon needed). Falls back to `uv run python -m main.colab.runner --watch` when `COLAB_OAUTH_TOKEN_JSON` is not set. Unsetting `TRANSLATION_BACKEND` reverts immediately to Modal, and deleting `main/colab/` removes the feature cleanly

## Key Constraints
- Source language is Japanese only (`source_lang = "ja"`)
- Translation output must be concise (speech bubble space limits)
- Translated text must use only basic ASCII + standard punctuation (font rendering constraints)
- All translated dialogue is rendered in ALL CAPS (standard manga lettering convention)

# Project Structure

```
manga-translator-ocr/
├── main/                        # All application source code
│   ├── app.py                   # Gradio UI launcher (entry point)
│   ├── cli.py                   # CLI entry point (python -m main.cli)
│   ├── config.py                # Settings dataclass, .env loading, singleton `settings`
│   ├── pipeline.py              # Core orchestrator: detection → OCR → translate → inpaint → render
│   ├── detector.py              # ModalTextDetector (Modal client + mask region extraction), TextRegion dataclass
│   ├── inpainter.py             # ModalInpainter (LaMa Modal client for lettering on the art)
│   ├── ocr.py                   # ModalOCREngine (Modal client + crop preprocessing/scoring)
│   ├── translator.py            # LLM prompting, batch translation, repair pass
│   ├── model_client.py          # OpenAI-compatible chat-completions client
│   ├── renderer.py              # Inpainting (cv2), text rendering (PIL), font/bubble logic
│   ├── gcp_storage.py           # GCS download/upload, presigned URLs, ZIP handling, library listing
│   ├── colab/                   # Optional flag-controlled Colab GPU backend & shared pool
│   │   ├── local_models.py      # Local GPU/CPU detector, batched manga-ocr, LaMa (`MODEL_BACKEND=local`)
│   │   ├── pool.py              # Headless Space-to-Space shared Colab GPU pool client (`/content/pool/`)
│   │   ├── space_dispatcher.py  # Autonomous Space dispatcher + safe idle shutdown timer
│   │   ├── queue.py             # GCS-backed TranslationQueue drop-in (`TRANSLATION_BACKEND=colab`)
│   │   ├── worker.py            # Shared-pool Colab VM coordinator (`/content/pool/gpu.lock`, leases, VRAM handoff)
│   │   ├── gpu_turn.py          # Isolated GPU worker subprocess (`/content/venvs/translator`, `worker.pid`)
│   │   └── runner.py            # Optional local launcher & systemd watcher
│   ├── fonts/                   # Bundled comic fonts (animeace2.otf, CCWildWordsRoman.ttf), tracked in git
│   ├── scripts/                 # Deployment and utility scripts
│   │   ├── modal_ocr_service.py     # Modal CPU OCR service definition
│   │   ├── modal_detector_service.py # Modal detector service definition
│   │   ├── modal_inpaint_service.py  # Modal LaMa inpainting service definition
│   │   └── deploy_space.py          # Deploy to both HF Spaces (holds their README metadata)
│   └── ui/                      # Gradio UI components
│       ├── gradio_app.py        # Full Gradio Blocks app, event handlers, global state
│       ├── pipeline_runner.py   # Generator-based pipeline wrapper for UI progress reporting
│       ├── translation_queue.py # In-memory FIFO of translation jobs with one worker thread
│       ├── scripts.py           # Custom JS for the page head (Library zoom viewer)
│       └── styles.py            # Custom CSS
├── manga_testing/               # Test images (gitignored)
├── AGENTS.md                    # Agent instructions (this file, the single source of truth)
├── FUTURE_FIXES.md              # Known problems and fixes to try next
├── CLAUDE.md                    # Only imports AGENTS.md; do not add content there
├── pyproject.toml               # Project metadata and dependencies
├── .env                         # Local secrets (gitignored in production)
└── .python-version              # Python 3.12
```

## Architecture Patterns

### Singleton Models
`ModalTextDetector` and `ModalOCREngine` both use `__new__`-based singletons. The Modal handle is created on first use via `_ensure_modal()`. Never instantiate these directly in loops.

### Factory Functions
Use factory functions to get the right backend based on config:
- `get_text_detector()` → returns `ModalTextDetector`
- `get_ocr_engine(lang)` → returns `ModalOCREngine`

### Settings Singleton
`from main.config import settings` — always import the singleton, never instantiate `Settings()` directly except in `pipeline_runner.py` where a config override is needed.

### Pipeline Data Flow
`pipeline.py` is the single orchestrator. It uses `RenderTextUnit` dataclass to carry per-region state (source text, translated text, style hint, text color, context region) through the pipeline stages.

### Gradio Global State
`GLOBAL_STATE` dict in `gradio_app.py` holds the workspace (loaded folder, picked pages), shared by every session. Translation jobs live in `translation_queue` (see below); the UI polls it via a `gr.Timer` while jobs are queued or running. Do not block Gradio event handlers with long-running work.
- Gradio 6 quirk: sending `visible=True` to an already visible Column stops its child buttons from hiding again. Only send a container's visibility when it changes (see the `results` key in `render_queue`).

### Translation Queue
- `translation_queue.py` keeps an in-memory FIFO of jobs (folder + pages). One worker thread runs them one at a time, so the next job starts when the previous one finishes. The queue is lost on restart; raw pages stay in the bucket, so lost jobs are just added again.
- "Translate" adds the loaded folder's picked pages to the queue. The "Choose a folder" card also has a ZIP dropzone: dropping ZIPs uploads them straight away and can queue each one with all its pages. The dropzone and Clear are locked while an upload runs. A ZIP whose folder already exists opens a "Replace it?" popup; replacing deletes the old raw pages and translated output (`upload_raw_manga_zip(replace=True)`). A queued or running folder is never replaced. A folder can be in the queue only once at a time, and a queued or running folder cannot be deleted.
- Stop ends a running job after the pages in progress and uploads nothing. Clear empties the workspace and drops finished jobs, never queued or running ones.
- The timer render skips parts that did not change (`queue_render_keys`), so ticks don't redraw the table or log for nothing.

### Lock Screen
The web UI opens on a lock screen and stays hidden until `GRADIO_ACTION_PASSWORD` is entered. After that no action asks for the password again.
- Unlock state is a per-session `gr.State` (`unlocked`), which lives on the server. Every handler that reads or changes data must be wired as `fn=_require_unlocked(handler)` with `unlocked` as its **first** input. Hiding the UI is not protection, because Gradio endpoints can be called directly.
- Handlers that also fire from programmatic value changes (`.change`, timer syncs) should skip locked sessions quietly instead of raising (see `select_images_for_session`, `render_queue_for_session`).
- The browser remembers a device by storing `{"token": HMAC(password)}` in localStorage via `gr.BrowserState`, never the plaintext password. BrowserState does not save falsy values, so clearing it means writing `{"token": ""}`.
- `_require_unlocked` copies the handler's signature and annotations (with `is_unlocked` in front), so special arguments such as `evt: gr.SelectData` still reach a guarded handler. Keep handler annotations resolvable from `gradio_app`'s module globals.

### Translated Library
- Every run writes `translated-manga/<folder>/Chapter.cbz`. Signed links set `Content-Disposition`, so the browser saves it as `<folder> - translated.zip` (`archive_download_name`). The name ends in `.zip`, not `.cbz`: the object is served as `application/zip`, and browsers append `.zip` to a `.cbz` name. `list_translated_archives()` lists the folders that have one, using a single listing of the prefix.
- The table's last three columns (Preview, Download, Delete) are a row's actions. Gradio dataframes can't hold buttons, so `click_library_cell` checks the clicked column: an action cell runs that action, any other cell does nothing. The CSS hides Gradio's cell selection ring and arrows on these tables. Action cells are styled as pills in `styles.py` by column position, so keep the CSS `nth-child` in step with `_LIBRARY_COLUMNS`.
- Delete (a table row's Delete cell, or the preview's Delete button) opens a confirmation popup. It removes `translated-manga/<folder>/` (`delete_translated_folder`); the raw pages go too only when "Also delete the raw pages" is ticked. A queued or running folder cannot be deleted.
- The preview loads pages through short-lived signed URLs (`translated_page_urls`), so the browser fetches them straight from the bucket instead of through the app.
- The preview gallery has no fullscreen button: Gradio's pins the gallery at `100vh`, and on Spaces the iframe is as tall as the whole page, so the image is cropped and can't be scrolled or zoomed. Its "Zoom" toolbar button opens the viewer in `scripts.py` over the gallery instead (scroll, +/-, Ctrl+wheel or pinch, Fit width, Fit page, drag, Esc). Gradio runs no `js` for a gallery's custom buttons, so the script catches the click itself. Avoid `vh` and `position: fixed` sizing in the UI for the same reason: `styles.py` uses pixel sizes only. Popups are still a fixed overlay, so inside an iframe `scripts.py` moves the card next to the click or drop that opened it (the app can't read the parent page's scroll position); without that, a popup on a long page opens in the middle of the whole iframe, off screen.
- "Downloaded" is a `downloaded-at` custom metadata key on the CBZ. The app sets it whenever it hands out the CBZ's link, from the Library tab or from a job's download button in the queue. A new run replaces the CBZ, which clears the mark. Patching metadata moves the object's `updated` time, so the translated time shown is `time_created`.

### Parallelism
- Multiple pages: `pipeline.map_pages` keeps up to `MODAL_MAX_PARALLEL_PAGES` pages in work and starts the next one as soon as one finishes, once for detection + OCR and once for translation + rendering (see "Chapter notes")
- Multiple OCR sub-regions per page: parallel Modal calls (3 workers max)
- LLM translation API: bounded by `BoundedSemaphore` (`TRANSLATION_MAX_CONCURRENT_CALLS`)

## Code Style Conventions
- `from __future__ import annotations` at the top of every module
- Type hints throughout; use `NDArray` from `numpy.typing` for numpy arrays
- Dataclasses (`@dataclass`) for structured data (e.g. `TextRegion`, `RenderTextUnit`, `Settings`)
- Logging via `logging.getLogger(__name__)` — never use `print()`
- Image arrays are BGR (OpenCV convention) internally; convert to RGB only for PIL operations
- All font paths resolved at module load time via `_find_font()` — never hardcode absolute paths

## Testing Policy
- Do not add new tests while implementing fixes, features, refactors, or any other work in this repository.
- Do not create test files or add test cases to existing files unless the user explicitly asks for tests in the current task.

## Pull Requests and Releases
- Split a task into several small PRs instead of one big one. Each PR covers one concern (for example a storage change, a backend feature, the UI on top of it) and works on its own, so it can be reviewed and merged by itself.
- Branch every PR from `master` unless it needs another PR's code. Then stack it: branch from that PR's branch, set that branch as the PR's base, and say so in the PR description. When the lower PR is merged, retarget the stacked PR to `master` (`gh pr edit <n> --base master`) **before** its base branch is deleted: GitHub closes a PR whose base branch is gone. So merge the lower PR without `--delete-branch`, retarget, then delete the branch.
- Merge every PR into `master` yourself as soon as it is open and checked (`gh pr merge <n> --merge`, a merge commit like the earlier PRs). Do not wait for a review or ask first. Merge stacked PRs in order, lowest first.
- Deploy once, at the end: when every PR of the task is merged, redeploy any changed Modal service to every Modal account (see "Deploying Modal services"), then update **both** Hugging Face Spaces from a clean, up-to-date `master` (see "Deploying to Hugging Face Spaces"). Do not deploy after each PR.

# Improving Translation Quality

Most requests are "these pages look wrong, fix it". A request can be as short as a test set, some page numbers and the symptom. These rules fill in the rest.

## Test data
- Raw pages: `manga_testing/<set>/` (for example `manga_testing/dosei/12.webp`). The user's translated output for a set, when present, is in `output/<set>/`. Both folders are gitignored, so search tools may skip them: list them with the shell and open the images directly to look at them.
- Write your own runs to a new folder per experiment, for example `uv run python -m main.cli --input manga_testing/dosei/12.webp manga_testing/dosei/14.webp --output output/<task>-after/`.
- Reference implementations worth reading: [manga-image-translator](https://github.com/zyddnys/manga-image-translator) and [comic-translate](https://github.com/ogkalu2/comic-translate) (parts of `renderer.py` follow comic-translate). If you need their code, clone them **outside the repository**, for example in a scratch directory. A clone inside the repo would be untracked, and the deploy script refuses to run with untracked files.

## Cost limits
Every page costs Modal compute and LLM tokens, and takes time.
- Never translate a whole folder. Use **at most 5 pages per run**: the reported pages plus a few others from different sets, to catch regressions.
- Re-run only the pages a change can affect.

## Quality rules (check every result against all of them)
1. Translated text fits inside its bubble. It must not spill outside, be clipped, or hide behind the bubble outline.
2. Text size follows the bubble. A big bubble must not get tiny text, but never shrink text until it is hard to read.
3. Never break a word across lines with a hyphen. This bug was fixed once; do not bring it back.
4. One bubble gets one translation. Adjacent bubbles must not be merged into one.
5. No empty bubbles. If Japanese text was erased, a translation must be drawn in its place. The `Page coverage: detected=…, OCR=…, rendered=…, OCR-empty=…, OCR-unsure=…, render-failed=…, filtered=…` log line shows where units were lost.
6. Erase cleanly. No leftover ink, outlines or halos under the new text. Sound effects and big lettering are either fully replaced or left alone, never half erased.

## Future fixes
`FUTURE_FIXES.md` in the project root lists known problems worth fixing later, each with an example page and a likely fix. Keep it current on every fix run:
- Check it before starting quality work.
- File every entry under a severity heading: `High`, `Medium` or `Low` (defined at the top of the file). Most valuable first within a severity. When new findings change how bad an entry is, move it. Unless the user picks one, work on High entries first.
- **Update once per run, not after each individual fix:** after finishing a run's fix PRs, recheck recent conversions for any newly visible problems and update `FUTURE_FIXES.md` in one wrap-up pass — removing every entry that was fixed (or is no longer reproducible on `master`) and adding any newly discovered issues under the right severity.
- Ideas the user has decided against are listed under "Decided against"; don't add them back.

## How to work
- **Fixes must be generic.** They must improve translation quality across manga, not just on the reported pages. Do not add a change that fixes the examples but makes other pages worse.
- **Always compare against a baseline.** Run the same pages on unchanged `master` (stash your changes or use a separate worktree) into `output/<task>-before/`, then with your change into `output/<task>-after/`, and look at both. Regressions often come from collision luck in the older renderer path, not from your change, and only a baseline tells them apart.
- Iterate in small steps until the result is clearly better. If it is not, refine the change and check again. In the PR, report before and after per page.
- **Clean up when done.** Once the task's PRs are merged and the before/after results are no longer needed, delete your experiment folders under `output/` (`output/<task>-before/`, `output/<task>-after/` and the like) and any debug images or scratch files you wrote. Keep `output/<set>/` (the user's own translated output), `output/raw-upload-temp/` (used by the app) and the tracked `output/.gitkeep`. Look at a folder before deleting it. A session of A/B runs left over 40 experiment folders behind.

## Pipeline notes
- Balloon-aware path: the detector's text blocks and mask go to `layout.group_text_by_bubbles`, which produces one unit per balloon, rendered by `renderer.render_text_in_bubble`. Glyphs outside any balloon go through the older region path in `pipeline.py` / `renderer.py`.
- Balloons are found by flood-filling the paper around the glyphs. The bubble detector's boxes (`DetectionResult.bubbles`) back it up in `_apply_bubble_boxes`: glyphs with no valid fill inside a detected balloon get the box's inset ellipse as their balloon (see-through balloons over the art), provided the box either scored at least `0.70` or encloses a balloon-like neutral paper surface (`_box_has_balloon_surface`, blocking low-score false positives over outlined brush text on dark art such as karamitsuku/39's `お姉さんっ!!`); and a fill whose glyphs sit in two non-overlapping detected balloons (each holding at least 8% of the fill's glyph pixels, with under 50% area overlap between the boxes) is split per balloon by intersecting the flood fill with each box's inset ellipse and invalidating the un-split fill so `_fills_overlap` cannot re-merge it (touching balloons, kaki/145's `いやっ` / `意外とぬるいんであのっ……` and `ごっ` / `ごめんなさいっ`; connected double-lobe balloons, chotto/32 and chotto/53). Split balloons carry `BubbleMask.split_from` so `_merge_split_columns` never re-merges two lobes from the same split fill, glyphs sitting in the overlap of two split boxes' inscribed ellipses follow the unambiguous part of their vertical column (keeping chotto/32's `ピル飲むの` intact in the lower lobe), and loose glyphs outside a block's balloon fills are only absorbed when close to a fill's bounding box (preventing outside SFX such as chotto/32's `ピッ` from being swallowed and erased). Each glyph takes the smallest box around it whose inscribed ellipse holds its centre (the smallest box when none does: touching balloons' boxes overlap, and kaki/4's 大 sat in the corner of the box above and was read with キケン？), unless that box cuts its text block in two and a higher-scoring box holds the whole block (a stray box over part of a big see-through balloon). A fill whose glyphs all sit in one box but with under 80% of its pixels inside that box — or with at least 3% of its area leaking >= 45% of the box's width/height past it (e.g. almarosso/30's top-left balloon leaking down a white margin into an SFX and adjacent balloon) — leaked out (through an outline gap, or a side drawn without an outline into white skin) and is clipped to the box (`_clip_fill_to_box`, hige/7), unless a higher-scoring box holds 80% of that box: then it is a stray box over one column of a bigger balloon (dosei/41) and the fill is right. Disjoint balloon units whose rectangular text boxes happen to overlap are never merged by `_merge_split_columns` when they sit in distinct non-overlapping detected balloons or their actual glyph masks do not come within 12 px. `_apply_bubble_boxes` also skips splitting a connected fill along overlapping vertical boxes when the narrower box is `< max(48, 4 * min_font)` wide and tall (`_is_narrow_overlapping_split`, keeping karamitsuku/87's connected top-center balloon unified instead of creating an unrenderable sliver), and `_render_collides_with_balloons` plus `rendered_pixel_mask` projection into `render_text_in_bubble`'s `avoid_mask` prevent balloon fallbacks and sibling balloons from drawing over each other. Boxes over 25% of the page are ignored. When all glyphs of one text block sit in one box but in several fills that each lie mostly inside it, a line of the art cut the balloon in two (futari/37: a sleeve line split わかった？ into "YOU" and "GOT IT?"): `_cut_balloon_fills` joins the pieces plus the box's inset ellipse, which bridges the line so the text is not fitted into one piece. The pieces stay on the balloon (`BubbleMask.parts`) and `_clip_per_balloon_part` erases each piece's glyphs with its own paper colour: one colour for a white sleeve and the pink skin under it left pale blotches. If the bubble model fails, `bubbles` is empty and layout works as before. A balloon unit drops glyph components whose ink is far more colourful than its text (Lab chroma 30 more, and at least 40) when one of them exceeds dialogue glyph size in both dimensions (`max(w, h) >= 2.0 * glyph` and `min(w, h) >= 1.6 * glyph`, `_without_colour_lettering`): the box ellipse and the text block's box took in strokes of a pink SFX beside a see-through balloon (dosei/30), which were erased with the balloon's text into blotches and turned its English pink. They go to the lettering path instead; coloured emphasis words in dark dialogue (even vertically touching pairs like almarosso/12's pink `セックスドラッグ`) keep a 1x narrow side and stay. Pairs of ultra-narrow overlapping vertical capsule balloons (each under 4x the readable minimum font width and at least 1.8x taller than wide, overlapping horizontally and vertically as columns of one phrase, e.g. karamitsuku/55's ~35 px handwritten red capsules) are merged into one balloon before OCR (`_merge_narrow_overlapping_balloons`) so OCR reads the whole sentence and the ~60 px union fits English instead of failing at 2-3 letters per line.
- Translation: each page goes to the LLM in one call (up to 40 lines), in manga reading order (`_manga_reading_order`), so the model has the whole scene when it picks speakers and pronouns. The first-pass reply opens with a `CAST:` line (who is on the page, their gender and the evidence) that the parser skips and the log shows at debug level. Keep the prompt's sections (`_READING_RULES`, `_WRITING_RULES`, `_OUTPUT_RULES`) short and concrete; the configured model is a small flash model. `_WRITING_RULES` includes common OCR-blurred SFX variants (`ちゅっ / ちゃっ` "SMOOCH", `きゅん / きゃん` "SQUEEZE"/"THROB", `んほぉ` "OHHH", `けけ / ひひ / えへ` "HEH HEH"/"HEHE", `オラ` "HEY"/"COME ON"/"TAKE THIS", `うひぇ` "WHOA"/"YIKES"), `_ROMAJI_SFX_SET` triggers repair when the model slips into romaji (`KYAN`, `CHA`, `CHU`, etc.), and `_ROMAJI_INTERJECTIONS` (`keke`, `hahe`, `hihi`, `ora`, `ehe`, `uhye`, etc.) triggers repair anywhere inside a multi-word dialogue line; `_postprocess_translation` enforces ALL CAPS across every line.
- Chapter notes: a run of several pages is two phases. `prepare_page` (detection + OCR) runs for every page first, then `build_page_glossary` makes one LLM call over all pages' OCR text for character notes (names, gender, first-person words, how each one's lines sound), then `finish_page` translates and renders every page with those notes in its prompt. Both the CLI (`translate_images`) and the UI runner work this way, so pages translated in parallel agree on who is who. A single page, or a failed notes call, translates without notes. `translate_page` still does one page end to end.
- OCR confidence: the Modal OCR service's `ocr_scored` method returns the text plus the mean and lowest token probability of manga-ocr's decoder (`OCRReading`). Lettering outside balloons whose single-view reading is short and below `_MIN_LETTERING_OCR_CONFIDENCE` (0.67; agreeing chromatic views use `_MIN_AGREED_LETTERING_OCR_CONFIDENCE` = 0.60) is left untouched, neither erased nor translated: stylised SFX, logos and outlined brush calligraphy come out as plausible but wrong text (0.12-0.64 on the test pages, correct reads 0.67+), and a wrong word is worse than the original. Longer non-balloon readings (> 16 chars) still enforce `_MIN_LONG_LETTERING_OCR_CONFIDENCE` (0.60), rejecting hallucinated long brush-text reads such as karamitsuku/164's 18-char misread at 0.52 while keeping real narration (0.73+). Short non-balloon sub-regions split from a legacy parent region whose adjacent sibling was dropped as unsure OCR (karamitsuku/164's `飯買って来て!!` split into unsure `！？` and partial `そりゃ`) are also left alone instead of half-erasing the lettering, and dropped same-parent siblings are excluded from `foreign` in `_colored_lettering_ink_coverage`. An SFX-length reading (1-4 characters besides punctuation) outside balloons needs `_MIN_SFX_OCR_CONFIDENCE` (0.72) unless two OCR views of chromatic lettering agreed on it (`_lettering_floor`): wrong SFX reads reached 0.71 (ぬぷっ as あぶっ, ずにゅう as いくらい), while correct ones under 0.72 had agreeing views. When the views disagree, `_vote_lettering_reading` takes the surest kana reading, not the first view's. Inside confirmed balloons (`BubbleMask.confirmed`, where at least 50% of the group's glyphs sit inside a detected balloon box, or an unboxed flood fill is a compact bright white balloon bounded by a closed contrast perimeter via `_is_closed_white_balloon`, recovering almarosso/12's `ゴクッ` and pentacle/52's `はぁ`) the floor is `_MIN_BALLOON_OCR_CONFIDENCE` (0.5): dialogue reads at 0.77+, and a short reading below 0.5 is lettering on the art that a balloon estimate took in (hige/7: プルル read as "それではなく、" at 0.44). Flood-fill-only surfaces with no confirming balloon box (plain white panel walls holding handwritten B&W SFX such as kaki/56's `ちゅぷっ` misread as `ぢゃぷっ` at 0.55 and `だから．．．` at 0.59) use `_lettering_floor` and `_infer_unit_style`, so low-confidence SFX misreads are left alone while crisp white-wall narration still renders. These count as `OCR-unsure` in the coverage line; the debug log shows `conf=` per region. Changing `modal_ocr_service.py` needs a Modal redeploy to every account (see "Deploying Modal services").
- OCR service errors: a failed Modal OCR call sets `OCRReading.error`. When every OCR region of a page failed that way, `prepare_page` raises `OCRServiceError`, so the page counts as failed (a job with no translated page ends FAILED and uploads nothing). It must not fall back to saving the untranslated original: that looked like a finished chapter when one Modal account ran an outdated OCR service.
- Slanted text: manga-ocr reads only upright lines and turns slanted lettering (a book cover, a sign) into plausible nonsense. For units outside balloons, `_deskewed_reading` measures the slant of the glyph mask (`_text_block_tilt`, 6-40 degrees off an axis, elongated blocks only), reads the block again rotated upright and keeps that reading when it is at least 0.1 more confident and at least 5 characters long. Short slanted SFX keep their plain reading: one "ドキ" of a "ドキドキ" read alone would half erase the lettering. The kept slant goes on the unit (`RenderTextUnit.tilt`); when every upright render fails (a cover title on coloured art has no flat box), `_render_tilted_lettering` rotates the region upright, draws the English with the balloon renderer in the straightened glyph box (`page_height` keeps the page's size limits, not the crop's) and rotates it back. For confirmed speech balloons whose upright reading is failing (`conf < 0.55`, e.g. almarosso/37's slanted handwritten `うへっ…マジヤベェ…`), `_deskewed_balloon_reading` (in both Modal and local batched OCR) retries paper-padded rotations (`±10°`, `±20°`, or PCA tilt) and keeps the best reading when it clears `max(0.50, base_conf + 0.10)`. On bright confirmed balloons (`paper_gray >= 200`), `_ocr_view_of_group_region` also paints out pixels outside `bubble.mask` and border-touching dark outline strokes (`>= 25%` outside the eroded interior) and clears them from the OCR crop mask so jagged balloon borders are not misread as kanji (e.g. almarosso/37's `くはああんっ♡`). Before `uf.union`, `group_text_by_bubbles` demotes giant background flood fills (`>= 2x` area, `< 50%` inside the box, overlapping `>= 25%` of a smaller boxed balloon fill) so pale skin/background behind SFX (`ネニュッ!!`) cannot swallow an adjacent detected balloon (`オラ！`). Short non-balloon readings mixing digits with kana (`<= 6` chars, e.g. `１１ヘッ` from handwritten `ハヘッ`) or kanji (`<= 3` chars, e.g. `１月` from vertical spine lines on `urakan/19`) require `_MIN_DIGIT_KANA_SFX_OCR_CONFIDENCE` (`0.92`).
- Lettering fragments: the detector cuts big SFX and logos into pieces, and a piece read as one character ("ズ" of "ズニュッ", "会" of "タケママ委員会") would be translated alone and half erase the lettering. `_merge_lettering_fragments` joins each one-character reading outside balloons to its nearest neighbour outside balloons and reads the union again; it keeps the merge only when the new reading is confident and longer. Otherwise the fragment is left untouched (counted as `OCR-unsure`), and so is a lone one-character SFX. A lone one-character dialogue line (a moan) is still translated. A glyph-sized piece (at least 2% of the page height each way) read as punctuation only is a fragment too: `_split_region_for_ocr` cut "ギシッ" into "ギ" (read "キャ") and "シッ" (read "．．．"), so "KYAH" was drawn next to untouched シッ. When that union does not read confidently, the short neighbour (3 characters or fewer) is left untouched as well, and the dots stay a dot unit. A merged reading under 0.8 must read the same once more with the art around the strokes whited out (`_merge_reading_holds`): a slanted ギシ… column read as ギャン… (0.72) and as ギャッ… without the art, while the correct merge あぁっ (0.79) reads the same in every view. A one-character SFX fragment that merges with nothing also takes along the nearest short SFX (2-3 characters) up to 4 glyph sizes away whose glyphs are about as big and whose ink has the same colour (`_distant_sfx_partner`): dotei2/14's ギ and シッ sit on either side of a body, ギ was left alone and シッ was misread as ライツ (3 views agreeing) and drawn as "LIGHTS". Reading the two pieces together failed: the detector mask covers only part of ギ, and シッ is slanted.
- Balloon text size: `_balloon_font_cap` lets a balloon's size raise the source-glyph size cap (`_source_glyph_font_size`), up to 20% of the balloon's height (or 30% of its width) and at most 2.6x the readable minimum, so "MMH..." in a big balloon is not as small as the Japanese glyphs. The renderer still takes the largest size that fits, so narrow balloons stay width-bound.
- Balloon text face: `render_text_in_bubble` uses the default face (animeace2) unless its best size is under 1.4x the readable minimum and the condensed face (CCWildWordsRoman, same letter height, 20% narrower) fits at least 1.15x bigger. Narrow balloons are width-bound by their longest word, so they get the condensed face; text at a comfortable size keeps the default look.
- Narrow balloons: the longest word sets the size, and the first translation pass ignores width hints. Before rendering, `_shorten_narrow_balloon_lines` measures every dialogue balloon line (`renderer.bubble_text_size`, the same fit as `render_text_in_bubble` without drawing). Lines under 1.25x the readable minimum go to one extra model call per page (`translator.shorten_for_narrow_balloons`, "max N letters per word", N = longest word minus 2), and a rewrite is kept only when it renders at least 1.15x bigger. The prompt asks to keep small meaning words (TOO, ALSO, NOT): the model dropped "TOO" before that line was added. A line that fits at no size or only at/below the readable floor (`size <= floor`) gets its limits from the balloon instead (`renderer.bubble_letter_budget`: letters per line and in all at the readable minimum, in the condensed face), and the prompt names its words that are too long while asking for fewer words as well as shorter ones: the model ignored a bare "max 4 letters" and kept "PUTTING" for a 52 px balloon (dotei2/14) or "THERE"/"FEELS" for a 56 px balloon (dotei2/40). A rewrite that trails off mid-word ("VAG...") is rejected (`_cuts_a_word_short`).
- Dialogue units (both balloon units whose balloon render failed and balloon-less dialogue on the art) call the box renderer with `keep_all_words=True`: its fitters otherwise drop words to fit narrow columns (turning "I'M PUTTING IT IN." into "IT IN." or chopping narration on karamitsuku/175 and karamitsuku/55 in half). With `keep_all_words=True`, `_tighten_non_bubble_dialogue` and `_fit_narrow_dialogue_rescue` do not drop words, and any drawn text that lost a word fails instead (stutters like "R-RIGHT" may fold to "RIGHT") so balloon-less dialogue falls through to `_render_art_dialogue` and widens cleanly until every word fits.
- Balloon text that does not fit at the readable floor is tried once more without tildes and without leading ellipses or trailing "..." / "!?" runs (`_without_flourish`: `"...AGAIN?"` -> `"AGAIN?"` on kaki/24, `"GOOD EVENING~"` -> `"GOOD EVENING"`), and may wrap after an existing stutter or compound hyphen (`"I-"` / `"INOHARA"`, never inventing a new hyphen) before stepping down to the rescue floor (`max(8, round(page_h * 0.0065))`, or down to `8 px` for short <=12-char or <=3-word lines inside ultra-narrow balloons under `3x` the readable floor such as kaki/83's 33 px `はー…` balloon). Tall wavy balloons also search wider vertical shifts (`±2..3` line pitches) to settle into a wider bulge. If a balloon unit still fails both `render_text_in_bubble` and the box fallback (e.g. an unbreakable 10-letter proper name like `ICHINOHARA` in karamitsuku/185's wavy 53 px balloon), `_render_narrow_balloon_rescue` smooths inward wavy notches across the balloon's own bounding box (`pad=0`), then steps horizontally by the smallest collision-free margin while carving out other balloons, rendered text, and panel gutters, drawing with `min_stroke=2` and sampling paper luma strictly from the true balloon interior (`luma_mask`). Plain words beat leaving the Japanese. Confirmed speech balloons holding heart/tilde-only moans (`〜…♡` on kaki/83) also pass `_is_renderable_unit` when translated to English letters.
- Balloon text face cleaning: `_fit_text_in_bubble` cleans the text for the default face, and the condensed face gets its own cleaned copy: CCWildWordsRoman has no tilde, caret, underscore, backtick, braces or bar, and "NOWADAYS~" was drawn as "NOWADAYS□". Without `fc-query` (the Spaces image may lack fontconfig) `_get_font_charset` checks each glyph with PIL against the font's .notdef glyph instead of assuming all ASCII.
- Balloon text position: `render_text_in_bubble` centres the lines on the balloon interior's centroid, unless that is more than 15% of the balloon's width or height away from the source glyphs' centre (`text_center`). Then the fill leaked out of the balloon (for example into the white outline of an SFX below it), and the text is centred on the glyphs, which always sit in the real balloon.
- Balloon erase: `inpaint_text_region` gets the balloon interior as `clip_mask`. The paper colour is sampled and the "continue the surface" sources are taken only inside it, because around tight text the region crop is mostly the art outside the balloon (a grey backdrop became the paper colour on hige/7). `_local_paper_fill` smoothly interpolates clean surrounding paper (normalized Gaussian smoothing excluding dark ink and a thin glyph halo) so gently graded or translucent balloons (dosei/48's grey-to-white `もう出ちゃうっ！`) erase seamlessly instead of stamping flat ghost silhouettes in the shape of erased glyphs. `_balloon_outline_ink` keeps the outline out of the erase: ink outside the detector's glyph mask that joins one stroke lining at least a quarter of the interior's edge. The interior can take in part of the outline, and the erase halo then cut it.
- Stray marks and unmasked ink in balloons: before OCR, `_recover_unmasked_balloon_ink` in `layout.py` recovers missed glyph strokes inside clean plain-paper balloons — and inside locally smooth gradient/translucent balloons for chromatic ink (excluding same-colour unmasked strokes from the flatness check and `tm` before connected components, fixing futari/45's blue `ポン` and pink `あッ`/`んッアッ…♡`) — whose ink colour matches the group's masked text and whose surrounding ring is clean paper (futari/18: detector masked only `ピンポ` of orange `ピンポーン`, leaving `ーン` out of OCR and unerased below `"DING DONG"`). `_recover_unmasked_balloon_groups` also creates a `TextGroup` for any unclaimed high-confidence detected balloon (`score >= 0.80`) whose `text_mask` is empty yet whose smooth local-median interior holds isolated non-edge ink strokes (futari/59's pink `ん？` balloon at `score=0.96`; blank and dot-only balloons like karamitsuku/164's `•••` stay untouched after OCR). `_absorb_unclaimed_balloon_marks` attaches small unclaimed detector-mask punctuation (`！` below `ママっ` on dosei/48) strictly inside confirmed balloons when aligned with the balloon's text and matching its ink chroma (never re-absorbing coloured SFX dropped by `_without_colour_lettering`). `_without_colour_lettering` also drops high-chroma SFX pieces that protrude outside the unexpanded `bubble_fill` (`>= 20%` outside) while neutral dialogue sits strictly inside (`< 10%` outside), protecting dosei/48's overlapping pink `ズップッ` while keeping inline coloured emphasis words (`almarosso/12`'s `セックスドラッグ`). Loose-glyph absorption measures distance against the tight `rf.mask > 0` bounding box rather than the padded ROI, and `_flood_fills_for_components` allows tight multi-column balloons down to `0.95 * text_box_area` when `covered >= 0.80` and `fill_area >= 1.5 * glyph_footprint` (recovering almarosso/30's squiggly `あれ…はいる…は…` cleanly separate from adjacent `ビクッ♡`). After OCR, `_with_stray_marks` adds to a balloon unit's erase mask any remaining dot-shaped dark blob in line with its glyphs (within 1.5 glyph sizes), at most 0.45 glyph sizes long and with clean paper all around (the last dot of a vertical "・・・"). The paper check keeps art strokes out in balloons drawn over the art.
- LaMa for lettering on the art: Telea cannot rebuild art under thick lettering (white patches, smears across panel borders). `finish_page` still erases every unit with the paper fill + Telea and lays out all text on that image, because the renderers read the erased pixels to place text and LaMa's rebuilt lines change those decisions (text moved or shrank when the renderers saw LaMa's output). Then one Modal call (`inpainter.py`, the manga LaMa ONNX from comic-translate) rebuilds the balloon-less units' erase masks, and those pixels replace the Telea ones wherever no text was drawn (letter fills enclosed by drawn outlines count as drawn) and the unit was not restored. If the call fails the page keeps the Telea erase. LaMa continues any lettering ink left at the mask edge; growing the mask into touching ink was tried and half erased neighbouring lettering. Instead `_lettering_trailing_marks` adds detector-mask pieces that no unit claimed and that continue the column (or row) past the unit's region, within one glyph size of each other: the dots after "ジャリ" or "ザザ：". They go into the LaMa mask only, so the layout never sees them. A punctuation-only unit ("．．．", never rendered) also counts when its region is at most 1.2 glyph sizes of that lettering; a bigger one is lettering of its own (dotei2/5: a big yellow "!" read as "．．．" was half erased before this limit). `PreparedPage.text_mask` keeps the detector's page mask for this. Coloured lettering (ink chroma at least `_LETTERING_MIN_CHROMA`) also adds pixels of its own ink colour within 0.3 of its region's thickness, plus a 4 px halo (`_lettering_ink_strokes`): the detector mask missed the lower stroke of each ニ in kaki/15's red ニヤ ニヤ ニヤ row, and LaMa redraws any ink left at the mask edge. A stroke piece lying more on another unit's detector mask than on this one's is left alone: it is lettering that is not being translated (futari/63's blue SFX). Coloured lettering outside balloons whose mask covers under half of its connected same-coloured ink — and where even `_lettering_ink_strokes`'s reach would leave over 15% behind — is left untouched (`_drop_partial_colored_lettering`, running after `_merge_lettering_fragments`): on dosei/30's left edge, the detector masked only 121 px at the top of pink うっ, which misread as くっ and left the rest half-erased beside "NGH".
- Lettering on the art (no balloon) is drawn only in a box close to its source glyphs (`_is_mask_anchored_art_dialogue_box`): up to `max(280, 1.45x source width)` (still capped at `5x` source width for narrow columns, so wide multi-column narration blocks like karamitsuku/175's 211 px block are not rejected by a 280 px ceiling). A one-line strip of horizontal lettering (a logo or a credit, at least twice as wide as tall) may use a box as wide as the strip plus one line height on each side. Non-bubble surface finders reject bright patches that cover under 45% of the source glyph mask (`_surface_covers_anchor`), so a patch of shirt/background cannot shrink a tall narration block. Any `render_text_on_image` output for a balloon-less unit that overlaps another unit's balloon mask is rejected (`_render_collides_with_balloons`), so it retries tightly or falls through to `_render_art_dialogue` instead of bleeding into adjacent balloons (chotto/33 bottom-left, karamitsuku/55 middle-right). When the box renderer fails for balloon-less dialogue (`bubble is None`, `style_hint == "dialogue"`, e.g. narrow single-column vertical narration on kaki/145 and karamitsuku/175), `_render_art_dialogue` widens a box horizontally around its source glyphs step-by-step while carving out other balloons, other text regions, already-rendered text and full-span panel gutters (`_panel_gutter_barrier`), then draws outlined text via `render_text_in_bubble(..., min_stroke=2)`. Both `render_text_on_image` and `_render_art_dialogue` sample background luma from the LaMa-rebuilt `lettering_clean` image when available (and inside `box_clip_mask` when set) so Telea smears or adjacent white balloons do not flip dark-art text to black fill. Merging a punctuation fragment (`．．．`) with a long dialogue block in `_merge_lettering_fragments` no longer stamps `style_hint="sfx"` on the merged dialogue unit.
- `normalize_ocr_text` turns OCR pause marks into "…", strips unmatched Japanese corner brackets (`「`/`」`, `『`/`』` via `_strip_unmatched_jp_quotes`, fixing dosei/30's stray opening quote), and turns reader-insert circle placeholders (`〇〇`/`○○`/`◯◯`) into `XX` before translation: manga-ocr reads the vertical "‥" as "：" or "；" (which the model copied as colons), and hollow circles triggered repair passes before being stripped into blank holes.
- The numbered-reply parser must not treat a dot after `[N]` as a separator, or "[3] ..." loses a dot and renders as "..".
- Vertical SFX: restricted to `unit.style_hint == "sfx"` (so slanted or short dialogue on the art like kaki/15's `うらやましー` stays upright or tilted instead of sideways SFX). When every other render of a short SFX fails and its column is at least 2.2x taller than wide, `_render_vertical_sfx` rotates the column, draws the English as horizontal SFX lettering and rotates it back, so it reads top to bottom. Without it, `GRAB!!` cannot fit a 52 px column and the Japanese is restored. It is also preferred over a horizontal render that worked (`_prefer_vertical_sfx`) when the column is at least 1.6x taller than wide and the vertical letters come out at least 1.8x bigger: a horizontal "CREAK" must fit the column's width and is tiny next to big vertical lettering. One word repeated ("THROB THROB THROB") keeps only as many repeats as fit one line at half the column's width (`fit_repeated_sfx_to_line`), instead of wrapping onto small lines.
- SFX style outside balloons: `_infer_unit_style` calls short kana with small kana, ー or a doubled kana SFX, and also one short sound repeated (`ニヤニヤ`, `ドキドキ`; small kana count as large, since OCR read ニヤニヤニヤ as ニャニヤニヤ). Coloured short kana lettering becomes SFX too (`_is_short_colored_lettering`). Balloon units are always dialogue.
- SFX box: the box renderer places SFX on the biggest glyph cluster and its close neighbours (`_resolve_sfx_box`). In a region at least 2.5x longer than thick it also takes the clusters continuing that line, up to 1.5 line thicknesses apart (`_sfx_line_components`): a row of repeated SFX (kaki/15: ニヤ ニヤ ニヤ) is several clusters, and the box around one drew "GRIN GRIN GRIN" stacked and tiny.
- Lettering refinement (k-means colour clustering) runs only for chromatic lettering. Refining black/white lettering breaks the older renderer's cloud and box heuristics.

# Tech Stack

## Language & Runtime
- Python 3.12 (see `.python-version`)
- Package manager: `uv` (preferred over pip)

## Core Dependencies
| Library | Purpose |
|---|---|
| `opencv-python-headless` | Image processing, inpainting, morphological ops |
| `Pillow` | Text rendering onto images |
| `httpx` | LLM provider API calls (sync, with timeout config) |
| `python-dotenv` | `.env` loading via `main/config.py` |
| `gradio>=5.0` | Web UI |
| `modal>=0.73` | Runs OCR, detection and LaMa inpainting (the services install `manga-ocr` / `onnxruntime` in their own images) |
| `google-cloud-storage` | GCP bucket integration (raw/translated manga storage) |
| `huggingface-hub` | Space deploy script |

## Configuration
All settings are loaded from `.env` via `main/config.py` into a `Settings` dataclass singleton (`settings`). Key env vars:

```
BASE_URL                  # Required OpenAI-compatible API root
API_KEY                   # Required API key for the translation endpoint
MODEL                     # Required translation model ID
MODAL_TOKEN_ID / MODAL_TOKEN_SECRET  # Required for default Modal backend
TRANSLATION_BACKEND       # "modal" (default) or "colab" (GCS queue + Colab GPU)
COLAB_OAUTH_TOKEN_JSON    # Optional Space secret: Google Colab OAuth refresh token JSON for autonomous Spaces
COLAB_GPU                 # Primary Colab GPU ("T4" default, or "L4")
COLAB_HIGH_MEM            # Request High-RAM shape on Colab (default true; 8 CPUs on T4, ignored on L4)
COLAB_IDLE_STOP_SECONDS   # Seconds with 0 live pool leases before unassigning managed VM (default 300)
MODEL_BACKEND             # "modal" (default) or "local" (in-process GPU/CPU, set by Colab worker)
MODAL_MAX_PARALLEL_PAGES  # Pages processed at once
TRANSLATION_MAX_CONCURRENT_CALLS  # LLM translation request concurrency
GCP_SERVICE_ACCOUNT_BASE64
GCP_BUCKET_NAME
GRADIO_ACTION_PASSWORD
HF_TOKEN
```

## Common Commands

```bash
# Install dependencies
uv sync

# Run Gradio web UI (localhost:7860)
uv run python main/app.py

# Translate a single image via CLI
uv run python -m main.cli --input page01.jpg

# Translate a directory
uv run python -m main.cli --input ./manga_chapter/ --output ./output/ -v

# Deploy Modal services (OCR, detector, LaMa inpainting; all on CPU) to EVERY Modal account
# (see "Deploying Modal services" below). One account, by its ~/.modal.toml profile:
env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET MODAL_PROFILE=<profile> uv run modal deploy main/scripts/modal_ocr_service.py
env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET MODAL_PROFILE=<profile> uv run modal deploy main/scripts/modal_detector_service.py
env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET MODAL_PROFILE=<profile> uv run modal deploy main/scripts/modal_inpaint_service.py

# Deploy both Hugging Face Spaces (see "Deploying to Hugging Face Spaces" below).
# Do not use `uv run gradio deploy`; it ignores .gitignore.
uv run python -m main.scripts.deploy_space --dry-run
uv run python -m main.scripts.deploy_space

```

## Deploying Modal services
The two Spaces do not use the same Modal account: each Space's `MODAL_TOKEN_*` secrets point to its own account, and the active `MODAL_TOKEN_*` in `.env` (local runs) may point to a third. Space secrets can't be read back, so treat every account as live.
- Any change under `main/scripts/modal_*.py` must be deployed to **every** Modal account: each profile in `~/.modal.toml` (`modal profile list`; the commented-out tokens in `.env` are one of them). Deploying only with the `.env` tokens left the Copy Space on an old OCR service without `ocr_scored`: every OCR call failed and whole chapters came out untranslated.
- Deploy the Modal services before the Spaces, so the app code never calls a method its account doesn't have yet. Old app code keeps working against a new service only while the service keeps the old methods.
- `env -u MODAL_TOKEN_ID -u MODAL_TOKEN_SECRET` matters: exported tokens override `MODAL_PROFILE`. The CLI and app read `.env` through `load_dotenv`, which fills in unset tokens, so a local test run against another account needs `MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=...` set explicitly.
- Check each account afterwards: `modal.Cls.from_name(app, cls)` then `hydrate()` must succeed for `manga-ocr-service`/`MangaOCRCPU`, `manga-detector-service`/`ComicTextDetectorService` and `manga-inpaint-service`/`LamaInpaintService`, and `getattr(instance, "ocr_scored")` must not raise.

## Deploying to Hugging Face Spaces
The app is deployed to **two** Spaces, and both must be updated on every release, once all of a task's PRs are merged: `kaushikpaul/Manga-Translator-OCR` and `kaushikpaul/Manga-Translator-OCR_Copy`.

`main/scripts/deploy_space.py` does the whole job:
- `uv run python -m main.scripts.deploy_space --dry-run` lists, per Space, the files it would upload and the stale files it would delete.
- `uv run python -m main.scripts.deploy_space` deploys every Space, one commit each, and waits until each one runs the new commit. It stops at the first Space that fails to build or start. `--repo-id <Space>` deploys just one.

How it works:
- Hugging Face reads a Space's config (`sdk`, `sdk_version`, `app_file`, `python_version`, title, emoji, colors) from YAML front matter at the top of `README.md`. That front matter lives in `SPACES` in the script and is added to `README.md` only in the uploaded copy. The GitHub `README.md` must **never** contain front matter. `sdk_version` is the locally installed Gradio version.
- It uploads only git-visible files minus `DEPLOY_IGNORE_PATTERNS`, so fonts are included and `.env`, `AGENTS.md`, `CLAUDE.md`, `FUTURE_FIXES.md`, `main/cli.py` and `main/scripts/` are not. Every other file on the Space is deleted in the same commit, so a Space always matches `master`.
- It refuses to deploy unless the checkout is a clean `master`, since uncommitted and untracked files would be uploaded. Run `git checkout master && git pull` first.
- It reads `HF_TOKEN` from `.env`.

App secrets (`BASE_URL`, `API_KEY`, `MODEL`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `GCP_SERVICE_ACCOUNT_BASE64`, `GCP_BUCKET_NAME`, `GRADIO_ACTION_PASSWORD`, ...) are set in each Space's settings on Hugging Face, never uploaded.

## Linting
- Ruff is configured (`.ruff_cache/` present). Run with: `uv run ruff check .`

## Image Formats
Supported: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`
Output quality: WebP at quality=82, JPEG at quality=85 (via PIL, not cv2, to avoid bloat)

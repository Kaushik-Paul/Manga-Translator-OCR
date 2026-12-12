# Future fixes

Fixes worth trying next, most valuable first. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it here.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## Translation

### 1. Speakers and gender across pages
Each page is translated on its own, and pages run in parallel. A character's gender and name are guessed again on every page, so a page with few cues can still flip "he" and "she".
- Seen on: hige/9, where the son's "I'll ..." line still comes out as "YOU'RE GONNA ..." with DeepSeek V4.1 Flash.
- Fix: build a chapter glossary first (names, gender, how each character refers to themselves), from one cheap LLM pass over all OCR text or the first pages' `CAST:` lines. Then send it with every page. Translating a chapter in order, with the previous page's lines as context, also helps, at the cost of parallelism.

### 2. Garbage OCR on stylised lettering
Big outlined SFX and title logos come out of manga-ocr as plausible but wrong kana. The LLM then turns them into fluent, wrong English.
- Seen on: almarosso/37 (`ビクッ` read as `じゃーっと` / `どうして`, drawn as "JUST STAY..." / "WHY..."; `ビビクゥゥン` read as `じじクッシック`, drawn as "OLD MAN"), takemama/3 (title logo `仲居さんと僕` read as `ぱぱぱ`, `会`, `１０月`).
- Fix: have the Modal OCR service return a confidence (mean token probability from manga-ocr's decoder), and leave low-confidence lettering untouched instead of erasing it. Rule 6 allows leaving SFX alone; a wrong word is worse than the original.

### 3. Single-character fragments of one SFX
One large SFX can be split into several one-character OCR units (`そ`, `み`, `ズ`, `＾`), each translated alone ("SO", "SPLASH", "SLURP"). The big lettering is then half erased.
- Seen on: almarosso/37 (`ズニュッ!!` in the narrow middle panel).
- Fix: merge sibling one-character SFX units from the same detector region before OCR, or OCR the whole region once. Leave the region alone if the merged text still makes no sense.

## Rendering

### 4. See-through balloons are not found
White balloons drawn semi-transparent over the art are not detected as balloons. The text goes through the older region path, gets a narrow box, comes out small, and leaves erase residue in the balloon.
- Seen on: takemama/3 (tall left balloon `お客さまいらっしゃったんですか`; `Layout: 5 model blocks -> 5 units (1 in balloons)`), dosei/3 (two touching see-through balloons read as one).
- Fix: a dedicated bubble detector, such as comic-translate's RT-DETR model, run on Modal next to the text detector.

### 5. Small text in big balloons
Short lines in large balloons are capped by the source glyph size (`_source_glyph_font_size`), so "MGH" or "WE HAVE A CUSTOMER..." can look tiny in a big balloon.
- Seen on: almarosso/26 (bottom-left balloon), takemama/3, takemama/5.
- Fix: raise the cap with the balloon's size (for example 22% to 30% of the balloon's inner height for one or two lines), keeping the hyphen rule and the readability minimum.

### 6. Erased balloons with the text drawn elsewhere
Sometimes a tall balloon is erased, and its translation ends up small beside it, so the balloon looks empty.
- Seen on: almarosso/26 (tall balloon left of "EHHH" in the bottom panel; its text "JUICY-JUICY..." is drawn outside it).
- Fix: when a unit's render box ends up outside the erased balloon, retry inside the balloon's own mask before falling back to free placement.

### 7. Vertical SFX with repeated words
The vertical SFX fallback fits "THROB THROB THROB" on two small lines in a thin column.
- Seen on: dotei2/20 (`つポポポッ`).
- Fix: ask for one SFX word (with "x3" or a single repeat) when the source column is thin, or let the vertical fallback prefer one line.

## Web UI

### 8. `vh` sizes inside the Spaces iframe
On Hugging Face the app runs in an iframe as tall as the whole page, so `vh` and `dvh` units mean the page height, not the screen height. `main/ui/styles.py` still uses them in six places, including the popups (`100dvh`, `92dvh`) and the phone preview gallery (`60vh`).
- Fix: replace them with pixel or `clamp()` values, then check the popups and the Library preview on a phone on the real Space.

# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it under its severity.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

- **SFX pieces far apart are read on their own.** dotei2/14 bottom right: ギ and シッ of one ギシッ sit about 3 glyph sizes apart (the body between them); ギ is left alone as a one-character fragment while シッ is read as ライツ (0.64) and translated ("RIGHT THERE"). `_merge_lettering_fragments` only looks within half a glyph size. Likely fix: for a one-character SFX fragment, also try a neighbour of the same colour further along its row or column (up to about 4 glyph sizes), reading the union with the art between masked out. The entry below (a higher floor for SFX reads) would leave both pieces alone instead. Also, when a split column does merge, manga-ocr can misread it (dotei2/14 panel 4: ギシ… read as ギャン… → "GAAH...").
- **Confident misreads of SFX drawn over lettering that stays.** Some stylised SFX read at 0.6-0.7 confidence, just over `_MIN_LETTERING_OCR_CONFIDENCE`, as unrelated words, and only part of the lettering is erased. dotei2/14: ずにゅう read as いくらい (0.65) → "HOW DEEP..." on top of the pink lettering; dotei2/40: ぬぷっ read as あぶっ (0.70) → "OOPS."; dosei/55: part of ジュプ → "YES". Correct SFX reads on these pages are 0.74+. Likely fix: measure SFX-style reads over more pages and raise the floor for SFX-style lettering (not dialogue) to about 0.72, or require the reading length to match the number of glyphs in the region.
- **Lettering next to a see-through balloon erased into blotches, nothing drawn.** dosei/30, bottom panel: the pink グボッ that overlaps the tail of the translucent balloon is wiped into grey-white rectangles and no English is drawn there (its own unit ボッ was left alone as unsure, 0.58). Likely cause: the balloon unit's erase takes in detector mask pixels of lettering that falls inside the balloon's box ellipse. Likely fix: keep mask components that belong to another unit (or to a left-alone unit) out of the balloon unit's erase.

## Medium

- **Very narrow balloons still get floor-size text.** dotei2/40: "RIGHT THERE... FEELS NICE." at size 12 in a 56 px wide balloon; the rewrite "THERE... FEELS GOOD." is no bigger, so it is dropped. Likely fix: lines that fit at no size already get a limit from the balloon's width (`bubble_letter_budget`) and the prompt names their too-long words; do the same for lines near the floor size, and ask for fewer words (one or two short words per line), not only shorter ones.
- **Tall see-through balloon not found, text tiny.** dosei/55: イくぅーーーっ！ in a tall translucent balloon is drawn as a tiny "I'M COMING...!" at its top, through the older box path. Likely fix: let `_apply_bubble_boxes` use a detected box for a long single column even when the flood fill fails, or let the box path use the whole column height and the balloon renderer.
- **Stray 「 from OCR becomes a quote in English.** manga-ocr reads a gap between columns as 「: dosei/30 陽太ママパンスト履いて「めっちゃ興奮してない？ → `YOUTA'S MOM, WEARING PANTYHOSE... "AREN'T YOU SUPER TURNED ON?"`. Likely fix: drop an unmatched 「 or 」 in `normalize_ocr_text`.
- **Slanted SFX keeps the wrong plain reading.** dotei2/14: スリ… slanted 33 degrees reads upright as スリ．．． (0.74) but the plain reading んぃ．．． (0.70) is kept because `_deskewed_reading` needs a 0.1 gain, so it becomes "MMH...". Likely fix: keep the straightened reading when the plain one is below about 0.75 and the straightened one is surer at all.
- **Tall SFX drawn as a small horizontal word.** dosei/30 top: the vertical グボッ becomes a small horizontal "GULP", although `_prefer_vertical_sfx` turned the same SFX lower on the page into big vertical letters. Find out why it did not apply here (collision with the balloon next to it, or the aspect/gain limits). Also, the see-through balloon in the bottom panel loses the panel border that showed through it (erased to a pale patch).

## Low

- **Commas drawn in vertical SFX.** hige/5: ぐぐっ… is read as んぐっ、んっ、 and drawn vertically as "MMGH, MMH,". Likely fix: strip commas from SFX render text (`_render_vertical_sfx` and the horizontal SFX path).
- **Stroke left beside a translated moan.** dosei/55 top left: あぁっ becomes "OH!" with the top stroke of the first あ left above it. Likely fix: check whether the stroke is in the detector mask; if not, extend `_lettering_trailing_marks`-style mask growth to pieces touching the region's edge.

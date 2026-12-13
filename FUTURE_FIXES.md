# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it under its severity.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

- **Narrow balloon dialogue cut down to its last words.** When a balloon line fits at no size, the shorten pass (`_shorten_narrow_balloon_lines`) gets size 0 back for the rewrite too, and the box renderer's `_fit_narrow_dialogue_rescue` keeps only a tail that fits. dotei2/14: じゃあ入れるわね ("ALL RIGHT, I'M PUTTING IT IN.") is drawn as "IT IN."; dotei2/40: そ、そう ("R-RIGHT.") as "RIGHT". Likely fix: for a size-0 line, base the shorten limit on how many letters fit the balloon's width at the readable minimum (not longest word minus 2), and stop the rescue from dropping words of balloon dialogue (try the condensed face and the minimum size first).
- **Bed-creak SFX split in two and half translated.** The detector cuts ギシッ into ギ and シッ, and each piece is read on its own: dotei2/40 ギ → "GYAH!"/"KYAH!" while シッ stays Japanese; dotei2/14 シッ read as ライツ → "RIGHT THERE" while the big ギ stays. `_merge_lettering_fragments` only joins one-character readings. Likely fix: before OCR, join lettering pieces outside balloons that sit in one column (or row) with the same colour and a gap under one glyph size, and read the union.
- **Confident misreads of SFX drawn over lettering that stays.** Some stylised SFX read at 0.6-0.7 confidence, just over `_MIN_LETTERING_OCR_CONFIDENCE`, as unrelated words, and only part of the lettering is erased. dotei2/14: ずにゅう read as いくらい (0.65) → "HOW DEEP..." on top of the pink lettering; dotei2/40: ぬぷっ read as あぶっ (0.70) → "OOPS."; dosei/55: part of ジュプ → "YES". Correct SFX reads on these pages are 0.74+. Likely fix: measure SFX-style reads over more pages and raise the floor for SFX-style lettering (not dialogue) to about 0.72, or require the reading length to match the number of glyphs in the region.
- **Lettering next to a see-through balloon erased into blotches, nothing drawn.** dosei/30, bottom panel: the pink グボッ that overlaps the tail of the translucent balloon is wiped into grey-white rectangles and no English is drawn there (its own unit ボッ was left alone as unsure, 0.58). Likely cause: the balloon unit's erase takes in detector mask pixels of lettering that falls inside the balloon's box ellipse. Likely fix: keep mask components that belong to another unit (or to a left-alone unit) out of the balloon unit's erase.

## Medium

- **Very narrow balloons still get floor-size text.** dotei2/40: "RIGHT THERE... FEELS NICE." at size 12 in a 56 px wide balloon; the rewrite "THERE... FEELS GOOD." is no bigger, so it is dropped. Likely fix: the same width-based letter limit as the High entry above, and ask for fewer words (one or two short words per line), not only shorter ones.
- **Tall see-through balloon not found, text tiny.** dosei/55: イくぅーーーっ！ in a tall translucent balloon is drawn as a tiny "I'M COMING...!" at its top, through the older box path. Likely fix: let `_apply_bubble_boxes` use a detected box for a long single column even when the flood fill fails, or let the box path use the whole column height and the balloon renderer.
- **Stray 「 from OCR becomes a quote in English.** manga-ocr reads a gap between columns as 「: dosei/30 陽太ママパンスト履いて「めっちゃ興奮してない？ → `YOUTA'S MOM, WEARING PANTYHOSE... "AREN'T YOU SUPER TURNED ON?"`. Likely fix: drop an unmatched 「 or 」 in `normalize_ocr_text`.
- **Slanted SFX keeps the wrong plain reading.** dotei2/14: スリ… slanted 33 degrees reads upright as スリ．．． (0.74) but the plain reading んぃ．．． (0.70) is kept because `_deskewed_reading` needs a 0.1 gain, so it becomes "MMH...". Likely fix: keep the straightened reading when the plain one is below about 0.75 and the straightened one is surer at all.
- **Tall SFX drawn as a small horizontal word.** dosei/30 top: the vertical グボッ becomes a small horizontal "GULP", although `_prefer_vertical_sfx` turned the same SFX lower on the page into big vertical letters. Find out why it did not apply here (collision with the balloon next to it, or the aspect/gain limits). Also, the see-through balloon in the bottom panel loses the panel border that showed through it (erased to a pale patch).

## Low

- **Commas drawn in vertical SFX.** hige/5: ぐぐっ… is read as んぐっ、んっ、 and drawn vertically as "MMGH, MMH,". Likely fix: strip commas from SFX render text (`_render_vertical_sfx` and the horizontal SFX path).
- **Stroke left beside a translated moan.** dosei/55 top left: あぁっ becomes "OH!" with the top stroke of the first あ left above it. Likely fix: check whether the stroke is in the detector mask; if not, extend `_lettering_trailing_marks`-style mask growth to pieces touching the region's edge.

# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it under its severity.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

- **Merged SFX column misread as another word.** dotei2/14 panel 4: the column ギシ… is cut into ギ, シ and the dots; the merge reads ギャ + dots as ギャン… (0.72) and it is drawn as "GRRGH..." or "NGAAH...", a moan where the page has a bed creak. Likely fix: when a merged reading is barely over the floor (under 0.8), read the union through the lettering views (`_lettering_ocr_views`) as well and keep it only if two views agree; else leave the pieces alone.

## Medium

- **Very narrow balloons still get floor-size text.** dotei2/40: "RIGHT THERE... FEELS NICE." at size 12 in a 56 px wide balloon; the rewrite "THERE... FEELS GOOD." is no bigger, so it is dropped. Likely fix: lines that fit at no size already get a limit from the balloon's width (`bubble_letter_budget`) and the prompt names their too-long words; do the same for lines near the floor size, and ask for fewer words (one or two short words per line), not only shorter ones.
- **Tall see-through balloon not found, text tiny.** dosei/55: イくぅーーーっ！ in a tall translucent balloon is drawn as a tiny "I'M COMING...!" at its top, through the older box path. Likely fix: let `_apply_bubble_boxes` use a detected box for a long single column even when the flood fill fails, or let the box path use the whole column height and the balloon renderer.
- **Stray 「 from OCR becomes a quote in English.** manga-ocr reads a gap between columns as 「: dosei/30 陽太ママパンスト履いて「めっちゃ興奮してない？ → `YOUTA'S MOM, WEARING PANTYHOSE... "AREN'T YOU SUPER TURNED ON?"`. Likely fix: drop an unmatched 「 or 」 in `normalize_ocr_text`.
- **Slanted SFX left alone although its straightened reading is right.** dotei2/14: スリ… slanted 33 degrees reads upright as スリ．．． (0.74), but the plain reading んぃ．．． (0.70) is kept because `_deskewed_reading` needs a 0.1 gain; that is now under the SFX floor, so the lettering is left alone instead of becoming "MMH...". Likely fix: keep the straightened reading when the plain one is under the SFX floor and the straightened one clears it.
- **Tall SFX drawn as a small horizontal word.** dosei/30 top: the vertical グボッ becomes a small horizontal "GULP", although `_prefer_vertical_sfx` turned the same SFX lower on the page into big vertical letters. dotei2/14 panel 4 too: the merged ギシ… column became a small horizontal "GRRGH..." in one run and a big vertical "GAAH..." in another, so the outcome depends on the English length. Same for dotei2/14's right ビキ: a tiny horizontal "TWITCH" with a brown smear of the yellow glyphs left under it in one run, a clean big vertical "TSSK" in another. Find out why it did not apply here (collision with the balloon next to it, or the aspect/gain limits). Also, the see-through balloon in the bottom panel loses the panel border that showed through it (erased to a pale patch).

## Low

- **Commas drawn in vertical SFX.** hige/5: ぐぐっ… is read as んぐっ、んっ、 and drawn vertically as "MMGH, MMH,". Likely fix: strip commas from SFX render text (`_render_vertical_sfx` and the horizontal SFX path).
- **Stroke left beside a translated moan.** dosei/55 top left: あぁっ becomes "OH!" with the top stroke of the first あ left above it. Likely fix: check whether the stroke is in the detector mask; if not, extend `_lettering_trailing_marks`-style mask growth to pieces touching the region's edge.

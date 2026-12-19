# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`). `kaki` is `raw-manga/(C91) [Hito no Fundoshi (Yukiyoshi Mamizu)] Kaki Hoshuu Soushuuhen 1~6+/` and `futari` is `raw-manga/[グラスタートル] ふたりの母 叔母・夏樹編/`.

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it under its severity.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

- **One see-through balloon's column split into two units.** futari/37: わかった？ in a translucent balloon over a shirt is read as わか and った？, translated as "YOU" and "GOT IT?" and drawn far apart in the same balloon. A drawn line of the art probably cuts the balloon's fill in two, and each half becomes a balloon unit. Likely fix: in `layout.group_text_by_bubbles`, join balloon units whose glyphs belong to one detector text block and sit in the same detected balloon box.
- **First glyph of a column taken by the touching balloon above.** kaki/4: two touching balloons hold キケン？ and 大丈夫 おしりぅぇ; 大 goes to the upper unit, so they read キケン？大 and 丈夫おしりうぇ and come out as "DANGER? BIG" and "STURDY BUTT WHE". Likely fix: when `_apply_bubble_boxes` splits a fill per detected balloon, assign glyphs by text block (a block's glyphs stay together) or by which balloon's interior holds the glyph's centre, not by the smallest box around it.
- **Thin coloured SFX row half erased.** kaki/15: two rows of red ニヤ ニヤ ニヤ above a crowd. Both read ニャニヤニヤ; the left row becomes a big black "GRIN GRIN GRIN", the right row is read as dialogue, only its middle is erased (ニヤ and ーヤ stay) and a tiny stacked "GRIN GRIN GRIN" is drawn there. Likely fix: give the same reading the same style ("sfx" when another unit with that text is SFX, or for repeated short kana), and erase the whole row (the detector mask covers only part of the thin strokes; grow it to the lettering colour along the row like `_lettering_trailing_marks`).

## Medium

- **Slanted dialogue on the art drawn as sideways SFX.** kaki/15 top: うらやましー in an open balloon cut by the page edge is straightened (-22 degrees) and read right, but `_render_vertical_sfx` draws it as sideways lettering ("SO JEALOUS") over the わははは SFX next to it. Likely fix: never use the vertical SFX render for dialogue-style units; use `_render_tilted_lettering` or the upright box instead.
- **Very narrow balloons still get floor-size text.** dotei2/40: "RIGHT THERE... FEELS NICE." at size 12 in a 56 px wide balloon; the rewrite "THERE... FEELS GOOD." is no bigger, so it is dropped. Likely fix: lines that fit at no size already get a limit from the balloon's width (`bubble_letter_budget`) and the prompt names their too-long words; do the same for lines near the floor size, and ask for fewer words (one or two short words per line), not only shorter ones.
- **Tall see-through balloon not found, text tiny.** dosei/55: イくぅーーーっ！ in a tall translucent balloon is drawn as a tiny "I'M COMING...!" at its top, through the older box path. Likely fix: let `_apply_bubble_boxes` use a detected box for a long single column even when the flood fill fails, or let the box path use the whole column height and the balloon renderer.
- **Stray 「 from OCR becomes a quote in English.** manga-ocr reads a gap between columns as 「: dosei/30 陽太ママパンスト履いて「めっちゃ興奮してない？ → `YOUTA'S MOM, WEARING PANTYHOSE... "AREN'T YOU SUPER TURNED ON?"`. Likely fix: drop an unmatched 「 or 」 in `normalize_ocr_text`.
- **Slanted SFX left alone although its straightened reading is right.** dotei2/14: スリ… slanted 33 degrees reads upright as スリ．．． (0.74), but the plain reading んぃ．．． (0.70) is kept because `_deskewed_reading` needs a 0.1 gain; that is now under the SFX floor, so the lettering is left alone instead of becoming "MMH...". Likely fix: keep the straightened reading when the plain one is under the SFX floor and the straightened one clears it.
- **Tall SFX drawn as a small horizontal word.** dosei/30 top: the vertical グボッ becomes a small horizontal "GULP", although `_prefer_vertical_sfx` turned the same SFX lower on the page into big vertical letters. dotei2/14 panel 4 too: the merged ギシ… column became a small horizontal "GRRGH..." in one run and a big vertical "GAAH..." in another, so the outcome depends on the English length. Same for dotei2/14's right ビキ: a tiny horizontal "TWITCH" with a brown smear of the yellow glyphs left under it in one run, a clean big vertical "TSSK" in another. Find out why it did not apply here (collision with the balloon next to it, or the aspect/gain limits). Also, the see-through balloon in the bottom panel loses the panel border that showed through it (erased to a pale patch).

## Low

- **Commas drawn in vertical SFX.** hige/5: ぐぐっ… is read as んぐっ、んっ、 and drawn vertically as "MMGH, MMH,". Likely fix: strip commas from SFX render text (`_render_vertical_sfx` and the horizontal SFX path).
- **Stroke left beside a translated moan.** dosei/55 top left: あぁっ becomes "OH!" with the top stroke of the first あ left above it. Likely fix: check whether the stroke is in the detector mask; if not, extend `_lettering_trailing_marks`-style mask growth to pieces touching the region's edge.

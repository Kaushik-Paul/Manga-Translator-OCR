# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`). `kaki` is `raw-manga/(C91) [Hito no Fundoshi (Yukiyoshi Mamizu)] Kaki Hoshuu Soushuuhen 1~6+/`, `futari` is `raw-manga/[グラスタートル] ふたりの母 叔母・夏樹編/`, `karamitsuku` is `raw-manga/[Negurie] Karamitsuku Shisen 5 [Digital]/`, and `chotto` is `raw-manga/Chotto B-sen Shiofuki ka Mitai Hokenshitsu no Sensei ni Hitomebore Full Color-ban/`.

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it under its severity.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

*(No open High issues.)*

## Medium

- **Small balloons missed completely before OCR.** kaki/96 top-right panel (two small narrow white balloons containing `ふー`), kaki/56 (small `はっ` balloons), kaki/72 bottom-left (small balloon containing `い`, dropped as a lone 1-char non-balloon SFX), and futari/59 bottom-right (small pink balloon containing `ん？`) stay in Japanese. Likely fix: check whether `comic-text-detector`'s mask had pixels for them that were dropped by `min_area` / component filtering in `layout.py` or `detector.py`, and lower the floor for small components inside a detected balloon box.
- **Faint coloured text barely visible inside bright/translucent balloons.** futari/59 bottom-left (`うん` -> `"YEAH"` rendered in pale blue over a bright translucent balloon, nearly invisible). Likely fix: in `render_text_in_bubble`, require stronger luma contrast (`>= 100`, or darken pale chromatic fills when `paper_luma > 180`) instead of keeping faint pastel fills at `abs(luma - paper_luma) >= 70`.
- **Connected double-lobe balloons leave one lobe empty.** chotto/53 middle-right (all text packed into the upper lobe while the lower lobe is completely empty white). Likely fix: when a `BubbleMask` has two wide lobes joined by a narrow waist with source glyphs in both, split per lobe or distribute wrapped lines across both lobes.
- **Light/translucent balloons get harsh white text with thick black outline.** futari/18 bottom-left (`"AUNTIE...?"` in lavender balloon, also touching the narrow edges) and middle panel (`"COMING!"`), plus futari/52 top-right. Dark text with a thin white halo in the raw page (`叔母さん・・・`) is picked as white fill + black outline instead of readable dark text. Likely fix: check `detect_text_color` and `render_text_in_bubble` on `futari/18` so dark-filled text with a white halo inside a light balloon renders as dark text (with a subtle light halo only when needed over busy translucent art).

- **Slanted dialogue on the art drawn as sideways SFX.** kaki/15 top: うらやましー in an open balloon cut by the page edge is straightened (-22 degrees) and read right, but `_render_vertical_sfx` draws it as sideways lettering ("SO JEALOUS") over the わははは SFX next to it. Likely fix: never use the vertical SFX render for dialogue-style units; use `_render_tilted_lettering` or the upright box instead.
- **Very narrow balloons still get floor-size text.** dotei2/40: "RIGHT THERE... FEELS NICE." at size 12 in a 56 px wide balloon; the rewrite "THERE... FEELS GOOD." is no bigger, so it is dropped. Likely fix: lines that fit at no size already get a limit from the balloon's width (`bubble_letter_budget`) and the prompt names their too-long words; do the same for lines near the floor size, and ask for fewer words (one or two short words per line), not only shorter ones.
- **Tall see-through balloon not found, text tiny.** dosei/55: イくぅーーーっ！ in a tall translucent balloon is drawn as a tiny "I'M COMING...!" at its top, through the older box path. Likely fix: let `_apply_bubble_boxes` use a detected box for a long single column even when the flood fill fails, or let the box path use the whole column height and the balloon renderer.
- **Stray 「 from OCR becomes a quote in English.** manga-ocr reads a gap between columns as 「: dosei/30 陽太ママパンスト履いて「めっちゃ興奮してない？ → `YOUTA'S MOM, WEARING PANTYHOSE... "AREN'T YOU SUPER TURNED ON?"`. Likely fix: drop an unmatched 「 or 」 in `normalize_ocr_text`.
- **Slanted SFX left alone although its straightened reading is right.** dotei2/14: スリ… slanted 33 degrees reads upright as スリ．．． (0.74), but the plain reading んぃ．．． (0.70) is kept because `_deskewed_reading` needs a 0.1 gain; that is now under the SFX floor, so the lettering is left alone instead of becoming "MMH...". Likely fix: keep the straightened reading when the plain one is under the SFX floor and the straightened one clears it.
- **Tall SFX drawn as a small horizontal word.** dosei/30 top: the vertical グボッ becomes a small horizontal "GULP", although `_prefer_vertical_sfx` turned the same SFX lower on the page into big vertical letters. dotei2/14 panel 4 too: the merged ギシ… column became a small horizontal "GRRGH..." in one run and a big vertical "GAAH..." in another, so the outcome depends on the English length. Same for dotei2/14's right ビキ: a tiny horizontal "TWITCH" with a brown smear of the yellow glyphs left under it in one run, a clean big vertical "TSSK" in another. Find out why it did not apply here (collision with the balloon next to it, or the aspect/gain limits). Also, the see-through balloon in the bottom panel loses the panel border that showed through it (erased to a pale patch).

## Low

- **See-through balloons over busy art erase to smudges.** futari/63: お母さんには言わないで in a translucent balloon across a panel border; the erase leaves pale and smeared patches over the window and the white border band (a small red smear too). futari/37: a pale notch where the ? touched the sleeve edge. Likely fix: rebuild balloon units whose erase found a non-paper surface (`_surface_background`) with LaMa as well, like lettering on the art.
- **Commas drawn in vertical SFX.** hige/5: ぐぐっ… is read as んぐっ、んっ、 and drawn vertically as "MMGH, MMH,". Likely fix: strip commas from SFX render text (`_render_vertical_sfx` and the horizontal SFX path).
- **Stroke left beside a translated moan.** dosei/55 top left: あぁっ becomes "OH!" with the top stroke of the first あ left above it. Likely fix: check whether the stroke is in the detector mask; if not, extend `_lettering_trailing_marks`-style mask growth to pieces touching the region's edge.

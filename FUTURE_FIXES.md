# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`). `kaki` is `raw-manga/(C91) [Hito no Fundoshi (Yukiyoshi Mamizu)] Kaki Hoshuu Soushuuhen 1~6+/`, `futari` is `raw-manga/[グラスタートル] ふたりの母 叔母・夏樹編/`, `karamitsuku` is `raw-manga/[Negurie] Karamitsuku Shisen 5 [Digital]/`, and `chotto` is `raw-manga/Chotto B-sen Shiofuki ka Mitai Hokenshitsu no Sensei ni Hitomebore Full Color-ban/`.

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. Update this file once per fix run (not after each individual PR): remove every fixed or no-longer-reproducible entry and add newly found problems under their severity after rechecking recent conversions.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

*(No open High issues.)*

## Medium

- **Tiny unboxed balloons missed by both detectors.** kaki/96 top-right panel (two small narrow white balloons containing `ふー`), kaki/56 (small `はっ` balloons), kaki/72 bottom-left (small balloon containing `い`, dropped as a lone 1-char non-balloon SFX), kaki/83 bottom-left (small narrow blue `はー…` balloon, dropped as a 1-char non-balloon fragment because `ー` is stripped), and kaki/126 middle-right (small white `ぬぽ` balloon) stay in Japanese because neither `comic-text-detector` nor RT-DETR-v2 boxes them (detected unmasked balloons like futari/59's pink `ん？` are now recovered by `_recover_unmasked_balloon_groups`). Likely fix: check whether lowering RT-DETR-v2's box threshold for small white/coloured ovals or letting 1-kana + prolongation-mark moans (`はー…`) inside small bright ovals bypass `_merge_lettering_fragments` recovers them without false positives.
- **Slanted dialogue on the art drawn as sideways SFX.** kaki/15 top: うらやましー in an open balloon cut by the page edge is straightened (-22 degrees) and read right, but `_render_vertical_sfx` draws it as sideways lettering ("SO JEALOUS") over the わははは SFX next to it. Likely fix: never use the vertical SFX render for dialogue-style units; use `_render_tilted_lettering` or the upright box instead.
- **Very narrow balloons still get floor-size text.** dotei2/40: "RIGHT THERE... FEELS NICE." at size 12 in a 56 px wide balloon; the rewrite "THERE... FEELS GOOD." is no bigger, so it is dropped. Likely fix: lines that fit at no size already get a limit from the balloon's width (`bubble_letter_budget`) and the prompt names their too-long words; do the same for lines near the floor size, and ask for fewer words (one or two short words per line), not only shorter ones.
- **Tall see-through balloon not found, text tiny.** dosei/55: イくぅーーーっ！ in a tall translucent balloon is drawn as a tiny "I'M COMING...!" at its top, through the older box path. Likely fix: let `_apply_bubble_boxes` use a detected box for a long single column even when the flood fill fails, or let the box path use the whole column height and the balloon renderer.
- **Stray 「 from OCR becomes a quote in English.** manga-ocr reads a gap between columns as 「: dosei/30 陽太ママパンスト履いて「めっちゃ興奮してない？ → `YOUTA'S MOM, WEARING PANTYHOSE... "AREN'T YOU SUPER TURNED ON?"`. Likely fix: drop an unmatched 「 or 」 in `normalize_ocr_text`.
- **Slanted SFX left alone although its straightened reading is right.** dotei2/14: スリ… slanted 33 degrees reads upright as スリ．．． (0.74), but the plain reading んぃ．．． (0.70) is kept because `_deskewed_reading` needs a 0.1 gain; that is now under the SFX floor, so the lettering is left alone instead of becoming "MMH...". Likely fix: keep the straightened reading when the plain one is under the SFX floor and the straightened one clears it.
- **Tall SFX drawn as a small horizontal word.** dosei/30 top: the vertical グボッ becomes a small horizontal "GULP", although `_prefer_vertical_sfx` turned the same SFX lower on the page into big vertical letters. dotei2/14 panel 4 too: the merged ギシ… column became a small horizontal "GRRGH..." in one run and a big vertical "GAAH..." in another, so the outcome depends on the English length. Same for dotei2/14's right ビキ: a tiny horizontal "TWITCH" with a brown smear of the yellow glyphs left under it in one run, a clean big vertical "TSSK" in another. Find out why it did not apply here (collision with the balloon next to it, or the aspect/gain limits). Also, the see-through balloon in the bottom panel loses the panel border that showed through it (erased to a pale patch).

## Low

- **See-through balloons over busy art erase to smudges.** futari/63: お母さんには言わないで in a translucent balloon across a panel border; the erase leaves pale and smeared patches over the window and the white border band (a small red smear too). futari/37: a pale notch where the ? touched the sleeve edge. Likely fix: rebuild balloon units whose erase found a non-paper surface (`_surface_background`) with LaMa as well, like lettering on the art.
- **Narrow vertical page-margin credits fail upright render.** karamitsuku/164 bottom-left page margin: `絡みつく視線44/おわり` (`"CLINGING GAZE 4 - THE END"`) sits in a 44×364 px margin strip outside the panels and fails upright rendering (`render-failed`), staying in Japanese. Likely fix: for tall single-column non-balloon credits in page margins (`w < 50`, `h > 4 * w`), rotate 90 degrees along the margin strip (like vertical SFX) instead of trying to fit upright words horizontally.
- **Commas drawn in vertical SFX.** hige/5: ぐぐっ… is read as んぐっ、んっ、 and drawn vertically as "MMGH, MMH,". Likely fix: strip commas from SFX render text (`_render_vertical_sfx` and the horizontal SFX path).
- **Stroke left beside a translated moan.** dosei/55 top left: あぁっ becomes "OH!" with the top stroke of the first あ left above it. Likely fix: check whether the stroke is in the detector mask; if not, extend `_lettering_trailing_marks`-style mask growth to pieces touching the region's edge.

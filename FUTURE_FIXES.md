# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`). `kaki` is `raw-manga/(C91) [Hito no Fundoshi (Yukiyoshi Mamizu)] Kaki Hoshuu Soushuuhen 1~6+/`, `futari` is `raw-manga/[グラスタートル] ふたりの母 叔母・夏樹編/`, `karamitsuku` is `raw-manga/[Negurie] Karamitsuku Shisen 5 [Digital]/`, `chotto` is `raw-manga/Chotto B-sen Shiofuki ka Mitai Hokenshitsu no Sensei ni Hitomebore Full Color-ban/`, `almarosso` is `raw-manga/Almarosso Married Woman Investigator Nagi/`, and `pentacle` is `raw-manga/Pentacle Shimipan Kanojo no Okaa-san ni Hitomebore Kobamenai Otokomasari no Haha/`.

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. Update this file once per fix run (not after each individual PR): remove every fixed or no-longer-reproducible entry and add newly found problems under their severity after rechecking recent conversions.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

*(None currently open — verified with a 5-page blind retest on `master` after PR #272.)*

## Medium

- **SFX inside a white background gap between art outlines treated as balloon dialogue.** hige/8 top-left panel right side: `コリッ♡` (nipple-pinch SFX sitting in a narrow white gap between hair and hand) gets an unboxed white flood fill (`box=(463,270,67,157)`), is OCR'd as `コーッ` (`conf=0.64`), and translates as `...!` instead of an SFX (`PINCH` / `RUB`). Likely fix: reject unboxed white flood fills whose glyphs are SFX-shaped (`_is_effect_like_source`) or whose interior contains hair/hand border intrusions (`conf < 0.72`), or let short katakana + `っ` sounds (`コーッ`/`コリッ`) inside unboxed gaps fall through to the SFX path.
- **Split `ギッ` / `ぎゅむっ` SFX half-erased by detached strokes.** dotei2/15 bottom panel: top-center `ギッ` -> `CREAK` leaves part of the detached `ッ` stroke beside it; dotei2/39 top-right panel: blue `ぎゅむっ` splits so `"SQUEEZE"` draws tiny while `むっ` stays un-erased underneath (the `GYAH`/`STARE` misreads on `ギッ` are fixed by PR #274's `manga-ocr-base-CPT` upgrade). Likely fix: guard split colored/vertical SFX against partial replacement, and check why `_lettering_trailing_marks` missed detached `ッ` strokes next to `ギ`.
- **Top-edge `はぁ` moan on art mistranslated as `"YEAH"` and rotated vertically.** dosei/18 top edge left of the upper balloon: pink `はぁ` clipped near `y=0` renders vertically as `"YEAH"` while the matching `はぁ` right beside it stays in Japanese. Likely fix: check `dosei/18` OCR/translation for the clipped top-edge `はぁ` and keep 2-char moans (`はぁ`) translated as breaths (`HAAH`/`AH`) rather than `"YEAH"`.

## Low

- **Tiny unboxed balloons missed by both detectors.** kaki/96 top-right lower `ふー`, kaki/72 bottom-left `い`, kaki/105 (`はっ`, `ふ`, `ごっ`), kaki/126 (`ぬぽ`), and pentacle/52 bottom-right lower `はぁ` stay in Japanese when neither `comic-text-detector` (`blk` + `seg`) nor RT-DETR-v2 detects them (closed pastel balloons like kaki/83's blue `はー…` and unmasked YOLO-block closed balloons like kaki/56's top-right `はっ` are now recovered by PR #268). Likely fix: only cleanly addressable with a balloon/text detector better trained on tiny 1–2 kana ovals; leave safely untouched rather than risking false positives on art.
- **Handwritten brush scrawl inside thin translucent bubbles missed by detectors.** karamitsuku/153 bottom panel: thin handwritten translucent capsules (`素人童貞卒業っ`, `いちかちゃんで…`, `くっ…黒ギャルで…`) are missed by RT-DETR-v2 and only 9–42% masked by `comic-text-detector` (PR #274's `manga-ocr-base-CPT` now reads `素人童貞卒業` at `conf=0.89`, and `_drop_partial_colored_lettering` safely leaves them untouched). Likely fix: only addressable with a detector trained on thin translucent brush capsules; leave safely untouched rather than risking false positives on art.
- **See-through balloons over busy art erase to smudges.** futari/63: お母さんには言わないで in a translucent balloon across a panel border; the erase leaves pale and smeared patches over the window and the white border band (a small red smear too). futari/37: a pale notch where the ? touched the sleeve edge. Likely fix: rebuild balloon units whose erase found a non-paper surface (`_surface_background`) with LaMa as well, like lettering on the art.
- **Narrow vertical page-margin credits fail upright render.** karamitsuku/164 bottom-left page margin: `絡みつく視線44/おわり` (`"CLINGING GAZE 4 - THE END"`) sits in a 44×364 px margin strip outside the panels and fails upright rendering (`render-failed`), staying in Japanese. Likely fix: for tall single-column non-balloon credits in page margins (`w < 50`, `h > 4 * w`), rotate 90 degrees along the margin strip (like vertical SFX) instead of trying to fit upright words horizontally.
- **Commas drawn in vertical SFX.** hige/5: ぐぐっ… is read as んぐっ、んっ、 and drawn vertically as "MMGH, MMH,". Likely fix: strip commas from SFX render text (`_render_vertical_sfx` and the horizontal SFX path).
- **Stroke left beside a translated moan or border-straddling SFX.** dosei/55 top left: あぁっ becomes "OH!" with the top stroke of the first あ left above it; dosei/21 middle-left: pink `グッ` straddling the panel border leaves one pink stroke above `"SQUEEZE"`. Likely fix: check whether the stroke is in the detector mask; if not, extend `_lettering_trailing_marks`-style mask growth to pieces touching the region's edge (including across a panel border line).
- **Tiny stifle balloon `つ…` translates to a bare ellipsis.** kaki/103 top-left panel: tiny balloon `つ…` (stifled gasp `っ…`) renders as `...` instead of `NGH...` / `T-...`. Likely fix: document lone `っ…` / `つ…` gasp balloons in `_READING_RULES` so they render as a stifled breath rather than bare dots.

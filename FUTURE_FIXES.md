# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`). `kaki` is `raw-manga/(C91) [Hito no Fundoshi (Yukiyoshi Mamizu)] Kaki Hoshuu Soushuuhen 1~6+/`, `futari` is `raw-manga/[グラスタートル] ふたりの母 叔母・夏樹編/`, `karamitsuku` is `raw-manga/[Negurie] Karamitsuku Shisen 5 [Digital]/`, `chotto` is `raw-manga/Chotto B-sen Shiofuki ka Mitai Hokenshitsu no Sensei ni Hitomebore Full Color-ban/`, `almarosso` is `raw-manga/Almarosso Married Woman Investigator Nagi/`, and `pentacle` is `raw-manga/Pentacle Shimipan Kanojo no Okaa-san ni Hitomebore Kobamenai Otokomasari no Haha/`.

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. Update this file once per fix run (not after each individual PR): remove every fixed or no-longer-reproducible entry and add newly found problems under their severity after rechecking recent conversions.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

*(None currently open — verified across 11 retested pages on `master` after PR #281–#283.)*

## Medium

*(None currently open — verified after PR #281–#283: `dosei/18` clipped top-edge `はぁ`, `dotei2/39` blue `ぎゅむっ` / `ギシタパ` / `パンパ`, `karamitsuku/164` `ギッシ` / `イラッ…`, `hige/8` `むにゅ`, `almarosso/30` `ビクッ♡`, and `dotei2/15` `I-I FEEL IT TOO` border / pink `ヌプッ` are all resolved, with a 5-page blind retest across `chotto/53`, `kaki/145`, `futari/45`, `pentacle/52`, and `karamitsuku/175` showing zero regressions.)*

## Low

- **Tiny unboxed balloons missed by both detectors.** kaki/96 top-right lower `ふー`, kaki/72 bottom-left `い`, kaki/105 (`はっ`, `ふ`, `ごっ`), kaki/126 (`ぬぽ`), and pentacle/52 bottom-right lower `はぁ` stay in Japanese when neither `comic-text-detector` (`blk` + `seg`) nor RT-DETR-v2 detects them (closed pastel balloons like kaki/83's blue `はー…` and unmasked YOLO-block closed balloons like kaki/56's top-right `はっ` are now recovered by PR #268). Likely fix: only cleanly addressable with a balloon/text detector better trained on tiny 1–2 kana ovals; leave safely untouched rather than risking false positives on art.
- **Handwritten brush scrawl inside thin translucent bubbles missed by detectors.** karamitsuku/153 bottom panel: thin handwritten translucent capsules (`素人童貞卒業っ`, `いちかちゃんで…`, `くっ…黒ギャルで…`) are missed by RT-DETR-v2 and only 9–42% masked by `comic-text-detector` (PR #274's `manga-ocr-base-CPT` now reads `素人童貞卒業` at `conf=0.89`, and `_drop_partial_colored_lettering` safely leaves them untouched). Likely fix: only addressable with a detector trained on thin translucent brush capsules; leave safely untouched rather than risking false positives on art.
- **See-through balloons over busy art erase to smudges.** futari/63: お母さんには言わないで in a translucent balloon across a panel border; the erase leaves pale and smeared patches over the window and the white border band (a small red smear too). futari/37: a pale notch where the ? touched the sleeve edge. Likely fix: rebuild balloon units whose erase found a non-paper surface (`_surface_background`) with LaMa as well, like lettering on the art.
- **Narrow vertical page-margin credits fail upright render.** karamitsuku/164 bottom-left page margin: `絡みつく視線44/おわり` (`"CLINGING GAZE 4 - THE END"`) sits in a 44×364 px margin strip outside the panels and fails upright rendering (`render-failed`), staying in Japanese. Likely fix: for tall single-column non-balloon credits in page margins (`w < 50`, `h > 4 * w`), rotate 90 degrees along the margin strip (like vertical SFX) instead of trying to fit upright words horizontally.
- **Small leftover stroke or outline tip beside translated SFX/brush text.** dosei/55 top left: あぁっ becomes "AH..." with the top stroke of the first あ left above it; dosei/21 middle-left: pink `グッ` straddling the panel border leaves one pink stroke above `"SQUEEZE"`; dotei2/15 bottom panel: `CREAK` still has a ~10 px unmasked lower tip of `ッ` (PR #282 fixed the balloon border and upper half); karamitsuku/164: olive-outlined `PARTNER!!` / `FOOD'S HERE!` leave small green outline tips / unmasked `!!`. Likely fix: extend `_lettering_trailing_marks` / white-outlined halo cleanup carefully without bleeding into art outlines.
- **Tiny stifle balloon `っ…` intermittently translates to a bare ellipsis.** kaki/103 top-left panel: tiny balloon `っ…` (now read cleanly by `manga-ocr-base-CPT` at `conf=1.00`) translates to `NGH...` on some runs and bare `...` on others. Likely fix: document lone `っ…` / `つ…` gasp balloons in `_READING_RULES` so they consistently render as a stifled breath rather than bare dots.

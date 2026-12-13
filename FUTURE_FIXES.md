# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it under its severity.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

None open.

## Medium

### Lettering bits the detector misses stay behind
The detector mask misses small parts of lettering: the dots after it ("ジャリ。。" on dotei2/5, "カララ。。。" on dotei2/3, "ザザ：" on dotei2/23) and sometimes the end of the last glyph and its outline (the bottom of カララ, the "に" ending dosei/2's slanted cover line). They stay when the rest is erased, and LaMa continues the ink it finds at the mask edge, so a missed piece of white outline becomes a column of ghost blobs (dotei2/3).
- Tried: adding to the LaMa mask the near-black and near-white bits that touch it and are smaller than a glyph. It fixed dotei2/3, but took in dark hair next to ガチャッ (dotei2/23, repainted orange) and the white outlines of neighbouring untouched lettering (ゾ and は on almarosso/26, half erased). Near-white only, closer and smaller: still half erased は and ゾ. Not merged.
- Likely fix: the balloon-only `_with_stray_marks` idea for lettering: add blobs in line with the column (dots, glyph ends) within about 1.5 glyph sizes, and never a blob that belongs to another detected text region.

### SFX translations are tiny next to big vertical lettering
A tall SFX column gets a small horizontal English word: "CREAK" for the big キィッ on dotei2/5 and dotei2/23, "RUSTLE..." for カララ on dotei2/3. Rule 2 (text size follows the source).
- `_render_vertical_sfx` only runs after every other render failed.
- Likely fix: for a column at least 2.2x taller than wide, use the vertical render first when the horizontal render's size is under about half the source glyph size.

### Small text in big see-through balloons
dosei/41: "COMMAND MODE!" is size 19 in a 149x373 balloon, "I WONDER IF IT'LL WORK ON ME" size 19 in a 134x289 one, while the source glyphs are about 35 px.
- Look at the balloon mask the flood fill gives these translucent balloons (narrow strips that follow the glyph columns) and at `_balloon_font_cap`.

### Narrow balloons force small text
Tall thin balloons only fit one short word per line, so long words push the size to the floor: dotei2/3 "YOU SHOULD JUST ENJOY YOURSELF TOO." (89 px wide) and "THE NIGHT ROADS ARE DARK, SO BE CAREFUL." (106 px) render at size 14.
- Tried: a "narrow: words of max N letters" hint in the line tag. The flash model ignored it (still "GOOD EVENING~", "YOURSELF").
- Likely fix: one focused follow-up LLM call, only for lines whose render fell to the floor size, asking for a shorter version with that word-length limit.

### Unsure readings of lettering inside a false balloon get translated
hige/7: the プルル lettering on the art sits in a 345x695 "balloon" (the bubble estimate covers the art), is read as "それではなく、" at confidence 0.44 and becomes "IT'S NOT THAT...". The erase leaves smudges on the skin. The 0.6 confidence floor (`_MIN_LETTERING_OCR_CONFIDENCE`) only applies outside balloons.
- Likely fix: apply the floor to short balloon readings too when the balloon is much bigger than its text, or when the reading is under about 0.5.

## Low

### Straightened titles on coloured art have nowhere to render
dosei/2: the slanted cover title "魔法使い入門" is now read correctly ("INTRO TO MAGIC USE"), but the renderer finds no safe surface on the teal cover (`no safe non-bubble surface`) and restores the Japanese. The reading also misses "魔", which a see-through balloon covers.
- Likely fix: for a straightened unit, render the English rotated by the same slant over the erased glyphs, as `_render_vertical_sfx` does for columns.

# Future fixes

Fixes worth trying next, grouped by severity. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

Severity:
- **High**: a reader notices it at once and it costs meaning or ruins a panel: wrong translation, Japanese left in a balloon, an erase that leaves a visible mess. Common on many pages.
- **Medium**: the page reads correctly but breaks a quality rule in `AGENTS.md`: text too small, an awkward phrase, a damaged outline.
- **Low**: rare or small: a few leftover dots, a faint smudge.

Within a severity, the most valuable fix comes first. When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it under its severity.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## High

### Outlined SFX on the art erase badly
White-outlined lettering drawn over the art (no balloon) leaves white patches, grey smears or bits of panel border behind. Examples: dotei2/23 (ガチャッ crossing the door edge and panel border), dotei2/5 (キィッ), dotei2/3 (カララ), almarosso/26 (はぁ, ビクッ heart).
- Cause: Telea inpainting can't rebuild art under thick lettering, and `_paper_fill_color` takes the lettering's own white outline for paper (ガチャッ gets `paper=[255 255 255]` and is stamped white).
- Tried: skipping the paper fill when the ring beyond the glyphs is not mostly paper (`clip_mask is None` units only). White patches became grey smears dragged from the panel border and gutter. Mixed, not merged.
- Likely fix: an ML inpainter (LaMa, as in comic-translate and manga-image-translator) on Modal for balloon-less lettering. Until then, leaving lettering that touches a panel border untouched may beat a smeared erase.

## Medium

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

### "立花さんの奥さん" becomes "MRS. TACHIBANA'S WIFE"
dotei2/23. 〜さんの奥さん is "Mr. X's wife" or just "MRS. X". A one-line example in `_WRITING_RULES` would likely fix it.

### Erasing a glyph fused with the balloon outline breaks the outline
hige/7: the left stroke of "はぁ" touches the balloon outline, so the erase removes part of the outline and leaves a grey smear, and "HAAH" touches the edge.
- Likely fix: in `_bubble_clip_for_region`, keep a few pixels inside the balloon outline out of the erase mask, even where the glyph footprint reaches it.

## Low

### Trailing dots of SFX stay behind
The detector mask misses the small dots after lettering, so they stay when the rest is erased: "ジャリ。。" on dotei2/5, "カララ。。。" on dotei2/3, "ザザ：" on dotei2/23. The same happens to a last glyph: the "に" ending dosei/2's slanted cover line stays as a white hook.
- Likely fix: the balloon-only `_with_stray_marks` idea for lettering: add dot-shaped blobs in line with the column, within about 1.5 glyph sizes, to the erase mask.

### Smudge where translucent balloons overlap
dosei/2: an orange ghost appears in the "昨日もコンビニのお姉さんに…" balloon where it overlaps the "マジだって！" balloon. Likely from `_surface_background` sampling the wrong surface.

### Straightened titles on coloured art have nowhere to render
dosei/2: the slanted cover title "魔法使い入門" is now read correctly ("INTRO TO MAGIC USE"), but the renderer finds no safe surface on the teal cover (`no safe non-bubble surface`) and restores the Japanese. The reading also misses "魔", which a see-through balloon covers.
- Likely fix: for a straightened unit, render the English rotated by the same slant over the erased glyphs, as `_render_vertical_sfx` does for columns.

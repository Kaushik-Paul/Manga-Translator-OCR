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

None open.

## Low

### Straightened titles on coloured art have nowhere to render
dosei/2: the slanted cover title "魔法使い入門" is now read correctly ("INTRO TO MAGIC USE"), but the renderer finds no safe surface on the teal cover (`no safe non-bubble surface`) and restores the Japanese. The reading also misses "魔", which a see-through balloon covers.
- Likely fix: for a straightened unit, render the English rotated by the same slant over the erased glyphs, as `_render_vertical_sfx` does for columns.

### Dots detected as their own unit after an SFX stay
dotei2/3: the "。。。" after カララ (now "RUSTLE" drawn along the column) is a separate detected "．．．" unit, so `_lettering_trailing_marks` does not take it (it only takes detector pixels no unit claimed), and the dots stay below the English. Same for the second dot after はぁっ ("WHOA") on almarosso/26.
- Likely fix: merge a punctuation-only unit into the lettering unit it continues (in line, within one glyph size), so its dots join that unit's LaMa mask.
- Tried before LaMa: growing the erase mask into ink touching it took in hair (dotei2/23) and half erased neighbouring lettering (almarosso/26).

# Future fixes

Fixes worth trying next, most valuable first. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it here.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## Rendering

### 1. Leftover pause dots in balloons
The detector's mask can miss the last dot of a vertical "・・・", so one dot stays under the English after erasing.
- Seen on: takemama/3 (`あら・・・` balloon, top right: the bottom dot remains below "OH MY...").
- Fix: inside a balloon, also erase small dark blobs in the source column's line (below or above the masked glyphs), since the balloon interior is plain paper.

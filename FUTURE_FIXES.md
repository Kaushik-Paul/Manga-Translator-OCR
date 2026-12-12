# Future fixes

Fixes worth trying next, most valuable first. Each entry says what goes wrong, a page that shows it, and the most likely fix. Test pages named here live in `manga_testing/<set>/` (gitignored; the raw pages are in the bucket under `raw-manga/`).

When you fix one, delete its entry in the same PR. When you find a new problem you can't fix now, add it here.

Decided against: sending the page image to the model (a vision model). It would settle the few speaker mix-ups that text alone cannot, but those edge cases are acceptable.

## Rendering

### 1. Erased balloons with the text drawn elsewhere
Sometimes a tall balloon is erased, and its translation ends up small beside it, so the balloon looks empty.
- Seen on: almarosso/26 (tall balloon left of "EHHH" in the bottom panel; its text "JUICY-JUICY..." is drawn outside it).
- Fix: when a unit's render box ends up outside the erased balloon, retry inside the balloon's own mask before falling back to free placement.

### 2. Vertical SFX with repeated words
The vertical SFX fallback fits "THROB THROB THROB" on two small lines in a thin column.
- Seen on: dotei2/20 (`つポポポッ`).
- Fix: ask for one SFX word (with "x3" or a single repeat) when the source column is thin, or let the vertical fallback prefer one line.

### 3. Logos and credits in one-line strips
A short line of lettering on the art, laid out as one wide strip, often gets a longer English text that cannot fit the strip, so the render fails and the Japanese is restored.
- Seen on: takemama/3 (`タケママ委員会`, translated "THE TAKE-MAMA COMMITTEE", left in Japanese).
- Fix: let the region renderer grow a strip's box sideways into free art, or ask for a shorter translation (a name) when the source is one short line of lettering.

### 4. Leftover pause dots in balloons
The detector's mask can miss the last dot of a vertical "・・・", so one dot stays under the English after erasing.
- Seen on: takemama/3 (`あら・・・` balloon, top right: the bottom dot remains below "OH MY...").
- Fix: inside a balloon, also erase small dark blobs in the source column's line (below or above the masked glyphs), since the balloon interior is plain paper.

## Web UI

### 5. `vh` sizes inside the Spaces iframe
On Hugging Face the app runs in an iframe as tall as the whole page, so `vh` and `dvh` units mean the page height, not the screen height. `main/ui/styles.py` still uses them in six places, including the popups (`100dvh`, `92dvh`) and the phone preview gallery (`60vh`).
- Fix: replace them with pixel or `clamp()` values, then check the popups and the Library preview on a phone on the real Space.

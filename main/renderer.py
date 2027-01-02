"""
Text replacement renderer.

Handles:
1. Inpainting (cleaning) original text using the ML-detected text mask
2. Rendering translated English text that fits within the region
3. Compositing the result onto the original image
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
import string

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

_MODULE_DIR = Path(__file__).resolve().parent
_FONTS_DIR = _MODULE_DIR / "fonts"


def _font_paths(*font_files: str) -> list[str]:
    """Build candidate font paths from bundled assets."""
    return [str(_FONTS_DIR / file_name) for file_name in font_files]


# Use bundled comic-lettering fonts for natural manga dialogue/SFX rendering.
# animeace2.otf has full printable ASCII (0x20-0x7E) and is safer as primary.
# CCWildWordsRoman.ttf has a limited charset (missing ^, _, {, }, |, ~) and
# renders unsupported chars as tofu boxes.
_DIALOGUE_FONT_SEARCH_PATHS = _font_paths(
    "animeace2.otf",
    "CCWildWordsRoman.ttf",
)

_SFX_FONT_SEARCH_PATHS = _font_paths(
    "animeace2.otf",
    "CCWildWordsRoman.ttf",
)

_NARROW_DIALOGUE_FONT_SEARCH_PATHS = _font_paths(
    "CCWildWordsRoman.ttf",
    "animeace2.otf",
)


def _find_font(search_paths: list[str]) -> str | None:
    """Find an available font from an ordered path list."""
    for path in search_paths:
        if Path(path).exists():
            return path
    return None


_DIALOGUE_FONT_PATH = _find_font(_DIALOGUE_FONT_SEARCH_PATHS)
_SFX_FONT_PATH = _find_font(_SFX_FONT_SEARCH_PATHS) or _DIALOGUE_FONT_PATH
_NARROW_DIALOGUE_FONT_PATH = (
    _find_font(_NARROW_DIALOGUE_FONT_SEARCH_PATHS) or _DIALOGUE_FONT_PATH
)
_DEFAULT_FONT_PATH = _DIALOGUE_FONT_PATH or _SFX_FONT_PATH

# ---------------------------------------------------------------------------
# Font charset cache — prevents tofu □ boxes by checking glyph coverage
# ---------------------------------------------------------------------------
_FONT_CHARSET_CACHE: dict[str, set[int]] = {}


def _get_font_charset(font_path: str) -> set[int]:
    """Parse supported codepoints from a font file (cached)."""
    if font_path in _FONT_CHARSET_CACHE:
        return _FONT_CHARSET_CACHE[font_path]

    import subprocess

    supported: set[int] = set()
    try:
        result = subprocess.run(
            ["fc-query", "--format=%{charset}\n", font_path],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            for part in result.stdout.strip().split():
                if "-" in part:
                    start_s, end_s = part.split("-", 1)
                    for cp in range(int(start_s, 16), int(end_s, 16) + 1):
                        supported.add(cp)
                else:
                    supported.add(int(part, 16))
    except Exception as e:
        logger.debug("fc-query failed for %s: %s — checking glyphs with PIL", font_path, e)
    if not supported:
        # The Spaces image has no fontconfig. Assuming all ASCII drew "~" as a
        # box in CCWildWordsRoman, which has no tilde ("TAKU~" -> "TAKU□").
        supported = _pil_charset(font_path)

    _FONT_CHARSET_CACHE[font_path] = supported
    return supported


def _pil_charset(font_path: str) -> set[int]:
    """Printable ASCII and Latin-1 codepoints the font draws with a real glyph.

    A missing character renders as the font's .notdef glyph, the same image
    as a codepoint no font has.
    """
    try:
        font = ImageFont.truetype(font_path, 32)
    except OSError:
        return set(range(0x20, 0x7F))

    def drawn(ch: str) -> bytes:
        image = Image.new("L", (64, 64), 0)
        ImageDraw.Draw(image).text((8, 8), ch, font=font, fill=255)
        return image.tobytes()

    notdef = drawn(chr(0x10FFFD))
    return {
        cp
        for cp in [*range(0x20, 0x7F), *range(0xA0, 0x100)]
        if cp == 0x20 or drawn(chr(cp)) != notdef
    }


def _sanitize_for_font(text: str, font_path: str | None) -> str:
    """Strip or replace characters that the given font cannot render.

    Characters outside the font's charset would render as □ (tofu) boxes.
    Common replacements (smart quotes → ASCII quotes, em-dash → hyphen, etc.)
    are applied first, then any remaining unsupported chars are removed.
    """
    if not font_path or not text:
        return text

    charset = _get_font_charset(font_path)
    if not charset:
        return text  # Can't determine charset, pass through

    # Quick check: if all characters are supported, return as-is
    if all(ord(c) in charset for c in text):
        return text

    # Apply common replacements for unsupported chars
    _REPLACEMENTS = {
        "\u2018": "'", "\u2019": "'", "\u201A": "'",
        "\u201C": '"', "\u201D": '"', "\u201E": '"',
        "\u2013": "-", "\u2014": "-", "\u2012": "-",
        "\u2026": "...",
        "\u2605": "*", "\u2606": "*",
        "\u2022": "-",
        "\u00B7": ".",
        "\u2192": "->", "\u2190": "<-",
        "\u266A": "~", "\u266B": "~",
        "\u2665": "<3", "\u2764": "<3",
        "\u301C": "~", "\uFF5E": "~",
    }

    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if cp in charset:
            out.append(ch)
        elif ch in _REPLACEMENTS:
            # Replace with ASCII equivalent, but only keep chars the font supports
            replacement = _REPLACEMENTS[ch]
            out.append("".join(c for c in replacement if ord(c) in charset) or "")
        elif 0x20 <= cp <= 0x7E:
            # Basic ASCII that the font doesn't support — unlikely but skip
            out.append("")
        else:
            # Unknown unsupported char — silently drop
            pass

    result = "".join(out)
    # Clean up doubled spaces from removed chars
    result = " ".join(result.split())
    return result.strip() if result.strip() else text


def _snap_extreme_neutrals(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Snap achromatic colours to pure black or white.

    Comic text is almost never intentionally grey.  If the detected
    colour is achromatic (low chroma) it is meant to be either black
    or white, so snap to whichever is closer.  Coloured text (high
    chroma) is returned unchanged.  For achromatic (low chroma)
    colours, returns ``None`` — the caller should fall back to its
    own brightness-based logic, which is more reliable for B&W manga.
    """
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    chroma = max(r, g, b) - min(r, g, b)

    # Achromatic → return None so the brightness fallback handles it.
    # Most manga text is pure black or white; the brightness-based
    # fallback in render_text_on_image is more reliable for these.
    if chroma < 60:
        return None

    return (r, g, b)


def detect_text_color(
    region_image: NDArray,
    region_mask: NDArray | None = None,
) -> tuple[int, int, int] | None:
    """Detect the foreground (text) colour from an original manga region.

    Uses spatial analysis: border pixels define the background colour,
    then Otsu thresholding on the colour-distance-from-background map
    cleanly separates text from background.  The median colour of
    the text pixels is returned.

    Only returns a colour for clearly *chromatic* text (e.g. coloured
    dialogue in colour manga).  For black, white, or grey text the
    function returns ``None`` so that the caller's brightness-based
    fallback handles it — that logic is more robust for B&W pages.

    Args:
        region_image: Cropped region from the *original* image (BGR).
        region_mask: Per-pixel text mask for this region (255=text).

    Returns:
        RGB tuple of the detected text colour, or None if detection
        fails or the colour is achromatic (black/white/grey).
    """
    if region_image is None or region_image.size == 0:
        return None

    h, w = region_image.shape[:2]
    if h < 6 or w < 6:
        return None

    if len(region_image.shape) != 3 or region_image.shape[2] < 3:
        return None

    # Work in RGB for the colour result.
    img_rgb = cv2.cvtColor(region_image, cv2.COLOR_BGR2RGB)

    # ── Strategy A: use the ML text mask directly if available ──
    if region_mask is not None and region_mask.shape[:2] == (h, w):
        if region_mask.max() > 1:
            _, binary_mask = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
        else:
            binary_mask = (region_mask > 0).astype(np.uint8) * 255

        text_pixels = img_rgb.reshape(-1, 3)[binary_mask.ravel() > 0]
        if len(text_pixels) >= 5:
            median_color = np.median(text_pixels.astype(np.float64), axis=0)
            rgb = tuple(int(c) for c in median_color.round())
            return _snap_extreme_neutrals(rgb)

    # ── Strategy B: border-sampling + Otsu (comic-translate approach) ──
    # 1. Border sampling — thin ring of pixels around the edge = background
    bw = max(2, min(h, w) // 8)
    top = img_rgb[:bw, :]
    bottom = img_rgb[-bw:, :]
    left = img_rgb[bw:-bw, :bw]
    right = img_rgb[bw:-bw, -bw:]

    border_pixels = np.concatenate(
        [
            top.reshape(-1, 3),
            bottom.reshape(-1, 3),
            left.reshape(-1, 3),
            right.reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float64)

    bg = np.median(border_pixels, axis=0)

    # 2. Per-pixel Euclidean distance from the background colour.
    flat = img_rgb.reshape(-1, 3).astype(np.float64)
    dist = np.sqrt(np.sum((flat - bg) ** 2, axis=1))

    # 3. Otsu threshold on the distance map.
    dist_u8 = np.clip(dist, 0, 255).astype(np.uint8)
    threshold = max(float(cv2.threshold(dist_u8, 0, 255, cv2.THRESH_OTSU)[0]), 25.0)

    # 4. Extract text pixels and compute their median colour.
    text_mask_flat = dist > threshold
    n_text = int(np.sum(text_mask_flat))
    if n_text < 5:
        return None

    fg = np.median(flat[text_mask_flat], axis=0).round().astype(int)
    rgb = (int(fg[0]), int(fg[1]), int(fg[2]))
    return _snap_extreme_neutrals(rgb)


def _outline_color_for_text(
    text_rgb: tuple[int, int, int],
) -> tuple[int, int, int]:
    """Choose an outline/stroke colour that contrasts with the text colour."""
    r, g, b = text_rgb
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    return (255, 255, 255) if luma < 128 else (0, 0, 0)


def inpaint_text_region(
    image: NDArray,
    x: int,
    y: int,
    w: int,
    h: int,
    region_mask: NDArray | None = None,
    clip_mask: NDArray | None = None,
    return_telea_mask: bool = False,
) -> NDArray | tuple[NDArray, NDArray | None]:
    """
    Remove original text from a region using inpainting.

    If a text mask is provided (from the ML detector), uses it directly
    for precise inpainting. Otherwise falls back to threshold-based detection.

    Args:
        image: Full page image (BGR).
        x, y, w, h: Bounding box of the text region.
        region_mask: Per-pixel text mask for this region (255=text, 0=background).
        clip_mask: Optional mask (same size as the region) limiting where
            pixels may be erased, e.g. a balloon interior so the halo
            expansion never eats into the balloon outline.
        return_telea_mask: When True, also return a local uint8 mask of pixels
            erased via OpenCV Telea (either because no paper surface was found
            or because ``_surface_background`` rebuilt wide non-paper art), so
            the pipeline can replace Telea smears with LaMa.

    Returns:
        Modified image with the text region cleaned (or ``(image, telea_mask)``
        when ``return_telea_mask`` is True).
    """
    result = image.copy()
    region = result[y : y + h, x : x + w]

    mask = build_inpaint_mask(region, region_mask)

    # Ensure mask is uint8
    mask = mask.astype(np.uint8)
    if clip_mask is not None and clip_mask.shape[:2] == mask.shape[:2]:
        mask[clip_mask == 0] = 0

    inside = None if clip_mask is None or clip_mask.shape[:2] != mask.shape[:2] else clip_mask > 0
    paper_fill = _paper_fill_color(region, mask, inside=inside)
    telea_mask: NDArray | None = None
    if paper_fill is not None:
        # Speech bubbles and narration boxes are cleaner when the detected text
        # is painted back to the local paper colour before a small inpaint pass.
        # Telea alone tends to leave grey/black ink shadows in large glyph holes.
        # Interpolate smoothly across clean surrounding paper so translucent or
        # subtly graded balloons (e.g. dosei/48's grey-to-white balloon) do not
        # get bright flat ghost silhouettes in the shape of the erased glyphs.
        cleaned = region.copy()
        local_paper = _local_paper_fill(region, mask, paper_fill, inside=inside)
        cleaned[mask > 0] = local_paper[mask > 0]
        # Where the text sat on a wide non-paper surface (a translucent
        # balloon over art, a panel-border band), continue that surface
        # instead of stamping paper-coloured patches.
        surface = _surface_background(
            region,
            mask,
            paper_fill,
            inside=inside,
        )
        if surface is not None:
            deviation = np.max(
                np.abs(surface.astype(np.int16) - paper_fill.astype(np.int16)), axis=2
            )
            hot = (deviation > _SURFACE_DIFF) & (mask > 0)
            cleaned[hot] = surface[hot]
            hot_px = int(np.count_nonzero(hot))
            mask_px = max(1, int(cv2.countNonZero(mask)))
            if hot_px >= 30:
                if hot_px >= 0.30 * mask_px:
                    telea_mask = mask.copy()
                else:
                    # Dilate slightly so Telea's transition edge blends cleanly
                    # under LaMa while staying inside the erase mask.
                    hot_u8 = hot.astype(np.uint8) * 255
                    telea_mask = cv2.bitwise_and(
                        cv2.dilate(hot_u8, np.ones((5, 5), np.uint8)), mask
                    )
        # Only blend a thin ring at the mask edge.  Inpainting the whole mask
        # would discard the paper fill and drag outline/border ink into the
        # hole wherever the mask touches a balloon or caption-box edge.
        inner = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=2)
        ring = cv2.subtract(mask, inner)
        inpainted = cv2.inpaint(cleaned, ring, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
    else:
        # Non-paper art/background needs true inpainting, but keep the radius
        # bounded so large decorative text does not smear the surrounding art.
        radius = int(np.clip(round(min(w, h) * 0.025), 3, 8))
        inpainted = cv2.inpaint(region, mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
        if cv2.countNonZero(mask) > 0:
            telea_mask = mask.copy()
    result[y : y + h, x : x + w] = inpainted

    if return_telea_mask:
        return result, telea_mask
    return result


# Max per-channel distance from the paper colour that still counts as paper.
_SURFACE_DIFF = 18


def _local_paper_fill(
    region: NDArray,
    mask: NDArray,
    paper_fill: np.ndarray,
    inside: NDArray | None = None,
) -> NDArray:
    """Smooth per-pixel paper colour interpolated from clean surrounding paper.

    On flat white balloons this matches ``paper_fill`` everywhere.  On gently
    graded or translucent balloons (where the local paper drifts by 5-18 levels
    across the balloon, below ``_SURFACE_DIFF``), normalized Gaussian smoothing
    of clean paper pixels avoids stamping flat ghost silhouettes in the shape
    of erased glyphs while ignoring dark ink and the immediate glyph halo.
    """
    erase = mask > 0
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    ink = gray.astype(np.int16) < cv2.medianBlur(gray, 11).astype(np.int16) - 25
    if int(paper_fill.mean()) > 128:
        ink |= gray < 60
    diff = np.max(np.abs(region.astype(np.int16) - paper_fill.astype(np.int16)), axis=2)
    # Exclude a thin fringe around the erase mask so anti-aliased white halos
    # next to dark glyphs do not brighten the sampled translucent paper.
    fringe = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
    paper_src = ~fringe & ~ink & (diff <= _SURFACE_DIFF)
    if inside is not None:
        paper_src &= inside
    if int(np.count_nonzero(paper_src)) < 40:
        out = np.empty_like(region)
        out[:] = paper_fill
        return out

    w_map = paper_src.astype(np.float32)
    sigma = float(np.clip(min(region.shape[0], region.shape[1]) * 0.18, 12.0, 28.0))
    w_blur = cv2.GaussianBlur(w_map, (0, 0), sigmaX=sigma, sigmaY=sigma)
    num = cv2.GaussianBlur(
        region.astype(np.float32) * w_map[:, :, None],
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )
    out = np.empty_like(region)
    out[:] = paper_fill
    valid = (w_blur > 0.05) & erase
    if np.any(valid):
        interp = num[valid] / w_blur[valid, None]
        out[valid] = np.clip(np.rint(interp), 0, 255).astype(np.uint8)
    return out


def _surface_background(
    region: NDArray,
    mask: NDArray,
    paper_fill: np.ndarray,
    inside: NDArray | None = None,
) -> NDArray | None:
    """Background behind ``mask`` rebuilt from wide non-paper surfaces.

    Returns ``None`` when the erased text is surrounded only by paper, so
    ordinary balloons keep the plain paper fill.

    Thin ink (balloon outlines, panel lines, glyph halos) never acts as an
    inpainting source: a 5x5 opening keeps only surfaces at least ~5 px wide.
    Neither does anything that can only be reached from the text by crossing
    such ink, e.g. art outside the balloon outline.  This avoids the black
    smears that whole-mask Telea used to drag in from outlines.

    ``inside`` (a balloon interior) limits the sources further: a gap or a
    faint stretch in the outline must not let the art around a balloon
    count as the surface its text was printed on.
    """
    erase = mask > 0
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    # Lines darker than their local surroundings (outlines and their
    # anti-aliasing).  Without this an outline bordering a wide gray area
    # outside the balloon survives the opening and bridges into the text.
    ink = gray.astype(np.int16) < cv2.medianBlur(gray, 11).astype(np.int16) - 25
    if int(paper_fill.mean()) > 128:
        # Very dark wide areas on light paper are ink (thick outlines, solid
        # blacks), not a surface the text was printed on.
        ink |= gray < 60
    diff = np.max(np.abs(region.astype(np.int16) - paper_fill.astype(np.int16)), axis=2)
    off_paper = ((diff > _SURFACE_DIFF) & ~erase & ~ink).astype(np.uint8) * 255
    wide = (
        cv2.morphologyEx(
            off_paper,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        > 0
    )
    sources = ~erase & ~ink & ((diff <= _SURFACE_DIFF) | wide)
    if inside is not None:
        sources &= inside
    _, labels = cv2.connectedComponents((sources | erase).astype(np.uint8), connectivity=4)
    touching = np.unique(labels[erase])
    reachable = np.isin(labels, touching[touching > 0]) & sources
    near_text = (
        cv2.dilate(
            mask.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
        > 0
    )
    if np.count_nonzero(wide & reachable & near_text) < 30:
        return None
    holes = (~reachable).astype(np.uint8) * 255
    return cv2.inpaint(region, holes, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def build_inpaint_mask(
    region_image: NDArray,
    region_mask: NDArray | None,
) -> NDArray:
    """Return the exact mask used to erase a detected text region.

    Keeping this operation reusable is important: if rendering is rejected, the
    pipeline must restore every pixel that inpainting touched.  Restoring only
    the raw detector mask leaves white/blurred halos around the source glyphs.
    """
    h, w = region_image.shape[:2]
    if region_mask is not None and region_mask.shape[:2] == (h, w):
        mask = region_mask.copy()
        if mask.max() > 1:
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        else:
            mask = (mask > 0).astype(np.uint8) * 255
    else:
        gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray)) > 127:
            _, mask = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
        else:
            _, mask = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

    return _complete_inpaint_mask(region_image, mask).astype(np.uint8)


def _complete_inpaint_mask(region: NDArray, mask: NDArray) -> NDArray:
    """Expand a detector text mask enough to remove antialiasing and ink halos."""
    h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return mask.astype(np.uint8)

    binary = mask.astype(np.uint8)
    if binary.max() > 1:
        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)
    else:
        binary = (binary > 0).astype(np.uint8) * 255

    if cv2.countNonZero(binary) == 0:
        return binary

    bbox = _mask_bbox(binary)
    if bbox is None:
        return binary
    x1, y1, x2, y2 = bbox
    text_span = max(1, min(x2 - x1, y2 - y1))

    close_k = _odd(int(np.clip(round(text_span * 0.045), 3, 11)))
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
        iterations=1,
    )

    dilate_k = _odd(int(np.clip(round(text_span * 0.16), 5, 25)))
    expanded = cv2.dilate(
        binary,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k)),
        iterations=1,
    )

    paper_color = _paper_fill_color(region, expanded)
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    near_k = _odd(int(np.clip(round(text_span * 0.32), 9, 45)))
    near_text = cv2.dilate(
        binary,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_k, near_k)),
        iterations=1,
    )

    if paper_color is not None:
        # If a detector mask misses antialiased outlines around the glyph, capture
        # nearby pixels whose colour differs from the local paper surface.
        diff = np.linalg.norm(
            region.astype(np.int16) - paper_color.astype(np.int16),
            axis=2,
        )
        ink_like = ((diff > 28) | (gray < 195)).astype(np.uint8) * 255
        halo = cv2.bitwise_and(near_text, ink_like)
        completed = cv2.bitwise_or(expanded, halo)
    else:
        # Free-floating white/black lettering on art: grow toward high-contrast
        # ink near the detector mask so leftover glyph fragments are erased.
        local = gray[y1:y2, x1:x2]
        if local.size == 0:
            return expanded
        local_mean = float(np.mean(local))
        if local_mean < 140:
            # White/light glyphs on dark art.
            ink_like = (gray >= max(165, int(local_mean + 45))).astype(np.uint8) * 255
        else:
            # Dark glyphs on mid/bright art.
            ink_like = (gray <= min(140, int(local_mean - 35))).astype(np.uint8) * 255
        halo = cv2.bitwise_and(near_text, ink_like)
        # Keep halo from eating large art regions: only accept components that
        # touch the original detector mask.
        halo = cv2.bitwise_and(
            halo,
            cv2.dilate(
                binary,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k)),
                iterations=1,
            ),
        )
        completed = cv2.bitwise_or(expanded, halo)

    return cv2.morphologyEx(
        completed,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )


def _paper_fill_color(
    region: NDArray, mask: NDArray, inside: NDArray | None = None
) -> np.ndarray | None:
    """Return a local BGR paper colour for bright low-saturation text surfaces.

    ``inside`` (a balloon interior) limits the sample: around tight text the
    region crop is mostly the art outside the balloon, and a grey backdrop
    would otherwise become the balloon's paper colour.
    """
    if region is None or region.size == 0 or len(region.shape) != 3:
        return None
    if mask.shape[:2] != region.shape[:2]:
        return None

    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    outside = mask == 0
    if inside is not None:
        outside &= inside
    paper = outside & (gray >= 188) & (hsv[:, :, 1] <= 70)
    paper_count = int(np.sum(paper))
    area = max(1, region.shape[0] * region.shape[1])
    if paper_count < max(80, int(area * 0.05)):
        return None

    paper_ratio = paper_count / float(area)
    mean_gray = float(np.mean(gray[paper]))
    mean_sat = float(np.mean(hsv[:, :, 1][paper]))
    if paper_ratio < 0.18 and mean_gray < 222:
        return None
    if mean_sat > 58:
        return None

    fill = np.median(region[paper].astype(np.float32), axis=0)
    return np.clip(fill.round(), 0, 255).astype(np.uint8)


def render_text_on_image(
    image: NDArray,
    text: str,
    x: int,
    y: int,
    w: int,
    h: int,
    font_path: str | None = None,
    region_mask: NDArray | None = None,
    style_hint: str | None = None,
    padding: int = 4,
    text_color: tuple[int, int, int] | None = None,
    allow_bubble_expansion: bool = True,
    return_status: bool = False,
    max_font_size: int | None = None,
    keep_all_words: bool = False,
    bg_image: NDArray | None = None,
) -> NDArray | tuple[NDArray, bool]:
    """
    Render translated text within a bounding box on the image.

    Auto-sizes the font to fit, with word wrapping and centering.

    Args:
        image: Full page image (BGR).
        text: Translated text to render.
        x, y, w, h: Bounding box of the target region.
        font_path: Path to a TTF font file.
        style_hint: Optional style override ("dialogue" or "sfx").
        padding: Internal padding.
        max_font_size: Optional upper bound for the font size, e.g. from the
            source glyph size, so short text never balloons past the lettering
            it replaces.
        keep_all_words: Fail instead of drawing a shortened text that lost
            words (the fitting fallbacks keep only the words that fit, which
            can turn "I'M PUTTING IT IN." into "IT IN.").

    Returns:
        Modified image with text rendered.
    """
    def _return(rendered_image: NDArray, did_render: bool) -> NDArray | tuple[NDArray, bool]:
        if return_status:
            return rendered_image, did_render
        return rendered_image

    if not text.strip():
        return _return(image, False)
    requested_text = text

    result = image.copy()
    if style_hint in {"dialogue", "sfx"}:
        text_style = style_hint
    else:
        text_style = _infer_text_style(text, w, h)

    # Heuristic override: the detector/OCR may label a region as SFX based on
    # short source text, but the translation can clearly be dialogue.
    if text_style == "sfx":
        maybe_dialogue = _infer_text_style(text, w, h) == "dialogue"
        word_count = len(text.strip().split())
        has_sentence_punct = any(c in text for c in ".?!")
        dialogue_markers = {
            "i",
            "i'm",
            "im",
            "you",
            "you're",
            "youre",
            "we",
            "he",
            "she",
            "they",
            "it",
            "this",
            "that",
            "that's",
            "thats",
            "what",
            "why",
            "how",
            "when",
            "where",
        }
        alpha_words = [w.lower() for w in re.findall(r"[A-Za-z']+", text)]
        marker_like = word_count >= 3 and any(w in dialogue_markers for w in alpha_words)
        is_repeated_sfx = (
            len(alpha_words) >= 2
            and len(set(alpha_words)) == 1
            and not has_sentence_punct
        )

        if not is_repeated_sfx and (
            maybe_dialogue
            or word_count >= 4
            or (word_count >= 2 and has_sentence_punct)
            or (word_count >= 1 and has_sentence_punct and h > w * 1.2)
            or marker_like
        ):
            text_style = "dialogue"

    # Convert BGR to RGB for PIL
    rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)

    region_slice = result[y : y + h, x : x + w]

    # For very narrow tall regions (typical of vertical Japanese text in bubbles),
    # expand the search area horizontally so bubble detection has a chance to find
    # the actual bubble outline, which is usually wider than the text mask.
    # Keep the expansion conservative so nearby regions don't collide into the
    # same bubble and produce overlapping translations.
    search_x, search_y, search_w, search_h = x, y, w, h
    search_region_image = region_slice
    search_region_mask = region_mask
    if allow_bubble_expansion and w < 100 and h > w * 1.35 and text_style == "dialogue":
        # Vertical Japanese often occupies only the right/left lane of a much
        # wider balloon.  Expand far enough horizontally to recover the oval
        # outline; otherwise text is centered in the glyph lane and spills out
        # the near edge while the far side of the balloon stays empty.
        pad_x = min(max(int(w * 1.15), 36), 90)
        pad_y = min(max(int(h * 0.08), 8), 28)
        sx1 = max(0, x - pad_x)
        sy1 = max(0, y - pad_y)
        sx2 = min(result.shape[1], x + w + pad_x)
        sy2 = min(result.shape[0], y + h + pad_y)
        search_x, search_y = sx1, sy1
        search_w, search_h = sx2 - sx1, sy2 - sy1
        search_region_image = result[search_y : search_y + search_h, search_x : search_x + search_w]
        if region_mask is not None and region_mask.shape[:2] == (h, w):
            padded_mask = np.zeros((search_h, search_w), dtype=np.uint8)
            offset_x = x - search_x
            offset_y = y - search_y
            mask_u8 = (
                region_mask.astype(np.uint8)
                if region_mask.max() <= 1
                else (region_mask > 0).astype(np.uint8) * 255
            )
            padded_mask[
                offset_y : offset_y + h,
                offset_x : offset_x + w,
            ] = mask_u8
            search_region_mask = padded_mask
        else:
            search_region_mask = None

    # Place text near the original glyph cluster inside the region when possible.
    # For longer dialogue, optionally expand toward the enclosing bubble shape.
    box_x, box_y, box_w, box_h, bubble_used, bubble_clip_mask_local = _resolve_text_box(
        x=search_x,
        y=search_y,
        w=search_w,
        h=search_h,
        region_mask=search_region_mask,
        region_image=search_region_image,
        translated_text=text,
        text_style=text_style,
    )

    def _skip_render(reason: str) -> NDArray:
        logger.debug(
            "Skipping render (%s): style=%s bubble=%s box=(%d,%d,%d,%d) text='%s'",
            reason,
            text_style,
            bubble_used,
            box_x,
            box_y,
            box_w,
            box_h,
            " ".join(text.split())[:80],
        )
        return _return(image, False)

    non_bubble_dialogue = text_style == "dialogue" and not bubble_used
    forced_box_clip_mask: NDArray | None = None
    mask_anchored_dialogue_box = False
    if non_bubble_dialogue:
        # Non-bubble regions are often noisy merged text; force compact phrasing
        # unless the caller insists on keeping every word.
        text = (
            " ".join(text.replace("\r", " ").replace("\n", " ").split())
            if keep_all_words
            else _tighten_non_bubble_dialogue(text=text, box_w=box_w, box_h=box_h)
        )
        if _is_low_signal_dialogue_fragment(text):
            return _skip_render("low-signal non-bubble dialogue")
        if _prefer_sfx_for_free_text(text=text, box_w=box_w, box_h=box_h):
            text_style = "sfx"
            non_bubble_dialogue = False
        else:
            surface_anchor_mask = _crop_source_mask_to_box(
                region_mask=search_region_mask,
                region_x=search_x,
                region_y=search_y,
                box_x=box_x,
                box_y=box_y,
                box_w=box_w,
                box_h=box_h,
            )
            surface = _non_bubble_dialogue_surface(
                region_image=result[box_y : box_y + box_h, box_x : box_x + box_w],
                text=text,
                anchor_mask=surface_anchor_mask,
            )
            if surface is None:
                # The stricter paper-surface finder intentionally rejects many
                # edge-touching components.  A detector-anchored fallback can
                # still safely recover those missed balloons as long as it
                # supplies an explicit connected-component clip mask.
                surface = _mask_anchored_neutral_dialogue_surface(
                    region_image=result[
                        box_y : box_y + box_h,
                        box_x : box_x + box_w,
                    ],
                    anchor_mask=surface_anchor_mask,
                    text=text,
                )
            if surface is None:
                # A maskless neutral fallback cannot prove where a balloon
                # ends; drawing into that rectangle is the main source of text
                # spilling across balloon outlines. Direct-to-art narration is
                # a separate, source-anchored case and remains supported.
                art_ok = _is_mask_anchored_art_dialogue_box(
                    region_image=result[box_y : box_y + box_h, box_x : box_x + box_w],
                    region_mask=search_region_mask,
                    search_x=search_x,
                    search_y=search_y,
                    box_x=box_x,
                    box_y=box_y,
                    box_w=box_w,
                    box_h=box_h,
                    text=text,
                )
                if not art_ok:
                    # Oversized fallback boxes (merged vertical columns / padded
                    # contexts) fail the art-lane check even when the source
                    # glyph mask itself is a valid free-text lane.  Shrink to
                    # the mask bbox and retry before giving up.
                    shrunk = _shrink_box_to_source_mask(
                        region_mask=search_region_mask,
                        search_x=search_x,
                        search_y=search_y,
                        box_x=box_x,
                        box_y=box_y,
                        box_w=box_w,
                        box_h=box_h,
                    )
                    if shrunk is not None:
                        box_x, box_y, box_w, box_h = shrunk
                        art_ok = _is_mask_anchored_art_dialogue_box(
                            region_image=result[
                                box_y : box_y + box_h,
                                box_x : box_x + box_w,
                            ],
                            region_mask=search_region_mask,
                            search_x=search_x,
                            search_y=search_y,
                            box_x=box_x,
                            box_y=box_y,
                            box_w=box_w,
                            box_h=box_h,
                            text=text,
                        )
                if not art_ok:
                    return _skip_render("no safe non-bubble surface")
                mask_anchored_dialogue_box = True
            else:
                local_x, local_y, local_w, local_h, forced_box_clip_mask = surface
                box_x += local_x
                box_y += local_y
                box_w = local_w
                box_h = local_h
    if _is_punctuation_only(text):
        return _skip_render("punctuation-only")

    if (
        forced_box_clip_mask is not None
        and forced_box_clip_mask.shape[:2] != (box_h, box_w)
    ):
        forced_box_clip_mask = None

    if (
        non_bubble_dialogue
        and forced_box_clip_mask is None
        and not mask_anchored_dialogue_box
        and not _non_bubble_dialogue_has_safe_surface(
            region_image=result[box_y : box_y + box_h, box_x : box_x + box_w],
            text=text,
            box_w=box_w,
            box_h=box_h,
        )
    ):
        return _skip_render("unsafe non-bubble surface")

    is_tall_dialogue = text_style == "dialogue" and box_h > box_w * 1.20
    if font_path:
        font_file = font_path
    elif text_style == "sfx":
        font_file = _SFX_FONT_PATH
    elif is_tall_dialogue:
        font_file = _NARROW_DIALOGUE_FONT_PATH
    else:
        font_file = _DIALOGUE_FONT_PATH
    if font_file is None:
        font_file = _DEFAULT_FONT_PATH

    # Strip characters the selected font can't render (prevents □ tofu boxes).
    text = _sanitize_for_font(text, font_file)

    if text_style == "dialogue":
        text_padding = max(5, int(round(min(box_w, box_h) * 0.06)), padding)
    else:
        text_padding = max(1, padding - 4)
    avail_w = box_w - 2 * text_padding
    avail_h = box_h - 2 * text_padding
    # If the clip mask is already box-sized (from expanded bubble search),
    # use it directly; otherwise crop from the region-local mask.
    if (
        forced_box_clip_mask is not None
        and forced_box_clip_mask.shape[:2] == (box_h, box_w)
    ):
        box_clip_mask = forced_box_clip_mask
    elif (
        bubble_clip_mask_local is not None
        and bubble_clip_mask_local.shape[:2] == (box_h, box_w)
    ):
        box_clip_mask = bubble_clip_mask_local
    else:
        box_clip_mask = _crop_clip_mask_to_box(
            bubble_clip_mask_local=bubble_clip_mask_local,
            region_x=search_x,
            region_y=search_y,
            region_w=search_w,
            region_h=search_h,
            box_x=box_x,
            box_y=box_y,
            box_w=box_w,
            box_h=box_h,
        )
    if box_clip_mask is not None:
        effective_w = _effective_mask_text_width(box_clip_mask)
        if effective_w > 14:
            # Trust the interior mask width.  Previously we refused to shrink
            # below 80% of the rectangular box, which let oval/jagged balloons
            # keep a wrap width wider than their outline and spill on the sides.
            mask_avail = max(10, effective_w - 2 * text_padding)
            if mask_avail < avail_w:
                avail_w = int(mask_avail)
    if avail_w <= 10 or avail_h <= 10:
        return _skip_render("no available text area")

    dialogue_min_size = _dialogue_min_font_size(
        box_w=box_w,
        box_h=box_h,
        avail_w=avail_w,
        avail_h=avail_h,
        bubble_used=bubble_used,
    )

    # Determine outline color from background brightness. Use bg_image (e.g.
    # LaMa-rebuilt background for art lettering) when provided so Telea smears
    # do not flip dark art to black text, and restrict to the clip mask when
    # one is active so adjacent balloons outside the mask do not skew luma.
    luma_source = bg_image if bg_image is not None else result
    region = luma_source[box_y : box_y + box_h, box_x : box_x + box_w]
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    if (
        box_clip_mask is not None
        and box_clip_mask.shape[:2] == gray.shape[:2]
        and np.any(box_clip_mask > 0)
    ):
        mean_brightness = float(np.mean(gray[box_clip_mask > 0]))
    else:
        mean_brightness = float(np.mean(gray))
    if mean_brightness > 140:
        outline_color = (255, 255, 255)
        brightness_color = (0, 0, 0)
    else:
        outline_color = (0, 0, 0)
        brightness_color = (255, 255, 255)

    # Use detected text colour for fill if provided, otherwise brightness fallback.
    # Guard: ensure detected colour has sufficient contrast against the background.
    render_color = brightness_color
    if text_color is not None:
        tr, tg, tb = text_color
        text_luma = 0.299 * tr + 0.587 * tg + 0.114 * tb
        text_chroma = max(tr, tg, tb) - min(tr, tg, tb)
        contrast_ratio = abs(text_luma - mean_brightness)
        if contrast_ratio >= 40:  # Minimum perceptual contrast
            if not (text_style == "dialogue" and text_chroma > 45 and text_luma > 55):
                render_color = text_color
    # Free-floating narration on dark art is almost always white with a dark
    # outline in doujinshi. Prefer that look when the mask-anchored art path
    # was selected and the local crop is clearly dark.
    if mask_anchored_dialogue_box and mean_brightness < 130:
        render_color = (255, 255, 255)
        outline_color = (0, 0, 0)

    # Auto-size font to fit
    max_size_cap = None
    if non_bubble_dialogue and not mask_anchored_dialogue_box:
        max_size_cap = max(14, min(24, int(min(avail_w, avail_h) * 0.42)))
    if max_font_size is not None:
        max_size_cap = (
            max_font_size if max_size_cap is None else min(max_size_cap, max_font_size)
        )
    font, lines, line_spacing = _fit_text_to_box(
        draw=draw,
        text=text,
        max_w=avail_w,
        max_h=avail_h,
        font_path=font_file,
        style=text_style,
        min_size=10 if text_style == "sfx" else dialogue_min_size,
        max_size_cap=max_size_cap,
    )
    stroke_width = _stroke_width_for_font(font)
    if text_style == "dialogue" and not lines and not keep_all_words:
        rescue = _fit_narrow_dialogue_rescue(
            draw=draw,
            text=text,
            max_w=avail_w,
            max_h=avail_h,
            font_path=font_file,
            max_size_cap=max_size_cap,
        )
        if rescue is not None:
            text, font, lines, line_spacing = rescue
            stroke_width = _stroke_width_for_font(font)
            logger.debug(
                "Dialogue constraints: using narrow rescue text='%s' size=%d lines=%d",
                text,
                getattr(font, "size", 0),
                len(lines),
            )
    if text_style == "sfx" and lines:
        widest = _max_line_width(draw, lines, font, stroke_width=stroke_width)
        if widest > int(avail_w * 1.08):
            compact_text = _compact_sfx_text(text)
            if compact_text and compact_text != text:
                font2, lines2, line_spacing2 = _fit_text_to_box(
                    draw=draw,
                    text=compact_text,
                    max_w=avail_w,
                    max_h=avail_h,
                    font_path=font_file,
                    style=text_style,
                    max_size_cap=max_size_cap,
                )
                if lines2:
                    font, lines, line_spacing = font2, lines2, line_spacing2
                    text = compact_text
                    stroke_width = _stroke_width_for_font(font)
                    widest = _max_line_width(draw, lines, font, stroke_width=stroke_width)
        if (not bubble_used) and widest > int(avail_w * 1.12):
            return _skip_render("non-bubble sfx too wide")

    # Enforce minimum readable font size (12px) AND a dynamic max line count for dialogue.
    # Tall narrow bubbles need more lines; cap based on available height.
    _DIALOGUE_MIN_SIZE = dialogue_min_size
    if box_h > box_w * 3:
        _DIALOGUE_MAX_LINES = 11
    elif box_h > box_w * 2:
        _DIALOGUE_MAX_LINES = 10
    elif box_h > box_w * 1.5:
        _DIALOGUE_MAX_LINES = 8
    else:
        _DIALOGUE_MAX_LINES = 6
    if text_style == "dialogue" and lines:
        current_size = getattr(font, "size", 99)
        current_lines = len(lines)
        needs_fix = current_size < _DIALOGUE_MIN_SIZE or current_lines > _DIALOGUE_MAX_LINES
        if needs_fix:
            # First: try fitting the full text at exactly min_size — no truncation yet.
            font_full, lines_full, spacing_full = _fit_text_to_box(
                draw=draw,
                text=text,
                max_w=avail_w,
                max_h=avail_h,
                font_path=font_file,
                style=text_style,
                min_size=_DIALOGUE_MIN_SIZE,
                max_size=_DIALOGUE_MIN_SIZE,
            )
            if lines_full and getattr(font_full, "size", 0) >= _DIALOGUE_MIN_SIZE:
                # Full text fits at min readable size — use it, skip truncation entirely.
                font, lines, line_spacing = font_full, lines_full, spacing_full
                stroke_width = _stroke_width_for_font(font)
                logger.debug(
                    "Dialogue constraints: full text fits at min size=%d, lines=%d (no truncation)",
                    _DIALOGUE_MIN_SIZE, len(lines_full),
                )
                needs_fix = False
            if needs_fix:
                # Full text doesn't fit at min size — fall back to word truncation.
                words = text.split()
                fixed = False
                seen_candidates: set[str] = set()
                best_candidate: str | None = None
                best_font2 = None
                best_lines2: list[str] | None = None
                best_spacing2 = None
                for max_w in range(len(words) - 1, 0, -1):
                    candidate = _compress_dialogue_for_tiny_box(text, max_words=max_w)
                    if candidate in seen_candidates:
                        continue
                    seen_candidates.add(candidate)
                    font2, lines2, spacing2 = _fit_text_to_box(
                        draw=draw,
                        text=candidate,
                        max_w=avail_w,
                        max_h=avail_h,
                        font_path=font_file,
                        style=text_style,
                        min_size=_DIALOGUE_MIN_SIZE,
                    )
                    if not lines2:
                        continue
                    size2 = getattr(font2, "size", 0)
                    # Track the best candidate seen so far (largest font that fits line count)
                    if best_lines2 is None or (
                        len(lines2) <= _DIALOGUE_MAX_LINES
                        and (best_lines2 is None or size2 > getattr(best_font2, "size", 0))
                    ):
                        best_candidate = candidate
                        best_font2 = font2
                        best_lines2 = lines2
                        best_spacing2 = spacing2
                    if size2 >= _DIALOGUE_MIN_SIZE and len(lines2) <= _DIALOGUE_MAX_LINES:
                        font, lines, line_spacing, text = font2, lines2, spacing2, candidate
                        stroke_width = _stroke_width_for_font(font)
                        logger.debug(
                            "Dialogue constraints: truncated to %d words, size=%d lines=%d",
                            max_w, font2.size, len(lines2),
                        )
                        fixed = True
                        break
                if not fixed:
                    # Use the best candidate found even if it doesn't perfectly satisfy both
                    # constraints — better to render something than leave the bubble empty.
                    if best_candidate and best_lines2 and best_font2:
                        font, lines, line_spacing, text = best_font2, best_lines2, best_spacing2, best_candidate
                        stroke_width = _stroke_width_for_font(font)
                        logger.debug(
                            "Dialogue constraints: using best-effort candidate, size=%d lines=%d",
                            getattr(font, "size", 0), len(lines),
                        )

    # If dialogue still overflows into too many tiny lines, aggressively shorten.
    rendered_area = box_w * box_h
    if (
        text_style == "dialogue"
        and rendered_area < 4000
        and lines
        and (len(lines) >= 6 or getattr(font, "size", 12) <= 9)
    ):
        short_text = _compress_dialogue_for_tiny_box(
            text,
            max_words=3 if rendered_area < 2500 else 5,
        )
        if short_text != text:
            font2, lines2, line_spacing2 = _fit_text_to_box(
                draw=draw,
                text=short_text,
                max_w=avail_w,
                max_h=avail_h,
                font_path=font_file,
                style=text_style,
            )
            if lines2:
                font, lines, line_spacing = font2, lines2, line_spacing2
                text = short_text
                stroke_width = _stroke_width_for_font(font)

    if not lines:
        return _skip_render("no fitted lines")
    if _is_overbroken_sfx(text=text, text_style=text_style, lines=lines, font=font):
        return _skip_render("overbroken sfx")
    if _should_skip_render_text(
        text=text,
        box_w=box_w,
        box_h=box_h,
    ):
        return _skip_render("tiny/noise text")

    # Calculate total text height (anchor-aware to avoid clipping)
    line_metrics: list[tuple[int, int, int, int]] = []
    for line in lines:
        left, top, right, bottom = draw.textbbox(
            (0, 0),
            line,
            font=font,
            anchor="lt",
            stroke_width=stroke_width,
        )
        lw = max(0, int(right - left))
        lh = max(0, int(bottom - top))
        line_metrics.append((lw, lh, int(left), int(top)))

    if (
        text_style == "dialogue"
        and box_clip_mask is None
        and line_metrics
        and max(lw for lw, _, _, _ in line_metrics) > avail_w + 2
    ):
        return _skip_render("dialogue line wider than unmasked box")

    total_text_height = (
        sum(lh for _, lh, _, _ in line_metrics) + (len(lines) - 1) * line_spacing
    )
    if total_text_height > avail_h and text_style == "dialogue":
        shortened = _fit_shortened_dialogue_to_box(
            draw=draw,
            text=text,
            font_path=font_file,
            avail_w=avail_w,
            avail_h=avail_h,
            min_size=_DIALOGUE_MIN_SIZE,
            max_size=getattr(font, "size", _DIALOGUE_MIN_SIZE),
            max_lines=_DIALOGUE_MAX_LINES,
        )
        if shortened is None:
            return _skip_render("dialogue taller than box")
        font, lines, line_spacing, line_metrics, text = shortened
        stroke_width = _stroke_width_for_font(font)
        total_text_height = (
            sum(lh for _, lh, _, _ in line_metrics) + (len(lines) - 1) * line_spacing
        )
    elif total_text_height > avail_h:
        return _skip_render("text taller than box")

    # Center vertically
    start_y = box_y + text_padding + max(0, (avail_h - total_text_height) // 2)
    x_anchor = box_x + text_padding

    # Bubble masks can be narrower near the top/bottom. Prefer a layout that is
    # proven to fit every line into the usable mask band instead of only fitting
    # the rectangular bounding box.
    if box_clip_mask is not None and text_style == "dialogue":
        mask_safe_layout = _fit_dialogue_to_bubble_mask(
            draw=draw,
            text=text,
            font_path=font_file,
            avail_w=avail_w,
            avail_h=avail_h,
            mask=box_clip_mask,
            text_padding=text_padding,
            min_size=_DIALOGUE_MIN_SIZE,
            max_size=getattr(font, "size", _DIALOGUE_MIN_SIZE),
            max_lines=_DIALOGUE_MAX_LINES,
        )
        if mask_safe_layout is not None:
            font, lines, line_spacing, line_metrics, local_start_y = mask_safe_layout
            stroke_width = _stroke_width_for_font(font)
            total_text_height = (
                sum(lh for _, lh, _, _ in line_metrics)
                + (len(lines) - 1) * line_spacing
            )
            start_y = box_y + local_start_y

        base_local_start = int(start_y - box_y)
        if not _layout_fits_bubble_mask(
            mask=box_clip_mask,
            start_y=base_local_start,
            line_metrics=line_metrics,
            line_spacing=line_spacing,
            margin=2,
        ):
            slack = max(0, int(avail_h - total_text_height))
            local_min = int(text_padding)
            local_max = int(text_padding + slack)
            max_shift = min(12, slack)
            shift_candidates = [min(6, max_shift), -min(6, max_shift), max_shift, -max_shift]
            for shift in shift_candidates:
                cand = int(np.clip(base_local_start + shift, local_min, local_max))
                if _layout_fits_bubble_mask(
                    mask=box_clip_mask,
                    start_y=cand,
                    line_metrics=line_metrics,
                    line_spacing=line_spacing,
                    margin=2,
                ):
                    start_y = box_y + cand
                    break
            else:
                narrowed_w = int(avail_w)
                for _ in range(2):
                    narrowed_w = max(10, int(narrowed_w * 0.90))
                    font2, lines2, line_spacing2 = _fit_text_to_box(
                        draw=draw,
                        text=text,
                        max_w=narrowed_w,
                        max_h=avail_h,
                        font_path=font_file,
                        style=text_style,
                        min_size=_DIALOGUE_MIN_SIZE,
                    )
                    if not lines2:
                        break
                    if len(lines2) > _DIALOGUE_MAX_LINES or getattr(font2, "size", 0) < _DIALOGUE_MIN_SIZE:
                        break
                    font, lines, line_spacing = font2, lines2, line_spacing2
                    stroke_width = _stroke_width_for_font(font)

                    line_metrics.clear()
                    for line in lines:
                        left, top, right, bottom = draw.textbbox(
                            (0, 0),
                            line,
                            font=font,
                            anchor="lt",
                            stroke_width=stroke_width,
                        )
                        lw = max(0, int(right - left))
                        lh = max(0, int(bottom - top))
                        line_metrics.append((lw, lh, int(left), int(top)))

                    total_text_height = (
                        sum(lh for _, lh, _, _ in line_metrics)
                        + (len(lines) - 1) * line_spacing
                    )

                    start_y = box_y + text_padding + max(
                        0, (avail_h - total_text_height) // 2
                    )

        if not _layout_fits_bubble_mask(
            mask=box_clip_mask,
            start_y=int(start_y - box_y),
            line_metrics=line_metrics,
            line_spacing=line_spacing,
            margin=3,
        ):
            shortened_layout = _fit_shortened_dialogue_to_bubble_mask(
                draw=draw,
                text=text,
                font_path=font_file,
                avail_w=avail_w,
                avail_h=avail_h,
                mask=box_clip_mask,
                text_padding=text_padding,
                min_size=_DIALOGUE_MIN_SIZE,
                max_size=getattr(font, "size", _DIALOGUE_MIN_SIZE),
                max_lines=_DIALOGUE_MAX_LINES,
            )
            if shortened_layout is None:
                # Never trade balloon ownership for readability.  A dilated mask
                # or rectangular fallback visibly spills into artwork and can
                # overlap adjacent dialogue.  The caller restores the Japanese
                # glyphs if even the shortened, minimum-readable layout cannot
                # fit the actual balloon.
                return _skip_render("dialogue does not fit bubble mask")
            else:
                font, lines, line_spacing, line_metrics, local_start_y, text = shortened_layout
                stroke_width = _stroke_width_for_font(font)
                start_y = box_y + local_start_y

    # Draw each line centered horizontally
    clip_dialogue_to_mask = box_clip_mask is not None and text_style == "dialogue"
    if clip_dialogue_to_mask:
        text_layer = Image.new("RGBA", pil_image.size, (0, 0, 0, 0))
        target_draw = ImageDraw.Draw(text_layer)
        fill_color = (*render_color, 255)
        stroke_color = (*outline_color, 255)
    else:
        text_layer = None
        target_draw = draw
        fill_color = render_color
        stroke_color = outline_color

    # Compute final per-line draw positions first.  When a bubble clip mask is
    # active, verify the complete layout pixel-accurately against the mask:
    # text that would be cut by the mask edge ("hidden inside the bubble") is
    # refitted smaller/narrower while staying readable, and only skipped when
    # no readable layout fits.
    line_positions: list[tuple[int, int]] = []
    if clip_dialogue_to_mask:
        line_positions = _place_dialogue_lines_in_mask(
            line_metrics=line_metrics,
            line_spacing=line_spacing,
            start_y=start_y,
            box_x=box_x,
            box_y=box_y,
            x_anchor=x_anchor,
            avail_w=avail_w,
            mask=box_clip_mask,
        ) or []
        outside_fraction = (
            _dialogue_text_outside_mask_fraction(
                positions=line_positions,
                lines=lines,
                font=font,
                stroke_width=stroke_width,
                mask=box_clip_mask,
                box_x=box_x,
                box_y=box_y,
                box_w=box_w,
                box_h=box_h,
            )
            if line_positions
            else 1.0
        )
        if outside_fraction > 0.02:
            refit = _refit_dialogue_inside_mask(
                draw=draw,
                text=text,
                font_path=font_file,
                avail_w=avail_w,
                avail_h=avail_h,
                mask=box_clip_mask,
                text_padding=text_padding,
                min_size=_DIALOGUE_MIN_SIZE,
                start_size=getattr(font, "size", _DIALOGUE_MIN_SIZE),
                max_lines=_DIALOGUE_MAX_LINES,
                box_x=box_x,
                box_y=box_y,
                x_anchor=x_anchor,
            )
            if refit is None:
                # Last chance: shorten the dialogue until a readable mask-safe
                # layout exists.  Prefer a compact English line over restoring
                # the original Japanese inside an already-inpainted balloon.
                shortened = _fit_shortened_dialogue_to_bubble_mask(
                    draw=draw,
                    text=text,
                    font_path=font_file,
                    avail_w=avail_w,
                    avail_h=avail_h,
                    mask=box_clip_mask,
                    text_padding=text_padding,
                    min_size=_DIALOGUE_MIN_SIZE,
                    max_size=max(_DIALOGUE_MIN_SIZE, getattr(font, "size", _DIALOGUE_MIN_SIZE)),
                    max_lines=_DIALOGUE_MAX_LINES,
                )
                if shortened is None:
                    return _skip_render("dialogue clipped by bubble mask")
                font, lines, line_spacing, line_metrics, local_start_y, text = shortened
                stroke_width = _stroke_width_for_font(font)
                start_y = box_y + local_start_y
                line_positions = _place_dialogue_lines_in_mask(
                    line_metrics=line_metrics,
                    line_spacing=line_spacing,
                    start_y=start_y,
                    box_x=box_x,
                    box_y=box_y,
                    x_anchor=x_anchor,
                    avail_w=avail_w,
                    mask=box_clip_mask,
                ) or []
                if not line_positions or (
                    _dialogue_text_outside_mask_fraction(
                        positions=line_positions,
                        lines=lines,
                        font=font,
                        stroke_width=stroke_width,
                        mask=box_clip_mask,
                        box_x=box_x,
                        box_y=box_y,
                        box_w=box_w,
                        box_h=box_h,
                    )
                    > 0.02
                ):
                    return _skip_render("dialogue clipped by bubble mask")
            else:
                font, lines, line_spacing, line_metrics, start_y, line_positions = refit
                stroke_width = _stroke_width_for_font(font)
    else:
        current_y = start_y
        for lw, lh, left, top in line_metrics:
            line_x = x_anchor + max(0, (avail_w - lw) // 2)
            if box_clip_mask is not None:
                masked_rel_x = _fit_line_x_to_mask(
                    mask=box_clip_mask,
                    y=current_y - box_y,
                    line_h=lh,
                    line_w=lw,
                )
                if masked_rel_x is not None:
                    line_x = box_x + masked_rel_x
            line_positions.append((int(line_x - left), int(current_y - top)))
            current_y += lh + line_spacing

    for (draw_x, draw_y), line in zip(line_positions, lines):
        # Draw outline for readability (stroke)
        target_draw.text(
            (draw_x, draw_y),
            line,
            font=font,
            anchor="lt",
            fill=fill_color,
            stroke_width=stroke_width,
            stroke_fill=stroke_color,
        )

    if clip_dialogue_to_mask and text_layer is not None:
        alpha = np.array(text_layer.getchannel("A"), dtype=np.uint8)
        clip = np.zeros_like(alpha)
        clip_mask = (box_clip_mask > 0).astype(np.uint8) * 255
        clip[box_y : box_y + box_h, box_x : box_x + box_w] = (
            clip_mask
        )
        alpha = np.minimum(alpha, clip)
        text_layer.putalpha(Image.fromarray(alpha))
        pil_image = Image.alpha_composite(pil_image.convert("RGBA"), text_layer).convert("RGB")

    # Convert back to BGR
    rendered = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    # Final placement sanity: dialogue ink must land on a surface that
    # contrasts with it.  This catches translations spilled onto dark artwork
    # (black text) or washed into white areas (white text) when no reliable
    # bubble mask constrained the draw.  Mask-anchored free-text narration is
    # exempt because its lane is already detector-proven and often sits on
    # mid-tone illustrated backgrounds.
    if (
        text_style == "dialogue"
        and not mask_anchored_dialogue_box
        and not _dialogue_render_has_contrast(
            rendered=rendered,
            base=image,
            render_color=render_color,
        )
    ):
        return _skip_render("dialogue placed on non-contrasting surface")
    if keep_all_words and _dropped_words(requested_text, text):
        return _skip_render("shortened text lost words")

    return _return(rendered, True)


def _dialogue_words(text: str) -> list[str]:
    """Words of ``text`` with stutters ("R-RIGHT") and hyphens folded."""
    folded = re.sub(r"\b([A-Za-z])-(?=\1)", "", text.upper(), flags=re.IGNORECASE)
    return re.findall(r"[A-Z0-9']+", folded.replace("-", " "))


def _dropped_words(requested: str, drawn: str) -> bool:
    """True when ``drawn`` is missing a word of ``requested``."""
    remaining = _dialogue_words(drawn)
    for word in _dialogue_words(requested):
        if word in remaining:
            remaining.remove(word)
        else:
            return True
    return False


def _dialogue_render_has_contrast(
    *,
    rendered: NDArray,
    base: NDArray,
    render_color: tuple[int, int, int],
) -> bool:
    """Verify drawn dialogue pixels sit on a contrasting background."""
    changed = np.any(rendered != base, axis=2)
    if int(np.count_nonzero(changed)) < 40:
        return True

    base_gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    bg_vals = base_gray[changed]
    r, g, b = render_color
    ink_luma = 0.299 * r + 0.587 * g + 0.114 * b
    if ink_luma < 128:
        # Dark ink: a meaningful share of the background must be light.
        bad_fraction = float(np.mean(bg_vals < 110))
    else:
        # Light ink: a meaningful share of the background must be dark.
        # Psychedelic/purple narration panels are mid-dark; avoid rejecting
        # valid white lettering on those surfaces.
        bad_fraction = float(np.mean(bg_vals > 165))
    return bad_fraction <= 0.32


def _place_dialogue_lines_in_mask(
    *,
    line_metrics: list[tuple[int, int, int, int]],
    line_spacing: int,
    start_y: int,
    box_x: int,
    box_y: int,
    x_anchor: int,
    avail_w: int,
    mask: NDArray,
) -> list[tuple[int, int]] | None:
    """Compute final draw positions for every line inside the bubble mask."""
    positions: list[tuple[int, int]] = []
    current_y = start_y
    for lw, lh, left, top in line_metrics:
        line_x = x_anchor + max(0, (avail_w - lw) // 2)
        masked_rel_x = _fit_line_x_to_mask(
            mask=mask,
            y=current_y - box_y,
            line_h=lh,
            line_w=lw,
        )
        if masked_rel_x is None:
            return None
        line_x = box_x + masked_rel_x
        positions.append((int(line_x - left), int(current_y - top)))
        current_y += lh + line_spacing
    return positions


def _dialogue_text_outside_mask_fraction(
    *,
    positions: list[tuple[int, int]],
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_width: int,
    mask: NDArray,
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
) -> float:
    """Dry-run the layout and measure what fraction of text pixels leave the mask."""
    if mask.shape[:2] != (box_h, box_w):
        return 1.0
    layer = Image.new("L", (box_w, box_h), 0)
    layer_draw = ImageDraw.Draw(layer)
    for (draw_x, draw_y), line in zip(positions, lines):
        layer_draw.text(
            (draw_x - box_x, draw_y - box_y),
            line,
            font=font,
            anchor="lt",
            fill=255,
            stroke_width=stroke_width,
        )
    alpha = np.array(layer)
    total = int(np.count_nonzero(alpha))
    if total == 0:
        return 1.0
    outside = int(np.count_nonzero(alpha[mask == 0]))
    return outside / float(total)


def _refit_dialogue_inside_mask(
    *,
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str | None,
    avail_w: int,
    avail_h: int,
    mask: NDArray,
    text_padding: int,
    min_size: int,
    start_size: int,
    max_lines: int,
    box_x: int,
    box_y: int,
    x_anchor: int,
) -> tuple[
    ImageFont.FreeTypeFont | ImageFont.ImageFont,
    list[str],
    int,
    list[tuple[int, int, int, int]],
    int,
    list[tuple[int, int]],
] | None:
    """Find a readable layout whose rendered pixels stay inside the bubble mask.

    Tries progressively smaller font sizes (never below ``min_size``) and
    modestly narrower wrap widths.  Words are never broken or hyphenated; the
    text itself is left unchanged.
    """
    for width_ratio in (1.0, 0.92, 0.85):
        wrap_w = max(10, int(avail_w * width_ratio))
        for size in range(int(start_size), min_size - 1, -1):
            font, lines, line_spacing = _fit_text_to_box(
                draw=draw,
                text=text,
                max_w=wrap_w,
                max_h=avail_h,
                font_path=font_path,
                style="dialogue",
                min_size=size,
                max_size=size,
            )
            if not lines or len(lines) > max_lines:
                continue
            if getattr(font, "size", 0) < size:
                continue
            stroke_width = _stroke_width_for_font(font)
            metrics = _line_metrics(
                draw=draw,
                lines=lines,
                font=font,
                stroke_width=stroke_width,
            )
            total_h = sum(lh for _, lh, _, _ in metrics) + (
                len(metrics) - 1
            ) * line_spacing
            if total_h > avail_h:
                continue
            slack = max(0, int(avail_h - total_h))
            centered = int(text_padding + slack // 2)
            for local_start_y in _candidate_mask_start_ys(centered, text_padding, slack):
                start_y = box_y + local_start_y
                positions = _place_dialogue_lines_in_mask(
                    line_metrics=metrics,
                    line_spacing=line_spacing,
                    start_y=start_y,
                    box_x=box_x,
                    box_y=box_y,
                    x_anchor=x_anchor,
                    avail_w=avail_w,
                    mask=mask,
                )
                if positions is None:
                    continue
                outside = _dialogue_text_outside_mask_fraction(
                    positions=positions,
                    lines=lines,
                    font=font,
                    stroke_width=stroke_width,
                    mask=mask,
                    box_x=box_x,
                    box_y=box_y,
                    box_w=mask.shape[1],
                    box_h=mask.shape[0],
                )
                if outside <= 0.02:
                    return font, lines, line_spacing, metrics, start_y, positions
    return None


def _infer_text_style(text: str, w: int, h: int) -> str:
    """Classify translated text into a coarse style bucket."""
    clean = text.strip()
    words = clean.split()
    alpha_len = sum(1 for c in clean if c.isalpha())
    has_sentence_punct = any(c in clean for c in ".?!")

    if (len(words) <= 2 and alpha_len <= 12 and not has_sentence_punct) or (
        h < int(w * 0.55) and len(words) <= 3
    ):
        return "sfx"
    return "dialogue"


def _resolve_text_box(
    x: int,
    y: int,
    w: int,
    h: int,
    region_mask: NDArray | None,
    region_image: NDArray,
    translated_text: str,
    text_style: str,
) -> tuple[int, int, int, int, bool, NDArray | None]:
    """
    Resolve a final text placement box.

    Dialogue uses bubble-aware bounds, while SFX stays anchored to source glyph
    clusters for closer placement.
    """
    if text_style == "dialogue":
        return _resolve_dialogue_box(
            x=x,
            y=y,
            w=w,
            h=h,
            region_mask=region_mask,
            region_image=region_image,
            translated_text=translated_text,
        )
    sx, sy, sw, sh = _resolve_sfx_box(x=x, y=y, w=w, h=h, region_mask=region_mask)
    return (sx, sy, sw, sh, False, None)


def _resolve_dialogue_box(
    x: int,
    y: int,
    w: int,
    h: int,
    region_mask: NDArray | None,
    region_image: NDArray,
    translated_text: str,
) -> tuple[int, int, int, int, bool, NDArray | None]:
    """
    Resolve a box for dialogue text.

    This follows the same idea as comic-translate's best-render-area flow:
    prioritize bubble interior (when detectable), otherwise keep the full region.
    """
    inset = max(2, int(min(w, h) * 0.05))
    default_box = (
        x + inset,
        y + inset,
        max(1, w - 2 * inset),
        max(1, h - 2 * inset),
    )
    fallback_box = _dialogue_fallback_box_from_mask(
        x=x,
        y=y,
        w=w,
        h=h,
        region_mask=region_mask,
        default_box=default_box,
    )

    def _fallback_result() -> tuple[int, int, int, int, bool, NDArray | None]:
        expanded_fallback_box = _expanded_neutral_dialogue_fallback_box(
            x=x,
            y=y,
            w=w,
            h=h,
            region_mask=region_mask,
            region_image=region_image,
            default_box=default_box,
            translated_text=translated_text,
        )
        if expanded_fallback_box is not None:
            # Geometry expansion alone does not prove that we found a speech
            # balloon.  Keep this maskless result on the guarded non-bubble path
            # so it must obtain a safe surface before any text is drawn.
            return (*expanded_fallback_box, False, None)
        logger.debug(
            "Dialogue box fallback for region (%d,%d,%d,%d): box=%s text='%s'",
            x, y, w, h, fallback_box, " ".join(translated_text.split())[:60],
        )
        return (*fallback_box, False, None)

    mask_anchor = _mask_centroid(region_mask, w, h)
    center_anchor = (w // 2, h // 2)
    # Expanded render contexts can contain more than one balloon.  The glyph
    # centroid identifies the balloon that owns this translation; the context
    # centre is only a fallback when the detector mask is unavailable.
    anchors: list[tuple[int, int]] = []
    if mask_anchor is not None:
        anchors.append(mask_anchor)
    if center_anchor not in anchors:
        anchors.append(center_anchor)

    bubble_mask = None
    for anchor in anchors:
        bubble_mask = _extract_bubble_mask(
            region_image=region_image,
            anchor=anchor,
            region_mask=region_mask,
        )
        if bubble_mask is not None:
            break
    if bubble_mask is None:
        bubble_mask = _extract_bright_paper_bubble_mask(
            region_image=region_image,
            region_mask=region_mask,
        )
    if bubble_mask is None:
        for anchor in anchors:
            bubble_box = _estimate_bubble_box(region_image=region_image, anchor=anchor)
            if bubble_box is None:
                continue
            bx, by, bw, bh = bubble_box
            # Reject boxes that are suspiciously narrow ONLY when the region is
            # wide enough that a narrow result likely means Otsu cut off the bubble.
            # For genuinely narrow bubbles in narrow regions, keep the estimate.
            if bw < int(w * 0.40) and bh >= int(h * 0.70) and w >= 120:
                logger.debug(
                    "Rejecting narrow estimated bubble box %dx%d for region %dx%d",
                    bw, bh, w, h,
                )
                continue
            bubble_mask = _surface_mask_from_estimated_bubble_box(
                region_image=region_image,
                bubble_box=(bx, by, bw, bh),
                translated_text=translated_text,
            )
            if bubble_mask is None:
                continue
            break
        if bubble_mask is None:
            paper_caption = _extract_rectangular_paper_caption_mask(
                region_image=region_image,
                region_mask=region_mask,
            )
            if paper_caption is not None:
                bubble_mask = paper_caption
            else:
                return _fallback_result()

    bubble_mask = _isolate_bubble_lobe_near_text(
        bubble_mask=bubble_mask,
        region_mask=region_mask,
    )
    if bubble_mask is None:
        # Rectangular narration/caption boxes are often missed by flood-fill and
        # oval balloon heuristics.  Recover a compact bright-paper mask around
        # the OCR glyphs before falling back to the guarded non-bubble path.
        paper_caption = _extract_rectangular_paper_caption_mask(
            region_image=region_image,
            region_mask=region_mask,
        )
        if paper_caption is None:
            return _fallback_result()
        bubble_mask = paper_caption

    # Flood-fill can leak through jagged spikes into a panel-scale white area.
    # If the accepted mask dwarfs the glyph cluster, prefer a compact bright
    # paper component instead of rendering into that leaked region.
    text_info = _text_mask_geometry(region_mask, w, h)
    bubble_bbox = _mask_bbox(bubble_mask)
    if text_info is not None and bubble_bbox is not None:
        (tx1, ty1, tx2, ty2), _ = text_info
        bx1, by1, bx2, by2 = bubble_bbox
        gw = max(1, tx2 - tx1)
        gh = max(1, ty2 - ty1)
        bw = max(1, bx2 - bx1)
        bh = max(1, by2 - by1)
        if max(bw / float(gw), bh / float(gh)) > 3.0:
            paper = _extract_bright_paper_bubble_mask(
                region_image=region_image,
                region_mask=region_mask,
            )
            if paper is not None:
                bubble_mask = paper

    bubble_mask = _trim_bubble_mask_at_outline(
        bubble_mask=bubble_mask,
        region_mask=region_mask,
        region_image=region_image,
    )

    bubble_bbox = _mask_bbox(bubble_mask)
    if bubble_bbox is None:
        return _fallback_result()
    bx1, by1, bx2, by2 = bubble_bbox
    bx, by, bw, bh = bx1, by1, (bx2 - bx1), (by2 - by1)
    bubble_area = bw * bh
    region_area = max(1, w * h)
    if bubble_area < int(region_area * 0.16):
        return _fallback_result()
    if bubble_area > int(region_area * 0.99):
        return _fallback_result()
    if not _bubble_mask_is_plausible_for_text(
        bubble_mask=bubble_mask,
        region_mask=region_mask,
    ):
        return _fallback_result()
    if not _bubble_mask_has_paper_surface(
        region_image=region_image,
        bubble_mask=bubble_mask,
    ):
        return _fallback_result()
    if not _bubble_mask_is_context_bounded(
        bubble_mask=bubble_mask,
        region_mask=region_mask,
    ):
        return _fallback_result()

    bubble_render_mask = _prepare_bubble_render_mask(bubble_mask)
    if bubble_render_mask is None:
        return _fallback_result()

    fit_bbox = _mask_bbox(bubble_render_mask)
    if fit_bbox is None:
        return _fallback_result()
    x1, y1, x2, y2 = fit_bbox
    # The mask is already eroded; we don't need additional aggressive shrinkage.
    shrink_ratio = 0.00
    x1, y1, x2, y2 = _shrink_centered_box(x1, y1, x2, y2, shrink_ratio)
    fit_w = x2 - x1
    fit_h = y2 - y1
    min_w = max(20, int(w * 0.20))
    min_h = max(18, int(h * 0.20))
    if fit_w < min_w or fit_h < min_h:
        return _fallback_result()

    # For longer dialogue, avoid overly tight boxes.
    if len(translated_text.strip()) >= 18:
        min_long_w_ratio = 0.70 if w < 120 else 0.50
        min_long_w = max(min_w, int(w * min_long_w_ratio))
        min_long_h = max(min_h, int(h * 0.38))
        if fit_w < min_long_w or fit_h < min_long_h:
            return _fallback_result()

    if fit_w < 58 and re.search(r"[A-Za-z0-9]{3,}", translated_text):
        expanded_fallback_box = _expanded_neutral_dialogue_fallback_box(
            x=x,
            y=y,
            w=w,
            h=h,
            region_mask=region_mask,
            region_image=region_image,
            default_box=default_box,
            translated_text=translated_text,
        )
        if expanded_fallback_box is not None:
            return (*expanded_fallback_box, False, None)

    return (x + x1, y + y1, fit_w, fit_h, True, bubble_render_mask)


def _dialogue_fallback_box_from_mask(
    x: int,
    y: int,
    w: int,
    h: int,
    region_mask: NDArray | None,
    default_box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Use a local glyph cluster fallback instead of a whole panel-sized box."""
    if region_mask is None or region_mask.shape[:2] != (h, w):
        return default_box

    if region_mask.max() > 1:
        _, binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        binary = (region_mask > 0).astype(np.uint8) * 255

    if cv2.countNonZero(binary) < 20:
        return default_box

    bbox = _mask_bbox(binary)
    if bbox is None:
        return default_box

    bx1, by1, bx2, by2 = bbox
    bw = bx2 - bx1
    bh = by2 - by1
    region_area = max(1, w * h)
    bbox_area = max(1, bw * bh)

    # If the glyph mask already occupies nearly the whole context, keep the
    # context. Otherwise stay close to the original glyph cluster; this prevents
    # missed bubble extraction from using an over-large lettering box.
    if bbox_area > int(region_area * 0.75):
        return default_box

    # Keep missed-bubble fallback close to the original glyph cluster.  The
    # previous expansion could turn a narrow vertical Japanese column into a
    # panel-wide English text lane when balloon extraction failed.
    expand_x = max(8, int(bw * 0.38), int(min(w, h) * 0.03))
    expand_y = max(8, int(bh * 0.36), int(min(w, h) * 0.03))
    if bh > bw * 1.35:
        expand_x = max(expand_x, min(58, int(bh * 0.14)))
    if bw > bh * 1.8:
        expand_y = max(expand_y, min(52, int(bw * 0.12)))

    lx1 = max(0, bx1 - expand_x)
    ly1 = max(0, by1 - expand_y)
    lx2 = min(w, bx2 + expand_x)
    ly2 = min(h, by2 + expand_y)

    max_fallback_w = max(48, int(bw * (1.42 if bh > bw * 1.20 else 1.70)))
    max_fallback_h = max(42, int(bh * (1.38 if bh > bw * 1.20 else 1.62)))
    lx1, lx2 = _cap_span_around_center(lx1, lx2, max_fallback_w, 0, w)
    ly1, ly2 = _cap_span_around_center(ly1, ly2, max_fallback_h, 0, h)

    fw = lx2 - lx1
    fh = ly2 - ly1
    if fw < 18 or fh < 18:
        return default_box

    return (x + lx1, y + ly1, fw, fh)


def _expanded_neutral_dialogue_fallback_box(
    *,
    x: int,
    y: int,
    w: int,
    h: int,
    region_mask: NDArray | None,
    region_image: NDArray,
    default_box: tuple[int, int, int, int],
    translated_text: str,
) -> tuple[int, int, int, int] | None:
    """Use the expanded search box for narrow vertical dialogue on paper."""
    if region_mask is None or region_mask.shape[:2] != (h, w):
        return None
    if w < 72 or w > 420 or h < 120:
        return None

    if region_mask.max() > 1:
        _, binary = cv2.threshold(region_mask.astype(np.uint8), 127, 255, cv2.THRESH_BINARY)
    else:
        binary = (region_mask > 0).astype(np.uint8) * 255
    if cv2.countNonZero(binary) < 20:
        return None

    bbox = _mask_bbox(binary)
    if bbox is None:
        return None
    bx1, by1, bx2, by2 = bbox
    glyph_w = max(1, bx2 - bx1)
    glyph_h = max(1, by2 - by1)
    if glyph_h < glyph_w * 1.30:
        return None
    if w < max(72, int(glyph_w * 1.30)):
        return None

    glyph_cx = (bx1 + bx2) // 2
    glyph_cy = (by1 + by2) // 2
    target_w = min(
        w,
        max(
            96,
            min(180, int(glyph_w * 1.85)),
            min(170, int(glyph_h * 0.48)),
        ),
    )
    target_h = min(
        h,
        max(
            120,
            int(glyph_h * 1.16),
            min(h, int(target_w * 2.2)),
        ),
    )
    local_x = max(0, int(glyph_cx - target_w // 2))
    local_y = max(0, int(glyph_cy - target_h // 2))
    local_x = min(local_x, max(0, w - target_w))
    local_y = min(local_y, max(0, h - target_h))
    box_x = x + local_x
    box_y = y + local_y
    box_w = int(target_w)
    box_h = int(target_h)

    _, _, default_w, _ = default_box
    if default_w <= 190:
        box_x, box_y, box_w, box_h = default_box

    local_x = box_x - x
    local_y = box_y - y
    if local_x < 0 or local_y < 0 or local_x + box_w > w or local_y + box_h > h:
        return None

    if not _is_neutral_mask_anchored_dialogue_box(
        region_image=region_image[local_y : local_y + box_h, local_x : local_x + box_w],
        region_mask=region_mask,
        search_x=x,
        search_y=y,
        box_x=box_x,
        box_y=box_y,
        box_w=box_w,
        box_h=box_h,
        text=translated_text,
    ):
        return None

    return (box_x, box_y, box_w, box_h)


def _resolve_sfx_box(
    x: int,
    y: int,
    w: int,
    h: int,
    region_mask: NDArray | None,
) -> tuple[int, int, int, int]:
    """Resolve a tighter box for short SFX/interjection text."""
    if region_mask is None or region_mask.shape[:2] != (h, w):
        return (x, y, w, h)

    if region_mask.max() > 1:
        _, binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        binary = (region_mask > 0).astype(np.uint8) * 255

    if cv2.countNonZero(binary) < 20:
        return (x, y, w, h)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    components: list[tuple[int, int, int, int, float]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 12:
            continue
        cx, cy, cw, ch = cv2.boundingRect(contour)
        components.append((cx, cy, cx + cw, cy + ch, area))

    if not components:
        return (x, y, w, h)

    components.sort(key=lambda item: item[4], reverse=True)
    px1, py1, px2, py2, _ = components[0]
    pcx = (px1 + px2) // 2
    pcy = (py1 + py2) // 2
    neighbor_dist = max(24, int(min(w, h) * 0.28))

    selected: list[tuple[int, int, int, int]] = [(px1, py1, px2, py2)]
    for cx1, cy1, cx2, cy2, _ in components[1:]:
        ccx = (cx1 + cx2) // 2
        ccy = (cy1 + cy2) // 2
        if abs(ccx - pcx) <= neighbor_dist and abs(ccy - pcy) <= neighbor_dist:
            selected.append((cx1, cy1, cx2, cy2))
    if max(w, h) >= _SFX_LINE_ASPECT * min(w, h):
        selected = _sfx_line_components(selected, components, horizontal=w >= h)

    tx1 = min(item[0] for item in selected)
    ty1 = min(item[1] for item in selected)
    tx2 = max(item[2] for item in selected)
    ty2 = max(item[3] for item in selected)

    text_w = tx2 - tx1
    text_h = ty2 - ty1
    expand_x = max(5, int(text_w * 0.45))
    expand_y = max(5, int(text_h * 0.60))

    bx1 = max(0, tx1 - expand_x)
    by1 = max(0, ty1 - expand_y)
    bx2 = min(w, tx2 + expand_x)
    by2 = min(h, ty2 + expand_y)

    min_w = max(28, int(w * 0.28))
    min_h = max(22, int(h * 0.24))
    if (bx2 - bx1) < min_w:
        cx = (bx1 + bx2) // 2
        half = min_w // 2
        bx1 = max(0, cx - half)
        bx2 = min(w, cx + half)
    if (by2 - by1) < min_h:
        cy = (by1 + by2) // 2
        half = min_h // 2
        by1 = max(0, cy - half)
        by2 = min(h, cy + half)

    return (x + bx1, y + by1, max(1, bx2 - bx1), max(1, by2 - by1))


# A lettering region this many times longer than thick is a line of SFX.
_SFX_LINE_ASPECT = 2.5
# Glyph clusters along it join when the gap is at most this many line
# thicknesses.
_SFX_LINE_GAP = 1.5


def _sfx_line_components(
    selected: list[tuple[int, int, int, int]],
    components: list[tuple[int, int, int, int, float]],
    horizontal: bool,
) -> list[tuple[int, int, int, int]]:
    """``selected`` plus the glyph clusters continuing it along its line.

    A row of repeated SFX (kaki/15: ニヤ ニヤ ニヤ) is several clusters; the
    box around the biggest one alone drew "GRIN GRIN GRIN" stacked and tiny.
    """
    chosen = list(selected)
    rest = [c[:4] for c in components if c[:4] not in chosen]
    changed = True
    while changed:
        changed = False
        x1 = min(c[0] for c in chosen)
        y1 = min(c[1] for c in chosen)
        x2 = max(c[2] for c in chosen)
        y2 = max(c[3] for c in chosen)
        lo, hi = (y1, y2) if horizontal else (x1, x2)
        for c in list(rest):
            centre = (c[1] + c[3]) / 2.0 if horizontal else (c[0] + c[2]) / 2.0
            if not lo <= centre <= hi:
                continue
            gap = max(c[0] - x2, x1 - c[2]) if horizontal else max(c[1] - y2, y1 - c[3])
            if gap <= _SFX_LINE_GAP * (hi - lo):
                chosen.append(c)
                rest.remove(c)
                changed = True
    return chosen


def _mask_centroid(
    region_mask: NDArray | None, w: int, h: int
) -> tuple[int, int] | None:
    """Return centroid of non-zero mask pixels in local coordinates."""
    if region_mask is None or region_mask.shape[:2] != (h, w):
        return None
    if region_mask.max() > 1:
        _, binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        binary = (region_mask > 0).astype(np.uint8) * 255

    ys, xs = np.where(binary > 0)
    if len(xs) < 20:
        return None
    return (int(np.mean(xs)), int(np.mean(ys)))


def _extract_rectangular_paper_caption_mask(
    region_image: NDArray,
    region_mask: NDArray | None = None,
) -> NDArray | None:
    """Recover tall/wide rectangular paper caption boxes missed by balloon finders."""
    if region_image is None or region_image.size == 0:
        return None
    h, w = region_image.shape[:2]
    if h < 40 or w < 28:
        return None

    text_info = _text_mask_geometry(region_mask, w, h)
    if text_info is None:
        return None
    (tx1, ty1, tx2, ty2), (tcx, tcy) = text_info
    gw = max(1, tx2 - tx1)
    gh = max(1, ty2 - ty1)
    # Caption boxes are usually taller or wider than a compact SFX cluster.
    if max(gw, gh) < 70:
        return None

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)
    thr = int(np.clip(np.percentile(gray, 80), 200, 240))
    bright = ((gray >= thr) & (hsv[:, :, 1] < 58)).astype(np.uint8) * 255
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)),
        iterations=2,
    )
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    if cv2.countNonZero(bright) < max(300, int(h * w * 0.03)):
        return None

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    region_area = max(1, h * w)
    text_area = max(1, gw * gh)
    best: NDArray | None = None
    best_score = -1e9
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(500, int(text_area * 0.70)):
            continue
        if bw < 24 or bh < 40:
            continue
        bbox_area = max(1, bw * bh)
        if bbox_area > int(region_area * 0.92):
            continue
        fill = area / float(bbox_area)
        # Rectangular captions are densely filled paper.
        if fill < 0.45:
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect < 1.15 and fill < 0.62:
            continue

        component = (labels == label).astype(np.uint8) * 255
        mean_sat = float(np.mean(hsv[:, :, 1][component > 0]))
        if mean_sat > 50:
            continue
        inside = x - 3 <= tcx <= x + bw + 3 and y - 3 <= tcy <= y + bh + 3
        overlap = (
            max(0, min(tx2, x + bw) - max(tx1, x))
            * max(0, min(ty2, y + bh) - max(ty1, y))
        )
        if not inside and overlap < int(text_area * 0.35):
            continue

        score = fill * 1000.0 + area * 0.01 + (200.0 if inside else 0.0)
        score -= abs((x + bw * 0.5) - tcx) * 0.4
        score -= abs((y + bh * 0.5) - tcy) * 0.4
        if score > best_score:
            best_score = score
            best = component

    if best is None:
        return None
    if not _bubble_mask_has_paper_surface(region_image, best):
        return None
    return best


def _extract_bright_paper_bubble_mask(
    region_image: NDArray,
    region_mask: NDArray | None = None,
) -> NDArray | None:
    """Find a compact bright speech-balloon component near the OCR glyphs.

    Flood-fill often leaks through jagged balloon spikes into surrounding art.
    Connected bright-paper components stay closer to the true balloon body.
    """
    if region_image is None or region_image.size == 0:
        return None
    h, w = region_image.shape[:2]
    if h < 24 or w < 24:
        return None

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)
    # Prefer very bright low-sat paper so skin/highlights do not merge into the
    # balloon component on close-up panels.  For jagged balloons, also try a
    # slightly lower threshold so spike valleys still connect into one body.
    thr = int(np.clip(np.percentile(gray, 88), 220, 245))
    bright = ((gray >= thr) & (hsv[:, :, 1] < 55)).astype(np.uint8) * 255
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=2,
    )
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    if cv2.countNonZero(bright) < max(400, int(h * w * 0.02)):
        thr2 = int(np.clip(np.percentile(gray, 78), 200, 235))
        bright = ((gray >= thr2) & (hsv[:, :, 1] < 60)).astype(np.uint8) * 255
        bright = cv2.morphologyEx(
            bright,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=2,
        )
        bright = cv2.morphologyEx(
            bright,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

    text_info = _text_mask_geometry(region_mask, w, h)
    if text_info is None:
        return None
    (tx1, ty1, tx2, ty2), (tcx, tcy) = text_info
    gw = max(1, tx2 - tx1)
    gh = max(1, ty2 - ty1)
    text_area = max(1, gw * gh)
    # Expanded render contexts often carry sparse detector ink far beyond the
    # true glyph cluster. Cap the area prior so compact jagged balloons are not
    # rejected as "too small" relative to a bloated text bbox.
    region_area = max(1, h * w)
    if text_area > int(region_area * 0.45):
        text_area = max(900, int(region_area * 0.18))
        gw = max(gw, int(np.sqrt(text_area * 0.55)))
        gh = max(gh, int(np.sqrt(text_area * 1.45)))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    best: NDArray | None = None
    best_score = -1e9
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(400, int(text_area * 0.55)):
            continue
        if bw < 28 or bh < 28:
            continue
        bbox_area = max(1, bw * bh)
        if bbox_area > int(region_area * 0.78):
            continue
        fill = area / float(bbox_area)
        # Jagged balloons have lower fill than ovals; still reject wispy noise.
        if fill < 0.28:
            continue
        oversize = max(bw / float(max(1, gw)), bh / float(max(1, gh)))
        if oversize > 4.5:
            continue

        component = (labels == label).astype(np.uint8) * 255
        mean_sat = float(np.mean(hsv[:, :, 1][component > 0]))
        if mean_sat > 48:
            continue

        overlap = (
            max(0, min(tx2, x + bw) - max(tx1, x))
            * max(0, min(ty2, y + bh) - max(ty1, y))
        )
        inside = x - 2 <= tcx <= x + bw + 2 and y - 2 <= tcy <= y + bh + 2
        if not inside and overlap < int(text_area * 0.12):
            continue

        cx = x + bw * 0.5
        cy = y + bh * 0.5
        dist = abs(cx - tcx) + abs(cy - tcy)
        score = overlap * 10.0 + area * 0.02 - dist * 1.5 - oversize * 40.0
        if inside:
            score += 2500.0
        # Prefer compact balloon bodies over panel-scale white leaks.
        score += fill * 180.0
        if score > best_score:
            best_score = score
            best = component

    return best


def _extract_bubble_mask(
    region_image: NDArray,
    anchor: tuple[int, int],
    region_mask: NDArray | None = None,
) -> NDArray | None:
    """
    Extract an explicit bubble mask using flood-fill, similar to MIT's approach.

    The seed is chosen near OCR-mask centroid and constrained by Canny edges so
    fill stays inside enclosed speech bubble boundaries.
    """
    if region_image.size == 0:
        return None

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    h, w = gray.shape[:2]
    if h < 8 or w < 8:
        return None

    ax = int(np.clip(anchor[0], 0, max(0, w - 1)))
    ay = int(np.clip(anchor[1], 0, max(0, h - 1)))

    edges = cv2.Canny(blurred, 70, 140, L2gradient=True)
    edges = cv2.dilate(
        edges,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flood_mask[1 : h + 1, 1 : w + 1][edges > 0] = 1

    blocked_seed_mask: NDArray | None = None
    if region_mask is not None and region_mask.shape[:2] == (h, w):
        if region_mask.max() > 1:
            _, seed_block = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
        else:
            seed_block = (region_mask > 0).astype(np.uint8) * 255
        # Only block the dense glyph core. Dilating a sparse/page-wide detector
        # mask would cover the entire balloon interior and leave no flood seeds.
        core = cv2.erode(
            seed_block.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        if cv2.countNonZero(core) >= max(24, int(cv2.countNonZero(seed_block) * 0.25)):
            seed_block = core
        blocked_seed_mask = cv2.dilate(
            seed_block.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

    seeds = _find_fill_seeds(
        blurred,
        flood_mask,
        (ax, ay),
        blocked_mask=blocked_seed_mask,
        max_seeds=4,
    )
    if not seeds:
        return None

    diff = int(np.clip(np.std(blurred) * 0.30, 8, 24))
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    min_area = max(220, int(h * w * 0.02))
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)

    best_component: NDArray | None = None
    best_score = -1e9
    for sx, sy in seeds:
        # Rebuild the edge-barrier mask per seed: floodFill mutates it.
        seed_flood_mask = flood_mask.copy()
        fill_src = blurred.copy()
        area, _, _, _ = cv2.floodFill(
            fill_src,
            seed_flood_mask,
            (sx, sy),
            255,
            loDiff=diff,
            upDiff=diff,
            flags=flags,
        )
        if area < min_area:
            continue

        filled = (seed_flood_mask[1:-1, 1:-1] == 255).astype(np.uint8) * 255
        if filled[sy, sx] == 0:
            continue

        # Keep only the connected component containing the seed.
        num_labels, labels, _, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
        label = int(labels[sy, sx])
        if label <= 0 or label >= num_labels:
            continue

        component = (labels == label).astype(np.uint8) * 255
        comp_area = cv2.countNonZero(component)
        if comp_area < min_area:
            continue
        # Reject near-full fills, but be less aggressive for narrow regions that
        # are genuinely mostly bubble interior.
        area_ratio = comp_area / float(max(1, h * w))
        if area_ratio > 0.98:
            continue
        if area_ratio > 0.94 and min(h, w) < 80:
            continue

        # Very dark, huge fills are often panel/background leakage.
        mean_val = float(np.mean(gray[component > 0])) if comp_area > 0 else 0.0
        if mean_val < 95 and comp_area > int(h * w * 0.55):
            continue
        # Reject colorful large fills (skin/clothes/panel background) that are not
        # speech bubbles. Bubbles are typically low-saturation interiors.
        sat_vals = hsv[:, :, 1][component > 0]
        if sat_vals.size > 0:
            mean_sat = float(np.mean(sat_vals))
            bright_ratio = float(np.mean(gray[component > 0] > 185))
            if mean_sat > 52 and comp_area > int(h * w * 0.12):
                continue
            if mean_sat > 42 and bright_ratio < 0.35 and comp_area > int(h * w * 0.18):
                continue

        k = _odd(max(3, int(round(np.sqrt(comp_area) / 30))))
        component = cv2.morphologyEx(
            component,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
            iterations=1,
        )
        component = cv2.morphologyEx(
            component,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

        score = _bubble_fill_score(
            component=component,
            region_mask=region_mask,
            region_h=h,
            region_w=w,
        )
        if score > best_score:
            best_score = score
            best_component = component

    return best_component


def _bubble_fill_score(
    *,
    component: NDArray,
    region_mask: NDArray | None,
    region_h: int,
    region_w: int,
) -> float:
    """Score a flood-filled candidate: prefer compact fills that wrap the text.

    A fill seeded outside the balloon (panel background) tends to touch the
    render-context edges and to dwarf the glyph cluster; a fill seeded inside
    the balloon is compact and contains the glyphs.  Comparing fills by these
    signals makes seed selection robust when the glyph centroid is blocked.
    """
    comp_area = cv2.countNonZero(component)
    bbox = _mask_bbox(component)
    if bbox is None:
        return -1e9
    bx1, by1, bx2, by2 = bbox
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)

    compactness = comp_area / float(bw * bh)
    score = compactness * 2.0

    touch_l = bx1 <= 1
    touch_r = bx2 >= region_w - 1
    touch_t = by1 <= 1
    touch_b = by2 >= region_h - 1
    touches = int(touch_l) + int(touch_r) + int(touch_t) + int(touch_b)

    text_info = _text_mask_geometry(region_mask, region_w, region_h)
    if text_info is not None:
        (tx1, ty1, tx2, ty2), _ = text_info
        gw = max(1, tx2 - tx1)
        gh = max(1, ty2 - ty1)
        # Containment of the source glyphs (seal glyph-shaped holes first).
        if region_mask.max() > 1:
            _, text_binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
        else:
            text_binary = (region_mask > 0).astype(np.uint8) * 255
        text_total = max(1, cv2.countNonZero(text_binary))
        seal_k = _odd(int(np.clip(round(min(region_h, region_w) * 0.08), 5, 21)))
        sealed = cv2.morphologyEx(
            component,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seal_k, seal_k)),
            iterations=1,
        )
        containment = cv2.countNonZero(cv2.bitwise_and(text_binary, sealed)) / float(text_total)
        score += containment * 4.0
        # Penalize fills that dwarf the glyph cluster (likely background).
        oversize = max(bw / float(gw), bh / float(gh))
        if oversize > 2.0:
            score -= (oversize - 2.0) * 1.5
        # Hard-reject panel-scale fills even when they contain the glyphs.
        # Jagged balloons often leak into surrounding bright art; containment
        # alone is not enough to trust those fills.
        if oversize > 2.8:
            return -1e9
        if (bw * bh) > int(region_w * region_h * 0.60) and touches >= 1:
            return -1e9
        if (bw * bh) > int(gw * gh * 6.0) and touches >= 2:
            return -1e9

    score -= touches * 1.0
    if (touch_l and touch_r) or (touch_t and touch_b):
        score -= 3.0
    return score


def _find_fill_seeds(
    gray: NDArray,
    flood_mask: NDArray,
    seed: tuple[int, int],
    blocked_mask: NDArray | None = None,
    max_seeds: int = 4,
) -> list[tuple[int, int]]:
    """Find up to ``max_seeds`` spatially distinct unblocked flood-fill seeds."""
    h, w = gray.shape[:2]
    sx = int(np.clip(seed[0], 0, max(0, w - 1)))
    sy = int(np.clip(seed[1], 0, max(0, h - 1)))

    def is_open(x: int, y: int) -> bool:
        if not (0 <= x < w and 0 <= y < h):
            return False
        if flood_mask[y + 1, x + 1] != 0:
            return False
        if blocked_mask is not None and blocked_mask.shape[:2] == (h, w):
            return blocked_mask[y, x] == 0
        return True

    candidates: list[tuple[int, int]] = []
    if is_open(sx, sy):
        candidates.append((sx, sy))

    max_radius = max(6, int(min(h, w) * 0.35))
    for r in range(1, max_radius + 1):
        x0 = max(0, sx - r)
        x1 = min(w - 1, sx + r)
        y0 = max(0, sy - r)
        y1 = min(h - 1, sy + r)

        ring_best: tuple[int, int] | None = None
        ring_best_score = -1e9
        for x in range(x0, x1 + 1):
            for y in (y0, y1):
                if not is_open(x, y):
                    continue
                score = float(gray[y, x]) - (abs(x - sx) + abs(y - sy)) * 1.2
                if score > ring_best_score:
                    ring_best_score = score
                    ring_best = (x, y)

        for y in range(y0 + 1, y1):
            for x in (x0, x1):
                if not is_open(x, y):
                    continue
                score = float(gray[y, x]) - (abs(x - sx) + abs(y - sy)) * 1.2
                if score > ring_best_score:
                    ring_best_score = score
                    ring_best = (x, y)

        if ring_best is not None:
            # Keep candidates spatially distinct so they land in different
            # fill components (inside balloon vs. outside background).
            if all(
                abs(ring_best[0] - cx) + abs(ring_best[1] - cy) > 14
                for cx, cy in candidates
            ):
                candidates.append(ring_best)
            if len(candidates) >= max_seeds:
                break
            # Candidates near the anchor are most useful; once a few rings with
            # open points have been seen, further ones are far away and rarely
            # change the outcome.
            if len(candidates) >= 2 and r >= 10:
                break

    return candidates


def _prepare_bubble_render_mask(mask: NDArray) -> NDArray | None:
    """Slightly shrink the bubble mask to keep text away from the outline."""
    if mask.size == 0:
        return None
    comp_area = cv2.countNonZero(mask.astype(np.uint8))
    if comp_area < 180:
        return None

    k = _odd(max(7, int(round(np.sqrt(comp_area) / 48))))
    eroded = cv2.erode(
        mask.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        iterations=1,
    )
    if cv2.countNonZero(eroded) >= max(120, int(comp_area * 0.35)):
        prepared = eroded
    else:
        prepared = mask.astype(np.uint8)

    # Jagged / burst balloons have deep spike valleys that inflate the mask
    # bbox.  Drop top/bottom tip rows that are much narrower than the body so
    # vertical centering stays in the readable interior instead of sitting on
    # the spikes.
    return _trim_jagged_mask_tips(prepared)


def _trim_jagged_mask_tips(mask: NDArray) -> NDArray:
    """Remove narrow spike-tip rows from a bubble mask before text layout."""
    if mask.size == 0:
        return mask
    binary = (mask > 0).astype(np.uint8) * 255
    widths = binary.sum(axis=1) // 255
    active = np.where(widths > 0)[0]
    if active.size < 24:
        return binary

    body_widths = widths[active]
    body_thr = max(12, int(np.percentile(body_widths, 35)))
    # Only treat clearly-narrow tip rows as spikes; jagged valleys mid-balloon
    # should not fragment the usable vertical range.
    tip_thr = max(8, int(body_thr * 0.45))
    tip_rows = widths < tip_thr

    y0 = int(active[0])
    y1 = int(active[-1])
    # Trim contiguous tip rows only from the ends, capped so we never discard
    # most of the balloon body.
    max_trim = max(4, int(active.size * 0.14))
    top_trim = 0
    while y0 + top_trim <= y1 and tip_rows[y0 + top_trim] and top_trim < max_trim:
        top_trim += 1
    bottom_trim = 0
    while y1 - bottom_trim >= y0 and tip_rows[y1 - bottom_trim] and bottom_trim < max_trim:
        bottom_trim += 1

    if top_trim == 0 and bottom_trim == 0:
        return binary

    new_y0 = y0 + top_trim
    new_y1 = y1 - bottom_trim
    if new_y1 - new_y0 + 1 < max(16, int(active.size * 0.55)):
        return binary

    trimmed = binary.copy()
    if top_trim:
        trimmed[:new_y0, :] = 0
    if bottom_trim:
        trimmed[new_y1 + 1 :, :] = 0
    if cv2.countNonZero(trimmed) < max(120, int(cv2.countNonZero(binary) * 0.55)):
        return binary
    return trimmed


def _mask_bbox(mask: NDArray) -> tuple[int, int, int, int] | None:
    """Return x1,y1,x2,y2 bounds for non-zero mask pixels."""
    ys, xs = np.where(mask > 0)
    if len(xs) < 20:
        return None
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max()) + 1
    y2 = int(ys.max()) + 1
    return (x1, y1, x2, y2)


def _surface_mask_from_estimated_bubble_box(
    region_image: NDArray,
    bubble_box: tuple[int, int, int, int],
    translated_text: str,
) -> NDArray | None:
    """Create a real white-surface mask from an estimated bubble rectangle."""
    if region_image.size == 0:
        return None

    region_h, region_w = region_image.shape[:2]
    bx, by, bw, bh = bubble_box
    bx = int(np.clip(bx, 0, max(0, region_w - 1)))
    by = int(np.clip(by, 0, max(0, region_h - 1)))
    bw = int(max(1, min(bw, region_w - bx)))
    bh = int(max(1, min(bh, region_h - by)))
    crop = region_image[by : by + bh, bx : bx + bw]
    if crop.size == 0:
        return None

    surface = _non_bubble_dialogue_surface(
        region_image=crop,
        text=translated_text,
    )
    if surface is None:
        return None

    sx, sy, sw, sh, local_mask = surface
    mask = np.zeros((region_h, region_w), dtype=np.uint8)
    mask[by + sy : by + sy + sh, bx + sx : bx + sx + sw] = local_mask
    if cv2.countNonZero(mask) < 120:
        return None
    return mask


def _isolate_bubble_lobe_near_text(
    bubble_mask: NDArray,
    region_mask: NDArray | None,
) -> NDArray | None:
    """Keep the speech-bubble lobe nearest the OCR text cluster.

    Adjacent balloons can be connected by a tiny white bridge or by a broad
    detector context. A light erosion often separates those lobes; choosing the
    one anchored to the OCR mask prevents rendering one translation across two
    neighbouring bubbles.
    """
    if bubble_mask.size == 0:
        return None

    bubble = (bubble_mask > 0).astype(np.uint8) * 255
    bubble_bbox = _mask_bbox(bubble)
    if bubble_bbox is None:
        return None

    text_info = _text_mask_geometry(region_mask, bubble.shape[1], bubble.shape[0])
    if text_info is None:
        return bubble
    text_bbox, text_centroid = text_info

    comp_area = cv2.countNonZero(bubble)
    if comp_area < 300:
        return bubble

    # Stronger than the final render-mask erosion: this is only used to reveal
    # whether the accepted white area is really multiple adjacent lobes.
    k = _odd(max(5, int(round(np.sqrt(comp_area) / 34))))
    eroded = cv2.erode(
        bubble,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        iterations=1,
    )
    if cv2.countNonZero(eroded) < max(140, int(comp_area * 0.18)):
        return bubble

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        eroded,
        connectivity=8,
    )
    components: list[tuple[int, float]] = []
    tcx, tcy = text_centroid
    tx1, ty1, tx2, ty2 = text_bbox
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(80, int(comp_area * 0.035)):
            continue

        cx = x + w * 0.5
        cy = y + h * 0.5
        overlap_w = max(0, min(tx2, x + w) - max(tx1, x))
        overlap_h = max(0, min(ty2, y + h) - max(ty1, y))
        overlap = overlap_w * overlap_h
        inside = x <= tcx <= x + w and y <= tcy <= y + h
        dist = abs(cx - tcx) + abs(cy - tcy)
        score = overlap * 8.0 + area * 0.05 - dist * 2.0
        if inside:
            score += 2000.0
        components.append((label, score))

    if len(components) < 2:
        return bubble

    best_label = max(components, key=lambda item: item[1])[0]
    selected = (labels == best_label).astype(np.uint8) * 255
    selected = cv2.dilate(
        selected,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        iterations=1,
    )
    selected = cv2.bitwise_and(selected, bubble)
    if cv2.countNonZero(selected) < max(160, int(comp_area * 0.12)):
        return bubble

    return selected


def _trim_bubble_mask_at_outline(
    bubble_mask: NDArray,
    region_mask: NDArray | None,
    region_image: NDArray,
) -> NDArray:
    """Trim a leaked bubble mask back to the dark outline enclosing the text.

    Flood-fill/bubble estimation can leak through a broken balloon outline into
    the panel background or a neighbouring balloon.  The real outline is a dark
    line somewhere between the source glyphs and the mask edge.  Scanning
    outward from the glyph bounding box, the first strong dark line (within the
    glyph row/column band) marks the true boundary; anything beyond it is not
    part of this balloon.  Correct masks are unaffected: their only dark line
    on the way out is the balloon's own outline at the mask edge.
    """
    h, w = bubble_mask.shape[:2]
    text_info = _text_mask_geometry(region_mask, w, h)
    if text_info is None or region_image.size == 0:
        return bubble_mask
    (tx1, ty1, tx2, ty2), _ = text_info
    mask_bbox = _mask_bbox(bubble_mask)
    if mask_bbox is None:
        return bubble_mask
    mx1, my1, mx2, my2 = mask_bbox

    gray = (
        region_image
        if region_image.ndim == 2
        else cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    )
    dark = gray < 110
    trimmed = (bubble_mask > 0).astype(np.uint8) * 255

    def _find_outline(
        start: int,
        stop: int,
        band_lo: int,
        band_hi: int,
        vertical: bool,
        step: int,
    ) -> int | None:
        """Return position of the first strong dark line scanning from start."""
        run = 0
        found: int | None = None
        pos = start
        while pos != stop:
            if vertical:
                band = dark[band_lo:band_hi, pos]
            else:
                band = dark[pos, band_lo:band_hi]
            frac = float(np.mean(band)) if band.size else 0.0
            if frac >= 0.45:
                if run == 0:
                    found = pos
                run += 1
                if run >= 2:
                    return found
            else:
                run = 0
                found = None
            pos += step
        return None

    # Right of the glyphs (scan within the glyph row band).
    if mx2 > tx2 + 6:
        outline = _find_outline(tx2 + 3, mx2, ty1, max(ty1 + 1, ty2), True, 1)
        if outline is not None:
            trimmed[:, outline:] = 0
    # Left of the glyphs.
    if mx1 < tx1 - 6:
        outline = _find_outline(tx1 - 3, mx1 - 1, ty1, max(ty1 + 1, ty2), True, -1)
        if outline is not None:
            trimmed[:, : outline + 1] = 0
    # Below the glyphs.
    if my2 > ty2 + 6:
        outline = _find_outline(ty2 + 3, my2, tx1, max(tx1 + 1, tx2), False, 1)
        if outline is not None:
            trimmed[outline:, :] = 0
    # Above the glyphs.
    if my1 < ty1 - 6:
        outline = _find_outline(ty1 - 3, my1 - 1, tx1, max(tx1 + 1, tx2), False, -1)
        if outline is not None:
            trimmed[: outline + 1, :] = 0

    new_bbox = _mask_bbox(trimmed)
    if new_bbox is None:
        return bubble_mask
    # Trimming only cuts beyond the glyph bounding box, so glyph pixels inside
    # the original mask are always preserved.  The only remaining guard is that
    # a usable area survives; a leaked mask is mostly leak by definition and
    # should be cut back hard.
    if region_mask.max() > 1:
        _, text_binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        text_binary = (region_mask > 0).astype(np.uint8) * 255
    text_pixels = cv2.countNonZero(text_binary)
    if cv2.countNonZero(trimmed) < max(800, int(text_pixels * 1.5)):
        return bubble_mask
    return trimmed


def _bubble_mask_is_context_bounded(
    bubble_mask: NDArray,
    region_mask: NDArray | None,
) -> bool:
    """Reject masks that behave like panel background rather than a balloon.

    The render context is always padded around the source text, so a genuine
    balloon mask ends inside the context.  A mask that touches opposite context
    edges (spanning the full width or height) is leaked panel background.  A
    mask touching one edge is only plausible when it stays tight around the
    source glyphs (panel-edge narration boxes).
    """
    h, w = bubble_mask.shape[:2]
    bbox = _mask_bbox(bubble_mask)
    if bbox is None:
        return False
    bx1, by1, bx2, by2 = bbox
    touch_l = bx1 <= 1
    touch_r = bx2 >= w - 1
    touch_t = by1 <= 1
    touch_b = by2 >= h - 1
    if (touch_l and touch_r) or (touch_t and touch_b):
        return False
    if touch_l or touch_r or touch_t or touch_b:
        text_info = _text_mask_geometry(region_mask, w, h)
        if text_info is not None:
            (tx1, ty1, tx2, ty2), _ = text_info
            gw = max(1, tx2 - tx1)
            gh = max(1, ty2 - ty1)
            bw = bx2 - bx1
            bh = by2 - by1
            if bw > gw * 2.0 + 60 or bh > gh * 1.8 + 60:
                return False
    return True


def _bubble_mask_is_plausible_for_text(
    bubble_mask: NDArray,
    region_mask: NDArray | None,
) -> bool:
    """Check that a bubble candidate is anchored to the OCR mask."""
    h, w = bubble_mask.shape[:2]
    text_info = _text_mask_geometry(region_mask, w, h)
    if text_info is None:
        return True

    text_bbox, text_centroid = text_info
    bubble_bbox = _mask_bbox(bubble_mask)
    if bubble_bbox is None:
        return False

    tx1, ty1, tx2, ty2 = text_bbox
    bx1, by1, bx2, by2 = bubble_bbox
    tcx, tcy = text_centroid
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    tw = max(1, tx2 - tx1)
    th = max(1, ty2 - ty1)

    if not (bx1 - 6 <= tcx <= bx2 + 6 and by1 - 6 <= tcy <= by2 + 6):
        return False

    # Containment: the majority of the OCR glyph pixels must sit inside the
    # accepted bubble.  Without this, a leaked flood-fill or a neighbouring
    # balloon is accepted and the translation is drawn far away from the text
    # it replaces (leaving the real bubble empty).
    if region_mask.max() > 1:
        _, text_binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        text_binary = (region_mask > 0).astype(np.uint8) * 255
    text_total = cv2.countNonZero(text_binary)
    if text_total >= 20:
        # The flood-filled bubble interior often keeps glyph-shaped holes where
        # the dark source characters blocked the fill.  Seal those holes before
        # measuring containment so a correct balloon is not rejected.
        bubble_bin = (bubble_mask > 0).astype(np.uint8) * 255
        seal_k = _odd(int(np.clip(round(min(h, w) * 0.08), 5, 21)))
        bubble_sealed = cv2.morphologyEx(
            bubble_bin,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seal_k, seal_k)),
            iterations=1,
        )
        inside = cv2.countNonZero(cv2.bitwise_and(text_binary, bubble_sealed))
        if inside < int(text_total * 0.35):
            logger.debug(
                "Bubble mask rejected: text containment %.2f < 0.35",
                inside / float(text_total),
            )
            return False

    overlap_w = max(0, min(tx2, bx2) - max(tx1, bx1))
    overlap_h = max(0, min(ty2, by2) - max(ty1, by1))
    if (overlap_w * overlap_h) < max(24, int(tw * th * 0.18)):
        return False

    # If the text cluster is pushed far toward one edge of a huge accepted
    # bubble, it is usually because two adjacent balloons were merged. Keep this
    # relaxed for tall/narrow vertical dialogue where the source text can sit a
    # little high or low.
    rel_x = (tcx - bx1) / float(bw)
    rel_y = (tcy - by1) / float(bh)
    if bw >= max(150, tw * 4) and (rel_x < 0.18 or rel_x > 0.82):
        return False
    if bh >= max(150, th * 4) and (rel_y < 0.12 or rel_y > 0.88):
        return False
    # When the accepted bubble is much larger than the glyph cluster, the glyphs
    # must sit reasonably close to its centre.  A mask that leaked toward a
    # panel border places the translation above/beside the real balloon.
    if bw >= max(120, tw * 2.2) and (rel_x < 0.22 or rel_x > 0.78):
        return False
    if bh >= max(120, th * 2.2) and (rel_y < 0.16 or rel_y > 0.84):
        return False

    return True


def _bubble_mask_has_paper_surface(
    region_image: NDArray,
    bubble_mask: NDArray,
) -> bool:
    """Return True when the accepted bubble mask is mostly paper-like."""
    if region_image.size == 0 or bubble_mask.size == 0:
        return False
    if bubble_mask.shape[:2] != region_image.shape[:2]:
        return False

    mask = bubble_mask > 0
    if int(np.sum(mask)) < 120:
        return False

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)
    gray_vals = gray[mask]
    sat_vals = hsv[:, :, 1][mask]
    if gray_vals.size == 0:
        return False

    paper = (gray_vals > 190) & (sat_vals < 65)
    paper_ratio = float(np.mean(paper))
    mean_sat = float(np.mean(sat_vals))
    mean_gray = float(np.mean(gray_vals))

    bbox = _mask_bbox(bubble_mask)
    if bbox is None:
        return False
    bx1, by1, bx2, by2 = bbox
    bh, bw = bubble_mask.shape[:2]
    bbox_area = max(1, (bx2 - bx1) * (by2 - by1))
    edge_touches = int(bx1 <= 1) + int(by1 <= 1)
    edge_touches += int(bx2 >= bw - 1) + int(by2 >= bh - 1)
    # Edge-touching panel leaks are usually dull grey.  Bright paper balloons
    # clipped by the render context (common for jagged corner balloons) remain
    # valid even when they touch two crop edges.
    if (
        edge_touches >= 2
        and bbox_area > int(bw * bh * 0.45)
        and mean_gray < 232
        and paper_ratio < 0.55
    ):
        return False

    if paper_ratio >= 0.38:
        return True
    if paper_ratio >= 0.26 and mean_gray >= 185 and mean_sat < 52:
        return True

    return False


def _text_mask_geometry(
    region_mask: NDArray | None,
    w: int,
    h: int,
) -> tuple[tuple[int, int, int, int], tuple[float, float]] | None:
    """Return OCR mask bbox and centroid in local region coordinates."""
    if region_mask is None or region_mask.shape[:2] != (h, w):
        return None

    if region_mask.max() > 1:
        _, binary = cv2.threshold(region_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        binary = (region_mask > 0).astype(np.uint8) * 255

    if cv2.countNonZero(binary) < 20:
        return None

    bbox = _mask_bbox(binary)
    if bbox is None:
        return None

    ys, xs = np.where(binary > 0)
    if xs.size < 20:
        return None

    return bbox, (float(np.mean(xs)), float(np.mean(ys)))


def _shrink_centered_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    shrink_percent: float,
) -> tuple[int, int, int, int]:
    """Shrink a box uniformly from the center (comic-translate style)."""
    if shrink_percent <= 0:
        return (x1, y1, x2, y2)
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    scale = max(0.2, 1.0 - shrink_percent)
    nw = w * scale
    nh = h * scale
    sx1 = int(round(cx - nw * 0.5))
    sy1 = int(round(cy - nh * 0.5))
    sx2 = int(round(cx + nw * 0.5))
    sy2 = int(round(cy + nh * 0.5))
    if sx2 <= sx1 or sy2 <= sy1:
        return (x1, y1, x2, y2)
    return (sx1, sy1, sx2, sy2)


def _odd(value: int) -> int:
    """Round up to odd integer."""
    return value if value % 2 == 1 else value + 1


def _estimate_bubble_box(
    region_image: NDArray,
    anchor: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Estimate speech-bubble bounds from bright connected components.

    Uses a fixed low threshold (120) instead of Otsu to avoid the common failure
    where Otsu picks a threshold above the bubble interior brightness (~170),
    splitting a valid bubble into a narrow partial component.
    """
    if region_image.size == 0:
        return None

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    region_h, region_w = gray.shape[:2]
    ax = int(np.clip(anchor[0], 0, max(0, region_w - 1)))
    ay = int(np.clip(anchor[1], 0, max(0, region_h - 1)))

    # Use a fixed low threshold so typical bubble interiors (brightness ~150-220)
    # are captured as bright. Otsu often picks ~180 which cuts off valid bubbles.
    # Try multiple thresholds and pick the one whose component best covers the anchor.
    best_box: tuple[int, int, int, int] | None = None
    best_score = -1e9

    for thresh in (100, 130, 160, 190, 220):
        _, bright = cv2.threshold(blurred, thresh, 255, cv2.THRESH_BINARY)

        bright = cv2.morphologyEx(
            bright,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            iterations=1,
        )
        bright = cv2.morphologyEx(
            bright,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )

        # Fast path: if anchor lies inside a plausible bright component, use it.
        if bright[ay, ax] > 0:
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
            label = int(labels[ay, ax])
            if label > 0 and label < num_labels:
                x, y, w, h, area = stats[label]
                if (
                    area >= 600
                    and w >= 28
                    and h >= 24
                    and (w * h) < int(region_w * region_h * 0.98)
                ):
                    # Prefer boxes that cover more of the region width/height
                    coverage = (w / region_w) + (h / region_h)
                    if coverage > best_score:
                        best_score = coverage
                        best_box = (int(x), int(y), int(w), int(h))
                    break  # anchor is inside — no need to try other thresholds

        contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 700:
                continue

            x, y, w, h = cv2.boundingRect(contour)
            if w < 26 or h < 22:
                continue

            # Ignore near-full panel regions.
            if (w * h) > int(region_w * region_h * 0.98):
                continue

            inside = cv2.pointPolygonTest(contour, (float(ax), float(ay)), False) >= 0
            center_dist = abs((x + w // 2) - ax) + abs((y + h // 2) - ay)
            coverage = (w / region_w) + (h / region_h)
            score = coverage * 1000 - center_dist * 0.5
            if inside:
                score += 5000

            if score > best_score:
                best_score = score
                best_box = (x, y, w, h)

    return best_box


def _fit_text_to_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    max_h: int,
    font_path: str | None,
    style: str = "dialogue",
    min_size: int = 10,
    max_size: int = 200,
    max_size_cap: int | None = None,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int]:
    """Find the largest font size where the wrapped text fits in the box."""

    # Dynamically compute max font size from box dimensions so text fills
    # the available space.  Let the binary search find the largest size that
    # fits — only cap to prevent absurdly large single-word renders.
    word_count = len(text.split())
    if style == "dialogue":
        if word_count <= 2:
            dynamic_max = min(200, max(max_h, int(max_w * 1.5)))
        elif word_count <= 5:
            dynamic_max = min(200, max(max_h, int(max_w * 1.4)))
        else:
            dynamic_max = min(200, max(24, int(min(max_h, max_w) * 1.5)))
        if word_count >= 9:
            dynamic_max = min(dynamic_max, max(20, min(28, int(max_w * 0.20))))
        elif word_count >= 6:
            dynamic_max = min(dynamic_max, max(20, min(30, int(max_w * 0.22))))
        elif word_count >= 4:
            dynamic_max = min(dynamic_max, max(20, min(34, int(max_w * 0.28))))
        max_size = min(max_size, dynamic_max)
    else:
        # SFX: can go large, scale with box dimensions
        dynamic_max = min(200, max(max_h, max_w))
        max_size = min(max_size, dynamic_max)
        min_size = min(min_size, 6)
    if max_size_cap is not None:
        max_size = min(max_size, max_size_cap)

    def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        try:
            if font_path:
                return ImageFont.truetype(font_path, size)
            return ImageFont.load_default(size=size)
        except (OSError, TypeError):
            return ImageFont.load_default()

    def _layout_at_size(
        size: int,
        allow_hyphenation: bool = False,
        allow_char_wrap: bool = False,
        width_slack: int = 0,
    ) -> tuple[
        ImageFont.FreeTypeFont | ImageFont.ImageFont,
        list[str],
        int,
        int,
        int,
    ]:
        stroke_width = max(1, size // 12)
        font = _load_font(size)
        wrap_w = max_w + max(0, int(width_slack))
        lines = _wrap_text(
            draw,
            text,
            font,
            wrap_w,
            allow_char_wrap=allow_char_wrap,
            allow_hyphenation=allow_hyphenation,
            stroke_width=stroke_width,
        )
        spacing = _line_spacing_for_size(size, style)
        if not lines:
            return font, [], spacing, 0, 0

        widths: list[int] = []
        heights: list[int] = []
        for line in lines:
            left, top, right, bottom = draw.textbbox(
                (0, 0),
                line,
                font=font,
                anchor="lt",
                stroke_width=stroke_width,
            )
            widths.append(max(0, int(right - left)))
            heights.append(max(0, int(bottom - top)))

        max_line_w = max(widths) if widths else 0
        total_h = sum(heights) + (len(lines) - 1) * spacing
        return font, lines, spacing, max_line_w, total_h

    # Binary search WITHOUT hyphenation. Dialogue gets a tiny slack allowance
    # so one slightly wide word does not become an ugly hyphenated split.
    no_hyphen_width_slack = 1 if style == "dialogue" else 0
    lo, hi = min_size, max_size
    best_no_hyphen: tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        font, lines, spacing, used_w, used_h = _layout_at_size(
            mid,
            allow_hyphenation=False,
            width_slack=no_hyphen_width_slack,
        )
        if lines and used_w <= max_w + no_hyphen_width_slack and used_h <= max_h:
            best_no_hyphen = (font, lines, spacing)
            lo = mid + 1
        else:
            hi = mid - 1

    best_hyphen: tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, list[str], int] | None = None
    if style != "dialogue":
        # Binary search WITH hyphenation. Dialogue deliberately avoids inserted
        # hyphen line breaks; those are visually noisy in manga bubbles.
        lo, hi = min_size, max_size
        while lo <= hi:
            mid = (lo + hi) // 2
            font, lines, spacing, used_w, used_h = _layout_at_size(
                mid,
                allow_hyphenation=True,
            )
            if lines and used_w <= max_w and used_h <= max_h:
                best_hyphen = (font, lines, spacing)
                lo = mid + 1
            else:
                hi = mid - 1

    # Prefer natural word-boundary wrapping. Hyphenation is useful as a rescue
    # path for genuinely tight boxes, but choosing it for every small font-size
    # gain makes dialogue choppy and hard to read.
    best = best_no_hyphen
    if best_hyphen is not None:
        if best is None:
            best = best_hyphen
        else:
            size_no_hyphen = getattr(best_no_hyphen[0], "size", 0)
            size_hyphen = getattr(best_hyphen[0], "size", 0)
            if _should_prefer_hyphenated_layout(
                no_hyphen_size=size_no_hyphen,
                hyphen_size=size_hyphen,
                hyphen_lines=best_hyphen[1],
            ):
                best = best_hyphen

    if best is not None:
        return best

    # Fallback to minimum size with character wrapping for non-dialogue only.
    # Dialogue should either fit at word boundaries or let the caller shrink,
    # truncate, or skip it; splitting English words is too distracting in bubbles.
    if style != "dialogue":
        font, lines, spacing, _, _ = _layout_at_size(
            min_size,
            allow_hyphenation=False,
            allow_char_wrap=True,
            width_slack=no_hyphen_width_slack,
        )
        return font, lines, spacing

    font, lines, spacing, _, _ = _layout_at_size(
        min_size,
        allow_hyphenation=False,
        allow_char_wrap=False,
        width_slack=no_hyphen_width_slack,
    )
    return font, lines, spacing


def _dialogue_min_font_size(
    *,
    box_w: int,
    box_h: int,
    avail_w: int,
    avail_h: int,
    bubble_used: bool,
) -> int:
    """Return a readable minimum dialogue size for the available text box."""
    area = max(1, int(avail_w * avail_h))
    min_dim = min(avail_w, avail_h)

    if min_dim < 38 or area < 2200:
        return 12
    if box_w < 52 and box_h > box_w * 1.8:
        return 12
    if area >= 34_000 and min_dim >= 78:
        return 15
    if area >= 14_000 and min_dim >= 54:
        return 14
    if bubble_used and area >= 7_000 and min_dim >= 44:
        return 13
    return 12


def _fit_narrow_dialogue_rescue(
    *,
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    max_h: int,
    font_path: str | None,
    max_size_cap: int | None,
) -> tuple[
    str,
    ImageFont.FreeTypeFont | ImageFont.ImageFont,
    list[str],
    int,
] | None:
    """Fit otherwise-blank dialogue using shorter word-boundary candidates."""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return None

    if max_h > max_w * 3:
        max_lines = 10
    elif max_h > max_w * 2:
        max_lines = 8
    else:
        max_lines = 6

    best: tuple[
        float,
        str,
        ImageFont.FreeTypeFont | ImageFont.ImageFont,
        list[str],
        int,
    ] | None = None
    for order, candidate in enumerate(_narrow_dialogue_rescue_candidates(clean)):
        if _is_punctuation_only(candidate):
            continue
        font, lines, spacing = _fit_text_to_box(
            draw=draw,
            text=candidate,
            max_w=max_w,
            max_h=max_h,
            font_path=font_path,
            style="dialogue",
            min_size=12,
            max_size_cap=max_size_cap,
        )
        if not lines or len(lines) > max_lines:
            continue
        stroke_width = _stroke_width_for_font(font)
        if _max_line_width(draw, lines, font, stroke_width=stroke_width) > max_w + 1:
            continue
        total_h = _text_layout_height(
            draw=draw,
            lines=lines,
            font=font,
            line_spacing=spacing,
            stroke_width=stroke_width,
        )
        if total_h > max_h:
            continue

        word_score = len(re.findall(r"[A-Za-z0-9']+", candidate))
        size_score = getattr(font, "size", 0)
        score = word_score * 100.0 + size_score * 2.0 - len(lines) * 3.0 - order * 0.1
        if best is None or score > best[0]:
            best = (score, candidate, font, lines, spacing)

    if best is None:
        return None

    _, candidate, font, lines, spacing = best
    return candidate, font, lines, spacing


def _narrow_dialogue_rescue_candidates(text: str) -> list[str]:
    """Generate short dialogue variants without breaking words or adding hyphens."""
    normalized = re.sub(r"\b([A-Z])-([A-Z][A-Z]+)", r"\2", text)
    normalized = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", normalized)
    normalized = " ".join(normalized.split())
    words = normalized.split()
    if not words:
        return []

    candidates: list[str] = []
    seen: set[str] = set()

    def add(candidate: str) -> None:
        candidate = " ".join(candidate.split()).strip()
        candidate = candidate.strip(" ,;:")
        if not candidate or candidate in seen:
            return
        seen.add(candidate)
        candidates.append(candidate)

    add(normalized)

    if len(words) == 1 and re.search(r"([A-Za-z])\1{2,}", words[0]):
        softened = re.sub(r"([A-Za-z])\1{2,}", r"\1\1", normalized)
        compact = re.sub(r"([A-Za-z])\1+", r"\1", normalized)
        add(softened)
        add(softened.rstrip(".!?"))
        add(compact)
        add(compact.rstrip(".!?"))

    max_words = min(8, len(words))
    for count in range(max_words, 0, -1):
        add(_truncate_dialogue_at_word_boundary(normalized, max_words=count))
        head = " ".join(words[:count]).rstrip(".,;:!?")
        if count < len(words):
            head = f"{head}..."
        add(head)
        add(" ".join(words[-count:]))

    # Prefer meaningful short words over rendering nothing when the first word
    # is the one that makes the layout impossible, e.g. "ESPECIALLY".
    shortish_words = [
        word
        for word in words
        if len(word.strip(".,;:!?\"'")) <= 8
        and any(ch.isalnum() for ch in word)
    ]
    for count in range(min(6, len(shortish_words)), 0, -1):
        add(" ".join(shortish_words[-count:]))

    return candidates


def _should_prefer_hyphenated_layout(
    *,
    no_hyphen_size: int,
    hyphen_size: int,
    hyphen_lines: list[str],
) -> bool:
    """Return True when hyphenation buys enough readability to be worth it."""
    if hyphen_size <= no_hyphen_size:
        return False

    # Never split a word with a hyphen while a whole-word layout fits: broken
    # words read far worse than slightly smaller lettering.
    return _hyphenated_line_break_count(hyphen_lines) == 0


def _hyphenated_line_break_count(lines: list[str]) -> int:
    """Count likely renderer-inserted word breaks across adjacent lines."""
    count = 0
    for current, following in zip(lines, lines[1:]):
        left = current.rstrip()
        right = following.lstrip()
        if not left.endswith("-") or not right:
            continue
        if re.search(r"[A-Za-z]-$", left) and right[0].isalpha():
            count += 1
    return count


def _stroke_width_for_font(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> int:
    """Match the outline thickness used at render time."""
    font_size = getattr(font, "size", 12)
    return max(1, font_size // 12)


def _line_spacing_for_size(size: int, style: str) -> int:
    """Compute line spacing as a function of font size and text style."""
    if style == "sfx":
        return max(2, int(size * 0.12))
    # Comic fonts have generous ascenders/descenders and strokes can bleed
    # 1-2px beyond textbbox. Use spacing that guarantees no overlap.
    return max(4, int(size * 0.25))


def _compress_dialogue_for_tiny_box(text: str, max_words: int) -> str:
    """Shorten long dialogue for very small render boxes.

    Extends past max_words to find the next natural sentence boundary
    (., !, ?, ...) so the result is always a complete sentence/phrase.
    Falls back to word-boundary truncation with ellipsis only when no
    sentence end exists in the remaining words.
    """
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return clean

    words = clean.split(" ")
    if len(words) <= max_words:
        return clean

    _SENTENCE_END = re.compile(r"[.!?]$|^\.\.\.$")

    # Start from max_words and scan forward for the next sentence boundary.
    for i in range(max_words - 1, len(words)):
        if _SENTENCE_END.search(words[i].rstrip()):
            return " ".join(words[: i + 1])

    # No sentence boundary found — cut at max_words with ellipsis.
    trimmed = " ".join(words[:max_words]).rstrip(".,;:!?")
    return f"{trimmed}..."


def _tighten_non_bubble_dialogue(text: str, box_w: int, box_h: int) -> str:
    """Apply light budgets for dialogue rendered outside detected bubbles."""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return clean
    # Just return the cleaned text — let the renderer handle fitting.
    # Only do a light trim for extremely long text in tiny boxes.
    area = max(1, box_w * box_h)
    words = clean.split()
    if area < 3000 and len(words) > 6:
        return _compress_dialogue_for_tiny_box(clean, max_words=4)
    return clean


def _is_punctuation_only(text: str) -> bool:
    """Return True when text has no letters/digits and is only punctuation/symbols."""
    cleaned = text.strip()
    if not cleaned:
        return True
    # Keep ellipsis-only bubbles instead of blanking them out.
    if _is_ellipsis_like(cleaned):
        return False
    return not any(ch.isalnum() for ch in cleaned)


def _should_skip_render_text(
    text: str,
    box_w: int,
    box_h: int,
) -> bool:
    """Suppress truly tiny noise that would be unreadable."""
    clean = " ".join(text.split())
    if not clean:
        return True
    if _is_punctuation_only(clean):
        return True
    if _is_ellipsis_like(clean):
        return False

    area = max(1, box_w * box_h)
    # Only skip truly tiny regions where no text could be legible
    if area < 400:
        return True
    return False


def _prefer_sfx_for_free_text(text: str, box_w: int, box_h: int) -> bool:
    """Use SFX style for very short non-bubble snippets.

    Does NOT force SFX when the text has sentence punctuation (it's dialogue)
    or when the box is tall relative to its width (vertical dialogue column).
    """
    clean = " ".join(text.split())
    words = clean.split(" ") if clean else []
    if len(words) > 2:
        return False
    # Keep as dialogue if it has sentence-ending punctuation
    if any(c in clean for c in ".?!"):
        return False
    # Keep as dialogue if the box is a tall column (vertical speech bubble)
    if box_h > box_w * 1.5:
        return False
    return True


def _non_bubble_dialogue_has_safe_surface(
    region_image: NDArray,
    text: str,
    box_w: int,
    box_h: int,
) -> bool:
    """Allow no-bubble dialogue only on a likely white lettering surface."""
    clean = " ".join(text.split())
    words = re.findall(r"[A-Za-z']+", clean)
    if len(words) <= 2 and len(clean) <= 18:
        return True
    if region_image is None or region_image.size == 0:
        return False
    if box_w < 18 or box_h < 18:
        return False

    return _non_bubble_dialogue_surface(
        region_image=region_image,
        text=text,
    ) is not None


def _is_neutral_mask_anchored_dialogue_box(
    *,
    region_image: NDArray,
    region_mask: NDArray | None,
    search_x: int,
    search_y: int,
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
    text: str,
) -> bool:
    """Allow fallback dialogue rendering on grey/white balloon interiors."""
    clean = " ".join(text.split())
    if not clean or not re.search(r"[A-Za-z0-9]", clean):
        return False
    if region_image is None or region_image.size == 0:
        return False
    if box_w < 28 or box_h < 28 or box_w * box_h < 1200:
        return False
    if region_mask is None:
        return False

    mask_h, mask_w = region_mask.shape[:2]
    lx1 = int(box_x - search_x)
    ly1 = int(box_y - search_y)
    lx2 = lx1 + int(box_w)
    ly2 = ly1 + int(box_h)
    if lx1 < 0 or ly1 < 0 or lx2 > mask_w or ly2 > mask_h:
        return False

    local_mask = region_mask[ly1:ly2, lx1:lx2].astype(np.uint8)
    if local_mask.max() > 1:
        _, local_mask = cv2.threshold(local_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        local_mask = (local_mask > 0).astype(np.uint8) * 255
    if cv2.countNonZero(local_mask) < max(24, int(box_w * box_h * 0.004)):
        return False

    neutral_ratio, median_sat, median_gray, mean_gray = _neutral_surface_stats(
        region_image,
    )

    # White and grey speech balloons are low-saturation surfaces. This rejects
    # skin/clothes/background art while allowing darker grey night-scene bubbles.
    whole_box_is_neutral = (
        neutral_ratio >= 0.86
        and median_sat <= 55
        and median_gray >= 115
        and mean_gray >= 105
    )
    dark_neutral_balloon = (
        neutral_ratio >= 0.78
        and median_sat <= 70
        and median_gray <= 95
        and mean_gray <= 110
    )
    if whole_box_is_neutral or dark_neutral_balloon:
        return True

    near_mask = _mask_neighborhood_sample(local_mask, box_w=box_w, box_h=box_h)
    if near_mask is None:
        return False
    neutral_ratio, median_sat, median_gray, mean_gray = _neutral_surface_stats(
        region_image,
        sample_mask=near_mask,
    )
    return (
        neutral_ratio >= 0.78
        and median_sat <= 65
        and median_gray >= 115
        and mean_gray >= 105
    )


def _shrink_box_to_source_mask(
    *,
    region_mask: NDArray | None,
    search_x: int,
    search_y: int,
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
) -> tuple[int, int, int, int] | None:
    """Tighten an oversized fallback box to the detector glyph lane."""
    if region_mask is None or region_mask.size == 0:
        return None
    mask_h, mask_w = region_mask.shape[:2]
    lx1 = int(box_x - search_x)
    ly1 = int(box_y - search_y)
    lx2 = lx1 + int(box_w)
    ly2 = ly1 + int(box_h)
    if lx1 < 0 or ly1 < 0 or lx2 > mask_w or ly2 > mask_h:
        return None

    local = region_mask[ly1:ly2, lx1:lx2]
    binary = (local > 0).astype(np.uint8) * 255
    if cv2.countNonZero(binary) < 24:
        return None
    bbox = _mask_bbox(binary)
    if bbox is None:
        return None
    sx1, sy1, sx2, sy2 = bbox
    pad_x = max(4, int((sx2 - sx1) * 0.18))
    pad_y = max(4, int((sy2 - sy1) * 0.08))
    nx1 = max(0, sx1 - pad_x)
    ny1 = max(0, sy1 - pad_y)
    nx2 = min(box_w, sx2 + pad_x)
    ny2 = min(box_h, sy2 + pad_y)
    if nx2 - nx1 < 20 or ny2 - ny1 < 20:
        return None
    # Always prefer the glyph lane when it is narrower or shorter than the
    # fallback box; free-floating narration often lands in an oversized crop.
    if (nx2 - nx1) >= box_w and (ny2 - ny1) >= int(box_h * 0.92):
        return None
    return (
        int(box_x + nx1),
        int(box_y + ny1),
        int(nx2 - nx1),
        int(ny2 - ny1),
    )


def _is_mask_anchored_art_dialogue_box(
    *,
    region_image: NDArray,
    region_mask: NDArray | None,
    search_x: int,
    search_y: int,
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
    text: str,
) -> bool:
    """Allow narration printed directly on art, anchored to its source glyphs.

    This path deliberately rejects paper-like crops. A missed white/grey speech
    balloon must produce an explicit surface mask; otherwise it is preserved.
    That separation lets free-standing narration/SFX be translated without
    reopening rectangular spill around speech balloons.
    """
    clean = " ".join(text.split())
    if not clean or not re.search(r"[A-Za-z0-9]", clean):
        return False
    if region_image is None or region_image.size == 0 or region_mask is None:
        return False
    if box_w < 24 or box_h < 20 or box_w * box_h < 700:
        return False

    mask_h, mask_w = region_mask.shape[:2]
    lx1 = int(box_x - search_x)
    ly1 = int(box_y - search_y)
    lx2 = lx1 + int(box_w)
    ly2 = ly1 + int(box_h)
    if lx1 < 0 or ly1 < 0 or lx2 > mask_w or ly2 > mask_h:
        return False

    local_mask = region_mask[ly1:ly2, lx1:lx2].astype(np.uint8)
    binary = (local_mask > 0).astype(np.uint8) * 255
    if cv2.countNonZero(binary) < max(24, int(box_w * box_h * 0.004)):
        return False
    bbox = _mask_bbox(binary)
    if bbox is None:
        return False
    sx1, sy1, sx2, sy2 = bbox
    source_w = max(1, sx2 - sx1)
    source_h = max(1, sy2 - sy1)
    # Stay close to the original lettering lane; broad panel detections are not
    # safe direct-to-art placements.
    # Vertical Japanese occupies a much narrower lane than wrapped English.
    # Permit moderate horizontal growth for direct-to-art narration while
    # retaining a hard cap so a panel-wide detector box can never qualify.
    # A one-line strip of horizontal lettering (a logo, a credit) is its own
    # lane: a box that hugs it, give or take a line height, is safe however
    # wide it is.
    strip_lane = source_w >= 2 * source_h and box_w <= source_w + 2 * source_h
    max_art_w = max(120, min(max(280, int(source_w * 1.45)), int(source_w * 5.0)))
    if not strip_lane and box_w > max_art_w:
        return False
    if box_h > max(140, int(source_h * 2.80)):
        return False

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)
    near_mask = _mask_neighborhood_sample(binary, box_w=box_w, box_h=box_h)
    sample = near_mask > 0 if near_mask is not None else np.ones(gray.shape, dtype=bool)
    if not np.any(sample):
        return False
    # Reject genuinely white balloon/paper interiors, not pale beige/grey art.
    # The broader old test (gray >= 185, saturation <= 28) classified walls,
    # skies and lightly coloured panels as white paper, so valid narration on
    # those surfaces was restored as Japanese.  Placement is still constrained
    # to a bounded multiple of the detected source glyph lane above.
    white_paper_ratio = float(
        np.mean((gray[sample] >= 242) & (hsv[:, :, 1][sample] <= 16))
    )
    if white_paper_ratio >= 0.72:
        return False
    return True


def _neutral_surface_stats(
    region_image: NDArray,
    sample_mask: NDArray | None = None,
) -> tuple[float, float, float, float]:
    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)
    if sample_mask is not None and sample_mask.shape[:2] == gray.shape[:2]:
        sample = sample_mask > 0
        if np.any(sample):
            sat_values = hsv[:, :, 1][sample]
            gray_values = gray[sample]
            neutral_ratio = float(np.mean(sat_values < 80))
            return (
                neutral_ratio,
                float(np.median(sat_values)),
                float(np.median(gray_values)),
                float(np.mean(gray_values)),
            )

    neutral = hsv[:, :, 1] < 80
    return (
        float(np.mean(neutral)),
        float(np.median(hsv[:, :, 1])),
        float(np.median(gray)),
        float(np.mean(gray)),
    )


def _mask_neighborhood_sample(
    local_mask: NDArray,
    *,
    box_w: int,
    box_h: int,
) -> NDArray | None:
    if local_mask.size == 0:
        return None
    radius = int(np.clip(min(box_w, box_h) * 0.16, 8, 26))
    kernel_size = radius * 2 + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    expanded = cv2.dilate(local_mask, kernel, iterations=1)
    sample = cv2.subtract(expanded, local_mask)
    if cv2.countNonZero(sample) < max(80, int(box_w * box_h * 0.015)):
        sample = expanded
    if cv2.countNonZero(sample) < 40:
        return None
    return sample


def _non_bubble_dialogue_surface(
    region_image: NDArray,
    text: str,
    anchor_mask: NDArray | None = None,
) -> tuple[int, int, int, int, NDArray] | None:
    """Find a bright local paper surface for fallback dialogue rendering."""
    if region_image is None or region_image.size == 0:
        return None

    h, w = region_image.shape[:2]
    if h < 18 or w < 18:
        return None

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)
    clean = " ".join(text.split())
    word_count = len(re.findall(r"[A-Za-z']+", clean))
    crop_area = max(1, w * h)

    high_confidence_surface = _bright_rect_dialogue_surface(
        gray=gray,
        hsv=hsv,
        crop_area=crop_area,
        word_count=word_count,
        anchor_mask=anchor_mask,
    )
    if high_confidence_surface is not None and _surface_covers_anchor(
        anchor_mask,
        *high_confidence_surface[:4],
        surface_mask=high_confidence_surface[4],
    ):
        return high_confidence_surface

    paper = ((gray > 200) & (hsv[:, :, 1] < 48)).astype(np.uint8) * 255
    paper = cv2.morphologyEx(
        paper,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=2,
    )
    paper = cv2.morphologyEx(
        paper,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        paper,
        connectivity=8,
    )
    if num_labels <= 1:
        return None

    cx = w * 0.5
    cy = h * 0.5
    best_label = -1
    best_score = -1e9
    best_edge_large = False
    best_mean_gray = 0.0
    best_area = 0
    best_bbox_area = 0
    best_fill_ratio = 0.0
    anchor_sample, min_anchor_overlap = _prepare_surface_anchor_mask(
        anchor_mask,
        width=w,
        height=h,
    )
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        bbox_area = max(1, cw * ch)
        fill_ratio = area / float(bbox_area)
        if area < max(180, int(crop_area * 0.055)):
            continue
        if cw < 18 or ch < 18:
            continue
        if fill_ratio < 0.34:
            continue
        edge_touches = int(x <= 1) + int(y <= 1)
        edge_touches += int((x + cw) >= w - 1)
        edge_touches += int((y + ch) >= h - 1)
        edge_large = edge_touches >= 2 and bbox_area > int(crop_area * 0.45)
        comp_mask = labels == label
        anchor_overlap = (
            int(np.count_nonzero(comp_mask & anchor_sample))
            if anchor_sample is not None
            else 0
        )
        if anchor_sample is not None and anchor_overlap < min_anchor_overlap:
            continue
        comp_mean_gray = float(np.mean(gray[comp_mask])) if np.any(comp_mask) else 0.0
        comp_cx = x + cw * 0.5
        comp_cy = y + ch * 0.5
        center_dist = abs(comp_cx - cx) + abs(comp_cy - cy)
        score = (
            area * 1.4
            + bbox_area * 0.15
            - center_dist * 3.0
            + anchor_overlap * 25.0
        )
        if edge_large:
            # Pale skin/walls often pass the low-saturation paper test. True
            # narration boxes are usually near-white, so only heavily penalize
            # large edge-touching surfaces that are not very bright.
            if comp_mean_gray < 232:
                score -= area * 4.0
            else:
                score -= area * 0.35
        if score > best_score:
            best_score = score
            best_label = label
            best_edge_large = edge_large
            best_mean_gray = comp_mean_gray
            best_area = area
            best_bbox_area = bbox_area
            best_fill_ratio = fill_ratio

    if best_label < 0:
        return None
    if best_edge_large and (
        best_mean_gray < 245 or best_fill_ratio < 0.82
    ):
        return None
    if word_count > 2:
        area_ratio = best_area / float(crop_area)
        bbox_ratio = best_bbox_area / float(crop_area)
        high_confidence_jagged_paper = (
            best_mean_gray >= 245
            and best_fill_ratio >= 0.48
            and (area_ratio >= 0.075 or bbox_ratio >= 0.14)
        )
        if (
            area_ratio < 0.11
            and bbox_ratio < 0.18
            and not high_confidence_jagged_paper
        ):
            return None

    component = (labels == best_label).astype(np.uint8) * 255
    # The paper fill can merge the balloon interior with a white panel
    # background through a thin/broken outline.  Trim back to the real dark
    # outline around the anchor glyphs when one exists.
    component = _trim_bubble_mask_at_outline(
        bubble_mask=component,
        region_mask=anchor_mask,
        region_image=region_image,
    )
    if cv2.countNonZero(component) < max(180, int(crop_area * 0.04)):
        return None
    bbox = _mask_bbox(component)
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 18 or bh < 18:
        return None

    local_mask = component[y1:y2, x1:x2].copy()
    if cv2.countNonZero(local_mask) < max(120, int(bw * bh * 0.25)):
        return None
    if not _surface_covers_anchor(
        anchor_mask, x1, y1, bw, bh, surface_mask=local_mask
    ):
        return None

    return x1, y1, bw, bh, local_mask


def _surface_covers_anchor(
    anchor_mask: NDArray | None,
    x1: int,
    y1: int,
    bw: int,
    bh: int,
    min_share: float = 0.45,
    surface_mask: NDArray | None = None,
) -> bool:
    """True when a candidate surface covers enough of the unit's glyphs.

    Checks actual mask pixels when ``surface_mask`` is provided so a concave
    bright background wrapping around art narration cannot pass merely because
    its rectangular bounding box encloses the glyphs.
    """
    if anchor_mask is None or anchor_mask.size == 0:
        return True
    total = int(np.count_nonzero(anchor_mask > 0))
    if total < 24:
        return True
    ah, aw = anchor_mask.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(aw, x1 + bw), min(ah, y1 + bh)
    if cx2 <= cx1 or cy2 <= cy1:
        return False
    anchor_crop = anchor_mask[cy1:cy2, cx1:cx2] > 0
    if surface_mask is not None and surface_mask.shape[:2] == (bh, bw):
        mask_crop = surface_mask[cy1 - y1 : cy2 - y1, cx1 - x1 : cx2 - x1] > 0
        inside = int(np.count_nonzero(anchor_crop & mask_crop))
    else:
        inside = int(np.count_nonzero(anchor_crop))
    return inside >= total * min_share


def _mask_anchored_neutral_dialogue_surface(
    *,
    region_image: NDArray,
    anchor_mask: NDArray | None,
    text: str,
) -> tuple[int, int, int, int, NDArray] | None:
    """Recover a missed white/grey balloon with an explicit safe clip mask."""
    if region_image is None or region_image.size == 0 or anchor_mask is None:
        return None

    h, w = region_image.shape[:2]
    if h < 28 or w < 28 or anchor_mask.shape[:2] != (h, w):
        return None
    if not _is_neutral_mask_anchored_dialogue_box(
        region_image=region_image,
        region_mask=anchor_mask,
        search_x=0,
        search_y=0,
        box_x=0,
        box_y=0,
        box_w=w,
        box_h=h,
        text=text,
    ):
        return None

    binary_anchor = (anchor_mask > 0).astype(np.uint8) * 255
    anchor_sample, min_anchor_overlap = _prepare_surface_anchor_mask(
        binary_anchor,
        width=w,
        height=h,
    )
    if anchor_sample is None:
        return None

    gray = cv2.cvtColor(region_image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(region_image, cv2.COLOR_BGR2HSV)
    # Use paper-like pixels, not the broader "neutral" definition used for
    # validation. Pale skin and beige art can be low-saturation too; admitting
    # them here lets a broken balloon outline merge the clip mask into artwork.
    neutral = ((hsv[:, :, 1] <= 52) & (gray >= 190)).astype(np.uint8) * 255
    neutral = cv2.morphologyEx(
        neutral,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    neutral = cv2.morphologyEx(
        neutral,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        neutral,
        connectivity=8,
    )
    best_label = -1
    best_score = -1
    crop_area = max(1, w * h)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < max(240, int(crop_area * 0.045)) or cw < 24 or ch < 24:
            continue
        component = labels == label
        overlap = int(np.count_nonzero(component & anchor_sample))
        if overlap < min_anchor_overlap:
            continue
        # Prefer the surface that owns the source glyphs, then the larger usable
        # area.  Other pale objects in the render context cannot win without
        # overlapping the detector anchor.
        score = overlap * 100 + area
        if score > best_score:
            best_score = score
            best_label = label

    if best_label < 0:
        return None

    component = (labels == best_label).astype(np.uint8) * 255
    component = _trim_bubble_mask_at_outline(
        bubble_mask=component,
        region_mask=anchor_mask,
        region_image=region_image,
    )
    # Pull lettering a few pixels away from the balloon outline.  Rendering is
    # clipped to this eroded component even when its bounding box is rectangular.
    component = cv2.erode(
        component,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    bbox = _mask_bbox(component)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 24 or bh < 24:
        return None
    local_mask = component[y1:y2, x1:x2].copy()
    if cv2.countNonZero(local_mask) < max(180, int(bw * bh * 0.22)):
        return None
    if not _surface_covers_anchor(
        anchor_mask, x1, y1, bw, bh, surface_mask=local_mask
    ):
        return None
    return x1, y1, bw, bh, local_mask


def _bright_rect_dialogue_surface(
    *,
    gray: NDArray,
    hsv: NDArray,
    crop_area: int,
    word_count: int,
    anchor_mask: NDArray | None = None,
) -> tuple[int, int, int, int, NDArray] | None:
    """Find a clean white narration/bubble surface before broader paper fill."""
    h, w = gray.shape[:2]
    bright = ((gray > 225) & (hsv[:, :, 1] < 45)).astype(np.uint8) * 255
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright,
        connectivity=8,
    )
    if num_labels <= 1:
        return None

    cx = w * 0.5
    cy = h * 0.5
    best_label = -1
    best_score = -1e9
    anchor_sample, min_anchor_overlap = _prepare_surface_anchor_mask(
        anchor_mask,
        width=w,
        height=h,
    )
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        bbox_area = max(1, cw * ch)
        if area < max(240, int(crop_area * 0.035)):
            continue
        if cw < 28 or ch < 28:
            continue
        fill_ratio = area / float(bbox_area)
        comp_mask = labels == label
        anchor_overlap = (
            int(np.count_nonzero(comp_mask & anchor_sample))
            if anchor_sample is not None
            else 0
        )
        if anchor_sample is not None and anchor_overlap < min_anchor_overlap:
            continue
        comp_mean_gray = float(np.mean(gray[comp_mask])) if np.any(comp_mask) else 0.0
        if comp_mean_gray < 238:
            continue
        edge_touches = int(x <= 1) + int(y <= 1)
        edge_touches += int((x + cw) >= w - 1)
        edge_touches += int((y + ch) >= h - 1)
        area_ratio = area / float(crop_area)
        bbox_ratio = bbox_area / float(crop_area)
        is_clean_rect = fill_ratio >= 0.78
        is_jagged_white_bubble = (
            comp_mean_gray >= 248
            and fill_ratio >= 0.45
            and area_ratio >= 0.06
            and bbox_ratio >= 0.12
            and bbox_ratio <= 0.82
            and not (edge_touches >= 3 and bbox_ratio > 0.55)
        )
        if not is_clean_rect and not is_jagged_white_bubble:
            continue
        if word_count > 2:
            if is_clean_rect:
                if area_ratio < 0.08 and bbox_ratio < 0.10:
                    continue
            elif area_ratio < 0.14 and bbox_ratio < 0.24:
                continue
        if is_clean_rect and edge_touches >= 2 and bbox_area > int(crop_area * 0.62):
            continue
        center_dist = abs((x + cw * 0.5) - cx) + abs((y + ch * 0.5) - cy)
        score = (
            area * 1.4
            + fill_ratio * 2000.0
            - center_dist * 5.0
            + anchor_overlap * 25.0
        )
        if score > best_score:
            best_score = score
            best_label = label

    if best_label < 0:
        return None

    component = (labels == best_label).astype(np.uint8) * 255
    component = _trim_bubble_mask_at_outline(
        bubble_mask=component,
        region_mask=anchor_mask,
        region_image=gray,
    )
    if cv2.countNonZero(component) < max(180, int(crop_area * 0.035)):
        return None
    bbox = _mask_bbox(component)
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    if bw < 18 or bh < 18:
        return None
    return x1, y1, bw, bh, component[y1:y2, x1:x2].copy()


def _crop_source_mask_to_box(
    *,
    region_mask: NDArray | None,
    region_x: int,
    region_y: int,
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
) -> NDArray | None:
    """Crop a region-local OCR mask into a page-space render box."""
    if region_mask is None:
        return None
    local_x = int(box_x - region_x)
    local_y = int(box_y - region_y)
    if local_x < 0 or local_y < 0:
        return None
    if local_x + box_w > region_mask.shape[1]:
        return None
    if local_y + box_h > region_mask.shape[0]:
        return None
    cropped = region_mask[local_y : local_y + box_h, local_x : local_x + box_w]
    if cropped.shape[:2] != (box_h, box_w):
        return None
    return cropped.astype(np.uint8).copy()


def _prepare_surface_anchor_mask(
    anchor_mask: NDArray | None,
    *,
    width: int,
    height: int,
) -> tuple[NDArray | None, int]:
    """Prepare a tolerant OCR-mask neighborhood for surface ownership."""
    if anchor_mask is None or anchor_mask.shape[:2] != (height, width):
        return None, 0
    binary = (anchor_mask > 0).astype(np.uint8) * 255
    count = cv2.countNonZero(binary)
    if count < 20:
        return None, 0
    radius = int(np.clip(min(width, height) * 0.035, 3, 9))
    sample = cv2.dilate(
        binary,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (radius * 2 + 1, radius * 2 + 1),
        ),
        iterations=1,
    ) > 0
    return sample, max(8, int(count * 0.04))


def _is_low_signal_dialogue_fragment(text: str) -> bool:
    """Detect truly empty/meaningless fragments from noisy OCR/translation."""
    tokens = [w.lower() for w in re.findall(r"[A-Za-z']+", text)]
    if not tokens:
        return True
    return False


def fit_repeated_sfx_to_line(text: str, line_length: int, min_size: int) -> str:
    """Drop repeats of a repeated SFX word until it fits one line.

    "THROB THROB THROB" in a thin column would otherwise wrap onto several
    small lines; one or two big repeats read better. Text that is not one
    word repeated is returned unchanged.
    """
    tokens = text.split()
    cores = {re.sub(r"[^A-Za-z]", "", token).upper() for token in tokens}
    if len(tokens) < 2 or len(cores) != 1 or "" in cores or not _SFX_FONT_PATH:
        return text
    font = ImageFont.truetype(_SFX_FONT_PATH, max(8, int(min_size)))
    for keep in range(len(tokens), 1, -1):
        candidate = " ".join(tokens[-keep:])
        if font.getlength(candidate) <= line_length:
            return candidate
    return tokens[-1]


def _compact_sfx_text(text: str) -> str:
    """Compress noisy SFX phrases to improve fit in narrow boxes."""
    tokens = re.findall(r"[A-Za-z']+", text)
    if not tokens:
        return text.strip()

    compacted: list[str] = []
    for token in tokens[:3]:
        t = token.lower()
        t = re.sub(r"(.)\1{2,}", r"\1\1", t)
        compacted.append(t)

    clean = " ".join(compacted)
    if len(compacted) >= 2:
        clean = " ".join(compacted[:2])
    if len(clean) > 14:
        clean = clean[:14].rstrip()
    return clean.capitalize()


def _max_line_width(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_width: int = 0,
) -> int:
    """Return the widest line in pixels."""
    if not lines:
        return 0
    widths: list[int] = []
    for line in lines:
        left, _, right, _ = draw.textbbox(
            (0, 0),
            line,
            font=font,
            anchor="lt",
            stroke_width=stroke_width,
        )
        widths.append(max(0, int(right - left)))
    return max(widths) if widths else 0


def _line_metrics(
    *,
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    stroke_width: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Return rendered line width, height, and glyph offsets."""
    metrics: list[tuple[int, int, int, int]] = []
    for line in lines:
        left, top, right, bottom = draw.textbbox(
            (0, 0),
            line,
            font=font,
            anchor="lt",
            stroke_width=stroke_width,
        )
        metrics.append(
            (
                max(0, int(right - left)),
                max(0, int(bottom - top)),
                int(left),
                int(top),
            )
        )
    return metrics


def _text_layout_height(
    *,
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    line_spacing: int,
    stroke_width: int = 0,
) -> int:
    """Return the rendered text block height in pixels."""
    if not lines:
        return 0
    heights: list[int] = []
    for line in lines:
        _, top, _, bottom = draw.textbbox(
            (0, 0),
            line,
            font=font,
            anchor="lt",
            stroke_width=stroke_width,
        )
        heights.append(max(0, int(bottom - top)))
    return sum(heights) + max(0, len(lines) - 1) * line_spacing


def _is_overbroken_sfx(
    text: str,
    text_style: str,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> bool:
    """
    Suppress tiny SFX renders that break one short word into many fragments.
    """
    if text_style != "sfx":
        return False
    words = text.split()
    if len(lines) <= 1:
        return False

    font_size = getattr(font, "size", 12)
    if len(words) == 1:
        token = words[0].strip(".,;:!?-_'\"")
        if len(token) <= 7 and len(lines) >= 2 and font_size <= 10:
            return True
        if len(token) <= 10 and len(lines) >= 3:
            return True

    if len(words) <= 2 and len(lines) >= 4 and font_size <= 11:
        return True

    return font_size <= 8


def _crop_clip_mask_to_box(
    bubble_clip_mask_local: NDArray | None,
    region_x: int,
    region_y: int,
    region_w: int,
    region_h: int,
    box_x: int,
    box_y: int,
    box_w: int,
    box_h: int,
) -> NDArray | None:
    """Crop region-local bubble mask into the chosen render box."""
    if (
        bubble_clip_mask_local is None
        or bubble_clip_mask_local.shape[:2] != (region_h, region_w)
    ):
        return None

    lx1 = box_x - region_x
    ly1 = box_y - region_y
    lx2 = lx1 + box_w
    ly2 = ly1 + box_h
    if lx1 < 0 or ly1 < 0 or lx2 > region_w or ly2 > region_h:
        return None

    crop = bubble_clip_mask_local[ly1:ly2, lx1:lx2].astype(np.uint8)
    if crop.shape[:2] != (box_h, box_w):
        return None
    if cv2.countNonZero(crop) < 20:
        return None
    return crop


def _effective_mask_text_width(mask: NDArray) -> int:
    """Estimate an interior usable line width from a bubble mask."""
    rows = mask > 0
    widths = rows.sum(axis=1)
    widths = widths[widths > 0]
    if widths.size == 0:
        return 0
    # Use 55th percentile so oval balloons report a width closer to their
    # true interior rather than the wide middle bulge alone.
    return int(np.percentile(widths, 55))


def _mask_band_span(mask: NDArray, y: int, line_h: int, line_w: int) -> tuple[int, int, int] | None:
    """Return (left, right, avail) span for a horizontal band inside the mask."""
    h, w = mask.shape[:2]
    if h <= 0 or w <= 0:
        return None
    y0 = max(0, int(y))
    y1 = min(h, int(y + max(1, line_h)))
    if y1 <= y0:
        return None

    band = mask[y0:y1, :] > 0
    row_left: list[int] = []
    row_right: list[int] = []
    for row in band:
        xs = np.where(row)[0]
        if xs.size == 0:
            continue
        row_left.append(int(xs.min()))
        row_right.append(int(xs.max()))

    if not row_left:
        return None

    left_values = np.array(row_left)
    right_values = np.array(row_right)

    # Use an inner span instead of the widest visible row.  Manga balloons often
    # curve sharply near the top/bottom; keep the usable band clearly inside the
    # outline so centered lines do not visually spill.
    left = int(np.percentile(left_values, 60))
    right = int(np.percentile(right_values, 40))
    avail = right - left + 1
    if avail < max(8, int(line_w * 0.60)):
        left = int(np.percentile(left_values, 45))
        right = int(np.percentile(right_values, 55))
        avail = right - left + 1

    if avail <= 6:
        return None
    return left, right, avail


def _fit_line_x_to_mask(
    mask: NDArray,
    y: int,
    line_h: int,
    line_w: int,
) -> int | None:
    """Center a line inside the mask span for the corresponding scan rows."""
    span = _mask_band_span(mask=mask, y=y, line_h=line_h, line_w=line_w)
    if span is None:
        return None
    left, right, avail = span
    if avail < line_w:
        return None

    h, w = mask.shape[:2]
    x = left + max(0, (avail - line_w) // 2)
    max_x = max(0, w - line_w)
    if max_x <= 0:
        return 0
    return int(np.clip(x, 0, max_x))


def _fit_dialogue_to_bubble_mask(
    *,
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str | None,
    avail_w: int,
    avail_h: int,
    mask: NDArray,
    text_padding: int,
    min_size: int,
    max_size: int,
    max_lines: int,
) -> tuple[
    ImageFont.FreeTypeFont | ImageFont.ImageFont,
    list[str],
    int,
    list[tuple[int, int, int, int]],
    int,
] | None:
    """Find the largest dialogue layout that fits the speech-bubble mask."""
    if mask.size == 0 or avail_w <= 0 or avail_h <= 0:
        return None

    hi = max(min_size, int(max_size))
    for size in range(hi, min_size - 1, -1):
        for width_ratio in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70):
            wrap_w = max(10, int(avail_w * width_ratio))
            font, lines, line_spacing = _fit_text_to_box(
                draw=draw,
                text=text,
                max_w=wrap_w,
                max_h=avail_h,
                font_path=font_path,
                style="dialogue",
                min_size=size,
                max_size=size,
            )
            if not lines or len(lines) > max_lines:
                continue
            if getattr(font, "size", size) < size:
                continue

            stroke_width = _stroke_width_for_font(font)
            metrics: list[tuple[int, int, int, int]] = []
            for line in lines:
                left, top, right, bottom = draw.textbbox(
                    (0, 0),
                    line,
                    font=font,
                    anchor="lt",
                    stroke_width=stroke_width,
                )
                metrics.append(
                    (
                        max(0, int(right - left)),
                        max(0, int(bottom - top)),
                        int(left),
                        int(top),
                    )
                )

            total_h = sum(lh for _, lh, _, _ in metrics) + (
                len(metrics) - 1
            ) * line_spacing
            if total_h > avail_h:
                continue

            slack = max(0, int(avail_h - total_h))
            centered = int(text_padding + slack // 2)
            candidates = _candidate_mask_start_ys(centered, text_padding, slack)
            for local_start_y in candidates:
                if _layout_fits_bubble_mask(
                    mask=mask,
                    start_y=local_start_y,
                    line_metrics=metrics,
                    line_spacing=line_spacing,
                    margin=3,
                ):
                    return font, lines, line_spacing, metrics, local_start_y

    return None


def _fit_shortened_dialogue_to_bubble_mask(
    *,
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str | None,
    avail_w: int,
    avail_h: int,
    mask: NDArray,
    text_padding: int,
    min_size: int,
    max_size: int,
    max_lines: int,
) -> tuple[
    ImageFont.FreeTypeFont | ImageFont.ImageFont,
    list[str],
    int,
    list[tuple[int, int, int, int]],
    int,
    str,
] | None:
    """Find a mask-safe dialogue layout, shortening only at word boundaries."""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return None

    words = clean.split()
    candidates: list[str] = [clean]
    seen = {clean}
    for max_words in range(min(len(words) - 1, 12), 1, -1):
        candidate = _compress_dialogue_for_tiny_box(clean, max_words=max_words)
        if candidate and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)
    for max_words in range(min(len(words) - 1, 10), 1, -1):
        candidate = _truncate_dialogue_at_word_boundary(clean, max_words=max_words)
        if candidate and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)
    for candidate in _narrow_dialogue_rescue_candidates(clean):
        if candidate and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)

    for candidate in candidates:
        layout = _fit_dialogue_to_bubble_mask(
            draw=draw,
            text=candidate,
            font_path=font_path,
            avail_w=avail_w,
            avail_h=avail_h,
            mask=mask,
            text_padding=text_padding,
            min_size=min_size,
            max_size=max_size,
            max_lines=max_lines,
        )
        if layout is None:
            continue
        font, lines, line_spacing, metrics, local_start_y = layout
        return font, lines, line_spacing, metrics, local_start_y, candidate

    return None


def _fit_shortened_dialogue_to_box(
    *,
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str | None,
    avail_w: int,
    avail_h: int,
    min_size: int,
    max_size: int,
    max_lines: int,
) -> tuple[
    ImageFont.FreeTypeFont | ImageFont.ImageFont,
    list[str],
    int,
    list[tuple[int, int, int, int]],
    str,
] | None:
    """Find a shortened dialogue layout that genuinely fits a rectangular box."""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return None

    words = clean.split()
    candidates: list[str] = [clean]
    seen = {clean}
    for max_words in range(min(len(words) - 1, 12), 1, -1):
        candidate = _compress_dialogue_for_tiny_box(clean, max_words=max_words)
        if candidate and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)
    for max_words in range(min(len(words) - 1, 10), 1, -1):
        candidate = _truncate_dialogue_at_word_boundary(clean, max_words=max_words)
        if candidate and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)
    for candidate in _narrow_dialogue_rescue_candidates(clean):
        if candidate and candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)

    for candidate in candidates:
        font, lines, line_spacing = _fit_text_to_box(
            draw=draw,
            text=candidate,
            max_w=avail_w,
            max_h=avail_h,
            font_path=font_path,
            style="dialogue",
            min_size=min_size,
            max_size=max(min_size, max_size),
        )
        if not lines or len(lines) > max_lines:
            continue
        if getattr(font, "size", 0) < min_size:
            continue
        stroke_width = _stroke_width_for_font(font)
        metrics = _line_metrics(
            draw=draw,
            lines=lines,
            font=font,
            stroke_width=stroke_width,
        )
        if _layout_fits_rect(
            line_metrics=metrics,
            line_spacing=line_spacing,
            avail_w=avail_w,
            avail_h=avail_h,
        ):
            return font, lines, line_spacing, metrics, candidate

    return None


def _truncate_dialogue_at_word_boundary(text: str, max_words: int) -> str:
    """Shorten dialogue for tiny masks without breaking or hyphenating words."""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    if not clean:
        return clean
    words = clean.split()
    if len(words) <= max_words:
        return clean
    trimmed = " ".join(words[:max_words]).rstrip(".,;:!?")
    return f"{trimmed}..."


def _candidate_mask_start_ys(centered: int, padding: int, slack: int) -> list[int]:
    """Return centered-first vertical starts within the available text slack."""
    low = int(padding)
    high = int(padding + max(0, slack))
    # Prefer a touch above geometric center: jagged balloon tips are usually
    # deeper at the bottom, so a slight upward bias reduces spill into spikes.
    preferred = int(np.clip(centered - min(8, max(0, slack // 5)), low, high))
    centered = int(np.clip(centered, low, high))
    values = [preferred]
    if centered not in values:
        values.append(centered)
    for delta in (4, -4, 8, -8, 12, -12, 18, -18, 24, -24):
        if abs(delta) > slack + 1:
            continue
        cand = int(np.clip(preferred + delta, low, high))
        if cand not in values:
            values.append(cand)
    for cand in (low, high):
        if cand not in values:
            values.append(cand)
    return values


def _layout_fits_bubble_mask(
    mask: NDArray,
    start_y: int,
    line_metrics: list[tuple[int, int, int, int]],
    line_spacing: int,
    margin: int = 2,
) -> bool:
    """Return True if every line's width fits within the bubble mask band."""
    if mask.size == 0:
        return True

    h, _ = mask.shape[:2]
    current_y = int(start_y)
    for line_w, line_h, _, _ in line_metrics:
        if current_y < 0 or current_y + line_h > h:
            return False
        span = _mask_band_span(mask=mask, y=current_y, line_h=line_h, line_w=line_w)
        if span is None:
            return False
        _, _, avail = span
        if avail < (line_w + margin):
            return False
        current_y += int(line_h + line_spacing)

    return True


def _layout_fits_rect(
    *,
    line_metrics: list[tuple[int, int, int, int]],
    line_spacing: int,
    avail_w: int,
    avail_h: int,
) -> bool:
    """Return True when every rendered line fits within a rectangular text area."""
    if not line_metrics:
        return False
    max_w = max(line_w for line_w, _, _, _ in line_metrics)
    total_h = sum(line_h for _, line_h, _, _ in line_metrics)
    total_h += max(0, len(line_metrics) - 1) * line_spacing
    return max_w <= avail_w + 1 and total_h <= avail_h


def _cap_span_around_center(
    start: int,
    end: int,
    max_len: int,
    lower: int,
    upper: int,
) -> tuple[int, int]:
    """Cap a 1D span around its center while staying inside bounds."""
    span = int(end - start)
    if span <= max_len:
        return start, end
    center = (start + end) * 0.5
    half = max_len * 0.5
    new_start = int(round(center - half))
    new_end = int(round(center + half))
    if new_start < lower:
        new_end += lower - new_start
        new_start = lower
    if new_end > upper:
        new_start -= new_end - upper
        new_end = upper
    new_start = max(lower, new_start)
    new_end = min(upper, new_end)
    if new_end <= new_start:
        return start, end
    return new_start, new_end


def _is_ellipsis_like(text: str) -> bool:
    """Return True when text is only ellipsis-like punctuation."""
    compact = text.replace(" ", "").strip()
    if not compact:
        return False
    return all(ch in ".…·･・" for ch in compact)


def _split_long_token_to_fit(
    *,
    draw: ImageDraw.ImageDraw,
    token: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    stroke_width: int = 0,
) -> list[str]:
    """
    Split a single token into multiple pieces so each piece fits max_width.

    This is a last-resort safeguard for extremely long words or hyphenation
    parts that still don't fit, to avoid rendering outside the bubble.
    """
    if not token:
        return [token]

    left, _, right, _ = draw.textbbox(
        (0, 0),
        token,
        font=font,
        anchor="lt",
        stroke_width=stroke_width,
    )
    if (right - left) <= max_width:
        return [token]

    # If the token already ends with a hyphen (e.g. from hyphenation),
    # drop it here — this fallback prefers breaking without inserting
    # additional hyphens.
    core = token[:-1] if token.endswith("-") and len(token) > 1 else token

    # Keep trailing punctuation on the last piece when possible.
    suffix = ""
    while core and core[-1] in ".,;:!?)]}\"":
        suffix = core[-1] + suffix
        core = core[:-1]

    pieces: list[str] = []
    current = ""
    for idx, ch in enumerate(core):
        candidate = current + ch
        t_left, _, t_right, _ = draw.textbbox(
            (0, 0),
            candidate,
            font=font,
            anchor="lt",
            stroke_width=stroke_width,
        )
        if (t_right - t_left) <= max_width or not current:
            current = candidate
            continue

        pieces.append(current)
        current = ch

    if current:
        pieces.append(current + suffix)
    elif suffix:
        if pieces:
            pieces[-1] = pieces[-1].rstrip("-") + suffix
        else:
            pieces.append(suffix)

    return pieces if pieces else [token]


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
    allow_char_wrap: bool = True,
    allow_hyphenation: bool = True,
    stroke_width: int = 0,
) -> list[str]:
    """Wrap text to fit within max_width pixels.

    Uses word-boundary wrapping only. Words are never split unless
    allow_hyphenation is True (syllable-aware splits) or allow_char_wrap
    is True (last-resort character splits).

    When both are False and a word exceeds max_width, returns [] to signal
    the caller that this font size is too large.
    """
    paragraphs = [p.strip() for p in text.replace("\r", "\n").split("\n") if p.strip()]
    if not paragraphs:
        return []

    def _measure(txt: str) -> int:
        bbox = draw.textbbox((0, 0), txt, font=font, anchor="lt", stroke_width=stroke_width)
        return max(0, int(bbox[2] - bbox[0]))

    wrapped: list[str] = []
    for paragraph in paragraphs:
        words = paragraph.split()
        if not words:
            continue

        # Check if any single word exceeds max_width
        if not allow_char_wrap and not allow_hyphenation:
            for word in words:
                if _measure(word) > max_width:
                    return []  # Signal: font too large, shrink it

        # Greedy word-boundary wrapping
        lines: list[str] = []
        current_line = words[0]
        for word in words[1:]:
            test_line = current_line + " " + word
            if _measure(test_line) <= max_width:
                current_line = test_line
            else:
                lines.append(current_line)
                current_line = word
        lines.append(current_line)

        # Post-process lines that still exceed max_width
        for line in lines:
            if _measure(line) <= max_width:
                wrapped.append(line)
                continue

            if not allow_char_wrap and not allow_hyphenation:
                # Should not happen (checked above), but safety net
                return []

            # Line exceeds width — split individual words if needed
            line_words = line.split()
            sub_lines: list[str] = []
            for lw in line_words:
                lw_width = _measure(lw)
                if lw_width <= max_width:
                    if sub_lines:
                        test = sub_lines[-1] + " " + lw
                        if _measure(test) <= max_width:
                            sub_lines[-1] = test
                        else:
                            sub_lines.append(lw)
                    else:
                        sub_lines.append(lw)
                else:
                    # Word too wide — try hyphenation first
                    tokens: list[str]
                    if allow_hyphenation:
                        parts = _hyphenate_word(lw)
                        if len(parts) > 1:
                            tokens = [
                                part + "-" if pi < len(parts) - 1 else part
                                for pi, part in enumerate(parts)
                            ]
                        else:
                            tokens = [lw]
                    else:
                        tokens = [lw]

                    # Hard char splits as absolute last resort
                    safe_tokens: list[str] = []
                    for token in tokens:
                        if _measure(token) <= max_width:
                            safe_tokens.append(token)
                        elif allow_char_wrap:
                            safe_tokens.extend(
                                _split_long_token_to_fit(
                                    draw=draw,
                                    token=token,
                                    font=font,
                                    max_width=max_width,
                                    stroke_width=stroke_width,
                                )
                            )
                        else:
                            return []  # Can't fit without char splitting

                    for ti, token in enumerate(safe_tokens):
                        if not sub_lines:
                            sub_lines.append(token)
                            continue
                        sep = " " if ti == 0 else ""
                        test = sub_lines[-1] + sep + token
                        if _measure(test) <= max_width:
                            sub_lines[-1] = test
                        else:
                            sub_lines.append(token)
            wrapped.extend(sub_lines if sub_lines else [line])

    return wrapped


def _hyphenate_word(word: str) -> list[str]:
    """Split a word at natural English syllable boundaries.

    Returns a list of parts. If no good split is found, returns [word].
    Uses common English suffix patterns for break points.
    """
    clean = word.rstrip(".,;:!?-_'\"")
    suffix = word[len(clean):]
    if len(clean) < 8:
        return [word]

    # Common English break patterns (ordered by preference — try longest
    # suffix first so we get the most balanced split).
    patterns = [
        "tion", "sion", "ment", "ness", "able", "ible",
        "ful", "less", "ous", "ive", "ing", "ting",
        "ally", "ely", "ily", "ly",
        "er", "ed", "en", "est", "ize", "ise",
        "ated", "ious", "eous", "tial", "cial",
    ]

    low = clean.lower()
    best_split = -1
    for pat in patterns:
        idx = low.rfind(pat)
        if idx > 1 and idx + len(pat) >= len(clean) - 1:
            if idx > best_split:
                best_split = idx

    if best_split > 1 and best_split < len(clean) - 1:
        return [clean[:best_split], clean[best_split:] + suffix]

    # Fallback: split at roughly the middle between consonant/vowel boundary
    vowels = set("aeiouAEIOU")
    mid = len(clean) // 2
    # Search outward from the middle for a consonant→vowel transition
    for offset in range(0, len(clean) // 2):
        for pos in (mid + offset, mid - offset):
            if 2 <= pos < len(clean) - 1:
                if clean[pos - 1] not in vowels and clean[pos] in vowels:
                    return [clean[:pos], clean[pos:] + suffix]

    return [word]


# ---------------------------------------------------------------------------
# Balloon-shape rendering
# ---------------------------------------------------------------------------
#
# When the layout stage has segmented the balloon interior, text is fitted to
# that exact shape: every line gets the horizontal span the balloon actually
# has at its height (narrow near the top/bottom of an oval, wide in the
# middle), a margin keeps glyphs off the outline, and words are only ever
# broken at spaces.

_BUBBLE_MIN_FONT_RATIO = 0.0085  # readable floor, as a fraction of page height
_BUBBLE_RESCUE_FONT_RATIO = 0.0065  # last-resort floor before giving up
_BUBBLE_ABS_MIN_FONT = 12
_BUBBLE_ABS_RESCUE_MIN_FONT = 8
# How far (as a share of the balloon's width/height) the interior's centre may
# drift from the source glyphs before the text is centred on the glyphs.
_ANCHOR_DRIFT = 0.15


def bubble_min_font_size(page_h: int) -> int:
    """Smallest comfortable dialogue size for a page of this height."""
    return max(_BUBBLE_ABS_MIN_FONT, int(round(page_h * _BUBBLE_MIN_FONT_RATIO)))


def _row_spans(inner: NDArray, cx: int) -> tuple[NDArray, NDArray]:
    """Per row, the [left, right) extent of the interior run containing ``cx``.

    Rows where ``cx`` is outside the interior get an empty span.  Using the run
    through the centre (not the row's total width) keeps a line from
    straddling a gap in irregular/double balloons.
    """
    h, w = inner.shape[:2]
    left = np.full(h, cx, dtype=np.int32)
    right = np.full(h, cx, dtype=np.int32)
    cx = int(np.clip(cx, 0, w - 1))
    for y in range(h):
        row = inner[y]
        if not row[cx]:
            continue
        off_left = np.flatnonzero(~row[:cx][::-1])
        off_right = np.flatnonzero(~row[cx:])
        left[y] = cx - (int(off_left[0]) if off_left.size else cx)
        right[y] = cx + (int(off_right[0]) if off_right.size else w - cx)
    return left, right


def _pack_words_into_bands(
    words: list[str],
    word_widths: list[float],
    space_w: float,
    band_widths: list[float],
    join_after_hyphen: bool = False,
) -> list[str] | None:
    """Greedily fill lines whose maximum widths are ``band_widths``."""
    lines: list[str] = []
    i = 0
    for cap in band_widths:
        if i >= len(words):
            lines.append("")
            continue
        if word_widths[i] > cap:
            return None
        current = [words[i]]
        used = word_widths[i]
        i += 1
        while i < len(words):
            no_space = join_after_hyphen and current[-1].endswith("-")
            sep_w = 0.0 if no_space else space_w
            if used + sep_w + word_widths[i] > cap:
                break
            used += sep_w + word_widths[i]
            if no_space:
                current[-1] = current[-1] + words[i]
            else:
                current.append(words[i])
            i += 1
        lines.append(" ".join(current))
    if i < len(words):
        return None
    return lines


_HYPHEN_TOKEN_RE = re.compile(r"[^\s-]+-|[^\s-]+")


def _layout_in_shape(
    text: str,
    font: ImageFont.FreeTypeFont,
    stroke: int,
    left: NDArray,
    right: NDArray,
    cy: int,
    *,
    split_hyphens: bool = False,
) -> tuple[list[str], list[int], list[int], int] | None:
    """Fit ``text`` around row ``cy`` of a shape described by row spans.

    Returns (lines, line_center_xs, line_top_ys, line_height) or None.
    When ``split_hyphens`` is True, lines may also wrap after an existing
    hyphen in the text (e.g. "I-INOHARA" -> "I-" / "INOHARA"); no new hyphen
    is ever inserted.
    """
    words = _HYPHEN_TOKEN_RE.findall(text) if split_hyphens else text.split()
    if not words:
        return None
    word_widths = [font.getlength(w) + 2 * stroke for w in words]
    space_w = font.getlength(" ")
    ascent, descent = font.getmetrics()
    line_h = ascent + descent + 2 * stroke
    gap = max(1, int(round(font.size * 0.08)))
    pitch = line_h + gap
    rows = left.shape[0]
    max_lines = min(len(words), max(1, rows // max(1, pitch)))

    for n in range(1, max_lines + 1):
        total = n * line_h + (n - 1) * gap
        # Try the vertically centred placement first, then nudge it, which
        # helps balloons whose widest part is off-centre (tails, lobes, or
        # wavy vertical balloons whose middle pinches narrower than a bulge).
        shifts = [0, -pitch // 2, pitch // 2, -pitch, pitch]
        if rows > total + 2 * pitch:
            shifts.extend((-2 * pitch, 2 * pitch, -3 * pitch, 3 * pitch))
        for shift in shifts:
            top = int(round(cy - total / 2.0)) + shift
            if top < 0 or top + total > rows:
                continue
            caps: list[float] = []
            centers: list[int] = []
            tops: list[int] = []
            ok = True
            for i in range(n):
                y0 = top + i * pitch
                band_l = int(left[y0 : y0 + line_h].max())
                band_r = int(right[y0 : y0 + line_h].min())
                if band_r - band_l <= 0:
                    ok = False
                    break
                caps.append(float(band_r - band_l))
                centers.append((band_l + band_r) // 2)
                tops.append(y0)
            if not ok:
                continue
            lines = _pack_words_into_bands(
                words,
                word_widths,
                space_w,
                caps,
                join_after_hyphen=split_hyphens,
            )
            if lines is None or any(not ln for ln in lines):
                continue
            return lines, centers, tops, line_h
    return None


_LEADING_FLOURISH_RE = re.compile(r"^(?:\.{2,}|~)+\s*")
_TRAILING_FLOURISH_RE = re.compile(r"(?:\.{2,}|[!?]{2,}|~)+$")


def _without_flourish(text: str) -> str:
    """``text`` without tildes, leading ellipses, and trailing "..." or "!?" runs.

    A trailing "!?" run keeps one mark, "?" when it has one.
    """
    plain = " ".join(text.replace("~", " ").split())
    plain = _LEADING_FLOURISH_RE.sub("", plain).strip()
    match = _TRAILING_FLOURISH_RE.search(plain)
    if match is None:
        return plain
    run = match.group(0)
    mark = "?" if "?" in run else "!" if "!" in run else ""
    return (plain[: match.start()].rstrip() + mark).strip()


def _fit_text_in_bubble(
    text: str,
    bubble_x: int,
    bubble_y: int,
    bubble_mask: NDArray,
    page_h: int,
    *,
    max_font_size: int,
    avoid_mask: NDArray | None = None,
    font_path: str | None = None,
    text_center: tuple[int, int] | None = None,
    min_stroke: int = 1,
):
    """Font, stroke and line layout of ``text`` in a balloon, or None.

    Returns ``(clean_text, inside_mask, (font, stroke, layout))``; see
    `render_text_in_bubble` for the arguments.
    """
    font_file = font_path or _DIALOGUE_FONT_PATH or _DEFAULT_FONT_PATH
    clean = " ".join(_sanitize_for_font(text, font_file).split())
    if not clean or not font_file:
        return None

    inside = bubble_mask > 0
    if avoid_mask is not None and avoid_mask.shape == bubble_mask.shape:
        inside &= avoid_mask == 0
    if int(np.count_nonzero(inside)) < 64:
        return None

    # Pad with background so the crop edge counts as balloon boundary (the
    # mask is cropped tight to the balloon bbox).
    inside_u8 = np.pad(inside.astype(np.uint8), 1)
    dist = cv2.distanceTransform(inside_u8, cv2.DIST_L2, 5)[1:-1, 1:-1]
    bh, bw = inside.shape
    floor = bubble_min_font_size(page_h)
    rescue_floor = max(
        _BUBBLE_ABS_RESCUE_MIN_FONT, int(round(page_h * _BUBBLE_RESCUE_FONT_RATIO))
    )
    max_size = int(max(floor, min(max_font_size, page_h * 0.06)))

    # Use the balloon body's inscribed thickness (2 * max distance) so long
    # speech tails don't inflate the margin; rectangular narration boxes have
    # straight vertical borders and need a slimmer margin than curved ovals.
    body_span = min(bw, bh, max(8, int(round(2.0 * float(dist.max())))))
    fill_ratio = float(np.count_nonzero(inside)) / float(max(1, bw * bh))
    if fill_ratio >= 0.82:
        base_margin = float(np.clip(body_span * 0.04, 2.5, 10.0))
    else:
        base_margin = float(np.clip(body_span * 0.07, 3.0, 18.0))
    anchor: tuple[int, int] | None = None
    if text_center is not None:
        ax, ay = text_center[0] - bubble_x, text_center[1] - bubble_y
        if 0 <= ax < bw and 0 <= ay < bh and inside[ay, ax]:
            anchor = (int(ax), int(ay))

    def _attempt(
        text: str,
        margin: float,
        sizes: range,
        face: str | None = None,
        *,
        split_hyphens: bool = False,
    ):
        face = face or font_file
        inner = dist >= margin
        if int(np.count_nonzero(inner)) < 32:
            return None
        ys, xs = np.nonzero(inner)
        # Centre on the inner region's centroid; fall back to its most
        # interior point when the centroid falls outside (crescent shapes).
        cx, cy = int(round(xs.mean())), int(round(ys.mean()))
        if anchor is not None:
            ax, ay = anchor
            if abs(cx - ax) > _ANCHOR_DRIFT * bw or abs(cy - ay) > _ANCHOR_DRIFT * bh:
                # Nearest interior point to the glyphs' centre.
                k = int(np.argmin((xs - ax) ** 2 + (ys - ay) ** 2))
                cx, cy = int(xs[k]), int(ys[k])
        if not inner[cy, cx]:
            iy, ix = np.unravel_index(int(np.argmax(dist)), dist.shape)
            cx, cy = int(ix), int(iy)
        left, right = _row_spans(inner, cx)
        for size in sizes:
            font = ImageFont.truetype(face, size)
            stroke = max(min_stroke, size // 12)
            layout = _layout_in_shape(
                text, font, stroke, left, right, cy, split_hyphens=split_hyphens
            )
            if layout is not None:
                return font, stroke, layout
        return None

    def _layout_height(fitted_tuple) -> int:
        lines_f, _, _, lh_f = fitted_tuple[2]
        sz = int(getattr(fitted_tuple[0], "size", 0))
        gap_f = max(1, int(round(sz * 0.08)))
        return len(lines_f) * lh_f + max(0, len(lines_f) - 1) * gap_f

    def _search_comfortable(text: str, *, split_hyphens: bool = False):
        narrow_face = _NARROW_DIALOGUE_FONT_PATH
        # The condensed face lacks glyphs the default face has ("~"), so it
        # gets its own cleaned text: "NOWADAYS~" was drawn as "NOWADAYS□".
        narrow_text = (
            " ".join(_sanitize_for_font(text, narrow_face).split()) if narrow_face else text
        )

        def _fit_at_margin(margin: float):
            found = _attempt(
                text, margin, range(max_size, floor - 1, -1), split_hyphens=split_hyphens
            )
            if found is None:
                return None
            size = int(getattr(found[0], "size", 0))
            if narrow_face and narrow_face != font_file:
                n_lines = len(found[2][0])
                total_h = _layout_height(found)
                width_bound_short = (
                    n_lines <= 3
                    and total_h < bh * 0.42
                    and size <= max_size * 0.75
                    and size < floor * 2.2
                )
                if size < floor * _NARROW_FACE_SMALL_FACTOR or width_bound_short:
                    min_gain = (
                        max(size + 3, int(round(size * _NARROW_FACE_GAIN)))
                        if width_bound_short and size >= floor * _NARROW_FACE_SMALL_FACTOR
                        else int(size * _NARROW_FACE_GAIN)
                    )
                    if min_gain <= max_size:
                        wider = _attempt(
                            narrow_text,
                            margin,
                            range(max_size, min_gain - 1, -1),
                            narrow_face,
                            split_hyphens=split_hyphens,
                        )
                        if wider is not None:
                            return wider
            return found

        first = _fit_at_margin(base_margin)
        if first is not None:
            size = int(getattr(first[0], "size", 0))
            cramped = size < max_size and (
                size < floor * 1.6
                or (len(first[2][0]) <= 3 and _layout_height(first) < bh * 0.45)
            )
            if cramped:
                tighter = _fit_at_margin(max(2.0, base_margin * 0.5))
                if tighter is not None:
                    t_size = int(getattr(tighter[0], "size", 0))
                    if t_size >= max(size + 2, int(round(size * 1.12))):
                        return tighter
            return first

        for margin in (base_margin * 0.5, 1.0):
            found = _fit_at_margin(margin)
            if found is not None:
                return found
        if narrow_face and narrow_face != font_file:
            # Narrow balloons: a condensed lettering face keeps the text at a
            # readable size instead of shrinking the wide default face.
            for margin in (base_margin * 0.5, 1.0):
                found = _attempt(
                    narrow_text,
                    margin,
                    range(max_size, floor - 1, -1),
                    narrow_face,
                    split_hyphens=split_hyphens,
                )
                if found is not None:
                    return found
        return None

    def _search_rescue(text: str, *, split_hyphens: bool = False):
        narrow_face = _NARROW_DIALOGUE_FONT_PATH
        narrow_text = (
            " ".join(_sanitize_for_font(text, narrow_face).split()) if narrow_face else text
        )
        candidate = narrow_text if narrow_face else text
        # Ultra-narrow vertical balloons on high-res pages (~30-60 px wide,
        # e.g. kaki/83's はー… or narrow name balloons) cannot fit moans or
        # unbreakable proper names at the proportional rescue floor (12 px);
        # allow stepping down to the 8 px absolute floor for short 1-3 word
        # lines rather than leaving the Japanese untranslated.
        low = (
            _BUBBLE_ABS_RESCUE_MIN_FONT
            if bw < 3 * floor
            and (len(candidate.strip()) <= 12 or len(candidate.split()) <= 3)
            else rescue_floor
        )
        return _attempt(
            candidate,
            1.0,
            range(floor - 1, low - 1, -1),
            narrow_face or font_file,
            split_hyphens=split_hyphens,
        )

    found = _search_comfortable(clean)
    if found is None and "-" in clean:
        found = _search_comfortable(clean, split_hyphens=True)
    elif (
        found is not None
        and "-" in clean
        and bool(re.search(r"[A-Za-z]{2,}-[A-Za-z]{2,}", clean))
    ):
        split_found = _search_comfortable(clean, split_hyphens=True)
        if split_found is not None:
            cur_size = int(getattr(found[0], "size", 0))
            split_size = int(getattr(split_found[0], "size", 0))
            has_stutter_orphan = any(
                re.fullmatch(r"[A-Za-z]-", ln.strip()) for ln in split_found[2][0]
            )
            if not has_stutter_orphan and split_size >= max(
                cur_size + 3, int(round(cur_size * 1.2))
            ):
                found = split_found
    if found is not None:
        cur_size = int(getattr(found[0], "size", 0))
        if cur_size < floor * 1.4 and cur_size < max_size * 0.7:
            plain = _without_flourish(clean)
            if plain and plain != clean:
                plain_comf = _search_comfortable(plain)
                if plain_comf is None and "-" in plain:
                    plain_comf = _search_comfortable(plain, split_hyphens=True)
                if plain_comf is not None:
                    plain_size = int(getattr(plain_comf[0], "size", 0))
                    if plain_size >= max(cur_size + 3, int(round(cur_size * 1.2))):
                        return plain, inside, plain_comf
    if found is None:
        # Before shrinking below the readable floor (or giving up), try
        # dropping leading/trailing flourishes ("...AGAIN?" -> "AGAIN?",
        # "EVENING~" -> "EVENING") so narrow balloons stay as large as possible.
        plain = _without_flourish(clean)
        if plain and plain != clean:
            plain_comf = _search_comfortable(plain)
            if plain_comf is None and "-" in plain:
                plain_comf = _search_comfortable(plain, split_hyphens=True)
            if plain_comf is not None:
                return plain, inside, plain_comf
        found = _search_rescue(clean)
        if found is None and "-" in clean:
            found = _search_rescue(clean, split_hyphens=True)
        if plain and plain != clean:
            plain_rescue = _search_rescue(plain)
            if plain_rescue is None and "-" in plain:
                plain_rescue = _search_rescue(plain, split_hyphens=True)
            if plain_rescue is not None:
                clean_size = int(getattr(found[0], "size", 0)) if found is not None else 0
                plain_size = int(getattr(plain_rescue[0], "size", 0))
                if found is None or plain_size >= clean_size + 2:
                    return plain, inside, plain_rescue
    if found is None:
        return None
    return clean, inside, found


def bubble_letter_budget(
    bubble_mask: NDArray,
    page_h: int,
    avoid_mask: NDArray | None = None,
) -> tuple[int, int]:
    """Letters that fit a balloon at the readable minimum size.

    Returns ``(per_line, total)``: the most characters one line can hold and
    the sum over all lines stacked in the balloon.  Measured in the condensed
    face with the smallest margin `_fit_text_in_bubble` tries, so a rewrite
    within these limits can fit where the default face would not.
    """
    inside = bubble_mask > 0
    if avoid_mask is not None and avoid_mask.shape == bubble_mask.shape:
        inside &= avoid_mask == 0
    face = _NARROW_DIALOGUE_FONT_PATH or _DIALOGUE_FONT_PATH or _DEFAULT_FONT_PATH
    if not face or int(np.count_nonzero(inside)) < 64:
        return 0, 0
    inside_u8 = np.pad(inside.astype(np.uint8), 1)
    dist = cv2.distanceTransform(inside_u8, cv2.DIST_L2, 5)[1:-1, 1:-1]
    bh, bw = inside.shape
    inner = dist >= float(np.clip(min(bw, bh) * 0.07, 3, 18)) * 0.5
    if not inner.any():
        return 0, 0
    ys, xs = np.nonzero(inner)
    left, right = _row_spans(inner, int(round(xs.mean())))
    size = bubble_min_font_size(page_h)
    font = ImageFont.truetype(face, size)
    stroke = max(1, size // 12)
    letter_w = font.getlength(string.ascii_uppercase) / 26
    ascent, descent = font.getmetrics()
    line_h = ascent + descent + 2 * stroke
    pitch = line_h + max(1, int(round(size * 0.08)))
    widths = (right - left).astype(np.int64)
    per_line = 0
    total = 0
    for top in range(int(ys.min()), int(ys.max()) - line_h + 2, pitch):
        band = int(widths[top : top + line_h].min()) - 2 * stroke
        letters = max(0, int(band // letter_w))
        per_line = max(per_line, letters)
        total += letters
    return per_line, total


def bubble_text_size(
    text: str,
    bubble_x: int,
    bubble_y: int,
    bubble_mask: NDArray,
    page_h: int,
    **kwargs,
) -> int:
    """Font size `render_text_in_bubble` would use for ``text`` (0 if it does not fit)."""
    fitted = _fit_text_in_bubble(text, bubble_x, bubble_y, bubble_mask, page_h, **kwargs)
    if fitted is None:
        return 0
    return int(getattr(fitted[2][0], "size", 0))


# The condensed face replaces the default one when the default size is within
# this factor of the readable minimum and the condensed face is this much
# bigger.  Text of a comfortable size keeps the default face.
_NARROW_FACE_SMALL_FACTOR = 1.4
_NARROW_FACE_GAIN = 1.15


def render_text_in_bubble(
    image: NDArray,
    text: str,
    bubble_x: int,
    bubble_y: int,
    bubble_mask: NDArray,
    *,
    max_font_size: int,
    text_color: tuple[int, int, int] | None = None,
    avoid_mask: NDArray | None = None,
    font_path: str | None = None,
    text_center: tuple[int, int] | None = None,
    page_height: int | None = None,
    min_stroke: int = 1,
    bg_image: NDArray | None = None,
    luma_mask: NDArray | None = None,
) -> tuple[NDArray, bool]:
    """Render ``text`` inside a segmented balloon interior.

    Args:
        image: Page image (BGR), already inpainted.
        text: Translated text.
        bubble_x, bubble_y: Page position of ``bubble_mask``.
        bubble_mask: uint8 balloon interior (non-zero = inside).
        max_font_size: Upper bound for the font size (from source glyph size).
        text_color: Detected chromatic text colour (RGB) or None.
        avoid_mask: Optional uint8 mask, same shape as ``bubble_mask``, of
            pixels that must stay free (e.g. a neighbouring balloon).
        font_path: Font override; defaults to the dialogue font.
        text_center: Page position of the source glyphs' centre. When the
            interior's centre is far from it (the fill leaked out of the
            balloon, for example into outlined SFX), the text is centred on
            the glyphs instead, which always sit in the real balloon.
        page_height: Height of the page the sizes are relative to, when
            ``image`` is only a crop of it.

    Returns:
        (image, rendered) - the input image unchanged when nothing fits.
    """
    page_h, page_w = image.shape[:2]
    fitted = _fit_text_in_bubble(
        text,
        bubble_x,
        bubble_y,
        bubble_mask,
        page_height or page_h,
        max_font_size=max_font_size,
        avoid_mask=avoid_mask,
        font_path=font_path,
        text_center=text_center,
        min_stroke=min_stroke,
    )
    if fitted is None:
        return image, False
    clean, inside, found = fitted
    bh, bw = inside.shape
    font, stroke, (lines, centers, tops, _line_h) = found

    # Colour: black text on light paper / white on dark paper, unless the
    # source lettering was clearly coloured and still contrasts.
    luma_source = bg_image if bg_image is not None else image
    crop = luma_source[bubble_y : bubble_y + bh, bubble_x : bubble_x + bw]
    sample_mask = inside
    if luma_mask is not None and luma_mask.shape == inside.shape:
        restricted = (luma_mask > 0) & inside
        if np.any(restricted):
            sample_mask = restricted
    paper = (
        crop[sample_mask]
        if crop.shape[:2] == sample_mask.shape
        else crop.reshape(-1, 3)
    )
    paper_luma = float(np.mean(cv2.cvtColor(paper.reshape(-1, 1, 3), cv2.COLOR_BGR2GRAY)))
    fill = (0, 0, 0) if paper_luma > 140 else (255, 255, 255)
    if text_color is not None:
        tr, tg, tb = (int(v) for v in text_color)
        luma = 0.299 * tr + 0.587 * tg + 0.114 * tb
        if paper_luma > 140:
            if paper_luma - luma >= 150:
                fill = (tr, tg, tb)
            elif max(tr, tg, tb) - min(tr, tg, tb) >= 25 and luma > 1.0:
                # Pale pastel ink (e.g. light blue on a bright translucent
                # balloon in futari/59) washes out on light paper, especially
                # at small font sizes; keep the hue while darkening enough to
                # read crisply.
                target = max(35.0, min(65.0, paper_luma - 150.0))
                scale = target / luma
                fill = (
                    int(np.clip(round(tr * scale), 0, 255)),
                    int(np.clip(round(tg * scale), 0, 255)),
                    int(np.clip(round(tb * scale), 0, 255)),
                )
        elif luma - paper_luma >= 90:
            fill = (tr, tg, tb)
    outline = _outline_color_for_text(fill)

    x1 = max(0, bubble_x)
    y1 = max(0, bubble_y)
    x2 = min(page_w, bubble_x + bw)
    y2 = min(page_h, bubble_y + bh)
    if x2 <= x1 or y2 <= y1:
        return image, False

    result = image.copy()
    pil = Image.fromarray(cv2.cvtColor(result[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    ox, oy = bubble_x - x1, bubble_y - y1
    ascent, _ = font.getmetrics()
    for line, cx_line, top in zip(lines, centers, tops):
        draw.text(
            (ox + cx_line, oy + top + stroke + ascent),
            line,
            font=font,
            anchor="ms",
            fill=fill,
            stroke_width=stroke,
            stroke_fill=outline,
        )
    result[y1:y2, x1:x2] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    logger.debug(
        "Bubble render: size=%d lines=%d box=(%d,%d,%d,%d) text='%s'",
        getattr(font, "size", 0),
        len(lines),
        bubble_x,
        bubble_y,
        bw,
        bh,
        clean[:60],
    )
    return result, True

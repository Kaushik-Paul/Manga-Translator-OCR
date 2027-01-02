"""
Bubble-aware grouping of detected text into translation units.

The detector gives us a pixel text mask and (optionally) YOLO text blocks.
Neither is a reliable unit on its own: morphology on the mask both merges
neighbouring balloons and splits one balloon's columns apart, while the block
head occasionally boxes two touching balloons together or misses a balloon.

This module resolves units with the strongest signal available on the page:
the balloon itself.  For every candidate block we flood-fill the paper surface
around its glyphs, bounded by image edges (balloon outlines).  Text that shares
one plausible balloon becomes one unit; a block whose glyphs sit in two
balloons is split.  Text that does not sit in a balloon keeps its block
grouping (free text / narration on art), and glyphs that belong to neither
are returned as a residual mask for the legacy SFX/free-text path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging

import cv2
import numpy as np
from numpy.typing import NDArray

from .detector import DetectedBlock, extract_regions_from_mask

logger = logging.getLogger(__name__)


@dataclass
class BubbleMask:
    """Interior of a speech balloon in page coordinates (uint8 0/255 local mask)."""

    x: int
    y: int
    mask: NDArray
    # Pieces of a balloon that a line of the art cut in two (bool masks in
    # this mask's frame). Each piece can sit on its own surface (a shirt, the
    # skin under it), so each is erased with its own paper colour.
    parts: list[NDArray] = field(default_factory=list)
    # True when a detected balloon box confirms this is a real speech balloon
    # rather than a flood-filled white panel background or wall holding SFX.
    confirmed: bool = True
    # Original flood-fill index when this balloon was split from a multi-lobe
    # or touching-balloon fill in `_apply_bubble_boxes`, so downstream merges
    # never glue the split lobes back into one.
    split_from: int | None = None

    @property
    def w(self) -> int:
        return int(self.mask.shape[1])

    @property
    def h(self) -> int:
        return int(self.mask.shape[0])

    @property
    def area(self) -> int:
        return int(cv2.countNonZero(self.mask))


@dataclass
class TextGroup:
    """One translation unit: all glyphs of one balloon (or one free-text block)."""

    x1: int
    y1: int
    x2: int
    y2: int
    text_mask: NDArray  # uint8 0/255, local to (x1, y1, x2, y2)
    bubble: BubbleMask | None
    component_ids: list[int] = field(default_factory=list)

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1


@dataclass
class _Fill:
    x: int
    y: int
    mask: NDArray  # bool, local
    valid: bool
    split_from: int | None = None

    @property
    def area(self) -> int:
        return int(np.count_nonzero(self.mask))


def _odd(value: int) -> int:
    return value if value % 2 == 1 else value + 1


def _fill_holes(mask: NDArray) -> NDArray:
    """Fill interior holes of a binary mask (uint8 0/255)."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _regularize_balloon_shape(
    filled: NDArray, roi: NDArray | None = None
) -> NDArray:
    """Recover a balloon interior from a ragged fill (returns bool mask).

    Translucent balloons let the artwork show through, so the flood fill stops
    at background texture and leaves a ragged, partial interior.  Balloons are
    (nearly) convex, so when the fill is clearly ragged its convex hull is a
    much better estimate of the interior.  Solid fills keep their exact shape
    so spiky/irregular balloons or opaque balloons with concave speech tails
    are not bridged across their own ink outlines.
    """
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return filled > 0
    largest = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= 0:
        return filled > 0
    solidity = float(cv2.countNonZero(filled)) / hull_area
    if solidity >= 0.85 or solidity < 0.45:
        return filled > 0
    hull_mask = np.zeros_like(filled)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)
    if roi is not None and roi.shape[:2] == filled.shape[:2]:
        defect = (hull_mask > 0) & (filled == 0)
        if np.any(defect):
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            fg = gray[filled > 0]
            if (
                fg.size >= 32
                and float(np.median(fg)) >= 220.0
                and float(np.percentile(fg, 25)) >= 200.0
            ):
                seam = (filled > 0) & (
                    cv2.dilate(
                        defect.astype(np.uint8) * 255, np.ones((3, 3), np.uint8)
                    )
                    > 0
                )
                dark_near = cv2.erode(gray, np.ones((7, 7), np.uint8)) <= 120
                if (
                    int(np.count_nonzero(seam)) >= 12
                    and float(np.mean(dark_near[seam])) >= 0.45
                ):
                    return filled > 0
    return hull_mask > 0


def _bbox_of(stats: NDArray, ids: list[int]) -> tuple[int, int, int, int]:
    xs1 = stats[ids, cv2.CC_STAT_LEFT]
    ys1 = stats[ids, cv2.CC_STAT_TOP]
    xs2 = xs1 + stats[ids, cv2.CC_STAT_WIDTH]
    ys2 = ys1 + stats[ids, cv2.CC_STAT_HEIGHT]
    return int(xs1.min()), int(ys1.min()), int(xs2.max()), int(ys2.max())


def _flood_fills_for_components(
    image: NDArray,
    gray_edges_cache: dict,
    labels: NDArray,
    stats: NDArray,
    text_binary: NDArray,
    comp_ids: list[int],
    require_paper: bool = False,
) -> tuple[list[_Fill], dict[int, int]]:
    """Flood-fill the paper surface around a set of glyph components.

    Returns the fills and a mapping component id -> fill index.  Components
    whose fill is not a plausible balloon are still mapped (to an invalid
    fill) so callers can tell "not in a balloon" apart from "not processed".
    """
    page_h, page_w = labels.shape
    bx1, by1, bx2, by2 = _bbox_of(stats, comp_ids)
    bw, bh = bx2 - bx1, by2 - by1
    pad = int(max(bw, bh) * 1.25) + 16
    rx1, ry1 = max(0, bx1 - pad), max(0, by1 - pad)
    rx2, ry2 = min(page_w, bx2 + pad), min(page_h, by2 + pad)

    roi = image[ry1:ry2, rx1:rx2]
    text_roi = text_binary[ry1:ry2, rx1:rx2]
    labels_roi = labels[ry1:ry2, rx1:rx2]

    # Glyph pixels (all text, not just this set) are treated as paper so the
    # fill can pass through every column of the balloon.
    text_d = cv2.dilate(text_roi, np.ones((5, 5), np.uint8))
    own = np.isin(labels_roi, comp_ids)
    own_d = cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ring = cv2.dilate(own.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    ring &= text_d == 0
    if int(np.count_nonzero(ring)) < 12:
        return [], {}
    paper = _dominant_color(roi[ring].reshape(-1, 3))
    # Balloons are white (or, rarely, black) and unsaturated.  Lettering on
    # skin, clothes or coloured backgrounds is SFX/free text even when the
    # surrounding surface happens to be flat and outlined.  Mask-only
    # candidates (mostly SFX) must additionally sit on a bright surface.
    paper_px = paper.reshape(1, 1, 3)
    paper_gray = int(cv2.cvtColor(paper_px, cv2.COLOR_BGR2GRAY)[0, 0])
    paper_sat = int(cv2.cvtColor(paper_px, cv2.COLOR_BGR2HSV)[0, 0, 1])
    is_light = paper_gray >= (200 if require_paper else 190)
    is_dark = paper_gray <= 60 and not require_paper
    if paper_sat > 50 or not (is_light or is_dark):
        return [], {}

    fill_img = roi.copy()
    fill_img[text_d > 0] = paper
    fill_img = cv2.medianBlur(fill_img, 3)

    cache_key = (rx1, ry1, rx2, ry2)
    edges = gray_edges_cache.get(cache_key)
    if edges is None:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 90)
        gray_edges_cache[cache_key] = edges
    barrier = _strip_glyph_edges(edges, text_roi)
    barrier = cv2.dilate(barrier, np.ones((2, 2), np.uint8))

    roi_h, roi_w = roi.shape[:2]
    # Sides of the ROI that are page borders may legitimately be touched by a
    # balloon cut off at the page edge; any other side means the fill leaked.
    open_sides = (rx1 > 0, ry1 > 0, rx2 < page_w, ry2 < page_h)

    base_mask = np.zeros((roi_h + 2, roi_w + 2), np.uint8)
    base_mask[1:-1, 1:-1] = (barrier > 0).astype(np.uint8)

    fills: list[_Fill] = []
    fill_label = np.full((roi_h, roi_w), -1, dtype=np.int32)
    comp_to_fill: dict[int, int] = {}
    tol = (20, 20, 20)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)

    order = sorted(comp_ids, key=lambda c: -int(stats[c, cv2.CC_STAT_AREA]))
    for cid in order:
        ys, xs = np.nonzero(labels_roi == cid)
        if ys.size == 0:
            continue
        existing = fill_label[ys, xs]
        hit = existing[existing >= 0]
        if hit.size:
            comp_to_fill[cid] = int(np.bincount(hit).argmax())
            continue
        flood_mask = base_mask.copy()
        k = ys.size // 2
        sy, sx = int(ys[k]), int(xs[k])
        if not base_mask[sy + 1, sx + 1]:
            cv2.floodFill(fill_img, flood_mask, (sx, sy), 0, tol, tol, flags)
        region = flood_mask[1:-1, 1:-1] == 255
        if not region.any():
            continue

        touches = (
            (open_sides[0] and region[:, 0].any())
            or (open_sides[1] and region[0, :].any())
            or (open_sides[2] and region[:, -1].any())
            or (open_sides[3] and region[-1, :].any())
        )
        filled_u8 = _fill_holes(region.astype(np.uint8) * 255)
        filled = filled_u8 > 0
        # A balloon's only holes are its glyphs.  A flat art surface (wall,
        # skin, pillow) usually encloses other objects - even other balloons.
        holes = filled & ~region & (text_d == 0)
        if int(np.count_nonzero(holes)) > 0.15 * max(1, int(np.count_nonzero(filled))):
            touches = True
        if not touches:
            filled = _regularize_balloon_shape(filled_u8, roi)
        idx = len(fills)
        fill_label[filled & (fill_label < 0)] = idx
        comp_to_fill[cid] = idx
        fills.append(_Fill(x=rx1, y=ry1, mask=filled, valid=not touches))

    # Plausibility: a balloon must surround its glyphs with clearly more paper
    # than the glyph footprint itself (otherwise the "fill" is just the
    # paper-coloured glyph area on top of artwork).
    roi_sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    for idx, fill in enumerate(fills):
        if not fill.valid:
            continue
        # Balloon paper is unsaturated across its whole interior; skin,
        # clothes and coloured backgrounds are not (measured on the surface
        # itself, so one lucky sample cannot pass a whole region).  An
        # ultra-flat bright pastel balloon (e.g. kaki/83's sky-blue はー…
        # oval) is allowed through for model blocks; _demote_unboxed_art_fills
        # still requires a closed dark outline to keep it.
        surface = fill.mask & ~own_d
        if np.count_nonzero(surface) >= 16:
            sat = roi_sat[surface]
            sat_med = float(np.median(sat))
            sat_p90 = float(np.percentile(sat, 90))
            if sat_med > 30 or sat_p90 > 40:
                surf_gray = roi_gray[surface]
                fys, fxs = np.nonzero(fill.mask)
                fbox_area = max(
                    1,
                    (int(fxs.max()) - int(fxs.min()) + 1)
                    * (int(fys.max()) - int(fys.min()) + 1),
                )
                is_flat_pastel = (
                    not require_paper
                    and sat_med <= 50
                    and sat_p90 <= 65
                    and float(np.median(surf_gray)) >= 220.0
                    and float(np.percentile(surf_gray, 10)) >= 200.0
                    and float(np.percentile(surf_gray, 90) - np.percentile(surf_gray, 10))
                    <= 20.0
                    and float(fill.area) / fbox_area >= 0.65
                )
                if not is_flat_pastel:
                    fill.valid = False
                    continue
        members = [c for c, f in comp_to_fill.items() if f == idx]
        if not members:
            fill.valid = False
            continue
        mx1, my1, mx2, my2 = _bbox_of(stats, members)
        lx1, ly1, lx2, ly2 = mx1 - rx1, my1 - ry1, mx2 - rx1, my2 - ry1
        text_box_area = max(1, (lx2 - lx1) * (ly2 - ly1))
        covered = float(np.count_nonzero(fill.mask[ly1:ly2, lx1:lx2])) / text_box_area
        glyph_footprint = int(np.count_nonzero(own_d & fill.mask))
        fill_area = fill.area
        # Tight multi-column balloons (e.g. almarosso/30's squiggly
        # あれ…はいる…は…) trim the four rectangular corners of text_box_area, so
        # fill_area can sit around 1.00-1.07x text_box_area while still holding
        # far more paper than glyphs (>= 1.5x glyph_footprint).
        min_box_factor = (
            0.95
            if covered >= 0.80 and fill_area >= glyph_footprint * 1.5
            else 1.08
        )
        if covered < 0.7 or fill_area < max(
            text_box_area * min_box_factor, glyph_footprint * 1.25
        ):
            fill.valid = False
        elif fill_area > text_box_area * (10 if require_paper else 14) or (
            fill_area > page_h * page_w * 0.08
        ):
            # Lettering on a large plain surface (wall, sky, bed sheet, title
            # page background) is free text/SFX, not balloon dialogue.
            fill.valid = False

    return fills, comp_to_fill


def _dominant_color(pixels: NDArray) -> NDArray:
    """Most common colour (coarse 16-level bins) of a pixel set, as BGR uint8.

    Unlike the median this stays on the balloon paper even when the sample
    ring around tight text also catches the outline and the art outside it.
    """
    q = (pixels.astype(np.int32) // 16)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    top = np.bincount(keys).argmax()
    return np.median(pixels[keys == top], axis=0).astype(np.uint8)


def _strip_glyph_edges(edges: NDArray, text: NDArray) -> NDArray:
    """Remove glyph contours from an edge map, keep balloon outlines.

    Canny traces every glyph stroke; those closed contours would box in a
    fill seeded on the glyph.  Edge chains lying entirely next to text are
    glyph contours; a balloon outline continues well away from the text and
    is kept, even where a column touches it (only its 1px glyph halo goes).
    """
    out = edges.copy()
    out[cv2.dilate(text, np.ones((3, 3), np.uint8)) > 0] = 0
    near = cv2.dilate(text, np.ones((9, 9), np.uint8)) > 0
    n, lab = cv2.connectedComponents((out > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return out
    total = np.bincount(lab.ravel(), minlength=n)
    inside = np.bincount(lab[near].ravel(), minlength=n)
    glyph_like = inside >= total * 0.95
    glyph_like[0] = False
    out[glyph_like[lab]] = 0
    return out


def _fills_overlap(a: _Fill, b: _Fill) -> bool:
    ax2, ay2 = a.x + a.mask.shape[1], a.y + a.mask.shape[0]
    bx2, by2 = b.x + b.mask.shape[1], b.y + b.mask.shape[0]
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    sub_a = a.mask[iy1 - a.y : iy2 - a.y, ix1 - a.x : ix2 - a.x]
    sub_b = b.mask[iy1 - b.y : iy2 - b.y, ix1 - b.x : ix2 - b.x]
    inter = int(np.count_nonzero(sub_a & sub_b))
    union = max(1, a.area + b.area - inter)
    return inter / union >= 0.5


def _union_fills(fills: list[_Fill]) -> BubbleMask:
    x1 = min(f.x for f in fills)
    y1 = min(f.y for f in fills)
    x2 = max(f.x + f.mask.shape[1] for f in fills)
    y2 = max(f.y + f.mask.shape[0] for f in fills)
    canvas = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    for f in fills:
        sub = canvas[f.y - y1 : f.y - y1 + f.mask.shape[0], f.x - x1 : f.x - x1 + f.mask.shape[1]]
        sub[f.mask] = 255
    # Remove thin leaks through outline gaps and smooth the contour.
    k = _odd(max(3, int(round(min(canvas.shape) * 0.03))))
    opened = cv2.morphologyEx(
        canvas, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    if cv2.countNonZero(opened) > cv2.countNonZero(canvas) * 0.6:
        canvas = opened
    # Keep the component(s) that actually hold paper, crop to their bbox.
    canvas = _fill_holes(canvas)
    ys, xs = np.nonzero(canvas)
    if ys.size == 0:
        return BubbleMask(x=x1, y=y1, mask=canvas)
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return BubbleMask(x=x1 + cx1, y=y1 + cy1, mask=canvas[cy1:cy2, cx1:cx2].copy())


def _fill_in_frame(fill: _Fill, bubble: BubbleMask) -> NDArray:
    """``fill``'s mask placed in ``bubble``'s frame (bool)."""
    out = np.zeros(bubble.mask.shape[:2], dtype=bool)
    x1, y1 = max(fill.x, bubble.x), max(fill.y, bubble.y)
    x2 = min(fill.x + fill.mask.shape[1], bubble.x + bubble.w)
    y2 = min(fill.y + fill.mask.shape[0], bubble.y + bubble.h)
    if x2 > x1 and y2 > y1:
        out[y1 - bubble.y : y2 - bubble.y, x1 - bubble.x : x2 - bubble.x] = fill.mask[
            y1 - fill.y : y2 - fill.y, x1 - fill.x : x2 - fill.x
        ]
    return out


def _include_text_footprint(
    bubble: BubbleMask, text_mask: NDArray, tx: int, ty: int
) -> BubbleMask:
    """Add the (column-closed) source glyph footprint to the balloon interior.

    The source text was printed there, so it is always safe render area, even
    where the flood fill was blocked (panel borders or tones crossing a
    translucent balloon).
    """
    ys, xs = np.nonzero(text_mask)
    if ys.size == 0:
        return bubble
    span = max(4, int(round(np.sqrt(ys.size) * 0.25)))
    k = _odd(min(41, span))
    footprint = cv2.morphologyEx(
        text_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    )
    x1 = min(bubble.x, tx)
    y1 = min(bubble.y, ty)
    x2 = max(bubble.x + bubble.w, tx + text_mask.shape[1])
    y2 = max(bubble.y + bubble.h, ty + text_mask.shape[0])
    canvas = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    canvas[bubble.y - y1 : bubble.y - y1 + bubble.h, bubble.x - x1 : bubble.x - x1 + bubble.w] = bubble.mask
    sub = canvas[ty - y1 : ty - y1 + text_mask.shape[0], tx - x1 : tx - x1 + text_mask.shape[1]]
    np.maximum(sub, footprint, out=sub)
    return BubbleMask(x=x1, y=y1, mask=_fill_holes(canvas))


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def group_text_by_bubbles(
    image: NDArray,
    text_mask: NDArray,
    blocks: list[DetectedBlock],
    bubbles: list[DetectedBlock] | None = None,
) -> tuple[list[TextGroup], NDArray]:
    """Group text-mask glyphs into balloon/block units.

    `bubbles` are balloon boxes from the bubble detector. They stand in for
    the flood fill where it fails (see-through balloons over the art) and
    split a fill that spans two detected balloons (touching balloons).

    Returns:
        (groups, residual_mask): groups in manga reading order, and a uint8
        mask of glyph pixels not claimed by any group (left for the legacy
        free-text/SFX path).
    """
    page_h, page_w = text_mask.shape[:2]
    binary = (text_mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return [], np.zeros_like(binary)

    min_cc = max(6, int(min(page_h, page_w) ** 2 * 4e-6))
    valid_comp = stats[:, cv2.CC_STAT_AREA] >= min_cc
    valid_comp[0] = False

    cx1 = stats[:, cv2.CC_STAT_LEFT]
    cy1 = stats[:, cv2.CC_STAT_TOP]
    cx2 = cx1 + stats[:, cv2.CC_STAT_WIDTH]
    cy2 = cy1 + stats[:, cv2.CC_STAT_HEIGHT]
    comp_area = np.maximum(1, stats[:, cv2.CC_STAT_WIDTH] * stats[:, cv2.CC_STAT_HEIGHT])

    # --- 1. candidate blocks: YOLO blocks, then mask regions for the rest ---
    comp_block = np.full(n, -1, dtype=np.int64)
    candidate_boxes: list[tuple[int, int, int, int]] = []
    candidate_is_model: list[bool] = []
    for b in sorted(blocks, key=lambda blk: blk.w * blk.h):
        m = max(2, int(min(b.w, b.h) * 0.08))
        bx1, by1, bx2, by2 = b.x1 - m, b.y1 - m, b.x2 + m, b.y2 + m
        ix = np.clip(np.minimum(cx2, bx2) - np.maximum(cx1, bx1), 0, None)
        iy = np.clip(np.minimum(cy2, by2) - np.maximum(cy1, by1), 0, None)
        inside = (ix * iy) / comp_area >= 0.5
        take = inside & valid_comp & (comp_block < 0)
        if not np.any(take):
            continue
        comp_block[take] = len(candidate_boxes)
        candidate_boxes.append((b.x1, b.y1, b.x2, b.y2))
        candidate_is_model.append(True)

    unassigned = valid_comp & (comp_block < 0)
    if np.any(unassigned):
        rest = np.isin(labels, np.nonzero(unassigned)[0]).astype(np.uint8) * 255
        for region in extract_regions_from_mask(image, rest):
            rx1, ry1, rx2, ry2 = region.x, region.y, region.x + region.w, region.y + region.h
            ix = np.clip(np.minimum(cx2, rx2) - np.maximum(cx1, rx1), 0, None)
            iy = np.clip(np.minimum(cy2, ry2) - np.maximum(cy1, ry1), 0, None)
            take = ((ix * iy) / comp_area >= 0.5) & unassigned & (comp_block < 0)
            if not np.any(take):
                continue
            comp_block[take] = len(candidate_boxes)
            candidate_boxes.append((rx1, ry1, rx2, ry2))
            candidate_is_model.append(False)

    # --- 2. balloon fills per candidate block ---
    edges_cache: dict = {}
    all_fills: list[_Fill] = []
    comp_fill = np.full(n, -1, dtype=np.int64)
    for bi in range(len(candidate_boxes)):
        ids = [int(c) for c in np.nonzero(comp_block == bi)[0]]
        if not ids:
            continue
        fills, mapping = _flood_fills_for_components(
            image, edges_cache, labels, stats, binary, ids,
            require_paper=not candidate_is_model[bi],
        )
        offset = len(all_fills)
        all_fills.extend(fills)
        for cid, fidx in mapping.items():
            comp_fill[cid] = offset + fidx

    # --- 2b. detected balloon boxes: fallback fills and splits ---
    box_fills, split_fills, cut_fills = _apply_bubble_boxes(
        bubbles or [],
        all_fills,
        comp_fill,
        comp_block,
        candidate_boxes,
        stats,
        (page_h, page_w),
        image,
        binary,
        candidate_is_model=candidate_is_model,
    )

    # --- 2c. demote background fills that swallow a boxed balloon fill ---
    # A non-balloon surface (e.g. pale skin behind an SFX like ネニュッ!! on
    # almarosso/37) can leak across a border spike into a real detected balloon
    # (オラ！); invalidating the giant outer fill before union keeps the balloon
    # intact and leaves the SFX on the lettering path.
    valid_boxes = [
        b
        for b in (bubbles or [])
        if b.w * b.h <= _MAX_BUBBLE_BOX_PAGE_SHARE * page_h * page_w
    ]
    box_fill_wrappers = [
        _Fill(x=b.x1, y=b.y1, mask=np.ones((b.h, b.w), dtype=bool), valid=True)
        for b in valid_boxes
    ]
    boxed_fill_to_box: dict[int, int] = {}
    if valid_boxes:
        # Map each valid fill to a detected balloon box that holds >= 80% of it
        # (skipping stray boxes nested inside a higher-scoring box).
        for fi, fill in enumerate(all_fills):
            if not fill.valid or fill.area == 0:
                continue
            for bi, b in enumerate(valid_boxes):
                if _share_inside_box(fill, box_fill_wrappers[bi]) < 0.80:
                    continue
                is_stray = any(
                    oi != bi
                    and other.score > b.score
                    and max(0, min(b.x2, other.x2) - max(b.x1, other.x1))
                    * max(0, min(b.y2, other.y2) - max(b.y1, other.y1))
                    >= _STRAY_BOX_SHARE * b.w * b.h
                    for oi, other in enumerate(valid_boxes)
                )
                if not is_stray:
                    boxed_fill_to_box[fi] = bi
                    break
        for outer_i, outer in enumerate(all_fills):
            if not outer.valid or outer.area == 0:
                continue
            ox2, oy2 = outer.x + outer.mask.shape[1], outer.y + outer.mask.shape[0]
            for inner_i, bi in boxed_fill_to_box.items():
                if outer_i == inner_i:
                    continue
                inner = all_fills[inner_i]
                if outer.area < 2.0 * inner.area:
                    continue
                if _share_inside_box(outer, box_fill_wrappers[bi]) >= 0.50:
                    continue
                ix1, iy1 = max(outer.x, inner.x), max(outer.y, inner.y)
                ix2 = min(ox2, inner.x + inner.mask.shape[1])
                iy2 = min(oy2, inner.y + inner.mask.shape[0])
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                sub_o = outer.mask[iy1 - outer.y : iy2 - outer.y, ix1 - outer.x : ix2 - outer.x]
                sub_i = inner.mask[iy1 - inner.y : iy2 - inner.y, ix1 - inner.x : ix2 - inner.x]
                if int(np.count_nonzero(sub_o & sub_i)) >= 0.25 * inner.area:
                    outer.valid = False
                    logger.debug(
                        "Layout: demoted background fill (%d px) swallowing boxed balloon fill (%d px).",
                        outer.area,
                        inner.area,
                    )
                    break

    # --- 2d. demote unboxed fills over shaded/tinted clothing or walls ---
    _demote_unboxed_art_fills(
        image, binary, all_fills, box_fills, box_fill_wrappers
    )

    # --- 3. build units: split blocks across balloons, merge blocks sharing one ---
    uf = _UnionFind(len(all_fills))
    for i in range(len(all_fills)):
        if not all_fills[i].valid:
            continue
        for j in range(i + 1, len(all_fills)):
            if all_fills[j].valid and _fills_overlap(all_fills[i], all_fills[j]):
                uf.union(i, j)
    # A flood fill that lies inside a detected balloon is part of it (but not
    # one that was split across balloons: it spans more than this one).
    for box_idx in box_fills:
        for j in range(len(all_fills)):
            if j in box_fills or j in split_fills:
                continue
            if all_fills[j].valid and (
                _share_inside_box(all_fills[j], all_fills[box_idx]) >= 0.6
            ):
                uf.union(box_idx, j)
    # One balloon cut in two by a line of the art: join its pieces and the
    # box interior that bridges them.
    for pieces, bridge in cut_fills:
        for j in pieces:
            uf.union(bridge, j)
    cut_roots = {uf.find(bridge) for _, bridge in cut_fills}
    bridges = {bridge for _, bridge in cut_fills}
    boxed_roots = {uf.find(f) for f in box_fills | set(boxed_fill_to_box)}

    # unit key: ("bubble", root fill) or ("block", block index)
    unit_of_comp: dict[int, tuple[str, int]] = {}
    for bi in range(len(candidate_boxes)):
        ids = [int(c) for c in np.nonzero(comp_block == bi)[0]]
        if not ids:
            continue
        in_bubble: dict[int, list[int]] = {}
        loose: list[int] = []
        for cid in ids:
            f = int(comp_fill[cid])
            if f >= 0 and all_fills[f].valid:
                in_bubble.setdefault(uf.find(f), []).append(cid)
            else:
                loose.append(cid)

        block_pixels = float(sum(int(stats[c, cv2.CC_STAT_AREA]) for c in ids))
        bubble_pixels = sum(
            int(stats[c, cv2.CC_STAT_AREA]) for cs in in_bubble.values() for c in cs
        )
        if in_bubble and bubble_pixels >= 0.5 * block_pixels:
            # Balloon text. Loose glyphs (punctuation touching the outline,
            # small marks) join the nearest balloon of this block.
            roots = list(in_bubble)
            for cid in ids:
                f = int(comp_fill[cid])
                if f >= 0 and all_fills[f].valid:
                    unit_of_comp[cid] = ("bubble", uf.find(f))
            for cid in loose:
                ccx = (cx1[cid] + cx2[cid]) / 2.0
                ccy = (cy1[cid] + cy2[cid]) / 2.0
                lx1, ly1, lx2, ly2 = int(cx1[cid]), int(cy1[cid]), int(cx2[cid]), int(cy2[cid])
                comp_mask = labels[ly1:ly2, lx1:lx2] == cid
                best: int | None = None
                best_d = float("inf")
                for root in roots:
                    rf = all_fills[root]
                    rys, rxs = np.nonzero(rf.mask)
                    if rys.size == 0:
                        continue
                    rx1 = rf.x + int(rxs.min())
                    ry1 = rf.y + int(rys.min())
                    rx2 = rf.x + int(rxs.max()) + 1
                    ry2 = rf.y + int(rys.max()) + 1
                    dx = max(rx1 - ccx, 0.0, ccx - rx2)
                    dy = max(ry1 - ccy, 0.0, ccy - ry2)
                    d_box = dx * dx + dy * dy
                    max_reach = max(16.0, 0.12 * min(rx2 - rx1, ry2 - ry1))
                    if d_box > max_reach * max_reach:
                        continue
                    # Must sit inside or touch the actual balloon fill mask
                    # (within 2 px), not just the empty corner of its bounding
                    # rectangle across the balloon border (dotei2/15: a
                    # detached ッ stroke outside わ、私もよ's outline).
                    rf_h, rf_w = rf.mask.shape[:2]
                    ox1 = max(rf.x, lx1 - 2)
                    oy1 = max(rf.y, ly1 - 2)
                    ox2 = min(rf.x + rf_w, lx2 + 2)
                    oy2 = min(rf.y + rf_h, ly2 + 2)
                    if ox2 <= ox1 or oy2 <= oy1:
                        continue
                    fill_patch = rf.mask[oy1 - rf.y : oy2 - rf.y, ox1 - rf.x : ox2 - rf.x] > 0
                    if not np.any(fill_patch):
                        continue
                    # Dilate the small local fill slice by 2 px and test overlap
                    # with the component's actual pixels.
                    cx_o1, cy_o1 = max(lx1, ox1), max(ly1, oy1)
                    cx_o2, cy_o2 = min(lx2, ox2), min(ly2, oy2)
                    if cx_o2 <= cx_o1 or cy_o2 <= cy_o1:
                        continue
                    near_fill = cv2.dilate(
                        fill_patch.astype(np.uint8), np.ones((5, 5), np.uint8)
                    ) > 0
                    sub_fill = near_fill[
                        cy_o1 - oy1 : cy_o2 - oy1, cx_o1 - ox1 : cx_o2 - ox1
                    ]
                    sub_comp = comp_mask[
                        cy_o1 - ly1 : cy_o2 - ly1, cx_o1 - lx1 : cx_o2 - lx1
                    ]
                    if not np.any(sub_fill & sub_comp):
                        continue
                    # When a loose glyph lies inside or on the edge of a lobe,
                    # break ties by distance to that lobe's glyph bbox.
                    mx1, my1, mx2, my2 = _bbox_of(stats, in_bubble[root])
                    gdx = max(mx1 - ccx, 0.0, ccx - mx2)
                    gdy = max(my1 - ccy, 0.0, ccy - my2)
                    d = d_box + gdx * gdx + gdy * gdy
                    if d < best_d:
                        best, best_d = root, d
                if best is not None:
                    unit_of_comp[cid] = ("bubble", best)
        elif candidate_is_model[bi]:
            # Free text the model boxed as one block (narration on art,
            # captions, titles): keep it as a single unit.
            for cid in ids:
                unit_of_comp[cid] = ("block", bi)
        elif in_bubble:
            # A mask-only region can merge a real detected balloon with nearby
            # outside SFX (e.g. dosei/55's tall translucent balloon イくぅーーーっ！
            # merged with pink ジュプッ below it), dropping bubble_pixels below
            # 50%.  Keep glyphs inside a detected balloon box as their own
            # balloon unit and leave the outside SFX glyphs residual.
            for root, cids in in_bubble.items():
                if root in boxed_roots:
                    for cid in cids:
                        unit_of_comp[cid] = ("bubble", root)
        # Mask-only candidates outside balloons stay residual (legacy path).

    units: dict[tuple[str, int], list[int]] = {}
    for cid, key in unit_of_comp.items():
        units.setdefault(key, []).append(cid)

    # Guard against fills that wrapped a whole plain panel: only keep a merged
    # balloon unit when its glyphs are a sensible share of the "balloon".
    groups: list[TextGroup] = []
    claimed = np.zeros(n, dtype=bool)
    dropped_colour_ids: set[int] = set()
    chroma: NDArray | None = None
    for key, ids in units.items():
        bubble: BubbleMask | None = None
        root = key[1]
        members: list[int] = []
        if key[0] == "bubble":
            members = [
                f for f in range(len(all_fills)) if all_fills[f].valid and uf.find(f) == root
            ]
            bubble = _union_fills([all_fills[f] for f in members])
            if bubble.area == 0:
                bubble = None
        if key[0] == "bubble" and len(ids) > 1:
            if chroma is None:
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
                chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
            kept_ids = _without_colour_lettering(
                ids, labels, stats, chroma, bubble_fill=bubble
            )
            if len(kept_ids) < len(ids):
                dropped_colour_ids.update(set(ids) - set(kept_ids))
                ids = kept_ids
        gx1, gy1, gx2, gy2 = _bbox_of(stats, ids)
        local = labels[gy1:gy2, gx1:gx2]
        gmask = np.isin(local, ids).astype(np.uint8) * 255
        if bubble is not None:
            bubble = _include_text_footprint(bubble, gmask, gx1, gy1)
            split_ids = {
                all_fills[f].split_from
                for f in members
                if all_fills[f].split_from is not None
            }
            if len(split_ids) == 1:
                bubble.split_from = next(iter(split_ids))
            if root in cut_roots:
                bubble.parts = [
                    _fill_in_frame(all_fills[f], bubble)
                    for f in members
                    if f not in bridges
                ]
        groups.append(
            TextGroup(
                x1=gx1, y1=gy1, x2=gx2, y2=gy2,
                text_mask=gmask,
                bubble=bubble,
                component_ids=sorted(ids),
            )
        )
        claimed[ids] = True

    _demote_surfaces_containing_balloons(groups)
    groups = _absorb_text_inside_balloons(groups)
    groups = _merge_split_columns(groups, bubbles or [], (page_h, page_w))
    groups = _merge_narrow_overlapping_balloons(groups, page_h)
    _recover_unmasked_balloon_groups(groups, image, binary, bubbles or [])
    _recover_unmasked_block_balloons(groups, image, binary, blocks)
    _mark_confirmed_balloons(groups, bubbles or [], (page_h, page_w), image)
    _recover_unmasked_balloon_ink(groups, image, binary)
    _absorb_unclaimed_balloon_marks(
        groups, labels, stats, valid_comp, claimed, dropped_colour_ids, chroma, image
    )
    groups = _split_staggered_narration_groups(groups, labels, stats)

    residual_ids = np.nonzero(valid_comp & ~claimed)[0]
    residual = (
        np.isin(labels, residual_ids).astype(np.uint8) * 255
        if residual_ids.size
        else np.zeros_like(binary)
    )

    groups = _sort_groups_manga_order(groups, page_w)
    logger.debug(
        "Layout: %d model blocks -> %d units (%d in balloons), residual glyph comps=%d.",
        len(blocks),
        len(groups),
        sum(1 for g in groups if g.bubble is not None),
        int(residual_ids.size),
    )
    return groups, residual


# Big lettering is "foreign" to a balloon's text when its ink is at least this
# much more colourful (Lab chroma) than the text, and at least this colourful.
_FOREIGN_CHROMA_GAP = 30.0
_FOREIGN_MIN_CHROMA = 40.0
# ...and when it includes a piece genuinely larger than dialogue glyphs in both
# dimensions (a pair of vertically touching coloured emphasis glyphs in a
# balloon like almarosso/12's セックスドラッグ has max(w,h) >= 2*glyph while
# its narrow side stays 1x glyph size).
_FOREIGN_SIZE_FACTOR = 2.0
_FOREIGN_THICKNESS_FACTOR = 1.6


def _split_staggered_narration_groups(
    groups: list[TextGroup],
    labels: NDArray,
    stats: NDArray,
) -> list[TextGroup]:
    """Split multi-passage balloon-less narration blocks that the detector merged.

    Free-text narration on art is often set as two diagonally staggered vertical
    passages (e.g. karamitsuku/87 bottom-right) or two vertically stacked
    passages.  When the detector boxes both as one block, manga-ocr garbles the
    combined crop.  Split along a clean vertical gutter when both sides are
    substantial and vertically staggered in the same direction (both top and
    bottom shifted by >= 40% of the shorter passage's height), or along a wide
    empty horizontal gap between stacked passages.
    """
    out: list[TextGroup] = []
    for group in groups:
        if group.bubble is not None or len(group.component_ids) < 6:
            out.append(group)
            continue
        split = _try_split_narration_group(group, labels, stats)
        if split is not None:
            out.extend(split)
        else:
            out.append(group)
    return out


def _make_group_from_ids(
    ids: list[int], labels: NDArray, stats: NDArray
) -> TextGroup:
    gx1, gy1, gx2, gy2 = _bbox_of(stats, ids)
    local = labels[gy1:gy2, gx1:gx2]
    gmask = np.isin(local, ids).astype(np.uint8) * 255
    return TextGroup(
        x1=gx1,
        y1=gy1,
        x2=gx2,
        y2=gy2,
        text_mask=gmask,
        bubble=None,
        component_ids=sorted(ids),
    )


def _try_split_narration_group(
    group: TextGroup,
    labels: NDArray,
    stats: NDArray,
) -> list[TextGroup] | None:
    mask = group.text_mask > 0
    gh, gw = mask.shape[:2]

    # 1. Diagonally staggered vertical passages separated by an empty vertical gutter.
    if gw >= 60 and gh >= 120:
        min_gutter = max(6, int(gw * 0.06))
        col_any = mask.any(axis=0)
        best_gutter: tuple[int, int] | None = None  # (gap_width, split_x)
        x = 0
        while x < gw:
            if not col_any[x]:
                start = x
                while x < gw and not col_any[x]:
                    x += 1
                gap_w = x - start
                if start > 0 and x < gw and gap_w >= min_gutter:
                    if best_gutter is None or gap_w > best_gutter[0]:
                        best_gutter = (gap_w, (start + x) // 2)
            else:
                x += 1
        if best_gutter is not None:
            split_x = group.x1 + best_gutter[1]
            left_ids = [
                c
                for c in group.component_ids
                if stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] / 2.0 < split_x
            ]
            right_ids = [
                c
                for c in group.component_ids
                if stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] / 2.0 >= split_x
            ]
            if len(left_ids) >= 3 and len(right_ids) >= 3:
                left_area = sum(int(stats[c, cv2.CC_STAT_AREA]) for c in left_ids)
                right_area = sum(int(stats[c, cv2.CC_STAT_AREA]) for c in right_ids)
                if left_area >= 400 and right_area >= 400:
                    lx_cut = best_gutter[1]
                    lys = np.nonzero(mask[:, :lx_cut])[0]
                    rys = np.nonzero(mask[:, lx_cut:])[0]
                    if lys.size >= 400 and rys.size >= 400:
                        ly1, ly2 = np.percentile(lys, [2, 98])
                        ry1, ry2 = np.percentile(rys, [2, 98])
                        lh, rh = float(ly2 - ly1), float(ry2 - ry1)
                        min_h = min(lh, rh)
                        dy_top = float(ly1 - ry1)
                        dy_bot = float(ly2 - ry2)
                        if (
                            min_h >= 80.0
                            and dy_top * dy_bot > 0
                            and min(abs(dy_top), abs(dy_bot)) >= 0.40 * min_h
                        ):
                            # Drop tiny isolated specks far outside a side's main
                            # vertical span so the OCR crop stays tight.
                            def _prune_specks(
                                side_ids: list[int], y_lo: float, y_hi: float
                            ) -> list[int]:
                                kept = [
                                    c
                                    for c in side_ids
                                    if int(stats[c, cv2.CC_STAT_AREA]) >= 25
                                    or (
                                        stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT]
                                        >= group.y1 + y_lo - 30
                                        and stats[c, cv2.CC_STAT_TOP]
                                        <= group.y1 + y_hi + 30
                                    )
                                ]
                                return kept if kept else side_ids

                            left_clean = _prune_specks(left_ids, float(ly1), float(ly2))
                            right_clean = _prune_specks(right_ids, float(ry1), float(ry2))
                            logger.debug(
                                "Layout: split staggered narration block (%d,%d,%dx%d) "
                                "at x=%d (dy_top=%.0f, dy_bot=%.0f).",
                                group.x1,
                                group.y1,
                                gw,
                                gh,
                                split_x,
                                dy_top,
                                dy_bot,
                            )
                            return [
                                _make_group_from_ids(right_clean, labels, stats),
                                _make_group_from_ids(left_clean, labels, stats),
                            ]

    # 2. Vertically stacked passages separated by a wide empty horizontal gap.
    if gh >= 140:
        comp_hs = [
            int(stats[c, cv2.CC_STAT_HEIGHT])
            for c in group.component_ids
            if int(stats[c, cv2.CC_STAT_AREA]) >= 20
        ]
        if comp_hs:
            med_h = float(np.median(comp_hs))
            min_hgap = max(32, int(round(med_h * 1.8)))
            row_any = mask.any(axis=1)
            best_hgap: tuple[int, int] | None = None
            y = 0
            while y < gh:
                if not row_any[y]:
                    start = y
                    while y < gh and not row_any[y]:
                        y += 1
                    gap_h = y - start
                    if start > 0 and y < gh and gap_h >= min_hgap:
                        if best_hgap is None or gap_h > best_hgap[0]:
                            best_hgap = (gap_h, (start + y) // 2)
                else:
                    y += 1
            if best_hgap is not None:
                split_y = group.y1 + best_hgap[1]
                top_ids = [
                    c
                    for c in group.component_ids
                    if stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT] / 2.0 < split_y
                ]
                bot_ids = [
                    c
                    for c in group.component_ids
                    if stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT] / 2.0 >= split_y
                ]
                if (
                    len(top_ids) >= 3
                    and len(bot_ids) >= 3
                    and sum(int(stats[c, cv2.CC_STAT_AREA]) for c in top_ids) >= 400
                    and sum(int(stats[c, cv2.CC_STAT_AREA]) for c in bot_ids) >= 400
                ):
                    top_g = _make_group_from_ids(top_ids, labels, stats)
                    bot_g = _make_group_from_ids(bot_ids, labels, stats)
                    if top_g.h >= 60 and bot_g.h >= 60:
                        logger.debug(
                            "Layout: split stacked narration block (%d,%d,%dx%d) "
                            "at y=%d (gap=%d px).",
                            group.x1,
                            group.y1,
                            gw,
                            gh,
                            split_y,
                            best_hgap[0],
                        )
                        return [top_g, bot_g]
    return None


def _without_colour_lettering(
    ids: list[int],
    labels: NDArray,
    stats: NDArray,
    chroma: NDArray,
    bubble_fill: BubbleMask | None = None,
) -> list[int]:
    """A balloon unit's glyph components without coloured SFX lettering.

    A see-through balloon's box ellipse and its text block's box can take in
    strokes of a big coloured SFX beside the balloon (dosei/30: pink グボッ
    over the balloon's tail; dosei/48: pink ズップッ straddling the rim of
    ママっ！); they were erased with the balloon's text into blotches and
    turned its English pink.  High-chroma pieces are dropped when either:
    - they include a piece much bigger than the unit's dialogue glyphs in both
      dimensions, or
    - the balloon has neutral dialogue glyphs strictly inside ``bubble_fill``
      while the bright coloured pieces protrude outside ``bubble_fill``.
    A coloured emphasis word inside dark dialogue (almarosso/12's pink
    セックスドラッグ) is glyph-sized and strictly inside the balloon, so it stays.
    """
    if len(ids) < 2:
        return ids
    ink = {}
    for cid in ids:
        x, y, w, h = (int(v) for v in stats[cid, :4])
        local = labels[y : y + h, x : x + w] == cid
        ink[cid] = float(np.percentile(chroma[y : y + h, x : x + w][local], 80))

    if bubble_fill is not None and bubble_fill.area > 0:
        neutral = [c for c in ids if ink[c] < 18.0]
        bright = [c for c in ids if ink[c] >= _FOREIGN_MIN_CHROMA]
        if len(neutral) >= 2 and bright:
            bx1, by1 = bubble_fill.x, bubble_fill.y
            bx2, by2 = bx1 + bubble_fill.w, by1 + bubble_fill.h

            def _outside_fill_frac(cid: int) -> float:
                x, y, w, h = (int(v) for v in stats[cid, :4])
                comp = labels[y : y + h, x : x + w] == cid
                total = int(np.count_nonzero(comp))
                if total == 0:
                    return 0.0
                ix1, iy1 = max(x, bx1), max(y, by1)
                ix2, iy2 = min(x + w, bx2), min(y + h, by2)
                if ix2 <= ix1 or iy2 <= iy1:
                    return 1.0
                sub_comp = comp[iy1 - y : iy2 - y, ix1 - x : ix2 - x]
                sub_fill = (
                    bubble_fill.mask[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1] > 0
                )
                return 1.0 - float(np.count_nonzero(sub_comp & sub_fill)) / total

            if (
                max(_outside_fill_frac(c) for c in neutral) < 0.10
                and max(_outside_fill_frac(c) for c in bright) >= 0.20
            ):
                kept_rim = [c for c in ids if c not in bright]
                logger.debug(
                    "Layout: %d rim-protruding coloured lettering piece(s) left out of a balloon unit.",
                    len(bright),
                )
                return kept_rim

    areas = {cid: int(stats[cid, cv2.CC_STAT_AREA]) for cid in ids}
    order = sorted(ids, key=lambda c: ink[c])
    half, seen, reference = sum(areas.values()) / 2.0, 0, ink[order[-1]]
    for cid in order:
        seen += areas[cid]
        if seen >= half:
            reference = ink[cid]
            break
    foreign = [
        c
        for c in ids
        if ink[c] >= _FOREIGN_MIN_CHROMA and ink[c] - reference >= _FOREIGN_CHROMA_GAP
    ]
    if not foreign:
        return ids
    kept = [c for c in ids if c not in foreign]
    if sum(areas[c] for c in kept) < sum(areas[c] for c in foreign):
        return ids
    glyph = float(np.median([max(stats[c, 2], stats[c, 3]) for c in kept]))
    has_big_sfx_piece = any(
        max(stats[c, 2], stats[c, 3]) >= _FOREIGN_SIZE_FACTOR * glyph
        and min(stats[c, 2], stats[c, 3]) >= _FOREIGN_THICKNESS_FACTOR * glyph
        for c in foreign
    )
    if not has_big_sfx_piece:
        return ids
    logger.debug(
        "Layout: %d coloured lettering piece(s) left out of a balloon unit.", len(foreign)
    )
    return kept


def _absorb_unclaimed_balloon_marks(
    groups: list[TextGroup],
    labels: NDArray,
    stats: NDArray,
    valid_comp: NDArray,
    claimed: NDArray,
    dropped_colour_ids: set[int],
    chroma: NDArray | None,
    image: NDArray,
) -> None:
    """Absorb unclaimed detector-mask punctuation strictly inside confirmed balloons.

    Small punctuation marks in ``text_mask`` (e.g. ``！`` below ``ママっ`` on
    dosei/48) can miss region extraction and stay in residual, leaving the mark
    unerased below the English translation.  Attach them to the confirmed
    balloon they sit inside when aligned with its text and matching its chroma.
    """
    unclaimed = [
        int(c) for c in np.nonzero(valid_comp & ~claimed)[0] if int(c) not in dropped_colour_ids
    ]
    if not unclaimed:
        return
    confirmed = [g for g in groups if g.bubble is not None and g.bubble.confirmed]
    if not confirmed:
        return
    if chroma is None:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)

    page_h, page_w = image.shape[:2]
    for g in confirmed:
        b = g.bubble
        assert b is not None
        g_local = g.text_mask > 0
        if not np.any(g_local):
            continue
        g_chroma = float(
            np.percentile(chroma[g.y1 : g.y2, g.x1 : g.x2][g_local], 80)
        )
        glyph = (
            float(np.median([max(stats[c, 2], stats[c, 3]) for c in g.component_ids]))
            if g.component_ids
            else float(max(16, min(g.w, g.h)))
        )
        max_gap = max(18.0, 1.5 * glyph)
        added: list[int] = []
        for cid in unclaimed:
            if claimed[cid]:
                continue
            cx, cy, cw, ch, area = (int(v) for v in stats[cid, :5])
            if max(cw, ch) > 1.5 * glyph or area > max(400, int(glyph * glyph)):
                continue
            # Must sit strictly inside this balloon's mask.
            if cx < b.x or cy < b.y or cx + cw > b.x + b.w or cy + ch > b.y + b.h:
                continue
            comp = labels[cy : cy + ch, cx : cx + cw] == cid
            in_b = b.mask[cy - b.y : cy + ch - b.y, cx - b.x : cx + cw - b.x] > 0
            if float(np.mean(in_b[comp])) < 0.90:
                continue
            # Aligned with the group's text column/row and close to it.
            dx = max(g.x1 - (cx + cw), 0, cx - g.x2)
            dy = max(g.y1 - (cy + ch), 0, cy - g.y2)
            vert_aligned = cx + cw > g.x1 - 4 and cx < g.x2 + 4 and dy <= max_gap
            horiz_aligned = cy + ch > g.y1 - 4 and cy < g.y2 + 4 and dx <= max_gap
            if not (vert_aligned or horiz_aligned):
                continue
            c_chroma = float(
                np.percentile(chroma[cy : cy + ch, cx : cx + cw][comp], 80)
            )
            if abs(c_chroma - g_chroma) >= 25.0:
                continue
            added.append(cid)

        if not added:
            continue
        nx1 = max(0, min(g.x1, *(int(stats[c, 0]) for c in added)))
        ny1 = max(0, min(g.y1, *(int(stats[c, 1]) for c in added)))
        nx2 = min(page_w, max(g.x2, *(int(stats[c, 0] + stats[c, 2]) for c in added)))
        ny2 = min(page_h, max(g.y2, *(int(stats[c, 1] + stats[c, 3]) for c in added)))
        merged = np.zeros((ny2 - ny1, nx2 - nx1), dtype=np.uint8)
        merged[g.y1 - ny1 : g.y2 - ny1, g.x1 - nx1 : g.x2 - nx1] = g.text_mask
        sub_labels = labels[ny1:ny2, nx1:nx2]
        merged[np.isin(sub_labels, added)] = 255
        g.x1, g.y1, g.x2, g.y2 = nx1, ny1, nx2, ny2
        g.text_mask = merged
        g.component_ids = sorted(set(g.component_ids) | set(added))
        g.bubble = _include_text_footprint(b, merged, nx1, ny1)
        for cid in added:
            claimed[cid] = True
        logger.debug(
            "Layout: absorbed %d unclaimed mark(s) inside confirmed balloon at (%d,%d).",
            len(added),
            b.x,
            b.y,
        )


# Balloon boxes larger than this share of the page are panels, not balloons.
_MAX_BUBBLE_BOX_PAGE_SHARE = 0.25
# A flood fill is split between two detected balloons only when each holds
# at least this share of the fill's glyph pixels and neither box covers more
# than _MAX_SPLIT_BOX_OVERLAP of the other (ruling out nested/duplicate boxes).
_MIN_SPLIT_SHARE = 0.08
_MAX_SPLIT_BOX_OVERLAP = 0.5
# A glyph's smallest balloon box "cuts" its text block when it holds less
# than this share of the block; a higher-scoring box holding at least
# _WHOLE_BLOCK_SHARE of the block is then taken instead.
_CUT_BLOCK_SHARE = 0.6
_WHOLE_BLOCK_SHARE = 0.9
# Fills of one text block in one balloon box are joined when each has this
# share of its pixels inside the box.
_JOIN_FILL_SHARE_IN_BOX = 0.6


def _box_interior(
    box: DetectedBlock,
    image: NDArray | None = None,
    text_binary: NDArray | None = None,
) -> NDArray:
    """Interior of a detected balloon box: an inset ellipse (bool mask).

    Balloons are round or rounded, so the inscribed ellipse stays inside the
    outline; the source glyph footprint is added to it later.  When ``image``
    is provided, solid black panel borders and balloon outlines (outside
    detected text glyphs) are carved out so a synthetic ellipse over a
    diagonally cut or edge-clipped balloon (e.g. basaki/79's top-left panel
    border) never lets text spill outside the balloon outline.
    """
    mask = np.zeros((box.h, box.w), dtype=np.uint8)
    cv2.ellipse(
        mask,
        (box.w // 2, box.h // 2),
        (max(1, int(box.w * 0.47)), max(1, int(box.h * 0.47))),
        0,
        0,
        360,
        255,
        thickness=cv2.FILLED,
    )
    ellipse = mask > 0
    if image is None or box.w < 24 or box.h < 24:
        return ellipse
    page_h, page_w = image.shape[:2]
    x1, y1 = max(0, box.x1), max(0, box.y1)
    x2, y2 = min(page_w, box.x2), min(page_h, box.y2)
    if x2 <= x1 or y2 <= y1:
        return ellipse
    roi = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark = gray <= 65
    if text_binary is not None:
        t_local = cv2.dilate(
            text_binary[y1:y2, x1:x2], np.ones((7, 7), np.uint8)
        ) > 0
        dark &= ~t_local
    if not np.any(dark):
        return ellipse
    # Only carve dark strokes that actually cross the ellipse rim (panel
    # borders and balloon outlines), never isolated interior art dots.
    barrier = np.zeros((box.h, box.w), dtype=np.uint8)
    barrier[y1 - box.y1 : y2 - box.y1, x1 - box.x1 : x2 - box.x1] = (
        cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
    )
    ell_u8 = ellipse.astype(np.uint8) * 255
    rim = (ell_u8 > 0) & ~(cv2.erode(ell_u8, np.ones((5, 5), np.uint8)) > 0)
    n_b, b_lab = cv2.connectedComponents(barrier, connectivity=8)
    cut = np.zeros_like(ellipse)
    for c in range(1, n_b):
        comp = b_lab == c
        if np.any(comp & rim):
            cut |= comp
    if not np.any(cut):
        return ellipse
    trimmed = ellipse & ~cut
    n_t, t_lab, t_stats, _ = cv2.connectedComponentsWithStats(
        trimmed.astype(np.uint8), connectivity=8
    )
    if n_t <= 1:
        return ellipse
    # Keep the component(s) containing detected glyphs (or the largest
    # component if no text_binary was passed).
    kept = np.zeros_like(ellipse)
    if text_binary is not None:
        t_box = np.zeros((box.h, box.w), dtype=bool)
        t_box[y1 - box.y1 : y2 - box.y1, x1 - box.x1 : x2 - box.x1] = (
            text_binary[y1:y2, x1:x2] > 0
        )
        t_in = t_box & trimmed
        if np.any(t_in):
            for cid in np.unique(t_lab[t_in]):
                if cid > 0:
                    kept |= t_lab == cid
    if not np.any(kept):
        best_c = 1 + int(np.argmax(t_stats[1:, cv2.CC_STAT_AREA]))
        kept = t_lab == best_c
    # Only accept the trim when it preserves a genuine balloon interior
    # (>= 45% of the ellipse) rather than a dark-art translucent balloon.
    if int(np.count_nonzero(kept)) >= 0.45 * int(np.count_nonzero(ellipse)):
        return kept
    return ellipse


def _share_inside_box(fill: _Fill, box_fill: _Fill) -> float:
    """Share of `fill`'s pixels that lie inside `box_fill`'s bounding box."""
    bx1, by1 = box_fill.x, box_fill.y
    bx2, by2 = bx1 + box_fill.mask.shape[1], by1 + box_fill.mask.shape[0]
    fx1, fy1 = max(fill.x, bx1), max(fill.y, by1)
    fx2 = min(fill.x + fill.mask.shape[1], bx2)
    fy2 = min(fill.y + fill.mask.shape[0], by2)
    if fx2 <= fx1 or fy2 <= fy1:
        return 0.0
    inside = int(np.count_nonzero(fill.mask[fy1 - fill.y : fy2 - fill.y, fx1 - fill.x : fx2 - fill.x]))
    return inside / max(1, fill.area)


# A fill with less than this share of its pixels inside its detected balloon
# box leaked out through the outline (or a side drawn without one) and is
# clipped to the box.
_MIN_FILL_SHARE_IN_BOX = 0.8
# Even when >80% of a fill lies inside its box, a thin tendril leaking far
# beyond the box (e.g. down a white gutter or into a neighbouring SFX outline
# on almarosso/30) swallows outside lettering and overlaps adjacent balloons.
_MAX_FILL_OVERSHOOT_RATIO = 0.45
_MIN_TENDRIL_OUTSIDE_SHARE = 0.03
# A box with this share of its area inside a higher-scoring box is a stray
# box over part of that balloon.
_STRAY_BOX_SHARE = 0.8
# Low-confidence detected balloon boxes below this score must show a real
# balloon-like paper surface (bright or black, low saturation) around their
# glyphs before standing in for a failed flood fill; otherwise stylized
# outlined brush lettering over dark art (karamitsuku/39) gets a fake balloon.
_SURE_BUBBLE_BOX_SCORE = 0.70


def _box_has_balloon_surface(
    image: NDArray, text_binary: NDArray, box: DetectedBlock
) -> bool:
    """True when the non-text interior of ``box`` looks like balloon paper."""
    page_h, page_w = image.shape[:2]
    x1, y1 = max(0, box.x1), max(0, box.y1)
    x2, y2 = min(page_w, box.x2), min(page_h, box.y2)
    if x2 <= x1 or y2 <= y1:
        return False
    ellipse = _box_interior(box)[y1 - box.y1 : y2 - box.y1, x1 - box.x1 : x2 - box.x1]
    text_local = (
        cv2.dilate(text_binary[y1:y2, x1:x2], np.ones((7, 7), np.uint8)) > 0
    )
    surface = ellipse & ~text_local
    if int(np.count_nonzero(surface)) < 16:
        return False
    roi = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)[surface]
    sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1][surface]
    p25, med_g, p75 = (float(v) for v in np.percentile(gray, (25, 50, 75)))
    med_s = float(np.median(sat))
    # Require a cohesive paper surface (low interquartile spread): real solid,
    # jagged, and translucent balloons stay under ~55 IQR, whereas low-score
    # false positives over hollow white SFX + black outlines + art (chotto/31)
    # span dark outlines, midtone art, and bright strokes (IQR > 100).
    return (
        (med_g >= 145.0 or med_g <= 55.0)
        and med_s <= 45.0
        and (p75 - p25) <= 75.0
    )


def _clip_fill_to_box(
    fill: _Fill, box_idx: int, boxes: list[DetectedBlock]
) -> _Fill | None:
    """``fill`` cut to its balloon box when much of it leaked out.

    Not when a higher-scoring box holds this one: then it is a stray box over
    part of a bigger balloon (one of its two columns), and the fill is right.
    """
    box = boxes[box_idx]
    for i, other in enumerate(boxes):
        if i == box_idx or other.score <= box.score:
            continue
        iw = max(0, min(box.x2, other.x2) - max(box.x1, other.x1))
        ih = max(0, min(box.y2, other.y2) - max(box.y1, other.y1))
        if iw * ih >= _STRAY_BOX_SHARE * box.w * box.h:
            return None
    fx1, fy1 = max(fill.x, box.x1), max(fill.y, box.y1)
    fx2 = min(fill.x + fill.mask.shape[1], box.x2)
    fy2 = min(fill.y + fill.mask.shape[0], box.y2)
    if fx2 <= fx1 or fy2 <= fy1:
        return None
    inside = fill.mask[fy1 - fill.y : fy2 - fill.y, fx1 - fill.x : fx2 - fill.x]
    inside_area = int(np.count_nonzero(inside))
    outside_area = fill.area - inside_area
    overshoot_x = max(box.x1 - fill.x, (fill.x + fill.mask.shape[1]) - box.x2, 0)
    overshoot_y = max(box.y1 - fill.y, (fill.y + fill.mask.shape[0]) - box.y2, 0)
    tendril_leak = (
        outside_area >= _MIN_TENDRIL_OUTSIDE_SHARE * fill.area
        and (
            overshoot_x >= _MAX_FILL_OVERSHOOT_RATIO * box.w
            or overshoot_y >= _MAX_FILL_OVERSHOOT_RATIO * box.h
        )
    )
    if inside_area >= _MIN_FILL_SHARE_IN_BOX * fill.area and not tendril_leak:
        return None
    logger.debug(
        "Layout: fill at (%d,%d) leaks out of balloon box %s; clipped to it.",
        fill.x,
        fill.y,
        (box.x1, box.y1, box.x2, box.y2),
    )
    return _Fill(x=fx1, y=fy1, mask=inside.copy(), valid=fill.valid)


def _box_wraps_disjoint_lobes(
    outer_idx: int, lobe_idx: int, boxes: list[DetectedBlock]
) -> bool:
    """True when ``outer_idx`` contains ``lobe_idx`` plus another disjoint balloon box."""
    outer = boxes[outer_idx]
    lobe = boxes[lobe_idx]
    lobe_area = max(1, lobe.w * lobe.h)
    ow = max(0, min(outer.x2, lobe.x2) - max(outer.x1, lobe.x1))
    oh = max(0, min(outer.y2, lobe.y2) - max(outer.y1, lobe.y1))
    if ow * oh < 0.80 * lobe_area:
        return False
    for j, other in enumerate(boxes):
        if j == outer_idx or j == lobe_idx:
            continue
        other_area = max(1, other.w * other.h)
        if other_area >= 0.80 * max(1, outer.w * outer.h):
            continue
        iw = max(0, min(outer.x2, other.x2) - max(outer.x1, other.x1))
        ih = max(0, min(outer.y2, other.y2) - max(outer.y1, other.y1))
        if iw * ih < 0.80 * other_area:
            continue
        mw = max(0, min(lobe.x2, other.x2) - max(lobe.x1, other.x1))
        mh = max(0, min(lobe.y2, other.y2) - max(lobe.y1, other.y1))
        if mw * mh < 0.20 * min(lobe_area, other_area):
            return True
    return False


def _boxes_overlap_heavily(a: DetectedBlock, b: DetectedBlock) -> bool:
    """True when one balloon box covers at least _MAX_SPLIT_BOX_OVERLAP of the other."""
    iw = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    ih = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    if iw <= 0 or ih <= 0:
        return False
    min_area = max(1, min(a.w * a.h, b.w * b.h))
    return (iw * ih) / min_area >= _MAX_SPLIT_BOX_OVERLAP


def _is_narrow_overlapping_split(
    a: DetectedBlock, b: DetectedBlock, page_h: int
) -> bool:
    """True when splitting a fill along ``a`` and ``b`` would make an unrenderably
    narrow vertical lobe overlapping its sibling (e.g. karamitsuku/87's 47 px
    right lobe overlapping its 69 px left lobe inside one connected balloon).
    """
    min_font = max(12, int(round(page_h * 0.008)))
    max_narrow_w = max(48, int(round(4.0 * min_font)))
    narrow = a if a.w <= b.w else b
    if narrow.w >= max_narrow_w or narrow.h < 1.8 * narrow.w:
        return False
    ix = min(a.x2, b.x2) - max(a.x1, b.x1)
    iy = min(a.y2, b.y2) - max(a.y1, b.y1)
    return ix >= 0.15 * min(a.w, b.w) and iy >= 0.40 * min(a.h, b.h)


def _is_unpinched_overlapping_split(
    fill: _Fill, a: DetectedBlock, b: DetectedBlock
) -> bool:
    """True when two overlapping balloon boxes sit over one continuous unpinched fill.

    Some large irregular/L-shaped balloons (e.g. basaki/69's bottom-right
    balloon) get two overlapping RT-DETR boxes (~20-45% overlap) across one
    wide-open white interior with no outline pinch between them.  Splitting
    them creates an empty gap in the middle and duplicates phrasing across two
    halves of one sentence.  Real touching/double-lobe balloons pinch down at
    the neck or barely overlap.
    """
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    iw, ih = ix2 - ix1, iy2 - iy1
    if iw <= 0 or ih <= 0:
        return False
    min_area = max(1, min(a.w * a.h, b.w * b.h))
    if (iw * ih) / min_area < 0.18:
        return False
    if min(iw, ih) < 0.30 * min(a.w, b.w, a.h, b.h):
        return False
    fx1, fy1 = max(ix1, fill.x), max(iy1, fill.y)
    fx2 = min(ix2, fill.x + fill.mask.shape[1])
    fy2 = min(iy2, fill.y + fill.mask.shape[0])
    if fx2 <= fx1 or fy2 <= fy1:
        return False
    sub = fill.mask[fy1 - fill.y : fy2 - fill.y, fx1 - fill.x : fx2 - fill.x]
    return float(np.count_nonzero(sub)) / max(1, iw * ih) >= 0.70


def _split_box_fill(
    fill: _Fill,
    box: DetectedBlock,
    image: NDArray | None = None,
    text_binary: NDArray | None = None,
) -> _Fill:
    """Intersect a split flood fill with a detected balloon's interior ellipse.

    Keeps the exact flood-filled outline on spiky or angular balloons while
    cutting cleanly at the neck between touching balloons.  Falls back to the
    inset ellipse (trimmed against solid black borders) when the flood fill
    barely covers the box.
    """
    ellipse = _box_interior(box, image, text_binary)
    fx1, fy1 = max(fill.x, box.x1), max(fill.y, box.y1)
    fx2 = min(fill.x + fill.mask.shape[1], box.x2)
    fy2 = min(fill.y + fill.mask.shape[0], box.y2)
    if fx2 > fx1 and fy2 > fy1:
        clipped = np.zeros_like(ellipse)
        clipped[fy1 - box.y1 : fy2 - box.y1, fx1 - box.x1 : fx2 - box.x1] = (
            fill.mask[fy1 - fill.y : fy2 - fill.y, fx1 - fill.x : fx2 - fill.x]
            & ellipse[fy1 - box.y1 : fy2 - box.y1, fx1 - box.x1 : fx2 - box.x1]
        )
        if np.count_nonzero(clipped) >= 0.5 * np.count_nonzero(ellipse):
            return _Fill(x=box.x1, y=box.y1, mask=clipped, valid=True)
    return _Fill(x=box.x1, y=box.y1, mask=ellipse, valid=True)


def _apply_bubble_boxes(
    bubbles: list[DetectedBlock],
    all_fills: list[_Fill],
    comp_fill: NDArray,
    comp_block: NDArray,
    block_boxes: list[tuple[int, int, int, int]],
    stats: NDArray,
    page_shape: tuple[int, int],
    image: NDArray | None = None,
    text_binary: NDArray | None = None,
    candidate_is_model: list[bool] | None = None,
) -> tuple[set[int], set[int]]:
    """Use detected balloon boxes where the flood fill fails or merges.

    - A glyph component with no valid fill whose centre lies in a balloon box
      gets that box's interior as its fill (see-through balloons).
    - A valid fill whose glyphs sit in two or more balloon boxes is split, one
      fill per box (touching balloons that the flood fill joined).
    - Of the boxes around a glyph, the smallest whose inscribed ellipse
      holds the glyph's centre wins (the smallest box when none does),
      unless it cuts the glyph's text block in two and a higher-scoring box
      holds the whole block (a stray box over part of a big see-through
      balloon).

    - Fills of one text block whose glyphs all sit in one balloon box, and
      that lie inside that box, are one balloon that a line of the art cut
      in two (a see-through balloon over a sleeve).

    Appends the box fills to `all_fills`, updates `comp_fill` in place and
    returns the indices of the box fills, of the fills that were split, and
    the cut balloons to join (see `_cut_balloon_fills`).
    """
    page_h, page_w = page_shape
    boxes = [
        b
        for b in bubbles
        if b.w * b.h <= _MAX_BUBBLE_BOX_PAGE_SHARE * page_h * page_w
    ]
    if not boxes:
        return set(), set(), []

    def block_share(box_idx: int, block: tuple[int, int, int, int]) -> float:
        b = boxes[box_idx]
        bx1, by1, bx2, by2 = block
        iw = max(0, min(b.x2, bx2) - max(b.x1, bx1))
        ih = max(0, min(b.y2, by2) - max(b.y1, by1))
        return iw * ih / max(1, (bx2 - bx1) * (by2 - by1))

    def containing_box(cid: int) -> int | None:
        cx = stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH] / 2.0
        cy = stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT] / 2.0
        hits = [i for i, b in enumerate(boxes) if b.x1 <= cx < b.x2 and b.y1 <= cy < b.y2]
        if not hits:
            return None

        def in_ellipse(i: int) -> bool:
            b = boxes[i]
            dx = (cx - (b.x1 + b.x2) / 2.0) / max(1.0, b.w / 2.0)
            dy = (cy - (b.y1 + b.y2) / 2.0) / max(1.0, b.h / 2.0)
            return dx * dx + dy * dy <= 1.0

        # Touching balloons' boxes overlap; a glyph in the overlap belongs to
        # the balloon whose round interior holds it (kaki/4: 大 of 大丈夫 in
        # the corner of the box above was read with キケン？).
        hits.sort(key=lambda i: (not in_ellipse(i), boxes[i].w * boxes[i].h))
        best = hits[0]
        block = block_boxes[int(comp_block[cid])]
        best_share = block_share(best, block)
        if best_share < _WHOLE_BLOCK_SHARE:
            for i in hits[1:]:
                if (
                    boxes[i].score <= boxes[best].score
                    or block_share(i, block) < _WHOLE_BLOCK_SHARE
                ):
                    continue
                # Never replace a lobe box with a giant outer box that wraps
                # two distinct non-overlapping balloon lobes (e.g. basaki/79's
                # stacked 孕め!! balloons), or both lobes merge into one and
                # leave the upper balloon blank.
                if _box_wraps_disjoint_lobes(i, best, boxes):
                    continue
                iw = max(
                    0,
                    min(boxes[best].x2, boxes[i].x2) - max(boxes[best].x1, boxes[i].x1),
                )
                ih = max(
                    0,
                    min(boxes[best].y2, boxes[i].y2) - max(boxes[best].y1, boxes[i].y1),
                )
                is_stray_nested = (
                    iw * ih >= _STRAY_BOX_SHARE * boxes[best].w * boxes[best].h
                )
                if best_share < _CUT_BLOCK_SHARE or is_stray_nested:
                    logger.debug(
                        "Layout: balloon box %s cuts its text block; using %s.",
                        (boxes[best].x1, boxes[best].y1, boxes[best].x2, boxes[best].y2),
                        (boxes[i].x1, boxes[i].y1, boxes[i].x2, boxes[i].y2),
                    )
                    return i
        return best

    box_fill_of: dict[int, int] = {}
    split_fill_of: dict[tuple[int, int], int] = {}

    def box_fill(box_idx: int) -> int:
        if box_idx not in box_fill_of:
            b = boxes[box_idx]
            box_fill_of[box_idx] = len(all_fills)
            all_fills.append(
                _Fill(x=b.x1, y=b.y1, mask=_box_interior(b, image, text_binary), valid=True)
            )
        return box_fill_of[box_idx]

    def split_box_fill(orig_fill_idx: int, box_idx: int) -> int:
        key = (orig_fill_idx, box_idx)
        if key not in split_fill_of:
            split_fill_of[key] = len(all_fills)
            split_fill = _split_box_fill(
                all_fills[orig_fill_idx], boxes[box_idx], image, text_binary
            )
            split_fill.split_from = orig_fill_idx
            all_fills.append(split_fill)
        return split_fill_of[key]

    comps = [int(c) for c in np.nonzero(comp_block >= 0)[0]]
    box_of = {c: containing_box(c) for c in comps}

    # Valid fills spanning several detected balloons.
    by_fill: dict[int, dict[int, int]] = {}
    fill_pixels: dict[int, int] = {}
    for c in comps:
        f = int(comp_fill[c])
        if f < 0 or not all_fills[f].valid:
            continue
        px = int(stats[c, cv2.CC_STAT_AREA])
        fill_pixels[f] = fill_pixels.get(f, 0) + px
        if box_of[c] is not None:
            per_box = by_fill.setdefault(f, {})
            per_box[box_of[c]] = per_box.get(box_of[c], 0) + px
    split_fills: set[int] = set()
    for f, per_box in by_fill.items():
        qualifying = [
            bi for bi, px in per_box.items() if px >= _MIN_SPLIT_SHARE * fill_pixels[f]
        ]
        if len(qualifying) >= 2 and any(
            not _boxes_overlap_heavily(boxes[a], boxes[b])
            and not _is_narrow_overlapping_split(boxes[a], boxes[b], page_h)
            and not _is_unpinched_overlapping_split(all_fills[f], boxes[a], boxes[b])
            for idx_a, a in enumerate(qualifying)
            for b in qualifying[idx_a + 1 :]
        ):
            split_fills.add(f)
            # Glyphs in the overlap of two split lobes (e.g. top of a column
            # in the lower lobe of a connected double-lobe balloon like
            # chotto/32's ピル飲むの) follow the rest of their vertical column.
            q_set = set(qualifying)
            f_comps = [c for c in comps if int(comp_fill[c]) == f]
            q_hits: dict[int, list[int]] = {}
            for c in f_comps:
                cx = stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] / 2.0
                cy = stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT] / 2.0
                e_hits = []
                for bi in qualifying:
                    b = boxes[bi]
                    dx = (cx - (b.x1 + b.x2) / 2.0) / max(1.0, b.w / 2.0)
                    dy = (cy - (b.y1 + b.y2) / 2.0) / max(1.0, b.h / 2.0)
                    if dx * dx + dy * dy <= 1.0:
                        e_hits.append(bi)
                q_hits[c] = e_hits
            unambig = [c for c in f_comps if len(q_hits[c]) == 1]
            for c in f_comps:
                if len(q_hits[c]) < 2 or box_of[c] not in q_set:
                    continue
                x1c = int(stats[c, cv2.CC_STAT_LEFT])
                y1c = int(stats[c, cv2.CC_STAT_TOP])
                wc = int(stats[c, cv2.CC_STAT_WIDTH])
                hc = int(stats[c, cv2.CC_STAT_HEIGHT])
                x2c, y2c = x1c + wc, y1c + hc
                votes: dict[int, int] = {}
                for u in unambig:
                    bi = q_hits[u][0]
                    if bi not in q_hits[c]:
                        continue
                    x1u = int(stats[u, cv2.CC_STAT_LEFT])
                    y1u = int(stats[u, cv2.CC_STAT_TOP])
                    wu = int(stats[u, cv2.CC_STAT_WIDTH])
                    hu = int(stats[u, cv2.CC_STAT_HEIGHT])
                    x2u, y2u = x1u + wu, y1u + hu
                    x_ov = min(x2c, x2u) - max(x1c, x1u)
                    if x_ov < 0.4 * min(wc, wu):
                        continue
                    v_gap = max(y1u - y2c, y1c - y2u, 0)
                    if v_gap <= 3.0 * max(wc, wu, hc, hu):
                        votes[bi] = votes.get(bi, 0) + int(stats[u, cv2.CC_STAT_AREA])
                if votes:
                    box_of[c] = max(votes, key=votes.__getitem__)

    fallback_ok: dict[int, bool] = {}

    def can_fallback_box(box_idx: int) -> bool:
        if box_idx not in fallback_ok:
            b = boxes[box_idx]
            if b.score >= _SURE_BUBBLE_BOX_SCORE or image is None or text_binary is None:
                fallback_ok[box_idx] = True
            else:
                fallback_ok[box_idx] = _box_has_balloon_surface(image, text_binary, b)
        return fallback_ok[box_idx]

    # A fill whose glyphs sit in one detected balloon (even if the leaked fill
    # also swallowed unboxed outside SFX from another block, e.g. almarosso/37's
    # オラ！ leaking into ネニュッ!!) but which spreads far outside it leaked
    # through the outline: clip it to the box and detach any outside glyphs.
    for f, per_box in by_fill.items():
        if f in split_fills or len(per_box) != 1:
            continue
        box_idx = next(iter(per_box))
        has_outside = sum(per_box.values()) < fill_pixels[f]
        if has_outside:
            if not can_fallback_box(box_idx) or per_box[box_idx] < 80:
                continue
            f_comps = [c for c in comps if int(comp_fill[c]) == f]
            in_blocks = {
                int(comp_block[c]) for c in f_comps if box_of[c] == box_idx
            }
            # Never split a single text block in two: every block inside this
            # box must sit >= 80% inside it before detaching outside blocks.
            cuts_block = False
            for bi in in_blocks:
                b_comps = [c for c in f_comps if int(comp_block[c]) == bi]
                b_tot = sum(int(stats[c, cv2.CC_STAT_AREA]) for c in b_comps)
                b_in = sum(
                    int(stats[c, cv2.CC_STAT_AREA])
                    for c in b_comps
                    if box_of[c] == box_idx
                )
                if b_in < 0.80 * max(1, b_tot):
                    cuts_block = True
                    break
            if cuts_block:
                continue
        clipped = _clip_fill_to_box(all_fills[f], box_idx, boxes)
        if clipped is not None:
            all_fills[f] = clipped
            if has_outside:
                for c in comps:
                    if int(comp_fill[c]) == f and box_of[c] != box_idx:
                        comp_fill[c] = -1

    # Boxes that already have a valid non-split flood fill are solid-outline
    # balloons (not see-through): an un-filled glyph grazing the outer edge of
    # such a box across the balloon border (e.g. dotei2/15's detached ッ stroke
    # beside わ、私もよ) must not get a synthetic box_fill that pulls it inside.
    valid_fill_of_box: dict[int, list[int]] = {}
    valid_blocks_of_box: dict[int, set[int]] = {}
    for f, per_box in by_fill.items():
        if f in split_fills or not all_fills[f].valid:
            continue
        for bi, px in per_box.items():
            if px >= _MIN_SPLIT_SHARE * fill_pixels[f]:
                valid_fill_of_box.setdefault(bi, []).append(f)
    for c in comps:
        f = int(comp_fill[c])
        b_idx = box_of[c]
        if b_idx is not None and f in valid_fill_of_box.get(b_idx, ()):
            valid_blocks_of_box.setdefault(b_idx, set()).add(int(comp_block[c]))

    for c in comps:
        box_idx = box_of[c]
        if box_idx is None:
            continue
        f = int(comp_fill[c])
        if f in split_fills:
            comp_fill[c] = split_box_fill(f, box_idx)
        elif (f < 0 or not all_fills[f].valid) and can_fallback_box(box_idx):
            existing = valid_fill_of_box.get(box_idx)
            if existing:
                # Only attach if the glyph touches an existing valid fill of
                # this balloon (within 2 px), OR belongs to the same text block
                # and sits well inside the balloon's inset ellipse (e.g.
                # takemama/41's を。 sitting below a translucent wainscot line
                # that blocked the upper flood fill).
                cx1_c = int(stats[c, cv2.CC_STAT_LEFT])
                cy1_c = int(stats[c, cv2.CC_STAT_TOP])
                cx2_c = cx1_c + int(stats[c, cv2.CC_STAT_WIDTH])
                cy2_c = cy1_c + int(stats[c, cv2.CC_STAT_HEIGHT])
                matched_fill: int | None = None
                for ef_idx in existing:
                    ef = all_fills[ef_idx]
                    ef_h, ef_w = ef.mask.shape[:2]
                    ox1 = max(ef.x, cx1_c - 2)
                    oy1 = max(ef.y, cy1_c - 2)
                    ox2 = min(ef.x + ef_w, cx2_c + 2)
                    oy2 = min(ef.y + ef_h, cy2_c + 2)
                    if ox2 <= ox1 or oy2 <= oy1:
                        continue
                    if np.any(ef.mask[oy1 - ef.y : oy2 - ef.y, ox1 - ef.x : ox2 - ef.x]):
                        matched_fill = ef_idx
                        break
                if matched_fill is not None:
                    comp_fill[c] = matched_fill
                elif int(comp_block[c]) in valid_blocks_of_box.get(box_idx, ()):
                    b = boxes[box_idx]
                    ccx = (cx1_c + cx2_c) / 2.0
                    ccy = (cy1_c + cy2_c) / 2.0
                    dx = (ccx - (b.x1 + b.x2) / 2.0) / max(1.0, b.w * 0.44)
                    dy = (ccy - (b.y1 + b.y2) / 2.0) / max(1.0, b.h * 0.44)
                    if dx * dx + dy * dy <= 1.0:
                        comp_fill[c] = box_fill(box_idx)
            else:
                # A residual mask-only glyph (not part of any YOLO text block)
                # sitting in the empty corner outside a balloon box's ellipse
                # belongs to adjacent art/SFX (e.g. kairoudou/54's ゅ of
                # どちゅっ♡ at ell_d2=1.76 outside ううっ 出る！), not the balloon.
                bi_c = int(comp_block[c])
                is_residual = (
                    candidate_is_model is not None
                    and 0 <= bi_c < len(candidate_is_model)
                    and not candidate_is_model[bi_c]
                )
                if is_residual:
                    b = boxes[box_idx]
                    ccx = stats[c, cv2.CC_STAT_LEFT] + stats[c, cv2.CC_STAT_WIDTH] / 2.0
                    ccy = stats[c, cv2.CC_STAT_TOP] + stats[c, cv2.CC_STAT_HEIGHT] / 2.0
                    dx = (ccx - (b.x1 + b.x2) / 2.0) / max(1.0, b.w / 2.0)
                    dy = (ccy - (b.y1 + b.y2) / 2.0) / max(1.0, b.h / 2.0)
                    if dx * dx + dy * dy > 1.05:
                        continue
                comp_fill[c] = box_fill(box_idx)
    for f in split_fills:
        all_fills[f].valid = False
    if split_fills:
        logger.debug("Layout: split %d fill(s) across detected balloons.", len(split_fills))
    return (
        set(box_fill_of.values()) | set(split_fill_of.values()),
        split_fills,
        _cut_balloon_fills(comps, box_of, boxes, all_fills, comp_fill, comp_block),
    )


def _cut_balloon_fills(
    comps: list[int],
    box_of: dict[int, int | None],
    boxes: list[DetectedBlock],
    all_fills: list[_Fill],
    comp_fill: NDArray,
    comp_block: NDArray,
) -> list[tuple[set[int], int]]:
    """Groups of fills that are one balloon cut in two by a line of the art.

    The detector boxes one balloon's text as one block. When all of a block's
    glyphs sit in one balloon box but in several fills that each lie inside
    that box, the fills are parts of that balloon: futari/37's わかった？ was
    split by a sleeve line into わか and った？, translated as two lines.
    Returns (pieces, bridge) pairs: the fill indices of the pieces, and of
    the box's interior, appended to `all_fills` to bridge the line between
    them so the text is not fitted into one piece.
    """
    by_block: dict[int, list[int]] = {}
    for c in comps:
        by_block.setdefault(int(comp_block[c]), []).append(c)
    groups: list[tuple[set[int], int]] = []
    for cs in by_block.values():
        hit = {box_of[c] for c in cs}
        if len(hit) != 1 or None in hit:
            continue
        box = boxes[next(iter(hit))]
        fills = {int(comp_fill[c]) for c in cs if comp_fill[c] >= 0 and all_fills[int(comp_fill[c])].valid}
        if len(fills) < 2:
            continue
        rect = _Fill(x=box.x1, y=box.y1, mask=np.zeros((box.h, box.w), dtype=bool), valid=True)
        if all(_share_inside_box(all_fills[f], rect) >= _JOIN_FILL_SHARE_IN_BOX for f in fills):
            logger.debug(
                "Layout: joined %d fills of one text block in balloon box %s.",
                len(fills),
                (box.x1, box.y1, box.x2, box.y2),
            )
            groups.append((fills, len(all_fills)))
            all_fills.append(_Fill(x=box.x1, y=box.y1, mask=_box_interior(box), valid=True))
    return groups


def _mask_overlap(a: BubbleMask, b: BubbleMask) -> int:
    ix1, iy1 = max(a.x, b.x), max(a.y, b.y)
    ix2, iy2 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    sub_a = a.mask[iy1 - a.y : iy2 - a.y, ix1 - a.x : ix2 - a.x] > 0
    sub_b = b.mask[iy1 - b.y : iy2 - b.y, ix1 - b.x : ix2 - b.x] > 0
    return int(np.count_nonzero(sub_a & sub_b))


def _demote_surfaces_containing_balloons(groups: list[TextGroup]) -> None:
    """A balloon never contains another balloon.

    When one "balloon" swallows most of another one, it is really a plain
    surface (wall, sheet, sky) that happens to hold lettering - keep that unit
    as free text so it cannot claim render space from the real balloons.
    """
    bubbles = [g for g in groups if g.bubble is not None]
    areas = {id(g): g.bubble.area for g in bubbles}
    demote: set[int] = set()
    for outer in bubbles:
        for inner in bubbles:
            if inner is outer or areas[id(outer)] <= 1.5 * areas[id(inner)]:
                continue
            if _mask_overlap(outer.bubble, inner.bubble) >= 0.5 * areas[id(inner)]:
                demote.add(id(outer))
                break
    for g in groups:
        if id(g) in demote:
            g.bubble = None


def _absorb_text_inside_balloons(groups: list[TextGroup]) -> list[TextGroup]:
    """Merge balloon-less units whose glyphs lie inside another unit's balloon.

    Happens when the detector boxes part of a balloon's text separately and
    only one part's fill was conclusive: it is all the same balloon.
    """
    bubbles = [g for g in groups if g.bubble is not None]
    if not bubbles:
        return groups
    absorbed: set[int] = set()
    for g in groups:
        if g.bubble is not None:
            continue
        ys, xs = np.nonzero(g.text_mask)
        if ys.size == 0:
            continue
        px, py = xs + g.x1, ys + g.y1
        for host in bubbles:
            b = host.bubble
            inb = (px >= b.x) & (px < b.x + b.w) & (py >= b.y) & (py < b.y + b.h)
            if not np.any(inb):
                continue
            hits = int(np.count_nonzero(b.mask[py[inb] - b.y, px[inb] - b.x] > 0))
            if hits >= 0.5 * ys.size:
                _merge_group_into(host, g)
                absorbed.add(id(g))
                break
    return [g for g in groups if id(g) not in absorbed]


def _primary_balloon_box(
    group: TextGroup, boxes: list[DetectedBlock]
) -> int | None:
    """Index of the smallest detected balloon box covering most of ``group``'s glyphs."""
    if not boxes:
        return None
    ys, xs = np.nonzero(group.text_mask)
    if ys.size == 0:
        return None
    px, py = xs + group.x1, ys + group.y1
    best: int | None = None
    best_area = float("inf")
    for idx, b in enumerate(boxes):
        inside = (px >= b.x1) & (px < b.x2) & (py >= b.y1) & (py < b.y2)
        if float(np.mean(inside)) >= 0.5 and b.w * b.h < best_area:
            best = idx
            best_area = float(b.w * b.h)
    return best


def _glyph_masks_near(a: TextGroup, b: TextGroup, margin: int = 12) -> bool:
    """True when ``a`` and ``b``'s actual glyph pixels come within ``margin`` px."""
    ix1 = max(a.x1 - margin, b.x1 - margin)
    iy1 = max(a.y1 - margin, b.y1 - margin)
    ix2 = min(a.x2 + margin, b.x2 + margin)
    iy2 = min(a.y2 + margin, b.y2 + margin)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    canvas_a = np.zeros((iy2 - iy1, ix2 - ix1), dtype=np.uint8)
    canvas_b = np.zeros((iy2 - iy1, ix2 - ix1), dtype=np.uint8)
    ax1, ay1 = max(a.x1, ix1), max(a.y1, iy1)
    ax2, ay2 = min(a.x2, ix2), min(a.y2, iy2)
    if ax2 > ax1 and ay2 > ay1:
        canvas_a[ay1 - iy1 : ay2 - iy1, ax1 - ix1 : ax2 - ix1] = a.text_mask[
            ay1 - a.y1 : ay2 - a.y1, ax1 - a.x1 : ax2 - a.x1
        ]
    bx1, by1 = max(b.x1, ix1), max(b.y1, iy1)
    bx2, by2 = min(b.x2, ix2), min(b.y2, iy2)
    if bx2 > bx1 and by2 > by1:
        canvas_b[by1 - iy1 : by2 - iy1, bx1 - ix1 : bx2 - ix1] = b.text_mask[
            by1 - b.y1 : by2 - b.y1, bx1 - b.x1 : bx2 - b.x1
        ]
    if not np.any(canvas_a) or not np.any(canvas_b):
        return False
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    return bool(np.any((cv2.dilate(canvas_a, k) > 0) & (canvas_b > 0)))


def _merge_split_columns(
    groups: list[TextGroup],
    bubbles: list[DetectedBlock] | None = None,
    page_shape: tuple[int, int] | None = None,
) -> list[TextGroup]:
    """Re-join lettering that the detector cut in two.

    Two units whose text boxes overlap, or that continue the same vertical
    column (or horizontal line) with almost no gap, are one sentence.
    Distinct balloons are separated by their outlines and some air, so the
    gap test keeps them apart; column continuations whose balloons are
    disjoint are never joined, and overlapping text boxes in disjoint
    balloons are only joined when their glyphs actually touch across the cut
    and do not sit in separate non-overlapping detected balloons.
    """
    valid_boxes: list[DetectedBlock] = []
    if bubbles and page_shape is not None:
        max_area = _MAX_BUBBLE_BOX_PAGE_SHARE * page_shape[0] * page_shape[1]
        valid_boxes = [b for b in bubbles if b.w * b.h <= max_area]
    merged = True
    while merged:
        merged = False
        for a in groups:
            for b in groups:
                if a is b:
                    continue
                if (
                    a.bubble is not None
                    and b.bubble is not None
                    and a.bubble.split_from is not None
                    and a.bubble.split_from == b.bubble.split_from
                ):
                    continue
                relation = _continues_line(a, b)
                if relation is None:
                    continue
                if a.bubble is not None and b.bubble is not None:
                    small = min(a.bubble.area, b.bubble.area)
                    disjoint_bubbles = _mask_overlap(a.bubble, b.bubble) < 0.15 * small
                    if relation == "line" and disjoint_bubbles:
                        continue
                    if relation == "overlap" and disjoint_bubbles:
                        box_a = _primary_balloon_box(a, valid_boxes)
                        box_b = _primary_balloon_box(b, valid_boxes)
                        if (
                            box_a is not None
                            and box_b is not None
                            and box_a != box_b
                            and not _boxes_overlap_heavily(
                                valid_boxes[box_a], valid_boxes[box_b]
                            )
                        ):
                            continue
                        if not _glyph_masks_near(a, b):
                            continue
                bubble_b = b.bubble
                _merge_group_into(a, b)
                if bubble_b is not None:
                    a.bubble = (
                        _include_text_footprint(bubble_b, a.text_mask, a.x1, a.y1)
                        if a.bubble is None
                        else _union_bubble_masks(a.bubble, bubble_b)
                    )
                groups = [g for g in groups if g is not b]
                merged = True
                break
            if merged:
                break
    return groups


def _merge_narrow_overlapping_balloons(
    groups: list[TextGroup], page_h: int
) -> list[TextGroup]:
    """Merge pairs of ultra-narrow overlapping vertical pill balloons.

    Some manga split one short sentence across two overlapping thin vertical
    capsules (~30-40 px wide each on a ~1000 px page, e.g. karamitsuku/55's
    handwritten red balloons).  Each capsule alone holds at most 2-3 English
    letters at the readable minimum font size, so balloon rendering fails and
    OCR misreads the split halves.  Merging them gives OCR the full sentence
    and gives the renderer a ~60 px interior that fits shortened English.
    """
    min_font = max(12, int(round(page_h * 0.008)))
    max_narrow_w = max(48, int(round(4.0 * min_font)))
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(groups):
            if a.bubble is None or a.bubble.w >= max_narrow_w:
                continue
            if a.bubble.h < 1.8 * a.bubble.w:
                continue
            for j in range(i + 1, len(groups)):
                b = groups[j]
                if b.bubble is None or b.bubble.w >= max_narrow_w:
                    continue
                if b.bubble.h < 1.8 * b.bubble.w:
                    continue
                ab, bb = a.bubble, b.bubble
                ix = min(ab.x + ab.w, bb.x + bb.w) - max(ab.x, bb.x)
                iy = min(ab.y + ab.h, bb.y + bb.h) - max(ab.y, bb.y)
                if ix < 0.15 * min(ab.w, bb.w) or iy < 0.40 * min(ab.h, bb.h):
                    continue
                union_w = max(ab.x + ab.w, bb.x + bb.w) - min(ab.x, bb.x)
                if union_w < max(ab.w, bb.w) + 0.25 * min(ab.w, bb.w):
                    continue
                bubble_b = b.bubble
                _merge_group_into(a, b)
                a.bubble = _union_bubble_masks(a.bubble, bubble_b)
                logger.debug(
                    "Layout: merged overlapping narrow balloons (%dx%d + %dx%d -> %dx%d).",
                    ab.w,
                    ab.h,
                    bb.w,
                    bb.h,
                    a.bubble.w,
                    a.bubble.h,
                )
                groups = [g for g in groups if g is not b]
                merged = True
                break
            if merged:
                break
    return groups


def _demote_unboxed_art_fills(
    image: NDArray,
    text_binary: NDArray,
    all_fills: list[_Fill],
    box_fills: set[int],
    box_fill_wrappers: list[_Fill],
) -> None:
    """Invalidate unboxed flood fills over shaded/tinted clothing or walls.

    Flood fills inside RT-DETR-v2 balloon boxes (including translucent or
    pastel balloons) and compact closed white balloons stay intact.  Unboxed
    fills that are neither boxed nor closed white balloons are only kept when
    their surface is genuinely flat, achromatic white paper (or flat black),
    not beige clothing, shaded walls, or textured art.
    """
    page_h = image.shape[0]
    dilate7 = np.ones((7, 7), np.uint8)
    for fi, fill in enumerate(all_fills):
        if not fill.valid or fill.area == 0 or fi in box_fills:
            continue
        if any(_share_inside_box(fill, bw) >= 0.50 for bw in box_fill_wrappers):
            continue
        ys, xs = np.nonzero(fill.mask)
        if ys.size == 0:
            continue
        mx1, my1 = int(xs.min()), int(ys.min())
        mx2, my2 = int(xs.max()) + 1, int(ys.max()) + 1
        tight_mask = fill.mask[my1:my2, mx1:mx2].astype(np.uint8) * 255
        tight_bubble = BubbleMask(x=fill.x + mx1, y=fill.y + my1, mask=tight_mask)
        if _is_closed_white_balloon(image, tight_bubble, page_h):
            continue
        fx1, fy1 = tight_bubble.x, tight_bubble.y
        fx2, fy2 = fx1 + tight_bubble.w, fy1 + tight_bubble.h
        roi = image[fy1:fy2, fx1:fx2]
        tm_d = cv2.dilate(text_binary[fy1:fy2, fx1:fx2], dilate7) > 0
        surf = (tight_mask > 0) & ~tm_d
        if int(np.count_nonzero(surf)) < 16:
            continue
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)[surf]
        sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1][surf]
        med_gray = float(np.median(gray))
        gray_p10, gray_p90 = (float(v) for v in np.percentile(gray, (10, 90)))
        gray_std = float(np.std(gray))
        sat_med, sat_p90 = (float(v) for v in np.percentile(sat, (50, 90)))
        is_flat_black = (
            med_gray <= 60.0
            and sat_med <= 15.0
            and (gray_p90 - gray_p10) <= 25.0
            and gray_std <= 20.0
        )
        is_flat_white = (
            med_gray >= 238.0
            and sat_med <= 10.0
            and sat_p90 <= 20.0
            and (gray_p90 - gray_p10) <= 20.0
            and gray_std <= 18.0
        )
        if not (is_flat_white or is_flat_black):
            fill.valid = False
            logger.debug(
                "Layout: demoted unboxed shaded/tinted surface fill "
                "(%d px, gray=%.0f±%.1f, sat=%.0f/%.0f).",
                fill.area,
                med_gray,
                gray_std,
                sat_med,
                sat_p90,
            )


def _is_closed_white_balloon(
    image: NDArray, bubble: BubbleMask, page_h: int
) -> bool:
    """True when an unboxed flood fill is visibly a compact white speech balloon.

    RT-DETR-v2 sometimes misses crisp black-outlined SFX balloons (almarosso/12's
    ゴクッ) or tiny white oval moan balloons (pentacle/52's はぁ).  A plain white
    panel wall (kaki/56's ちゅぷっ) is larger, irregular (fill ratio < 0.65), and
    lacks a closed contrast ring around its perimeter.
    """
    if bubble.w < 16 or bubble.h < 16:
        return False
    fill_ratio = float(bubble.area) / max(1, bubble.w * bubble.h)
    if fill_ratio < 0.65:
        return False
    h, w = image.shape[:2]
    pad = 6
    x1, y1 = max(0, bubble.x - pad), max(0, bubble.y - pad)
    x2, y2 = min(w, bubble.x + bubble.w + pad), min(h, bubble.y + bubble.h + pad)
    local_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    local_mask[
        bubble.y - y1 : bubble.y + bubble.h - y1,
        bubble.x - x1 : bubble.x + bubble.w - x1,
    ] = (bubble.mask > 0).astype(np.uint8) * 255
    outer = (cv2.dilate(local_mask, np.ones((7, 7), np.uint8)) > 0) & ~(local_mask > 0)
    inner = local_mask > 0
    if not np.any(outer) or not np.any(inner):
        return False
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    med_in = float(np.median(gray[inner]))
    if med_in < 230.0:
        return False
    step_ring = float(np.mean((med_in - gray[outer].astype(np.float32)) >= 35.0))
    if step_ring >= 0.75:
        return True
    small_limit = max(90, int(round(page_h * 0.08)))
    if med_in >= 240.0 and max(bubble.w, bubble.h) <= small_limit and step_ring >= 0.55:
        return True
    # Thin 1-px black-outlined small balloons sitting over a white background
    # (e.g. kaki/56's はっ, kaki/83's blue はー… over a bright window) dilute a
    # 7x7 outer ring with white background pixels; check whether the immediate
    # 1-px perimeter has dark outline ink within 2 px.
    compact_limit = max(120, int(round(page_h * 0.10)))
    if max(bubble.w, bubble.h) <= compact_limit:
        rim1 = (cv2.dilate(local_mask, np.ones((3, 3), np.uint8)) > 0) & ~inner
        if np.any(rim1):
            min_near = cv2.erode(gray, np.ones((5, 5), np.uint8))
            rim_dark = float(
                np.mean((med_in - min_near[rim1].astype(np.float32)) >= 35.0)
            )
            if rim_dark >= 0.70:
                return True
    return False


def _mark_confirmed_balloons(
    groups: list[TextGroup],
    bubbles: list[DetectedBlock],
    page_shape: tuple[int, int],
    image: NDArray | None = None,
) -> None:
    """Tag each balloon with whether a detected balloon box or closed outline confirms it.

    A flood fill over a plain white panel wall (kaki/56's handwritten ちゅぷっ
    SFX) produces a valid-looking ``BubbleMask`` without any speech balloon
    around it.  Marking those as unconfirmed lets the OCR gate apply the
    stricter lettering/SFX confidence floor and style inference to them while
    real balloons (boxed by RT-DETR-v2 or bounded by a closed bright outline)
    keep the relaxed balloon floor.
    """
    page_h, page_w = page_shape
    valid_boxes = [
        b
        for b in bubbles
        if b.w * b.h <= _MAX_BUBBLE_BOX_PAGE_SHARE * page_h * page_w
    ]
    for g in groups:
        if g.bubble is None:
            continue
        ys, xs = np.nonzero(g.text_mask)
        if ys.size == 0:
            g.bubble.confirmed = False
            continue
        px, py = xs + g.x1, ys + g.y1
        covered = np.zeros(ys.size, dtype=bool)
        for b in valid_boxes:
            covered |= (px >= b.x1) & (px < b.x2) & (py >= b.y1) & (py < b.y2)
        if float(np.mean(covered)) >= 0.5:
            g.bubble.confirmed = True
        elif image is not None and _is_closed_white_balloon(image, g.bubble, page_h):
            g.bubble.confirmed = True
        else:
            g.bubble.confirmed = False


def _recover_unmasked_balloon_ink(
    groups: list[TextGroup], image: NDArray, page_text_binary: NDArray
) -> None:
    """Recover unmasked glyph strokes inside clean/gradient balloons before OCR.

    The detector mask occasionally drops part of a balloon's text (futari/18:
    orange `ーン` below `ピンポ`; futari/45: blue `ン` in a lavender-gradient
    balloon and pink `ッ` inside translucent balloons), leaving those
    characters out of OCR and unerased below the English translation.  Inside
    a plain-paper balloon (or a locally smooth gradient/translucent balloon
    for chromatic ink), any isolated stroke matching the unit's ink colour and
    surrounded by clean paper is added to the group's text mask (and its
    bubble footprint).
    """
    if not groups:
        return
    page_h, page_w = image.shape[:2]
    erode7 = np.ones((7, 7), np.uint8)
    erode3 = np.ones((3, 3), np.uint8)
    dilate9 = np.ones((9, 9), np.uint8)
    dilate11 = np.ones((11, 11), np.uint8)
    for g in groups:
        b = g.bubble
        if b is None or not b.confirmed or b.w < 16 or b.h < 16:
            continue
        roi = image[b.y : b.y + b.h, b.x : b.x + b.w]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)

        tm = np.zeros((b.h, b.w), dtype=bool)
        ix1, iy1 = max(g.x1, b.x), max(g.y1, b.y)
        ix2, iy2 = min(g.x2, b.x + b.w), min(g.y2, b.y + b.h)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        tm[iy1 - b.y : iy2 - b.y, ix1 - b.x : ix2 - b.x] = (
            g.text_mask[iy1 - g.y1 : iy2 - g.y1, ix1 - g.x1 : ix2 - g.x1] > 0
        )
        page_text = page_text_binary[b.y : b.y + b.h, b.x : b.x + b.w] > 0

        inside = cv2.erode(b.mask, erode7) > 0
        paper_sel = inside & ~page_text
        if int(np.count_nonzero(paper_sel)) < 30:
            continue
        paper_lab = np.median(lab[paper_sel], axis=0)
        global_dist = np.linalg.norm(lab - paper_lab, axis=2)

        bg_k = min(31, max(15, int(round(min(b.w, b.h) * 0.25)) | 1))
        bg_lab = cv2.cvtColor(cv2.medianBlur(roi, bg_k), cv2.COLOR_BGR2Lab).astype(
            np.float32
        )
        local_dist = np.linalg.norm(lab - bg_lab, axis=2)

        fg_in_tm = tm & (np.maximum(global_dist, local_dist) > 25.0)
        if int(np.count_nonzero(fg_in_tm)) < 20:
            continue
        chroma_map = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
        fg_chroma = fg_in_tm & (chroma_map >= 25.0)
        if (
            int(np.count_nonzero(fg_chroma)) >= 20
            and int(np.count_nonzero(fg_chroma)) >= 0.25 * int(np.count_nonzero(fg_in_tm))
        ):
            ink_lab = np.median(lab[fg_chroma], axis=0)
        else:
            ink_lab = np.median(lab[fg_in_tm], axis=0)
        ink_chroma = float(np.hypot(ink_lab[1] - 128.0, ink_lab[2] - 128.0))
        chromatic = ink_chroma >= 25.0

        # Exclude unmasked strokes of the same ink colour when measuring paper
        # flatness so a large missed character (e.g. futari/45's blue ン) does
        # not make a smooth balloon look noisy.
        ink_dist = np.linalg.norm(lab - ink_lab, axis=2)
        non_ink_paper = paper_sel & ~(
            cv2.dilate((ink_dist < 32.0).astype(np.uint8), dilate9) > 0
        )
        flat_sel = non_ink_paper if int(np.count_nonzero(non_ink_paper)) >= 30 else paper_sel
        global_clean = float(np.mean(global_dist[flat_sel] < 22.0))
        plain_paper = global_clean >= 0.85
        if not plain_paper:
            if not chromatic:
                continue
            local_clean = float(np.mean(local_dist[flat_sel] < 18.0))
            local_p75 = float(np.percentile(local_dist[flat_sel], 75))
            if local_clean < 0.80 or local_p75 > 12.0:
                continue

        other_text = page_text & ~tm
        if chromatic:
            if plain_paper:
                # Unmasked coloured glyphs can indent the flood fill; search the
                # inset bubble box and rely on the surrounding paper ring to reject
                # art outside the balloon outline.
                search = np.zeros((b.h, b.w), dtype=bool)
                margin = min(6, max(2, min(b.w, b.h) // 16))
                search[margin : b.h - margin, margin : b.w - margin] = True
            else:
                # Translucent/gradient balloons over art: stay strictly inside
                # the segmented balloon interior so coloured art is never grabbed.
                search = b.mask > 0
            min_ring_paper = 0.55
            edge_band = ~(cv2.erode(search.astype(np.uint8), erode3) > 0)
            cand = (
                (ink_dist < 32.0)
                & (chroma_map >= max(25.0, ink_chroma * 0.5))
                & search
                & ~other_text
                & ~tm
            )
        else:
            search = inside
            min_ring_paper = 0.70
            edge_band = ~(cv2.erode(inside.astype(np.uint8), erode3) > 0)
            cand = (ink_dist < 32.0) & search & ~other_text

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            cand.astype(np.uint8), connectivity=8
        )
        added_mask = np.zeros((b.h, b.w), dtype=np.uint8)
        added_count = 0
        for c in range(1, count):
            cx, cy, cw, ch, area = (int(v) for v in stats[c])
            piece = labels == c
            if chromatic:
                in_bubble = float(np.mean(b.mask[piece] > 0)) >= 0.70
                if in_bubble:
                    if area < 16 or min(cw, ch) < 4:
                        continue
                elif area < 40 or min(cw, ch) < 5:
                    continue
            else:
                if area < 40 or min(cw, ch) < 5:
                    continue
                if np.any(piece & tm):
                    continue
            if edge_band is not None and np.any(piece & edge_band):
                continue
            piece_u8 = piece.astype(np.uint8)
            ring = (cv2.dilate(piece_u8, dilate11) > 0) & ~(
                cv2.dilate(piece_u8, erode3) > 0
            )
            if chromatic:
                ring &= ~tm & ~cand
            if not np.any(ring):
                continue
            if plain_paper:
                ring_clean = float(np.mean(global_dist[ring] < 28.0))
            else:
                ring_clean = float(
                    np.mean((global_dist[ring] < 28.0) | (local_dist[ring] < 22.0))
                )
            if ring_clean < min_ring_paper:
                continue
            added_mask[piece] = 255
            added_count += 1

        if added_count == 0:
            continue

        # Match detector-mask padding around strokes so anti-aliased edges erase cleanly.
        added_mask = cv2.dilate(added_mask, erode3)
        ays, axs = np.nonzero(added_mask)
        ax1, ay1 = b.x + int(axs.min()), b.y + int(ays.min())
        ax2, ay2 = b.x + int(axs.max()) + 1, b.y + int(ays.max()) + 1
        nx1, ny1 = max(0, min(g.x1, ax1)), max(0, min(g.y1, ay1))
        nx2, ny2 = min(page_w, max(g.x2, ax2)), min(page_h, max(g.y2, ay2))
        merged_mask = np.zeros((ny2 - ny1, nx2 - nx1), dtype=np.uint8)
        merged_mask[g.y1 - ny1 : g.y2 - ny1, g.x1 - nx1 : g.x2 - nx1] = g.text_mask
        sub_added = added_mask[ay1 - b.y : ay2 - b.y, ax1 - b.x : ax2 - b.x]
        dst = merged_mask[ay1 - ny1 : ay2 - ny1, ax1 - nx1 : ax2 - nx1]
        np.maximum(dst, sub_added, out=dst)
        g.x1, g.y1, g.x2, g.y2 = nx1, ny1, nx2, ny2
        g.text_mask = merged_mask
        g.bubble = _include_text_footprint(b, merged_mask, nx1, ny1)
        logger.debug(
            "Layout: recovered %d unmasked ink stroke(s) inside balloon at (%d,%d).",
            added_count,
            b.x,
            b.y,
        )


_MIN_UNMASKED_BALLOON_SCORE = 0.80


def _recover_unmasked_balloon_groups(
    groups: list[TextGroup],
    image: NDArray,
    page_text_binary: NDArray,
    bubbles: list[DetectedBlock],
) -> None:
    """Create units for high-confidence balloons whose text the mask missed.

    ``comic-text-detector`` occasionally leaves ``text_mask`` completely empty
    inside a small or coloured-ink speech balloon that RT-DETR-v2 detected
    confidently (e.g. futari/59's pink ``ん？`` balloon at score 0.956).
    Inside an unclaimed smooth-paper balloon, isolated interior ink strokes
    that do not touch the eroded border become a new ``TextGroup`` so OCR and
    translation can handle them; blank or dot-only balloons are safely skipped
    or filtered after OCR.
    """
    if not bubbles:
        return
    page_h, page_w = image.shape[:2]
    max_box_area = _MAX_BUBBLE_BOX_PAGE_SHARE * page_h * page_w
    dilate7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    erode3 = np.ones((3, 3), np.uint8)

    for box in bubbles:
        if (
            box.score < _MIN_UNMASKED_BALLOON_SCORE
            or box.w < 24
            or box.h < 24
            or box.w * box.h > max_box_area
        ):
            continue
        x1, y1 = max(0, box.x1), max(0, box.y1)
        x2, y2 = min(page_w, box.x2), min(page_h, box.y2)
        if x2 - x1 < 24 or y2 - y1 < 24:
            continue

        already_claimed = False
        for g in groups:
            if g.bubble is not None:
                gb = g.bubble
                ix = min(x2, gb.x + gb.w) - max(x1, gb.x)
                iy = min(y2, gb.y + gb.h) - max(y1, gb.y)
                if ix > 0 and iy > 0 and ix * iy >= 0.15 * min((x2 - x1) * (y2 - y1), gb.w * gb.h):
                    already_claimed = True
                    break
            ix = min(x2, g.x2) - max(x1, g.x1)
            iy = min(y2, g.y2) - max(y1, g.y1)
            if ix > 0 and iy > 0 and ix * iy >= 0.25 * max(1, g.w * g.h):
                already_claimed = True
                break
        if already_claimed:
            continue

        ellipse = _box_interior(box)[y1 - box.y1 : y2 - box.y1, x1 - box.x1 : x2 - box.x1]
        erode_r = max(3, int(round(min(box.w, box.h) * 0.08)))
        ek = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1)
        )
        inner = cv2.erode(ellipse.astype(np.uint8) * 255, ek) > 0
        inner_area = int(np.count_nonzero(inner))
        if inner_area < 64:
            continue
        if int(np.count_nonzero((page_text_binary[y1:y2, x1:x2] > 0) & inner)) >= 40:
            continue

        roi = image[y1:y2, x1:x2]
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2Lab).astype(np.float32)
        bg_k = min(31, max(15, int(round(min(box.w, box.h) * 0.25)) | 1))
        bg_lab = cv2.cvtColor(cv2.medianBlur(roi, bg_k), cv2.COLOR_BGR2Lab).astype(
            np.float32
        )
        dist = np.linalg.norm(lab - bg_lab, axis=2)

        # Smooth paper (opaque or translucent over gradients) stays locally flat.
        if float(np.percentile(dist[inner], 75)) > 12.0:
            continue

        ink = ((dist >= 38.0) & inner).astype(np.uint8)
        inner_edge = inner & ~(cv2.erode(inner.astype(np.uint8) * 255, erode3) > 0)
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        kept = np.zeros_like(ink)
        kept_area = 0
        for cid in range(1, n_cc):
            area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if area < 12:
                continue
            piece = cc_labels == cid
            if np.any(piece & inner_edge):
                continue
            kept[piece] = 255
            kept_area += area
        if kept_area < 30 or kept_area > 0.40 * inner_area:
            continue

        dilated = cv2.dilate(kept, dilate7)
        dilated &= ellipse.astype(np.uint8) * 255
        ys, xs = np.nonzero(dilated)
        if ys.size == 0:
            continue
        ly1, ly2 = int(ys.min()), int(ys.max()) + 1
        lx1, lx2 = int(xs.min()), int(xs.max()) + 1
        gmask = dilated[ly1:ly2, lx1:lx2].copy()
        bubble = BubbleMask(
            x=x1,
            y=y1,
            mask=ellipse.astype(np.uint8) * 255,
            confirmed=True,
        )
        groups.append(
            TextGroup(
                x1=x1 + lx1,
                y1=y1 + ly1,
                x2=x1 + lx2,
                y2=y1 + ly2,
                text_mask=gmask,
                bubble=bubble,
                component_ids=[],
            )
        )
        logger.debug(
            "Layout: recovered unmasked text inside detected balloon (%d,%d,%dx%d, score=%.2f).",
            box.x1,
            box.y1,
            box.w,
            box.h,
            box.score,
        )


def _recover_unmasked_block_balloons(
    groups: list[TextGroup],
    image: NDArray,
    page_text_binary: NDArray,
    blocks: list[DetectedBlock],
) -> None:
    """Recover unmasked YOLO text blocks sitting inside closed small balloons.

    When comic-text-detector's block head confidently boxes tiny text inside a
    small speech balloon (e.g. kaki/96's ふー or kaki/56's はっ) but its seg
    mask leaves zero pixels there and RT-DETR-v2 misses the tiny oval, flood-
    fill the enclosing closed bright balloon and extract its interior strokes.
    """
    if not blocks:
        return
    page_h, page_w = image.shape[:2]
    max_area = 0.04 * page_h * page_w
    dilate7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    erode3 = np.ones((3, 3), np.uint8)

    for blk in blocks:
        if blk.score < 0.55 or blk.w < 8 or blk.h < 12:
            continue
        bx1, by1 = max(0, blk.x1), max(0, blk.y1)
        bx2, by2 = min(page_w, blk.x2), min(page_h, blk.y2)
        if bx2 <= bx1 or by2 <= by1:
            continue
        if int(np.count_nonzero(page_text_binary[by1:by2, bx1:bx2] > 0)) >= 20:
            continue
        if any(
            min(bx2, g.x2) > max(bx1, g.x1)
            and min(by2, g.y2) > max(by1, g.y1)
            and (min(bx2, g.x2) - max(bx1, g.x1))
            * (min(by2, g.y2) - max(by1, g.y1))
            >= 0.20 * max(1, (bx2 - bx1) * (by2 - by1))
            for g in groups
        ):
            continue

        pad = int(max(blk.w, blk.h) * 1.25) + 16
        rx1, ry1 = max(0, bx1 - pad), max(0, by1 - pad)
        rx2, ry2 = min(page_w, bx2 + pad), min(page_h, by2 + pad)
        roi = image[ry1:ry2, rx1:rx2]
        roi_h, roi_w = roi.shape[:2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sat = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]

        lx1, ly1, lx2, ly2 = bx1 - rx1, by1 - ry1, bx2 - rx1, by2 - ry1
        bright_in_blk = (gray[ly1:ly2, lx1:lx2] >= 215) & (sat[ly1:ly2, lx1:lx2] <= 50)
        if int(np.count_nonzero(bright_in_blk)) < 25:
            continue
        paper = _dominant_color(roi[ly1:ly2, lx1:lx2][bright_in_blk].reshape(-1, 3))

        # Suppress thin interior ink strokes inside the YOLO block box so the
        # flood fill spans the entire closed balloon interior cleanly.
        blk_ink = (gray[ly1:ly2, lx1:lx2] < 180)
        fill_img = roi.copy()
        blk_ink_full = np.zeros((roi_h, roi_w), dtype=np.uint8)
        blk_ink_full[ly1:ly2, lx1:lx2] = blk_ink.astype(np.uint8) * 255
        blk_ink_d = cv2.dilate(blk_ink_full, np.ones((5, 5), np.uint8)) > 0
        fill_img[blk_ink_d] = paper
        fill_img = cv2.medianBlur(fill_img, 3)

        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 90)
        edges[blk_ink_d] = 0
        barrier = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        base_mask = np.zeros((roi_h + 2, roi_w + 2), np.uint8)
        base_mask[1:-1, 1:-1] = (barrier > 0).astype(np.uint8)

        seed_ys, seed_xs = np.nonzero(bright_in_blk)
        k = seed_ys.size // 2
        sy, sx = ly1 + int(seed_ys[k]), lx1 + int(seed_xs[k])
        if base_mask[sy + 1, sx + 1]:
            continue
        flags = 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8)
        cv2.floodFill(fill_img, base_mask, (sx, sy), 0, (20, 20, 20), (20, 20, 20), flags)
        region = base_mask[1:-1, 1:-1] == 255
        if not region.any():
            continue
        open_sides = (rx1 > 0, ry1 > 0, rx2 < page_w, ry2 < page_h)
        if (
            (open_sides[0] and region[:, 0].any())
            or (open_sides[1] and region[0, :].any())
            or (open_sides[2] and region[:, -1].any())
            or (open_sides[3] and region[-1, :].any())
        ):
            continue

        filled_u8 = _fill_holes(region.astype(np.uint8) * 255)
        filled = _regularize_balloon_shape(filled_u8, roi)
        f_area = int(np.count_nonzero(filled))
        if f_area < max(200, int(1.2 * blk.w * blk.h)) or f_area > max_area:
            continue
        fys, fxs = np.nonzero(filled)
        fx1, fy1, fx2, fy2 = (
            int(fxs.min()),
            int(fys.min()),
            int(fxs.max()) + 1,
            int(fys.max()) + 1,
        )
        tight_mask = filled[fy1:fy2, fx1:fx2].astype(np.uint8) * 255
        bubble = BubbleMask(
            x=rx1 + fx1,
            y=ry1 + fy1,
            mask=tight_mask,
            confirmed=True,
        )
        if not _is_closed_white_balloon(image, bubble, page_h):
            continue

        b_roi = image[bubble.y : bubble.y + bubble.h, bubble.x : bubble.x + bubble.w]
        erode_r = max(2, int(round(min(bubble.w, bubble.h) * 0.08)))
        ek = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1)
        )
        inner = cv2.erode(tight_mask, ek) > 0
        inner_area = int(np.count_nonzero(inner))
        if inner_area < 48:
            continue
        b_lab = cv2.cvtColor(b_roi, cv2.COLOR_BGR2Lab).astype(np.float32)
        paper_lab = cv2.cvtColor(
            paper.reshape(1, 1, 3), cv2.COLOR_BGR2Lab
        ).astype(np.float32)[0, 0]
        dist = np.linalg.norm(b_lab - paper_lab, axis=2)
        # Paper fills most of the interior (use median rather than p75 since
        # tiny balloons can be 25-35% glyph ink).
        if float(np.median(dist[inner])) > 12.0:
            continue

        ink = ((dist >= 35.0) & inner).astype(np.uint8)
        inner_edge = inner & ~(cv2.erode(inner.astype(np.uint8) * 255, erode3) > 0)
        n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        kept = np.zeros_like(ink)
        kept_area = 0
        for cid in range(1, n_cc):
            area = int(cc_stats[cid, cv2.CC_STAT_AREA])
            if area < 8:
                continue
            piece = cc_labels == cid
            if np.any(piece & inner_edge):
                continue
            kept[piece] = 255
            kept_area += area
        if kept_area < 20 or kept_area > 0.45 * inner_area:
            continue

        dilated = cv2.dilate(kept, dilate7) & tight_mask
        iys, ixs = np.nonzero(dilated)
        if iys.size == 0:
            continue
        gy1, gy2 = int(iys.min()), int(iys.max()) + 1
        gx1, gx2 = int(ixs.min()), int(ixs.max()) + 1
        groups.append(
            TextGroup(
                x1=bubble.x + gx1,
                y1=bubble.y + gy1,
                x2=bubble.x + gx2,
                y2=bubble.y + gy2,
                text_mask=dilated[gy1:gy2, gx1:gx2].copy(),
                bubble=bubble,
                component_ids=[],
            )
        )
        logger.debug(
            "Layout: recovered unmasked YOLO block (%d,%d,%dx%d, score=%.2f) inside closed balloon (%d,%d,%dx%d).",
            blk.x1,
            blk.y1,
            blk.w,
            blk.h,
            blk.score,
            bubble.x,
            bubble.y,
            bubble.w,
            bubble.h,
        )


def _continues_line(a: TextGroup, b: TextGroup) -> str | None:
    """True when ``b`` directly continues ``a``'s lettering.

    Either the two text boxes overlap substantially (one block cut across,
    e.g. at a panel border running through the balloon), or ``b`` continues
    ``a``'s single column / line after a tiny gap.
    """
    ix = min(a.x2, b.x2) - max(a.x1, b.x1)
    iy = min(a.y2, b.y2) - max(a.y1, b.y1)
    if ix > 0 and iy > 0 and ix * iy >= 0.25 * min(a.w * a.h, b.w * b.h):
        return "overlap"
    for vertical in (True, False):
        if vertical:
            a_lo, a_hi, b_lo, b_hi = a.x1, a.x2, b.x1, b.x2
            a_len, b_len = a.h, b.h
            gap = b.y1 - a.y2
        else:
            a_lo, a_hi, b_lo, b_hi = a.y1, a.y2, b.y1, b.y2
            a_len, b_len = a.w, b.w
            gap = b.x1 - a.x2
        thick = min(a_hi - a_lo, b_hi - b_lo)
        if thick <= 0:
            continue
        # Both must look like one line: long along the axis, one glyph thick.
        if max(a_hi - a_lo, b_hi - b_lo) > 1.6 * thick:
            continue
        if a_len < 1.5 * (a_hi - a_lo):
            continue
        overlap = min(a_hi, b_hi) - max(a_lo, b_lo)
        if overlap < 0.7 * thick:
            continue
        if -2 <= gap <= 0.5 * thick and b_len <= 2.5 * a_len:
            return "line"
    return None


def _union_bubble_masks(a: BubbleMask, b: BubbleMask) -> BubbleMask:
    x1, y1 = min(a.x, b.x), min(a.y, b.y)
    x2, y2 = max(a.x + a.w, b.x + b.w), max(a.y + a.h, b.y + b.h)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    for m in (a, b):
        sub = mask[m.y - y1 : m.y - y1 + m.h, m.x - x1 : m.x - x1 + m.w]
        np.maximum(sub, m.mask, out=sub)
    return BubbleMask(x=x1, y=y1, mask=_fill_holes(mask))


def _merge_group_into(host: TextGroup, other: TextGroup) -> None:
    x1, y1 = min(host.x1, other.x1), min(host.y1, other.y1)
    x2, y2 = max(host.x2, other.x2), max(host.y2, other.y2)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    for g in (host, other):
        sub = mask[g.y1 - y1 : g.y2 - y1, g.x1 - x1 : g.x2 - x1]
        np.maximum(sub, g.text_mask, out=sub)
    host.x1, host.y1, host.x2, host.y2 = x1, y1, x2, y2
    host.text_mask = mask
    host.component_ids = sorted(set(host.component_ids) | set(other.component_ids))
    if host.bubble is not None:
        host.bubble = _include_text_footprint(host.bubble, other.text_mask, other.x1, other.y1)


def _sort_groups_manga_order(groups: list[TextGroup], page_w: int) -> list[TextGroup]:
    """Right-to-left columns, top-to-bottom within a column band."""
    col_w = page_w / 3.0

    def key(g: TextGroup) -> tuple[int, int]:
        cx = (g.x1 + g.x2) / 2.0
        col = 2 - min(2, int(cx / col_w))
        return (col, (g.y1 + g.y2) // 2)

    return sorted(groups, key=key)

"""
Pipeline orchestrator - ties the full translation workflow together.

Flow: Load image → Detect text (ML model) → OCR → Translate → Inpaint + Render → Save
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import time
from typing import TypeVar

import cv2
import numpy as np
from PIL import Image as PILImage

from .config import Settings, settings
from .detector import (
    TextRegion,
    _merge_nearby_boxes,
    detect_text_layout,
    extract_regions_from_mask,
)
from .inpainter import get_inpainter
from .layout import BubbleMask, TextGroup, group_text_by_bubbles
from .ocr import OCRReading, get_ocr_engine
from .renderer import (
    bubble_letter_budget,
    bubble_min_font_size,
    build_inpaint_mask,
    detect_text_color,
    fit_repeated_sfx_to_line,
    inpaint_text_region,
    bubble_text_size,
    render_text_in_bubble,
    render_text_on_image,
)
from .translator import (
    TranslationConstraint,
    _contains_cjk,
    _looks_like_refusal_text,
    build_chapter_glossary,
    shorten_for_narrow_balloons,
    translate_texts,
)

logger = logging.getLogger(__name__)

_Task = TypeVar("_Task")
_Result = TypeVar("_Result")

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

# WebP / JPEG quality targets that produce sizes close to professional scanlations.
_WEBP_QUALITY = 82
_WEBP_METHOD = 4  # default balanced compression (~1.7x faster than method=6, <2% size diff)
_JPEG_QUALITY = 85


class OCRServiceError(RuntimeError):
    """The Modal OCR service failed on every text region of a page."""


@dataclass
class RenderTextUnit:
    """A renderable text unit, potentially split from a larger detected region."""

    region: TextRegion
    context_region: TextRegion | None
    source_text: str
    style_hint: str
    parent_region_index: int
    text_color: tuple[int, int, int] | None = None
    # Balloon interior from the layout stage; when set the unit is one whole
    # balloon and is rendered into this exact shape.
    bubble: BubbleMask | None = None
    page_height: int = 0
    # Glyph strokes of refined balloon-less lettering (region-local), used to
    # read the lettering colour instead of the erase mask's outline halo.
    glyph_mask: np.ndarray | None = None
    # Mean token probability of the OCR reading (None when unknown).
    ocr_confidence: float | None = None
    # Slant (degrees, counter-clockwise) of lettering read straightened.
    tilt: float | None = None


@dataclass
class PreparedPage:
    """A page after detection and OCR, ready to be translated and rendered."""

    image_path: Path
    image: np.ndarray
    units: list[RenderTextUnit]
    inpaint_region_indices: set[int]
    detected_units: int = 0
    empty_ocr_units: int = 0
    # Lettering left untouched because its OCR reading was unsure.
    unsure_ocr_units: int = 0
    # The detector's page text mask, for marks no unit's region took in.
    text_mask: np.ndarray | None = None
    # Regions intentionally left untouched in Japanese (unsure OCR, dropped
    # fragments, partial/sparse SFX) so _lettering_trailing_marks never erases
    # them as orphan marks of a neighbouring SFX.
    preserved_regions: list[TextRegion] = field(default_factory=list)

    def source_texts_in_reading_order(self) -> list[str]:
        return [self.units[i].source_text for i in _manga_reading_order(self.units)]


def translate_page(
    image_path: str | Path,
    output_path: str | Path | None = None,
    config: Settings | None = None,
    glossary: str | None = None,
) -> Path:
    """
    Translate a single manga page end-to-end.

    Args:
        image_path: Path to the input manga page image.
        output_path: Path to save the translated image. Auto-generated if None.
        config: Settings override. Uses global settings if None.
        glossary: Optional chapter character notes (see build_page_glossary).

    Returns:
        Path to the saved translated image.
    """
    prepared = prepare_page(image_path, config=config)
    return finish_page(prepared, output_path=output_path, config=config, glossary=glossary)


def prepare_page(
    image_path: str | Path,
    config: Settings | None = None,
) -> PreparedPage:
    """Load a page, detect its text and OCR it (the Modal half of a page)."""
    cfg = config or settings
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    logger.debug("=" * 60)
    logger.debug("Processing: %s", image_path.name)
    logger.debug("=" * 60)

    # 1. Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")
    logger.debug("Image loaded: %dx%d", image.shape[1], image.shape[0])

    # 2. Detect text regions using ML model
    logger.debug("Step 1/4: Detecting text regions (ML model)...")
    detection = detect_text_layout(image)
    text_mask = detection.text_mask
    # Balloon-aware units first: one unit per balloon (or per model text
    # block outside balloons).  Glyphs claimed by neither fall back to the
    # legacy mask-morphology regions (mostly SFX / free lettering on art).
    groups, residual_mask = group_text_by_bubbles(
        image, text_mask, detection.blocks, detection.bubbles
    )
    group_regions = [_region_from_group(image, g) for g in groups]
    legacy_regions: list[TextRegion] = []
    if cv2.countNonZero(residual_mask) > 0:
        legacy_regions = extract_regions_from_mask(image, residual_mask)
        legacy_regions = _merge_overlapping_detected_regions(
            legacy_regions, image, residual_mask
        )
        legacy_regions = _merge_same_surface_detected_regions(
            legacy_regions, image, residual_mask
        )
    regions = group_regions + legacy_regions
    logger.debug(
        "Found %d text regions (%d balloon/block units, %d legacy).",
        len(regions),
        len(group_regions),
        len(legacy_regions),
    )

    if not regions:
        logger.warning("No text regions detected. Saving original image.")
        return PreparedPage(image_path=image_path, image=image, units=[], inpaint_region_indices=set())

    # 3. OCR - extract text from each region
    logger.debug("Step 2/4: Extracting text (OCR, lang=%s)...", cfg.source_lang)
    ocr_engine = get_ocr_engine(cfg.source_lang)
    units: list[RenderTextUnit] = []
    inpaint_region_indices: set[int] = set()

    # Balloon-less lettering: tighten sloppy detector masks to the glyphs.
    lettering: dict[int, _Lettering] = {}
    for region_idx, region in enumerate(regions):
        if region_idx < len(group_regions) and groups[region_idx].bubble is not None:
            continue
        refined = _refine_lettering_region(region)
        if refined is not None:
            lettering[region_idx] = refined
    if lettering:
        logger.debug("Refined %d lettering mask(s) to glyph strokes.", len(lettering))

    # Pre-split all regions into OCR sub-regions
    all_ocr_tasks: list[tuple[int, int, TextRegion]] = []
    for region_idx, region in enumerate(regions):
        if region_idx < len(group_regions):
            all_ocr_tasks.append(
                (
                    region_idx,
                    1,
                    _ocr_view_of_group_region(
                        region, text_mask, groups[region_idx].bubble
                    ),
                )
            )
            continue
        ocr_regions = _split_region_for_ocr(region)
        if len(ocr_regions) >= 2:
            logger.debug(
                "  Region %d split into %d OCR sub-regions.",
                region_idx + 1,
                len(ocr_regions),
            )
        for sub_idx, ocr_region in enumerate(ocr_regions, 1):
            all_ocr_tasks.append((region_idx, sub_idx, ocr_region))

    # Run OCR on Modal with up to 3 parallel calls
    def _ocr_one(
        task: tuple[int, int, TextRegion],
    ) -> tuple[int, int, TextRegion, str, float | None, float | None, str | None, bool]:
        region_idx, sub_idx, ocr_region = task
        reading = ocr_engine.extract_reading(ocr_region.cropped, ocr_region.mask)
        service_error = reading.error
        views_agree = False
        refined = lettering.get(region_idx)
        if refined is not None:
            views = _lettering_ocr_views(ocr_region.cropped, refined.glyph_lab)
            readings = [
                ocr_engine.extract_reading(view, ocr_region.mask) for view in views
            ]
            reading, views_agree = _vote_lettering_reading(readings + [reading])
        in_balloon = region_idx < len(group_regions) and groups[region_idx].bubble is not None
        in_confirmed_balloon = (
            in_balloon and groups[region_idx].bubble.confirmed
        )
        tilt = None
        if not in_balloon:
            reading, tilt = _deskewed_reading(ocr_engine, ocr_region, reading)
        elif in_confirmed_balloon:
            reading = _deskewed_balloon_reading(ocr_engine, ocr_region, reading)
        return (
            region_idx,
            sub_idx,
            ocr_region,
            reading.text.strip(),
            reading.confidence,
            tilt,
            service_error,
            views_agree,
        )

    if hasattr(ocr_engine, "extract_readings_batch") and all_ocr_tasks:
        ocr_results = _run_batched_ocr(
            ocr_engine, all_ocr_tasks, lettering, group_regions, groups
        )
    elif len(all_ocr_tasks) > 1:
        from concurrent.futures import ThreadPoolExecutor

        max_workers = min(3, len(all_ocr_tasks))
        logger.debug(
            "  Running OCR in parallel (%d workers, %d sub-regions)...",
            max_workers,
            len(all_ocr_tasks),
        )
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            ocr_results = list(pool.map(_ocr_one, all_ocr_tasks))
    else:
        ocr_results = [_ocr_one(t) for t in all_ocr_tasks]

    service_errors = [result[6] for result in ocr_results if result[6] is not None]
    if ocr_results and len(service_errors) == len(ocr_results):
        # A broken or outdated OCR service must fail the page loudly; saving
        # the untranslated original would look like a finished translation.
        raise OCRServiceError(
            f"OCR service failed on all {len(ocr_results)} text region(s) of "
            f"{image_path.name}: {service_errors[0]}"
        )

    empty_ocr_units = 0
    unsure_ocr_units = 0
    unsure_sibling_regions: dict[int, list[TextRegion]] = {}
    for region_idx, sub_idx, ocr_region, text, confidence, tilt, _, views_agree in ocr_results:
        if not text:
            empty_ocr_units += 1
            continue
        in_confirmed_balloon = (
            region_idx < len(group_regions)
            and groups[region_idx].bubble is not None
            and groups[region_idx].bubble.confirmed
        )
        if in_confirmed_balloon:
            floor = _MIN_BALLOON_OCR_CONFIDENCE
        elif _is_digit_kana_sfx(text):
            floor = _MIN_DIGIT_KANA_SFX_OCR_CONFIDENCE
        elif views_agree:
            floor = _MIN_AGREED_LETTERING_OCR_CONFIDENCE
        else:
            floor = _lettering_floor(text)
        if _is_unsure_lettering_reading(text, confidence, floor):
            # Stylised SFX and logos come out as plausible but wrong kana.
            # Leaving the original lettering is better than a wrong word.
            unsure_ocr_units += 1
            unsure_sibling_regions.setdefault(region_idx, []).append(ocr_region)
            logger.debug(
                "  Region %d.%d left alone, unsure OCR (conf=%.2f): '%s'",
                region_idx + 1,
                sub_idx,
                confidence,
                text[:40],
            )
            continue

        parent_region = regions[region_idx]
        refined = lettering.get(region_idx)
        glyph_mask: np.ndarray | None = None
        if refined is not None:
            # Erase, colour-detect and anchor the render on the glyphs, not
            # on the detector's blob.
            if region_idx < len(group_regions):
                glyph_mask = refined.glyph_mask
            else:
                glyph_mask = _slice_parent_mask(parent_region, ocr_region, refined.glyph_mask)
                ocr_region = _with_mask(
                    ocr_region,
                    _slice_parent_mask(parent_region, ocr_region, refined.erase_mask),
                )
        if region_idx < len(group_regions):
            group = groups[region_idx]
            # OCR ran on a cleaned view; render/inpaint use the real region.
            unit_region = (
                _with_mask(parent_region, refined.erase_mask)
                if refined is not None
                else parent_region
            )
            if group.bubble is not None and group.bubble.confirmed:
                style_hint = "dialogue"
                unit_region = _with_stray_marks(
                    image, text_mask, unit_region, group.bubble, text
                )
            else:
                style_hint = _infer_unit_style(text)
                if group.bubble is not None:
                    unit_region = _with_stray_marks(
                        image, text_mask, unit_region, group.bubble, text
                    )
                elif style_hint == "dialogue" and (
                    _is_short_colored_lettering(
                        text,
                        unit_region
                        if glyph_mask is None
                        else _with_mask(unit_region, glyph_mask),
                    )
                    or _is_short_katakana_lettering(text)
                ):
                    style_hint = "sfx"
            units.append(
                RenderTextUnit(
                    region=unit_region,
                    context_region=(
                        _bubble_context_region(image, text_mask, group.bubble)
                        if group.bubble is not None
                        else unit_region
                    ),
                    source_text=text,
                    style_hint=style_hint,
                    parent_region_index=region_idx,
                    bubble=group.bubble,
                    page_height=image.shape[0],
                    glyph_mask=glyph_mask,
                    ocr_confidence=confidence,
                    tilt=tilt,
                )
            )
        else:
            style_hint = _infer_unit_style(text)
            if style_hint == "dialogue" and (
                _is_short_colored_lettering(
                    text,
                    ocr_region
                    if glyph_mask is None
                    else _with_mask(ocr_region, glyph_mask),
                )
                or _is_short_katakana_lettering(text)
            ):
                style_hint = "sfx"
            units.append(
                RenderTextUnit(
                    region=ocr_region,
                    context_region=_select_render_context_region(
                        unit_region=ocr_region,
                        parent_region=parent_region,
                        style_hint=style_hint,
                    ),
                    source_text=text,
                    style_hint=style_hint,
                    parent_region_index=region_idx,
                    glyph_mask=glyph_mask,
                    ocr_confidence=confidence,
                    tilt=tilt,
                )
            )
        inpaint_region_indices.add(region_idx)
        logger.debug(
            "  Region %d.%d [%s%s, conf=%s]: '%s'",
            region_idx + 1,
            sub_idx,
            style_hint,
            "" if units[-1].bubble is None else ", balloon",
            "?" if confidence is None else f"{confidence:.2f}",
            text[:80],
        )

    all_ocr_pairs = [(task[0], task[2]) for task in all_ocr_tasks]
    preserved_regions: list[TextRegion] = [
        sib for sibs in unsure_sibling_regions.values() for sib in sibs
    ]
    pre_merge = list(units)
    units, left_fragments = _merge_lettering_fragments(
        units,
        regions,
        image,
        ocr_engine,
        inpaint_region_indices,
        unsure_sibling_regions,
    )
    unsure_ocr_units += left_fragments
    surviving_ids = {id(u) for u in units}
    for u in pre_merge:
        if id(u) not in surviving_ids and _reading_core(u.source_text):
            preserved_regions.append(u.region)
    pre_partial = list(units)
    units, left_partial = _drop_partial_colored_lettering(
        units,
        image,
        all_ocr_pairs,
        unsure_sibling_regions,
    )
    unsure_ocr_units += left_partial
    surviving_ids = {id(u) for u in units}
    for u in pre_partial:
        if id(u) not in surviving_ids and _reading_core(u.source_text):
            preserved_regions.append(u.region)
    pre_unmasked = list(units)
    units, left_unmasked = _drop_unmasked_sfx_lettering(
        units, ocr_engine, image, all_ocr_pairs
    )
    unsure_ocr_units += left_unmasked
    surviving_ids = {id(u) for u in units}
    for u in pre_unmasked:
        if id(u) not in surviving_ids and _reading_core(u.source_text):
            preserved_regions.append(u.region)

    if empty_ocr_units:
        logger.warning(
            "OCR returned no text for %d of %d detected unit(s).",
            empty_ocr_units,
            len(ocr_results),
        )

    if not units:
        logger.warning("No text extracted from any region. Saving original image.")
    else:
        _assign_render_context_regions(
            units=[unit for unit in units if unit.bubble is None],
            parent_regions=regions,
            image=image,
            text_mask=text_mask,
        )

    return PreparedPage(
        image_path=image_path,
        image=image,
        units=units,
        inpaint_region_indices=inpaint_region_indices,
        detected_units=len(all_ocr_tasks),
        empty_ocr_units=empty_ocr_units,
        unsure_ocr_units=unsure_ocr_units,
        text_mask=text_mask,
        preserved_regions=preserved_regions,
    )


def finish_page(
    prepared: PreparedPage,
    output_path: str | Path | None = None,
    config: Settings | None = None,
    glossary: str | None = None,
) -> Path:
    """Translate, erase and render a prepared page, then save it."""
    cfg = config or settings
    image_path = prepared.image_path
    image = prepared.image
    units = prepared.units
    inpaint_region_indices = prepared.inpaint_region_indices

    if not units:
        out = _resolve_output_path(image_path, output_path, cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        _save_image(out, image)
        return out

    # 4. Translate
    logger.debug("Step 3/4: Translating %d text segments...", len(units))
    source_texts = [unit.source_text for unit in units]
    constraints = [
        _build_translation_constraint(unit)
        for unit in units
    ]
    # The model reads the page in manga order, so each line has its scene
    # context (who speaks, who is talked about) before and after it.
    reading_order = _manga_reading_order(units)
    translated_in_order = translate_texts(
        [source_texts[i] for i in reading_order],
        source_lang=cfg.source_lang,
        model=cfg.active_translation_model,
        constraints=[constraints[i] for i in reading_order],
        glossary=glossary,
    )
    translated_texts = [""] * len(units)
    for position, unit_index in enumerate(reading_order):
        translated_texts[unit_index] = translated_in_order[position]
    # Light sanitization: only block CJK leakage, let renderer handle sizing
    translated_texts = [
        _sanitize_translated_text(text=text)
        for text in translated_texts
    ]
    renderable_unit_mask = [
        _is_renderable_unit(unit, text)
        for unit, text in zip(units, translated_texts)
    ]
    # Never erase text unless we have a replacement that passed the renderability
    # gate. A preserved source bubble is preferable to an empty inpainted bubble.
    inpaintable_unit_mask = list(renderable_unit_mask)
    renderable_region_indices = {
        unit.parent_region_index
        for unit, can_render in zip(units, renderable_unit_mask)
        if can_render
    }
    for i, (src, tgt) in enumerate(zip(source_texts, translated_texts)):
        logger.debug("  [%d] %s → %s", i + 1, src[:40], tgt[:60])
    skipped_units = len(renderable_unit_mask) - sum(renderable_unit_mask)
    if skipped_units > 0:
        logger.warning(
            "Skipping %d unit(s) with empty/non-renderable translated text.",
            skipped_units,
        )
    if inpaint_region_indices and not renderable_region_indices:
        logger.warning(
            "No renderable translations for this page; preserving original text regions."
        )

    # 5. Detect original text colours *before* inpainting erases them.
    logger.debug("Step 4/5: Detecting original text colours...")
    for unit, can_render in zip(units, renderable_unit_mask):
        if not can_render:
            continue
        region = unit.region
        unit.text_color = detect_text_color(
            region_image=region.cropped,
            region_mask=region.mask if unit.glyph_mask is None else unit.glyph_mask,
        )
        if unit.text_color is not None:
            logger.debug(
                "  Region at (%d,%d): detected colour RGB%s",
                region.x,
                region.y,
                unit.text_color,
            )

    # 6. Inpaint original text, then render translated text
    logger.debug("Step 5/5: Inpainting and rendering translated text...")
    result = image.copy()

    # Erase only OCR units that have renderable replacements. A detector parent
    # may contain Japanese glyphs for which OCR produced no unit; erasing its
    # entire mask would create blank balloons with no possible replacement.
    # Lettering on the art (no balloon) is also rebuilt with LaMa below.
    lettering_mask = np.zeros(result.shape[:2], dtype=np.uint8)
    lettering_windows: dict[int, list[tuple[int, int, np.ndarray]]] = {}
    balloon_render_regions: dict[int, TextRegion] = {}
    balloon_protruding: dict[int, tuple[int, int, np.ndarray]] = {}
    orphan_text = _orphan_text_mask(
        prepared.text_mask, units, prepared.preserved_regions
    )
    # Units of punctuation only (the dots after an SFX detected on their own)
    # never render; small ones can be taken as trailing marks.
    dot_units = [u for u in units if u.region.mask is not None and not _reading_core(u.source_text)]
    for unit_idx, (unit, should_inpaint) in enumerate(zip(units, inpaintable_unit_mask)):
        if not should_inpaint:
            continue
        region = _expand_balloon_erase_region(image, unit, units)
        clip = _bubble_clip_for_region(unit.bubble, region, image)
        balloon_telea_windows: list[tuple[int, int, np.ndarray]] = []
        for part_clip in _clip_per_balloon_part(unit.bubble, region, clip):
            result, part_telea = inpaint_text_region(
                result,
                region.x,
                region.y,
                region.w,
                region.h,
                region.mask,
                clip_mask=part_clip,
                return_telea_mask=True,
            )
            if unit.bubble is not None and part_telea is not None:
                balloon_telea_windows.append((region.x, region.y, part_telea))
        if unit.bubble is None:
            window = _lettering_erase_window(image, unit)
            if window is not None:
                # Marks the unit's region missed (the dots after an SFX)
                # are rebuilt by LaMa with it; the layout never sees them.
                windows = [window] + _lettering_trailing_marks(orphan_text, unit, dot_units)
                strokes = _lettering_ink_strokes(
                    image, unit, units, prepared.preserved_regions
                )
                if strokes is not None:
                    windows.append(strokes)
                lettering_windows[unit_idx] = windows
                for part in windows:
                    _paint_window(lettering_mask, part, 255)
        elif unit.bubble is not None:
            protruding = _balloon_protruding_brush_window(image, unit, units)
            if protruding is not None:
                balloon_telea_windows.append(protruding)
                balloon_protruding[unit_idx] = protruding
                balloon_render_regions[unit_idx] = region
            if balloon_telea_windows:
                # A balloon erase that fell back to Telea (false-positive balloon
                # over white-outlined SFX/art, thick brush text filling a balloon,
                # or a translucent balloon over non-paper art), or thick brush
                # lettering protruding out of a white shout balloon, is rebuilt
                # cleanly with LaMa instead of Telea smears.
                lettering_windows[unit_idx] = balloon_telea_windows
                for part in balloon_telea_windows:
                    _paint_window(lettering_mask, part, 255)
    # The renderers read the erased pixels to place text (flat surfaces,
    # balloon outlines), and LaMa's rebuilt art changes those decisions.  So
    # text is laid out on the OpenCV erase as before, and the LaMa pixels
    # replace it at the end wherever no text was drawn.
    lettering_clean = (
        get_inpainter().inpaint(result, lettering_mask)
        if cv2.countNonZero(lettering_mask) > 0
        else None
    )

    # Second pass: render translated text onto the cleaned image
    rendered_pixel_mask = np.zeros(result.shape[:2], dtype=np.uint8)
    preserved_sfx_mask = _build_preserved_sfx_mask(
        prepared.text_mask, units, renderable_unit_mask, lettering_mask, image.shape[:2]
    )
    rendered_units = 0
    failed_render_units = 0
    bubble_avoid = _bubble_avoid_masks(units, renderable_unit_mask, image.shape[:2])
    translated_texts = _shorten_narrow_balloon_lines(
        units, translated_texts, renderable_unit_mask, bubble_avoid, image.shape[0], cfg
    )
    for unit_idx, (unit, translated, can_render) in enumerate(
        zip(units, translated_texts, renderable_unit_mask)
    ):
        if can_render and unit.bubble is not None:
            bubble = unit.bubble
            avoid = bubble_avoid.get(unit_idx)
            prev_local = rendered_pixel_mask[
                bubble.y : bubble.y + bubble.h, bubble.x : bubble.x + bubble.w
            ]
            if np.any(prev_local):
                prev_dilated = cv2.dilate(prev_local, np.ones((5, 5), np.uint8))
                avoid = (
                    prev_dilated
                    if avoid is None
                    else np.maximum(avoid, prev_dilated)
                )
            uses_lama_bg = unit_idx in lettering_windows and lettering_clean is not None
            render_mask_b = bubble.mask
            center_region = balloon_render_regions.get(unit_idx, unit.region)
            if unit_idx in balloon_protruding and lettering_clean is not None:
                px, py, pm = balloon_protruding[unit_idx]
                ix1, iy1 = max(bubble.x, px), max(bubble.y, py)
                ix2 = min(bubble.x + bubble.w, px + pm.shape[1])
                iy2 = min(bubble.y + bubble.h, py + pm.shape[0])
                if ix2 > ix1 and iy2 > iy1:
                    filled_b = bubble.mask.copy()
                    sub_p = pm[iy1 - py : iy2 - py, ix1 - px : ix2 - px] > 0
                    clean_b = cv2.cvtColor(
                        lettering_clean[
                            bubble.y : bubble.y + bubble.h,
                            bubble.x : bubble.x + bubble.w,
                        ],
                        cv2.COLOR_BGR2GRAY,
                    )
                    sub_white = (
                        clean_b[
                            iy1 - bubble.y : iy2 - bubble.y,
                            ix1 - bubble.x : ix2 - bubble.x,
                        ]
                        >= 225
                    )
                    filled_b[
                        iy1 - bubble.y : iy2 - bubble.y,
                        ix1 - bubble.x : ix2 - bubble.x,
                    ][sub_p & sub_white] = 255
                    cnts, _ = cv2.findContours(
                        filled_b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    closed_b = np.zeros_like(filled_b)
                    cv2.drawContours(closed_b, cnts, -1, 255, cv2.FILLED)
                    render_mask_b = np.where(
                        (bubble.mask > 0) | ((closed_b > 0) & (clean_b >= 225)),
                        255,
                        0,
                    ).astype(np.uint8)
            rendered_result, did_render = render_text_in_bubble(
                result,
                translated,
                bubble.x,
                bubble.y,
                render_mask_b,
                max_font_size=_balloon_font_cap(unit, bubble, image.shape[0]),
                text_color=unit.text_color,
                avoid_mask=avoid,
                text_center=_region_glyph_center(center_region),
                min_stroke=2 if uses_lama_bg else 1,
                bg_image=lettering_clean if uses_lama_bg else None,
            )
            if did_render and not _render_collides_with_previous(
                rendered_result=rendered_result,
                result=result,
                rendered_pixel_mask=rendered_pixel_mask,
            ):
                rendered_units += 1
                changed = np.any(rendered_result != result, axis=2)
                rendered_pixel_mask[changed] = 255
                result = rendered_result
                continue
            logger.debug(
                "  Balloon render did not fit for unit at (%d,%d); "
                "falling back to box renderer.",
                unit.region.x,
                unit.region.y,
            )
        if can_render:
            # If multiple renderable units share a parent, keep each in its own
            # local render context to avoid overlapping translations in adjacent
            # bubbles/SFX while still giving the renderer enough surrounding
            # pixels to find the bubble outline.
            region = unit.context_region or unit.region
            render_mask = _project_region_mask_into_context(
                unit_region=unit.region,
                context_region=region,
            )
            # Re-evaluate style using the English translation: _infer_unit_style
            # guesses "sfx" on short kana/elongated phrases before translation,
            # which can misclassify dialogue inside missed spiky balloons (e.g.
            # takemama/25's イっくうううう -> "I'M CUMMIIIIING").  Upgrading
            # spoken dialogue keeps all words intact and prevents 90° rotation.
            effective_style = (
                "dialogue"
                if unit.style_hint == "sfx"
                and _is_spoken_dialogue_translation(translated)
                else unit.style_hint
            )
            keep_all = unit.bubble is not None or effective_style == "dialogue"
            art_bg = (
                lettering_clean
                if (unit.bubble is None or unit_idx in lettering_windows)
                else None
            )
            rendered_result, did_render = render_text_on_image(
                result,
                translated,
                region.x,
                region.y,
                region.w,
                region.h,
                region_mask=render_mask,
                style_hint=effective_style,
                text_color=unit.text_color,
                allow_bubble_expansion=True,
                return_status=True,
                max_font_size=_source_glyph_font_size(unit),
                # Dialogue (in balloons or on art) must keep its full meaning:
                # the box fitters' shortening drops words; failing lets
                # _render_art_dialogue widen the box so every word fits.
                keep_all_words=keep_all,
                bg_image=art_bg,
            )
            non_gutter_collided = did_render and (
                _render_collides_with_previous(
                    rendered_result=rendered_result,
                    result=result,
                    rendered_pixel_mask=rendered_pixel_mask,
                )
                or _render_collides_with_balloons(
                    rendered_result=rendered_result,
                    result=result,
                    unit=unit,
                    units=units,
                    unit_idx=unit_idx,
                    renderable_unit_mask=renderable_unit_mask,
                )
                or (
                    unit.bubble is None
                    and _render_collides_with_preserved_sfx(
                        rendered_result, result, unit, preserved_sfx_mask
                    )
                )
            )
            gutter_collided = (
                did_render
                and not non_gutter_collided
                and unit.bubble is None
                and _render_crosses_panel_gutter(
                    rendered_result, result, unit, bg_image=art_bg
                )
            )
            # If the source lettering intentionally straddles an interior gutter
            # and clamping cannot fit it cleanly inside one panel, keep this
            # collision-free render rather than falling back to render-failed.
            straddle_gutter_fallback = (
                rendered_result
                if (
                    gutter_collided
                    and not _render_crosses_panel_gutter(
                        rendered_result,
                        result,
                        unit,
                        max_straddle_share=0.75,
                        bg_image=art_bg,
                    )
                )
                else None
            )
            collided = non_gutter_collided or gutter_collided
            if collided:
                # The render context let this translation bleed into a bubble,
                # a panel border, preserved SFX, or earlier translated text.
                # Retry anchored tightly to the unit's own OCR region so it stays clear.
                logger.debug(
                    "  Render for unit at (%d,%d) collided with earlier text, "
                    "a balloon, preserved SFX, or a panel border; retrying with tight region.",
                    unit.region.x,
                    unit.region.y,
                )
                retry_result, retry_did_render = render_text_on_image(
                    result,
                    translated,
                    unit.region.x,
                    unit.region.y,
                    unit.region.w,
                    unit.region.h,
                    region_mask=unit.region.mask,
                    style_hint=effective_style,
                    text_color=unit.text_color,
                    allow_bubble_expansion=False,
                    return_status=True,
                    max_font_size=_source_glyph_font_size(unit),
                    keep_all_words=keep_all,
                    bg_image=art_bg,
                )
                if (
                    retry_did_render
                    and not _render_collides_with_previous(
                        rendered_result=retry_result,
                        result=result,
                        rendered_pixel_mask=rendered_pixel_mask,
                    )
                    and not _render_collides_with_balloons(
                        rendered_result=retry_result,
                        result=result,
                        unit=unit,
                        units=units,
                        unit_idx=unit_idx,
                        renderable_unit_mask=renderable_unit_mask,
                    )
                    and not (
                        unit.bubble is None
                        and _render_crosses_panel_gutter(
                            retry_result, result, unit, bg_image=art_bg
                        )
                    )
                    and not (
                        unit.bubble is None
                        and _render_collides_with_preserved_sfx(
                            retry_result, result, unit, preserved_sfx_mask
                        )
                    )
                ):
                    rendered_result = retry_result
                else:
                    did_render = False
            if (
                not did_render
                and collided
                and unit.bubble is None
                and effective_style == "sfx"
                and any(ch.isalnum() for ch in translated)
            ):
                clamped_result, clamped_did_render = _render_panel_clamped_sfx(
                    result=result,
                    text=translated,
                    unit=unit,
                    units=units,
                    unit_idx=unit_idx,
                    renderable_unit_mask=renderable_unit_mask,
                    rendered_pixel_mask=rendered_pixel_mask,
                    preserved_sfx_mask=preserved_sfx_mask,
                    bg_image=art_bg,
                )
                if (
                    clamped_did_render
                    and not _render_collides_with_previous(
                        rendered_result=clamped_result,
                        result=result,
                        rendered_pixel_mask=rendered_pixel_mask,
                    )
                    and not _render_collides_with_balloons(
                        rendered_result=clamped_result,
                        result=result,
                        unit=unit,
                        units=units,
                        unit_idx=unit_idx,
                        renderable_unit_mask=renderable_unit_mask,
                    )
                ):
                    rendered_result, did_render = clamped_result, True
            if (
                not did_render
                and unit.bubble is None
                and effective_style == "dialogue"
            ):
                # Free-floating vertical dialogue/narration on art often sits in
                # a narrow 1-column strip (~25-50 px) or over busy backgrounds
                # where the box renderer finds no paper surface.  Widen into a
                # collision-free outlined box anchored to its source glyphs.
                art_result, art_did_render = _render_art_dialogue(
                    result=result,
                    text=translated,
                    unit=unit,
                    units=units,
                    unit_idx=unit_idx,
                    renderable_unit_mask=renderable_unit_mask,
                    rendered_pixel_mask=rendered_pixel_mask,
                    preserved_sfx_mask=preserved_sfx_mask,
                    bg_image=art_bg,
                )
                if art_did_render and not _render_collides_with_previous(
                    rendered_result=art_result,
                    result=result,
                    rendered_pixel_mask=rendered_pixel_mask,
                ):
                    rendered_result, did_render = art_result, True
            if not did_render and unit.bubble is not None:
                # Narrow wavy/vertical balloons holding an unbreakable long word
                # (e.g. a proper name like ICHINOHARA) can fail both the strict
                # interior fit and the box fallback.  Try the balloon's own full
                # body width (then minimal collision-free horizontal steps) with
                # a crisp outline before giving up and leaving Japanese behind.
                rescue_result, rescue_did_render = _render_narrow_balloon_rescue(
                    result=result,
                    text=translated,
                    unit=unit,
                    units=units,
                    unit_idx=unit_idx,
                    renderable_unit_mask=renderable_unit_mask,
                    rendered_pixel_mask=rendered_pixel_mask,
                    preserved_sfx_mask=preserved_sfx_mask,
                )
                if rescue_did_render and not _render_collides_with_previous(
                    rendered_result=rescue_result,
                    result=result,
                    rendered_pixel_mask=rendered_pixel_mask,
                ):
                    rendered_result, did_render = rescue_result, True
            if (
                not did_render
                and effective_style != "sfx"
                and _is_compact_sfx_render(translated)
            ):
                # Short free text whose dialogue render found no paper surface
                # (it sits on art): draw it as outlined lettering in its own
                # region instead of leaving the Japanese in place.
                sfx_result, sfx_did_render = render_text_on_image(
                    result,
                    translated,
                    unit.region.x,
                    unit.region.y,
                    unit.region.w,
                    unit.region.h,
                    region_mask=unit.region.mask,
                    style_hint="sfx",
                    text_color=unit.text_color,
                    allow_bubble_expansion=False,
                    return_status=True,
                    max_font_size=_source_glyph_font_size(unit),
                    keep_all_words=keep_all,
                )
                if (
                    sfx_did_render
                    and not _render_collides_with_previous(
                        rendered_result=sfx_result,
                        result=result,
                        rendered_pixel_mask=rendered_pixel_mask,
                    )
                    and not _render_collides_with_balloons(
                        rendered_result=sfx_result,
                        result=result,
                        unit=unit,
                        units=units,
                        unit_idx=unit_idx,
                        renderable_unit_mask=renderable_unit_mask,
                    )
                    and not (
                        unit.bubble is None
                        and _render_crosses_panel_gutter(
                            sfx_result, result, unit, bg_image=art_bg
                        )
                    )
                ):
                    rendered_result, did_render = sfx_result, True
            allow_vertical_sfx = (
                unit.bubble is None
                and effective_style == "sfx"
                and not _is_vocalization_translation(translated)
            )
            if (
                not did_render
                and allow_vertical_sfx
                and _is_compact_sfx_render(translated)
            ):
                # Vertical lettering in a tall, narrow column: a horizontal
                # English word cannot fit its width, so draw it along the
                # column instead of leaving the Japanese in place.
                vertical_result, vertical_did_render = _render_vertical_sfx(
                    result, translated, unit, bg_image=art_bg
                )
                if (
                    vertical_did_render
                    and not _render_collides_with_previous(
                        rendered_result=vertical_result,
                        result=result,
                        rendered_pixel_mask=rendered_pixel_mask,
                    )
                    and not _render_collides_with_balloons(
                        rendered_result=vertical_result,
                        result=result,
                        unit=unit,
                        units=units,
                        unit_idx=unit_idx,
                        renderable_unit_mask=renderable_unit_mask,
                    )
                    and not _render_crosses_panel_gutter(
                        vertical_result, result, unit, bg_image=art_bg
                    )
                ):
                    rendered_result, did_render = vertical_result, True
            elif (
                did_render
                and allow_vertical_sfx
                and (
                    _is_compact_sfx_render(translated)
                    or len(re.findall(r"[A-Za-z]+", translated)) <= 3
                )
            ):
                cand_vertical = _prefer_vertical_sfx(
                    result=result,
                    horizontal=rendered_result,
                    text=translated,
                    unit=unit,
                    rendered_pixel_mask=rendered_pixel_mask,
                    bg_image=art_bg,
                )
                if (
                    cand_vertical is not rendered_result
                    and not _render_collides_with_balloons(
                        rendered_result=cand_vertical,
                        result=result,
                        unit=unit,
                        units=units,
                        unit_idx=unit_idx,
                        renderable_unit_mask=renderable_unit_mask,
                    )
                    and not _render_crosses_panel_gutter(
                        cand_vertical, result, unit, bg_image=art_bg
                    )
                ):
                    rendered_result = cand_vertical
            if not did_render and unit.tilt is not None:
                # Slanted lettering (a book title) on coloured art has no
                # flat box for the upright renderers: draw along its slant.
                tilted_result, tilted_did_render = _render_tilted_lettering(
                    result, translated, unit
                )
                if tilted_did_render and not _render_collides_with_previous(
                    rendered_result=tilted_result,
                    result=result,
                    rendered_pixel_mask=rendered_pixel_mask,
                ):
                    rendered_result, did_render = tilted_result, True
            if (
                not did_render
                and not collided
                and unit.bubble is None
                and effective_style == "sfx"
                and any(ch.isalnum() for ch in translated)
            ):
                # Narrow upright vocalizations / breath SFX on art (e.g.
                # karamitsuku/185's フゥ♡, ハァ♡, ハァ〜♡) fail their tight raw
                # box and skip vertical rotation; widen into free panel space
                # clear of balloons and gutters before falling back to
                # render-failed.
                clamped_result, clamped_did_render = _render_panel_clamped_sfx(
                    result=result,
                    text=translated,
                    unit=unit,
                    units=units,
                    unit_idx=unit_idx,
                    renderable_unit_mask=renderable_unit_mask,
                    rendered_pixel_mask=rendered_pixel_mask,
                    preserved_sfx_mask=preserved_sfx_mask,
                    bg_image=art_bg,
                )
                if (
                    clamped_did_render
                    and not _render_collides_with_previous(
                        rendered_result=clamped_result,
                        result=result,
                        rendered_pixel_mask=rendered_pixel_mask,
                    )
                    and not _render_collides_with_balloons(
                        rendered_result=clamped_result,
                        result=result,
                        unit=unit,
                        units=units,
                        unit_idx=unit_idx,
                        renderable_unit_mask=renderable_unit_mask,
                    )
                ):
                    rendered_result, did_render = clamped_result, True
            if not did_render and straddle_gutter_fallback is not None:
                rendered_result, did_render = straddle_gutter_fallback, True
            if did_render:
                rendered_units += 1
                changed = np.any(rendered_result != result, axis=2)
                rendered_pixel_mask[changed] = 255
                result = rendered_result
            else:
                failed_render_units += 1
                result = _restore_unit_source_text(
                    result=result,
                    original=image,
                    unit=unit,
                    protected_mask=rendered_pixel_mask,
                )
                if (
                    preserved_sfx_mask is not None
                    and unit.region.mask is not None
                    and unit.region.mask.shape[:2] == (unit.region.h, unit.region.w)
                ):
                    rx1, ry1 = max(0, unit.region.x), max(0, unit.region.y)
                    rx2 = min(image.shape[1], unit.region.x + unit.region.w)
                    ry2 = min(image.shape[0], unit.region.y + unit.region.h)
                    if rx2 > rx1 and ry2 > ry1:
                        preserved_sfx_mask[ry1:ry2, rx1:rx2] |= (
                            unit.region.mask[
                                ry1 - unit.region.y : ry2 - unit.region.y,
                                rx1 - unit.region.x : rx2 - unit.region.x,
                            ]
                            > 0
                        ).astype(np.uint8) * 255
                for part in lettering_windows.get(unit_idx, []):
                    _paint_window(lettering_mask, part, 0)

    if lettering_clean is not None:
        rebuilt = (lettering_mask > 0) & ~_drawn_text_area(rendered_pixel_mask)
        result[rebuilt] = lettering_clean[rebuilt]

    logger.info(
        "Page coverage: detected=%d, OCR=%d, rendered=%d, "
        "OCR-empty=%d, OCR-unsure=%d, render-failed=%d, filtered=%d.",
        prepared.detected_units,
        len(units),
        rendered_units,
        prepared.empty_ocr_units,
        prepared.unsure_ocr_units,
        failed_render_units,
        skipped_units,
    )

    # 6. Save output
    out = _resolve_output_path(image_path, output_path, cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    _save_image(out, result)
    logger.debug("Saved translated image: %s", out)
    logger.debug("=" * 60)

    return out


def translate_directory(
    input_dir: str | Path,
    config: Settings | None = None,
) -> list[Path]:
    """
    Translate all images in a directory.

    Args:
        input_dir: Directory containing manga page images.
        config: Settings override.

    Returns:
        List of paths to translated images.
    """
    cfg = config or settings
    input_dir = Path(input_dir)

    image_files = list_image_files(input_dir)

    if not image_files:
        logger.warning("No image files found in %s", input_dir)
        return []

    logger.info("Found %d images to translate in %s", len(image_files), input_dir)
    return translate_images(image_files, config=cfg)


def build_page_glossary(
    pages: list[PreparedPage],
    config: Settings | None = None,
) -> str | None:
    """Character notes for a chapter, from the OCR text of its prepared pages.

    One cheap model call over every page, so pages translated in parallel
    agree on names, gender and pronouns. None for a single page.
    """
    cfg = config or settings
    page_texts = [page.source_texts_in_reading_order() for page in pages]
    if sum(1 for texts in page_texts if texts) < 2:
        return None
    return build_chapter_glossary(
        page_texts,
        source_lang=cfg.source_lang,
        model=cfg.active_translation_model,
    )


def map_pages(
    process: Callable[[_Task], _Result], tasks: list[_Task], max_workers: int
) -> Iterator[_Result]:
    """Run `process` on every task, `max_workers` at a time, yielding each
    result as it finishes (not in task order).

    The next page starts as soon as one is done, so a slow page holds nothing
    up. `tasks` is emptied, so a finished page's image can be freed.
    """
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending = {pool.submit(process, task) for task in tasks}
        tasks.clear()
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            while done:
                yield done.pop().result()


def translate_images(
    image_files: list[str | Path],
    config: Settings | None = None,
) -> list[Path]:
    """
    Translate a list of image files as one chapter.

    Every page is detected and OCR'd first, then one model call writes
    character notes for the chapter, then every page is translated and
    rendered with those notes. Both phases work on up to
    MODAL_MAX_PARALLEL_PAGES pages at once.
    """
    cfg = config or settings
    files = [Path(f) for f in image_files]
    total = len(files)

    if total == 0:
        logger.warning("No input images provided.")
        return []

    max_workers = max(1, min(cfg.modal_max_parallel_pages, total))
    if max_workers > 1:
        logger.info(
            "Processing up to %d pages in parallel.",
            max_workers,
        )

    # Phase 1: detection and OCR.
    def _prepare_one(task: tuple[int, Path]) -> tuple[int, PreparedPage | None]:
        i, img_path = task
        started_at = time.monotonic()
        logger.info("Page %d/%d reading: %s", i, total, img_path.name)
        try:
            prepared = prepare_page(img_path, config=cfg)
        except Exception as e:
            logger.error("Failed to process %s: %s", img_path.name, e)
            return i, None
        logger.info(
            "Page %d/%d read: %s, %d line(s) (%.1fs)",
            i,
            total,
            img_path.name,
            len(prepared.units),
            time.monotonic() - started_at,
        )
        return i, prepared

    prepared_by_number: dict[int, PreparedPage] = {}
    for i, prepared in map_pages(_prepare_one, list(enumerate(files, start=1)), max_workers):
        if prepared is not None:
            prepared_by_number[i] = prepared
    finish_tasks = sorted(prepared_by_number.items())
    prepared_by_number.clear()

    glossary = build_page_glossary([page for _, page in finish_tasks], cfg)

    # Phase 2: translation, erasing and rendering.
    def _finish_one(task: tuple[int, PreparedPage]) -> tuple[int, Path | None]:
        i, prepared = task
        started_at = time.monotonic()
        try:
            out = finish_page(prepared, config=cfg, glossary=glossary)
        except Exception as e:
            logger.error("Failed to process %s: %s", prepared.image_path.name, e)
            return i, None
        logger.info(
            "Page %d/%d finished: %s -> %s (%.1fs)",
            i,
            total,
            prepared.image_path.name,
            out,
            time.monotonic() - started_at,
        )
        return i, out

    outputs = {
        i: out
        for i, out in map_pages(_finish_one, finish_tasks, max_workers)
        if out is not None
    }
    results = [outputs[i] for i in sorted(outputs)]

    logger.info("\nDone! Translated %d/%d images.", len(results), total)
    return results


def is_image_file(path: str | Path) -> bool:
    """Return True if `path` is a supported image file."""
    p = Path(path)
    return p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS


def list_image_files(input_dir: str | Path) -> list[Path]:
    """List supported image files in a directory."""
    input_path = Path(input_dir)
    if not input_path.is_dir():
        raise NotADirectoryError(f"Not a directory: {input_path}")
    return sorted(f for f in input_path.iterdir() if is_image_file(f))


def _resolve_output_path(
    image_path: Path, output_path: str | Path | None, cfg: Settings
) -> Path:
    """Determine the output file path."""
    if output_path:
        return Path(output_path)
    out_dir = cfg.output_dir
    return out_dir / image_path.name


def _save_image(output_path: Path, image_bgr: np.ndarray) -> None:
    """Save an image with format-aware compression to avoid file-size bloat.

    For WebP and JPEG, uses PIL with tuned quality settings that produce sizes
    close to professional scanlation quality.  Other formats fall back to
    cv2.imwrite for simplicity.
    """
    ext = output_path.suffix.lower()
    if ext in (".webp", ".jpg", ".jpeg"):
        # cv2 stores BGR; PIL expects RGB
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = PILImage.fromarray(rgb)
        if ext == ".webp":
            pil_img.save(
                str(output_path),
                format="WEBP",
                quality=_WEBP_QUALITY,
                method=_WEBP_METHOD,
            )
        else:
            pil_img.save(
                str(output_path),
                format="JPEG",
                quality=_JPEG_QUALITY,
                optimize=True,
            )
    else:
        cv2.imwrite(str(output_path), image_bgr)


def _build_preserved_sfx_mask(
    page_text_mask: np.ndarray | None,
    units: list[RenderTextUnit],
    renderable_unit_mask: list[bool],
    lettering_mask: np.ndarray,
    page_shape: tuple[int, int],
) -> np.ndarray | None:
    """Page mask of detector-found Japanese SFX/lettering left unerased on the page."""
    if page_text_mask is None or page_text_mask.shape[:2] != page_shape:
        return None
    preserved = (page_text_mask > 0).astype(np.uint8)
    if not np.any(preserved):
        return None
    page_h, page_w = page_shape
    erased = (lettering_mask > 0).astype(np.uint8)
    for unit, ok in zip(units, renderable_unit_mask):
        if not ok:
            continue
        r = unit.region
        if r.mask is not None and r.mask.shape[:2] == (r.h, r.w):
            rx1, ry1 = max(0, r.x), max(0, r.y)
            rx2, ry2 = min(page_w, r.x + r.w), min(page_h, r.y + r.h)
            if rx2 > rx1 and ry2 > ry1:
                erased[ry1:ry2, rx1:rx2] |= (
                    r.mask[ry1 - r.y : ry2 - r.y, rx1 - r.x : rx2 - r.x] > 0
                ).astype(np.uint8)
        if unit.bubble is not None:
            b = unit.bubble
            bx1, by1 = max(0, b.x), max(0, b.y)
            bx2, by2 = min(page_w, b.x + b.w), min(page_h, b.y + b.h)
            if bx2 > bx1 and by2 > by1:
                erased[by1:by2, bx1:bx2] |= (
                    b.mask[by1 - b.y : by2 - b.y, bx1 - b.x : bx2 - b.x] > 0
                ).astype(np.uint8)
    erased = cv2.dilate(erased, np.ones((7, 7), np.uint8))
    preserved[erased > 0] = 0
    if not np.any(preserved):
        return None
    return (preserved > 0).astype(np.uint8) * 255


def _render_collides_with_preserved_sfx(
    rendered_result: np.ndarray,
    result: np.ndarray,
    unit: RenderTextUnit,
    preserved_sfx_mask: np.ndarray | None,
) -> bool:
    """Return True when newly drawn text overlaps unerased Japanese SFX."""
    if preserved_sfx_mask is None or not np.any(preserved_sfx_mask):
        return False
    changed = np.any(rendered_result != result, axis=2)
    ys, xs = np.nonzero(changed)
    new_count = int(xs.size)
    if new_count == 0:
        return False
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    sub_pres = (preserved_sfx_mask[cy1:cy2, cx1:cx2] > 0).astype(np.uint8)
    if not np.any(sub_pres):
        return False
    sub_pres = cv2.dilate(sub_pres, np.ones((5, 5), np.uint8)) > 0
    # Exclude pixels immediately next to the unit's own source glyphs.
    r = unit.region
    if r.mask is not None and r.mask.shape[:2] == (r.h, r.w):
        rx1, ry1 = max(cx1, r.x), max(cy1, r.y)
        rx2, ry2 = min(cx2, r.x + r.w), min(cy2, r.y + r.h)
        if rx2 > rx1 and ry2 > ry1:
            own = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
            own[ry1 - cy1 : ry2 - cy1, rx1 - cx1 : rx2 - cx1] = (
                r.mask[ry1 - r.y : ry2 - r.y, rx1 - r.x : rx2 - r.x] > 0
            ).astype(np.uint8)
            sub_pres &= ~(cv2.dilate(own, np.ones((9, 9), np.uint8)) > 0)
    overlap = int(np.count_nonzero(changed[cy1:cy2, cx1:cx2] & sub_pres))
    return overlap > max(20, int(new_count * 0.02))


def _render_collides_with_previous(
    rendered_result: np.ndarray,
    result: np.ndarray,
    rendered_pixel_mask: np.ndarray,
) -> bool:
    """Return True when newly rendered pixels overlap earlier translations."""
    changed = np.any(rendered_result != result, axis=2)
    new_count = int(np.count_nonzero(changed))
    if new_count == 0 or not np.any(rendered_pixel_mask):
        return False
    ys, xs = np.nonzero(changed)
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    page_h, page_w = result.shape[:2]
    px1, py1 = max(0, cx1 - 2), max(0, cy1 - 2)
    px2, py2 = min(page_w, cx2 + 2), min(page_h, cy2 + 2)
    prev_crop = (rendered_pixel_mask[py1:py2, px1:px2] > 0).astype(np.uint8)
    if not np.any(prev_crop):
        return False
    prev_dilated = cv2.dilate(prev_crop, np.ones((5, 5), np.uint8)) > 0
    local_prev = prev_dilated[cy1 - py1 : cy2 - py1, cx1 - px1 : cx2 - px1]
    overlap = int(np.count_nonzero(changed[cy1:cy2, cx1:cx2] & local_prev))
    # Adjacent balloons or art narration blocks are often close; even a single
    # colliding word makes both lines hard to read.  Cap the absolute tolerance
    # so long multi-line passages cannot sneak a whole overlapping word under
    # a percentage threshold.
    limit = min(36, max(16, int(new_count * 0.02)))
    return overlap > limit


def _render_collides_with_balloons(
    rendered_result: np.ndarray,
    result: np.ndarray,
    unit: RenderTextUnit,
    units: list[RenderTextUnit],
    unit_idx: int,
    renderable_unit_mask: list[bool],
) -> bool:
    """Return True when a box render draws onto another unit's balloon.

    ``render_text_on_image`` runs for balloon-less lettering and for balloon
    units whose bubble render fell back to the box renderer; catching overlaps
    with any other unit's balloon keeps sibling balloons from overwriting each
    other and routes art dialogue to ``_render_art_dialogue``.
    """
    changed = np.any(rendered_result != result, axis=2)
    new_count = int(np.count_nonzero(changed))
    if new_count == 0:
        return False

    ys, xs = np.nonzero(changed)
    cx1, cy1, cx2, cy2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    page_h, page_w = result.shape[:2]
    is_dialogue = unit.style_hint == "dialogue"
    pad = 5 if is_dialogue else 3
    kernel = np.ones((2 * pad + 1, 2 * pad + 1), np.uint8) if pad > 0 else None

    balloon_mask = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
    hit_any = False
    for jdx, (other, ok) in enumerate(zip(units, renderable_unit_mask)):
        if jdx == unit_idx or not ok or other.bubble is None:
            continue
        ob = other.bubble
        if (
            ob.x + ob.w + pad <= cx1
            or ob.x - pad >= cx2
            or ob.y + ob.h + pad <= cy1
            or ob.y - pad >= cy2
        ):
            continue
        ox1, oy1 = max(0, ob.x), max(0, ob.y)
        ox2, oy2 = min(page_w, ob.x + ob.w), min(page_h, ob.y + ob.h)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        ex1, ey1 = max(cx1, ox1 - pad), max(cy1, oy1 - pad)
        ex2, ey2 = min(cx2, ox2 + pad), min(cy2, oy2 + pad)
        if ex2 <= ex1 or ey2 <= ey1:
            continue
        # Crop slightly around the overlap window and dilate in local coords.
        sx1, sy1 = max(ox1, ex1 - pad), max(oy1, ey1 - pad)
        sx2, sy2 = min(ox2, ex2 + pad), min(oy2, ey2 + pad)
        if sx2 <= sx1 or sy2 <= sy1:
            continue
        local = (ob.mask[sy1 - ob.y : sy2 - ob.y, sx1 - ob.x : sx2 - ob.x] > 0).astype(
            np.uint8
        )
        if kernel is not None:
            padded = np.zeros(
                (ey2 - ey1 + 2 * pad, ex2 - ex1 + 2 * pad), dtype=np.uint8
            )
            px, py = sx1 - (ex1 - pad), sy1 - (ey1 - pad)
            padded[py : py + (sy2 - sy1), px : px + (sx2 - sx1)] = local
            dilated = cv2.dilate(padded, kernel)[pad : pad + (ey2 - ey1), pad : pad + (ex2 - ex1)]
        else:
            dilated = local[ey1 - sy1 : ey2 - sy1, ex1 - sx1 : ex2 - sx1]
        balloon_mask[ey1 - cy1 : ey2 - cy1, ex1 - cx1 : ex2 - cx1] |= dilated
        hit_any = True

    if not hit_any:
        return False

    # Exclude the unit's own source glyphs if a neighbour's dilation grazed them.
    r = unit.region
    if r.mask is not None and r.mask.shape[:2] == (r.h, r.w):
        rx1, ry1 = max(cx1, r.x), max(cy1, r.y)
        rx2, ry2 = min(cx2, r.x + r.w), min(cy2, r.y + r.h)
        if rx2 > rx1 and ry2 > ry1:
            own = r.mask[ry1 - r.y : ry2 - r.y, rx1 - r.x : rx2 - r.x] > 0
            balloon_mask[ry1 - cy1 : ry2 - cy1, rx1 - cx1 : rx2 - cx1][own] = 0

    overlap = int(np.count_nonzero(changed[cy1:cy2, cx1:cx2] & (balloon_mask > 0)))
    threshold = max(16, int(new_count * 0.015)) if is_dialogue else max(24, int(new_count * 0.025))
    return overlap > threshold


# A column at least this many times taller than wide holds vertical lettering.
_VERTICAL_SFX_MIN_ASPECT = 2.2
_VERTICAL_SFX_MIN_SIZE_SHARE = 0.5  # of the column's width


def _render_vertical_sfx(
    result: np.ndarray,
    text: str,
    unit: RenderTextUnit,
    min_aspect: float = _VERTICAL_SFX_MIN_ASPECT,
    bg_image: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Draw short SFX along a tall, narrow column, reading top to bottom.

    The column is rotated a quarter turn, the text is drawn as ordinary
    horizontal SFX lettering filling it, and the column is rotated back. This
    is how English scanlations letter vertical sound effects.
    """
    region = unit.region
    img_h, img_w = result.shape[:2]
    x1, y1 = max(0, int(region.x)), max(0, int(region.y))
    x2 = min(img_w, int(region.x + region.w))
    y2 = min(img_h, int(region.y + region.h))
    # Derive the column box from the actual glyph footprint when available:
    # _group_to_region pads crops (and clips at page edges like y=0), which can
    # widen a tall column enough to drop its aspect below min_aspect.
    if region.mask is not None and region.mask.shape[:2] == (region.h, region.w):
        ys, xs = np.nonzero(region.mask > 0)
        if xs.size > 0:
            pad = 4
            x1 = max(0, int(region.x + xs.min()) - pad)
            y1 = max(0, int(region.y + ys.min()) - pad)
            x2 = min(img_w, int(region.x + xs.max()) + 1 + pad)
            y2 = min(img_h, int(region.y + ys.max()) + 1 + pad)
    # Trim or shift the vertical column clear of any panel border / outer frame.
    gpad = max(96, int(max(x2 - x1, y2 - y1) * 0.5))
    wx1, wy1 = max(0, x1 - gpad), max(0, y1 - gpad)
    wx2, wy2 = min(img_w, x2 + gpad), min(img_h, y2 + gpad)
    gutter = _combined_panel_gutter_barrier(result, bg_image, wx1, wy1, wx2, wy2)
    if gutter is not None:
        free = (gutter == 0).astype(np.uint8)
        _, labels = cv2.connectedComponents(free, connectivity=4)
        gutter_img = bg_image if bg_image is not None else result
        crop_gray = cv2.cvtColor(gutter_img[wy1:wy2, wx1:wx2], cv2.COLOR_BGR2GRAY)
        own_comp, _, _ = _pick_own_panel_comp(
            labels=labels,
            crop_gray=crop_gray,
            region=region,
            win=(wx1, wy1, wx2, wy2),
            page_shape=(img_h, img_w),
        )
        if own_comp > 0:
            own_panel = labels == own_comp
            sub_y1, sub_y2 = max(0, y1 - wy1), min(wy2 - wy1, y2 - wy1)
            sub_x1, sub_x2 = max(0, x1 - wx1), min(wx2 - wx1, x2 - wx1)
            col_band = own_panel[sub_y1:sub_y2, :]
            if np.any(col_band):
                pcols = np.where(np.any(col_band, axis=0))[0]
                px1, px2 = wx1 + int(pcols[0]), wx1 + int(pcols[-1]) + 1
                orig_w = x2 - x1
                if x1 < px1:
                    shift = min(px1 - x1, max(0, px2 - x2))
                    x1 = max(px1, x1 + shift)
                    x2 = min(px2, max(x2 + shift, x1 + min(orig_w, px2 - px1)))
                if x2 > px2:
                    shift = min(x2 - px2, max(0, x1 - px1))
                    x2 = min(px2, x2 - shift)
                    x1 = max(px1, min(x1 - shift, x2 - min(orig_w, px2 - px1)))
                sub_x1, sub_x2 = max(0, x1 - wx1), min(wx2 - wx1, x2 - wx1)
            row_band = own_panel[:, sub_x1:sub_x2]
            if np.any(row_band):
                prows = np.where(np.any(row_band, axis=1))[0]
                py1, py2 = wy1 + int(prows[0]), wy1 + int(prows[-1]) + 1
                y1 = max(y1, py1)
                y2 = min(y2, py2)
    col_w, col_h = x2 - x1, y2 - y1
    if col_w < 16 or col_h < col_w * min_aspect:
        return result, False

    rotated = np.ascontiguousarray(
        cv2.rotate(result[y1:y2, x1:x2], cv2.ROTATE_90_COUNTERCLOCKWISE)
    )
    rot_h, rot_w = rotated.shape[:2]
    padding = max(3, int(col_w * 0.08))
    # One line along the column, at least half its width tall: repeats of
    # one word ("THROB THROB THROB") are dropped rather than wrapped small.
    line_text = fit_repeated_sfx_to_line(
        text,
        line_length=rot_w - 2 * padding,
        min_size=int(col_w * _VERTICAL_SFX_MIN_SIZE_SHARE),
    )
    drawn, did_render = render_text_on_image(
        rotated,
        line_text,
        0,
        0,
        rot_w,
        rot_h,
        style_hint="sfx",
        # Keep clear of the column's edges, which often touch a panel border.
        padding=padding,
        text_color=unit.text_color,
        allow_bubble_expansion=False,
        return_status=True,
    )
    if not did_render:
        return result, False

    out = result.copy()
    out[y1:y2, x1:x2] = cv2.rotate(drawn, cv2.ROTATE_90_CLOCKWISE)
    logger.debug(
        "Vertical SFX render: box=(%d,%d,%d,%d) text='%s'",
        x1, y1, col_w, col_h, " ".join(line_text.split())[:40],
    )
    return out, True


# The vertical render replaces a horizontal one whose letters are this many
# times smaller.  A column only this much taller than wide qualifies: the
# horizontal render exists, so the gain alone decides.
_VERTICAL_SFX_GAIN = 1.35
_VERTICAL_SFX_PREFER_ASPECT = 1.6


def _prefer_vertical_sfx(
    result: np.ndarray,
    horizontal: np.ndarray,
    text: str,
    unit: RenderTextUnit,
    rendered_pixel_mask: np.ndarray,
    bg_image: np.ndarray | None = None,
) -> np.ndarray:
    """The vertical render of a tall SFX column when the horizontal one is tiny.

    A horizontal "CREAK" must fit the column's width, so next to big vertical
    lettering it comes out a fraction of the source size.  Drawn along the
    column it is as big as the column is wide.
    """
    vertical, did_render = _render_vertical_sfx(
        result,
        text,
        unit,
        min_aspect=_VERTICAL_SFX_PREFER_ASPECT,
        bg_image=bg_image,
    )
    if not did_render or _render_collides_with_previous(
        rendered_result=vertical, result=result, rendered_pixel_mask=rendered_pixel_mask
    ):
        return horizontal
    horizontal_size = _drawn_letter_size(np.any(horizontal != result, axis=2), across=False)
    vertical_size = _drawn_letter_size(np.any(vertical != result, axis=2), across=True)
    if horizontal_size <= 0 or vertical_size < horizontal_size * _VERTICAL_SFX_GAIN:
        return horizontal
    logger.debug(
        "  Vertical SFX preferred for unit at (%d,%d): letters %d px instead of %d px.",
        unit.region.x,
        unit.region.y,
        vertical_size,
        horizontal_size,
    )
    return vertical


def _drawn_letter_size(drawn: np.ndarray, across: bool) -> int:
    """Median letter height of drawn text (its width when drawn rotated).

    Filters out small punctuation dots (like ellipses) so ``...`` cannot drag
    the median down to 4 px and falsely trigger vertical SFX rotation.
    """
    count, _, stats, _ = cv2.connectedComponentsWithStats(drawn.astype(np.uint8), connectivity=8)
    if count <= 1:
        return 0
    stats = stats[1:]
    stats = stats[stats[:, cv2.CC_STAT_AREA] >= 12]
    if stats.size == 0:
        return 0
    side = cv2.CC_STAT_WIDTH if across else cv2.CC_STAT_HEIGHT
    sizes = stats[:, side]
    peak = int(sizes.max())
    letters = sizes[sizes >= max(6, int(round(peak * 0.45)))]
    return int(np.median(letters if letters.size else sizes))


def _render_obstacle_mask(
    page_shape: tuple[int, int],
    unit: RenderTextUnit,
    units: list[RenderTextUnit],
    unit_idx: int,
    renderable_unit_mask: list[bool],
    rendered_pixel_mask: np.ndarray,
    *,
    preserved_sfx_mask: np.ndarray | None = None,
    preserve_own_glyphs: bool = True,
    balloon_pad: int = 6,
) -> np.ndarray:
    """Page-wide obstacle mask of rendered pixels, preserved SFX, and other balloons/regions."""
    page_h, page_w = page_shape
    obstacles = np.zeros((page_h, page_w), dtype=np.uint8)
    b_pad = max(1, int(balloon_pad))
    b_k = 2 * b_pad + 1
    for jdx, (other, ok) in enumerate(zip(units, renderable_unit_mask)):
        if jdx == unit_idx or not ok:
            continue
        if other.bubble is not None:
            ob = other.bubble
            x1, y1 = max(0, ob.x - b_pad), max(0, ob.y - b_pad)
            x2, y2 = min(page_w, ob.x + ob.w + b_pad), min(page_h, ob.y + ob.h + b_pad)
            if x2 > x1 and y2 > y1:
                sub = obstacles[y1:y2, x1:x2]
                ox1, oy1 = max(0, ob.x), max(0, ob.y)
                ox2, oy2 = min(page_w, ob.x + ob.w), min(page_h, ob.y + ob.h)
                if ox2 > ox1 and oy2 > oy1:
                    om = (
                        ob.mask[oy1 - ob.y : oy2 - ob.y, ox1 - ob.x : ox2 - ob.x] > 0
                    ).astype(np.uint8)
                    om = cv2.dilate(om, np.ones((b_k, b_k), np.uint8))
                    sub[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1] |= om
        else:
            r = other.region
            x1, y1 = max(0, r.x - b_pad), max(0, r.y - b_pad)
            x2, y2 = min(page_w, r.x + r.w + b_pad), min(page_h, r.y + r.h + b_pad)
            if x2 > x1 and y2 > y1:
                obstacles[y1:y2, x1:x2] = 1

    if preserved_sfx_mask is not None and preserved_sfx_mask.shape[:2] == page_shape:
        if np.any(preserved_sfx_mask):
            p_k = 2 * max(3, min(5, b_pad)) + 1
            obstacles |= cv2.dilate(
                (preserved_sfx_mask > 0).astype(np.uint8), np.ones((p_k, p_k), np.uint8)
            )

    # Never mask out our own source glyphs when a neighbour's dilation touched them.
    region = unit.region
    if (
        preserve_own_glyphs
        and region.mask is not None
        and region.mask.shape[:2] == (region.h, region.w)
    ):
        rx1, ry1 = max(0, region.x), max(0, region.y)
        rx2, ry2 = min(page_w, region.x + region.w), min(page_h, region.y + region.h)
        if rx2 > rx1 and ry2 > ry1:
            own = (
                region.mask[
                    ry1 - region.y : ry2 - region.y, rx1 - region.x : rx2 - region.x
                ]
                > 0
            )
            obstacles[ry1:ry2, rx1:rx2][own] = 0

    if np.any(rendered_pixel_mask):
        r_k = 2 * max(3, b_pad + 1) + 1
        obstacles |= cv2.dilate(
            (rendered_pixel_mask > 0).astype(np.uint8), np.ones((r_k, r_k), np.uint8)
        )
    return obstacles


def _render_art_dialogue(
    *,
    result: np.ndarray,
    text: str,
    unit: RenderTextUnit,
    units: list[RenderTextUnit],
    unit_idx: int,
    renderable_unit_mask: list[bool],
    rendered_pixel_mask: np.ndarray,
    preserved_sfx_mask: np.ndarray | None = None,
    bg_image: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Draw balloon-less dialogue/narration on art in a widened outlined box.

    Vertical Japanese narration on art sits in narrow columns (~25-55 px) that
    cannot wrap horizontal English without failing or dropping words.  Widen
    horizontally (and expand vertically into clear art when sandwiched between
    adjacent balloons) around the source glyphs, carving out other balloons,
    text regions and already-rendered lettering, and draw outlined text via
    ``render_text_in_bubble`` (never dropping words).
    """
    page_h, page_w = result.shape[:2]
    region = unit.region
    center = _region_glyph_center(region)
    if center is None:
        center = (region.x + region.w // 2, region.y + region.h // 2)
    gx, gy = center

    margin = 6
    min_font = bubble_min_font_size(page_h)
    max_font = min(
        _source_glyph_font_size(unit),
        max(min_font + 4, int(round(page_h * 0.022))),
    )
    max_w = min(int(page_w * 0.48), max(260, int(region.h * 1.35), region.w + 80))
    base_w = max(region.w + 16, min(110, max_w))
    raw_widths = [
        base_w,
        max(base_w, int(page_w * 0.16)),
        max(base_w, int(page_w * 0.22)),
        max(base_w, int(page_w * 0.30)),
        max(base_w, int(page_w * 0.38)),
        max_w,
    ]
    widths: list[int] = []
    for w in raw_widths:
        cw = min(max_w, max(48, w))
        if not widths or cw > widths[-1] + 8:
            widths.append(cw)

    base_h = max(region.h + 12, 72)
    raw_heights = [
        base_h,
        max(base_h + 44, int(region.h * 1.25)),
        max(base_h + 96, int(region.h * 1.65)),
        max(base_h + 150, int(region.h * 2.15)),
    ]
    heights: list[int] = []
    for h in raw_heights:
        ch = min(page_h - 2 * margin, h)
        if not heights or ch > heights[-1] + 12:
            heights.append(ch)

    fallback_fit: tuple[int, int, int, np.ndarray, tuple[int, int] | None] | None = None
    obstacles = _render_obstacle_mask(
        (page_h, page_w),
        unit,
        units,
        unit_idx,
        renderable_unit_mask,
        rendered_pixel_mask,
        preserved_sfx_mask=preserved_sfx_mask,
        balloon_pad=6,
    )
    # Compute panel borders once over a wide padded window using both the
    # OpenCV erase and LaMa rebuild so borders damaged by either pass remain intact.
    gutter_img = bg_image if bg_image is not None else result
    gpad = max(120, int(max(region.w, region.h) * 0.8))
    gwx1 = max(0, region.x - gpad)
    gwy1 = max(0, region.y - gpad)
    gwx2 = min(page_w, region.x + region.w + gpad)
    gwy2 = min(page_h, region.y + region.h + gpad)
    wide_gutter = _combined_panel_gutter_barrier(
        result, bg_image, gwx1, gwy1, gwx2, gwy2
    )
    page_gutter = np.zeros((page_h, page_w), dtype=np.uint8)
    if wide_gutter is not None:
        page_gutter[gwy1:gwy2, gwx1:gwx2] = wide_gutter

    for balloon_pad in (6, 2):
        if balloon_pad != 6:
            obstacles = _render_obstacle_mask(
                (page_h, page_w),
                unit,
                units,
                unit_idx,
                renderable_unit_mask,
                rendered_pixel_mask,
                preserved_sfx_mask=preserved_sfx_mask,
                balloon_pad=balloon_pad,
            )
        for h_idx, cand_h in enumerate(heights):
            # First stay centred on the source glyphs; when wider/taller
            # candidates are needed for dialogue sandwiched between balloons
            # (e.g. basaki/39), let the box shift slightly toward open art below
            # or above the pinch while still anchored to the source glyphs.
            y_centers = (
                [gy]
                if h_idx < 2
                else [gy, gy + region.h // 3, gy - region.h // 3]
            )
            for cy in y_centers:
                by1 = int(
                    np.clip(cy - cand_h // 2, margin, max(margin, page_h - margin - cand_h))
                )
                by2 = min(page_h - margin, by1 + cand_h)
                anchor = center if cy == gy else None
                for cand_w in widths:
                    bx1 = int(
                        np.clip(
                            gx - cand_w // 2, margin, max(margin, page_w - margin - cand_w)
                        )
                    )
                    bx2 = min(page_w - margin, bx1 + cand_w)
                    bw, bh = bx2 - bx1, by2 - by1
                    if bw < 48 or bh < 36:
                        continue
                    free = (obstacles[by1:by2, bx1:bx2] == 0).astype(np.uint8)
                    gutter = _combined_panel_gutter_barrier(
                        result, bg_image, bx1, by1, bx2, by2
                    )
                    if gutter is not None:
                        free &= (gutter == 0).astype(np.uint8)
                    if wide_gutter is not None:
                        free &= (page_gutter[by1:by2, bx1:bx2] == 0).astype(np.uint8)
                    # Keep only the free component belonging to the unit's panel
                    # so text cannot leap across another balloon, rendered block,
                    # or outer panel border into a white page margin.
                    _, labels = cv2.connectedComponents(free, connectivity=4)
                    crop_gray = cv2.cvtColor(
                        gutter_img[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY
                    )
                    own_comp, _, _ = _pick_own_panel_comp(
                        labels=labels,
                        crop_gray=crop_gray,
                        region=region,
                        win=(bx1, by1, bx2, by2),
                        page_shape=(page_h, page_w),
                    )
                    if own_comp == 0:
                        lx = int(np.clip(gx - bx1, 0, bw - 1))
                        ly = int(np.clip(gy - by1, 0, bh - 1))
                        if not free[ly, lx]:
                            ys, xs = np.nonzero(free)
                            if ys.size < 64:
                                continue
                            k = int(np.argmin((xs - lx) ** 2 + (ys - ly) ** 2))
                            lx, ly = int(xs[k]), int(ys[k])
                        own_comp = int(labels[ly, lx])
                    comp = (labels == own_comp).astype(np.uint8) * 255
                    if cv2.countNonZero(comp) < 256:
                        continue
                    size = bubble_text_size(
                        text,
                        bx1,
                        by1,
                        comp,
                        page_h,
                        max_font_size=max_font,
                        text_center=anchor,
                        min_stroke=2,
                    )
                    if size >= min_font:
                        drawn, ok = render_text_in_bubble(
                            result,
                            text,
                            bx1,
                            by1,
                            comp,
                            max_font_size=max_font,
                            text_color=unit.text_color,
                            text_center=anchor,
                            page_height=page_h,
                            min_stroke=2,
                            bg_image=bg_image,
                        )
                        if ok:
                            logger.debug(
                                "Art dialogue render: size=%d box=(%d,%d,%d,%d) text='%s'",
                                size,
                                bx1,
                                by1,
                                bw,
                                bh,
                                " ".join(text.split())[:60],
                            )
                            return drawn, True
                    elif size > 0 and (fallback_fit is None or size > fallback_fit[0]):
                        fallback_fit = (size, bx1, by1, comp, anchor)
        if fallback_fit is not None:
            break

    if fallback_fit is not None:
        size, bx1, by1, comp, anchor = fallback_fit
        drawn, ok = render_text_in_bubble(
            result,
            text,
            bx1,
            by1,
            comp,
            max_font_size=max_font,
            text_color=unit.text_color,
            text_center=anchor,
            page_height=page_h,
            min_stroke=2,
            bg_image=bg_image,
        )
        if ok:
            logger.debug(
                "Art dialogue render (rescue): size=%d box=(%d,%d,%d,%d) text='%s'",
                size,
                bx1,
                by1,
                comp.shape[1],
                comp.shape[0],
                " ".join(text.split())[:60],
            )
            return drawn, True

    return result, False


def _render_narrow_balloon_rescue(
    *,
    result: np.ndarray,
    text: str,
    unit: RenderTextUnit,
    units: list[RenderTextUnit],
    unit_idx: int,
    renderable_unit_mask: list[bool],
    rendered_pixel_mask: np.ndarray,
    preserved_sfx_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Last-resort balloon render when an unbreakable word exceeds the interior.

    Starts by smoothing inward wavy notches across the balloon's own full
    horizontal bounding box (pad=0), then steps outward horizontally by the
    smallest collision-free margin while carving out other balloons, rendered
    text, and panel borders.  Draws with a 2 px outline and samples paper luma
    from the true balloon interior so text stays legible against the outline.
    """
    bubble = unit.bubble
    if bubble is None or bubble.w < 12 or bubble.h < 12:
        return result, False
    page_h, page_w = result.shape[:2]
    center = _region_glyph_center(unit.region)
    if center is None:
        center = (bubble.x + bubble.w // 2, bubble.y + bubble.h // 2)
    gx, gy = center

    obstacles = _render_obstacle_mask(
        (page_h, page_w),
        unit,
        units,
        unit_idx,
        renderable_unit_mask,
        rendered_pixel_mask,
        preserved_sfx_mask=preserved_sfx_mask,
    )

    row_w = np.sum(bubble.mask > 0, axis=1)
    max_row_w = int(row_w.max()) if row_w.size else 0
    if max_row_w == 0:
        return result, False
    wide_rows = row_w >= max(1, int(round(max_row_w * 0.55)))
    if not np.any(wide_rows):
        wide_rows = row_w > 0

    margin = 4
    by1 = max(0, bubble.y)
    by2 = min(page_h, bubble.y + bubble.h)
    bh = by2 - by1
    if bh < 16:
        return result, False
    local_wide = wide_rows[by1 - bubble.y : by2 - bubble.y]
    max_width = min(int(page_w * 0.28), bubble.w + 84)
    max_font = _balloon_font_cap(unit, bubble, page_h)

    for pad in (0, 6, 12, 20, 30, 42):
        bx1 = max(margin, bubble.x - pad)
        bx2 = min(page_w - margin, bubble.x + bubble.w + pad)
        bw = bx2 - bx1
        if bw < 16 or (pad > 0 and bw > max_width):
            continue
        cand = np.zeros((bh, bw), dtype=np.uint8)
        own_mask = np.zeros((bh, bw), dtype=np.uint8)
        ox1 = max(bx1, bubble.x)
        ox2 = min(bx2, bubble.x + bubble.w)
        if ox2 <= ox1:
            continue
        b_slice = bubble.mask[
            by1 - bubble.y : by2 - bubble.y, ox1 - bubble.x : ox2 - bubble.x
        ]
        own_mask[:, ox1 - bx1 : ox2 - bx1] = (b_slice > 0).astype(np.uint8) * 255
        cand[:, ox1 - bx1 : ox2 - bx1] = own_mask[:, ox1 - bx1 : ox2 - bx1]
        cand[local_wide, :] = 255

        free = (cand > 0) & (obstacles[by1:by2, bx1:bx2] == 0)
        gutter = _panel_gutter_barrier(result[by1:by2, bx1:bx2])
        if gutter is not None:
            gutter[own_mask > 0] = 0
            free &= gutter == 0
        if int(np.count_nonzero(free)) < 64:
            continue

        lx = int(np.clip(gx - bx1, 0, bw - 1))
        ly = int(np.clip(gy - by1, 0, bh - 1))
        if not free[ly, lx]:
            ys, xs = np.nonzero(free)
            k = int(np.argmin((xs - lx) ** 2 + (ys - ly) ** 2))
            lx, ly = int(xs[k]), int(ys[k])
        _, labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        comp = (labels == labels[ly, lx]).astype(np.uint8) * 255
        if cv2.countNonZero(comp) < 64:
            continue

        drawn, ok = render_text_in_bubble(
            result,
            text,
            bx1,
            by1,
            comp,
            max_font_size=max_font,
            text_color=unit.text_color,
            text_center=center,
            page_height=page_h,
            min_stroke=2,
            luma_mask=own_mask,
        )
        if ok:
            logger.debug(
                "Narrow balloon rescue: pad=%d box=(%d,%d,%d,%d) text='%s'",
                pad,
                bx1,
                by1,
                bw,
                bh,
                " ".join(text.split())[:60],
            )
            return drawn, True
    return result, False


def _panel_gutter_barrier(crop: np.ndarray) -> np.ndarray | None:
    """Thin pure-white or pure-black panel borders spanning a candidate box."""
    bh, bw = crop.shape[:2]
    if bh < 36 or bw < 48:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    barrier = np.zeros((bh, bw), dtype=np.uint8)
    found = False
    for is_black, mask in (
        (False, (gray >= 245).astype(np.uint8)),
        (True, (gray <= 25).astype(np.uint8)),
    ):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for c in range(1, count):
            cx, cy, cw, ch, area = (int(v) for v in stats[c])
            max_thick = 18 if is_black else 30
            tall = ch >= int(bh * 0.72) and area / max(1, ch) <= max_thick
            wide = cw >= int(bw * 0.72) and area / max(1, cw) <= max_thick
            if tall or wide:
                barrier[labels == c] = 1
                found = True
                # Extend crisp axis-aligned panel borders cleanly to the crop
                # edge so a glyph touching one tip cannot bridge across.
                if is_black and tall and cw <= 14:
                    barrier[:, cx : cx + cw] = 1
                if is_black and wide and ch <= 14:
                    barrier[cy : cy + ch, :] = 1

    # Also catch slanted or briefly interrupted double-lined white gutters
    # (thin white strip flanked by black panel borders on both sides, e.g.
    # basaki/69).
    white = gray >= 240
    black = (gray <= 45).astype(np.uint8)
    left_k = np.zeros((1, 29), dtype=np.uint8)
    left_k[0, :14] = 1
    right_k = np.zeros((1, 29), dtype=np.uint8)
    right_k[0, 15:] = 1
    v_gutter = (
        white
        & (cv2.dilate(black, left_k) > 0)
        & (cv2.dilate(black, right_k) > 0)
    )
    up_k = np.zeros((29, 1), dtype=np.uint8)
    up_k[:14, 0] = 1
    dn_k = np.zeros((29, 1), dtype=np.uint8)
    dn_k[15:, 0] = 1
    h_gutter = (
        white
        & (cv2.dilate(black, up_k) > 0)
        & (cv2.dilate(black, dn_k) > 0)
    )
    for gmask, is_vert in ((v_gutter, True), (h_gutter, False)):
        u8 = gmask.astype(np.uint8) * 255
        if cv2.countNonZero(u8) < 40:
            continue
        span = bh if is_vert else bw
        min_len = int(span * 0.50)
        lines = cv2.HoughLinesP(
            u8,
            1,
            np.pi / 180,
            threshold=max(30, min_len // 2),
            minLineLength=min_len,
            maxLineGap=max(24, int(span * 0.18)),
        )
        if lines is None:
            continue
        for x1, y1, x2, y2 in lines[:, 0]:
            dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
            if is_vert and dy >= int(bh * 0.65) and dx <= dy * 0.45:
                slope = (int(x2) - int(x1)) / float(int(y2) - int(y1))
                tx = int(round(int(x1) - slope * int(y1)))
                bx = int(round(int(x1) + slope * (bh - 1 - int(y1))))
                cv2.line(barrier, (tx, 0), (bx, bh - 1), 1, thickness=5)
                found = True
            elif not is_vert and dx >= int(bw * 0.65) and dy <= dx * 0.45:
                slope = (int(y2) - int(y1)) / float(int(x2) - int(x1))
                ly = int(round(int(y1) - slope * int(x1)))
                ry = int(round(int(y1) + slope * (bw - 1 - int(x1))))
                cv2.line(barrier, (0, ly), (bw - 1, ry), 1, thickness=5)
                found = True

    # Axis-aligned double-bordered white gutters partially interrupted by a
    # speech balloon or inpainted SFX (e.g. basaki/80 panel 1/2): a crisp
    # white strip flanked on both sides by black borders across >= 30% of the
    # window is still a full panel gutter.
    if bw >= 80:
        row_hg = np.mean(h_gutter, axis=1)
        matched_hg = [y for y in range(4, bh - 4) if row_hg[y] >= 0.30]
        i = 0
        while i < len(matched_hg):
            j = i
            while j + 1 < len(matched_hg) and matched_hg[j + 1] <= matched_hg[j] + 2:
                j += 1
            y_start, y_end = matched_hg[i], matched_hg[j] + 1
            if 2 <= y_end - y_start <= 32:
                barrier[max(0, y_start - 3) : min(bh, y_end + 3), :] = 1
                found = True
            i = j + 1
    if bh >= 80:
        col_vg = np.mean(v_gutter, axis=0)
        matched_vg = [x for x in range(4, bw - 4) if col_vg[x] >= 0.30]
        i = 0
        while i < len(matched_vg):
            j = i
            while j + 1 < len(matched_vg) and matched_vg[j + 1] <= matched_vg[j] + 2:
                j += 1
            x_start, x_end = matched_vg[i], matched_vg[j] + 1
            if 2 <= x_end - x_start <= 32:
                barrier[:, max(0, x_start - 3) : min(bw, x_end + 3)] = 1
                found = True
            i = j + 1

    # Catch outer panel frames (a crisp straight black border separating a
    # pure-white page margin from shaded/coloured panel art, even when the
    # black border connects to dark art, a panel corner, or is partially
    # interrupted by inpainted lettering).
    if bh >= 80:
        dark_v = cv2.dilate(black, np.ones((1, 3), np.uint8)) > 0
        col_dark = np.mean(dark_v, axis=0)
        matched_cols: list[int] = []
        for x in range(10, bw - 10):
            if col_dark[x] < 0.48:
                continue
            lf = float(np.mean(white[:, max(0, x - 30) : x - 2]))
            rf = float(np.mean(white[:, x + 3 : min(bw, x + 31)]))
            if (lf >= 0.85 and rf < 0.75) or (rf >= 0.85 and lf < 0.75):
                matched_cols.append(x)
        i = 0
        while i < len(matched_cols):
            j = i
            while j + 1 < len(matched_cols) and matched_cols[j + 1] <= matched_cols[j] + 2:
                j += 1
            x_start, x_end = matched_cols[i], matched_cols[j] + 1
            if x_end - x_start <= 12:
                barrier[:, x_start:x_end] = 1
                found = True
            i = j + 1

    if bw >= 80:
        dark_h = cv2.dilate(black, np.ones((3, 1), np.uint8)) > 0
        row_dark = np.mean(dark_h, axis=1)
        matched_rows: list[int] = []
        for y in range(10, bh - 10):
            if row_dark[y] < 0.48:
                continue
            tf = float(np.mean(white[max(0, y - 30) : y - 2, :]))
            bf = float(np.mean(white[y + 3 : min(bh, y + 31), :]))
            if (tf >= 0.85 and bf < 0.75) or (bf >= 0.85 and tf < 0.75):
                matched_rows.append(y)
        i = 0
        while i < len(matched_rows):
            j = i
            while j + 1 < len(matched_rows) and matched_rows[j + 1] <= matched_rows[j] + 2:
                j += 1
            y_start, y_end = matched_rows[i], matched_rows[j] + 1
            if y_end - y_start <= 12:
                barrier[y_start:y_end, :] = 1
                found = True
            i = j + 1

    if not found:
        return None
    return cv2.dilate(barrier, np.ones((11, 11), np.uint8))


def _combined_panel_gutter_barrier(
    result: np.ndarray,
    bg_image: np.ndarray | None,
    wx1: int,
    wy1: int,
    wx2: int,
    wy2: int,
) -> np.ndarray | None:
    """Union panel barriers from ``result`` and ``bg_image`` (when present).

    OpenCV Telea can smear an outer frame line that LaMa reconstructs cleanly,
    while LaMa can paint over a white interior gutter that Telea kept white;
    taking their union preserves both borders.
    """
    bar_res = _panel_gutter_barrier(result[wy1:wy2, wx1:wx2])
    if bg_image is None:
        return bar_res
    bar_bg = _panel_gutter_barrier(bg_image[wy1:wy2, wx1:wx2])
    if bar_res is None:
        return bar_bg
    if bar_bg is None:
        return bar_res
    return np.maximum(bar_res, bar_bg)


def _page_margin_comps(
    labels: np.ndarray,
    crop_gray: np.ndarray,
    win: tuple[int, int, int, int],
    page_shape: tuple[int, int],
) -> set[int]:
    """Component labels in ``labels`` that represent a blank white page margin."""
    wx1, wy1, wx2, wy2 = win
    page_h, page_w = page_shape
    edge_ids: set[int] = set()
    if wx1 == 0:
        edge_ids.update(int(v) for v in np.unique(labels[:, 0]) if v > 0)
    if wx2 == page_w:
        edge_ids.update(int(v) for v in np.unique(labels[:, -1]) if v > 0)
    if wy1 == 0:
        edge_ids.update(int(v) for v in np.unique(labels[0, :]) if v > 0)
    if wy2 == page_h:
        edge_ids.update(int(v) for v in np.unique(labels[-1, :]) if v > 0)
    margins: set[int] = set()
    for cid in edge_ids:
        comp = labels == cid
        if int(np.count_nonzero(comp)) >= 100 and float(np.mean(crop_gray[comp] >= 240)) >= 0.85:
            margins.add(cid)
    return margins


def _pick_own_panel_comp(
    *,
    labels: np.ndarray,
    crop_gray: np.ndarray,
    region: TextRegion,
    win: tuple[int, int, int, int],
    page_shape: tuple[int, int],
) -> tuple[int, float, set[int]]:
    """Return ``(own_comp, own_panel_share, margin_comps)`` for ``region`` inside ``win``.

    Prefers non-margin panel interiors over blank white page margins so lettering
    that slightly pokes past an outer panel frame stays anchored inside its panel.
    """
    wx1, wy1, wx2, wy2 = win
    wh, ww = labels.shape
    margins = _page_margin_comps(labels, crop_gray, win, page_shape)

    own_mask = np.zeros((wh, ww), dtype=bool)
    if region.mask is not None and region.mask.shape[:2] == (region.h, region.w):
        rx1, ry1 = max(wx1, region.x), max(wy1, region.y)
        rx2, ry2 = min(wx2, region.x + region.w), min(wy2, region.y + region.h)
        if rx2 > rx1 and ry2 > ry1:
            own_mask[ry1 - wy1 : ry2 - wy1, rx1 - wx1 : rx2 - wx1] = (
                region.mask[
                    ry1 - region.y : ry2 - region.y, rx1 - region.x : rx2 - region.x
                ]
                > 0
            )
    own_labels = labels[own_mask]
    own_labels = own_labels[own_labels > 0]
    if own_labels.size >= 20:
        counts = np.bincount(own_labels)
        non_margin_counts = counts.copy()
        for m in margins:
            if m < non_margin_counts.size:
                non_margin_counts[m] = 0
        nm_total = int(non_margin_counts.sum())
        if nm_total >= max(20, int(0.25 * own_labels.size)):
            own_comp = int(np.argmax(non_margin_counts))
            return own_comp, float(non_margin_counts[own_comp]) / float(nm_total), margins
        own_comp = int(np.argmax(counts))
        return own_comp, float(counts[own_comp]) / float(own_labels.size), margins

    center = _region_glyph_center(region) or (
        region.x + region.w // 2,
        region.y + region.h // 2,
    )
    lx = int(np.clip(center[0] - wx1, 0, ww - 1))
    ly = int(np.clip(center[1] - wy1, 0, wh - 1))
    cid = int(labels[ly, lx])
    if cid > 0 and cid not in margins:
        return cid, 1.0, margins
    non_margin_free = (labels > 0) & ~np.isin(labels, list(margins)) if margins else (labels > 0)
    ys, xs = np.nonzero(non_margin_free)
    if ys.size >= 64:
        k = int(np.argmin((xs - lx) ** 2 + (ys - ly) ** 2))
        return int(labels[int(ys[k]), int(xs[k])]), 1.0, margins
    return cid, 1.0, margins


def _separated_by_panel_gutter(
    image: np.ndarray, a: TextRegion, b: TextRegion
) -> bool:
    """Return True when two regions sit on opposite sides of a panel border."""
    img_h, img_w = image.shape[:2]
    pad = 24
    wx1 = max(0, min(a.x, b.x) - pad)
    wy1 = max(0, min(a.y, b.y) - pad)
    wx2 = min(img_w, max(a.x + a.w, b.x + b.w) + pad)
    wy2 = min(img_h, max(a.y + a.h, b.y + b.h) + pad)
    gutter = _panel_gutter_barrier(image[wy1:wy2, wx1:wx2])
    if gutter is None:
        return False
    free = (gutter == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(free, connectivity=4)
    wh, ww = free.shape

    def _region_label(region: TextRegion) -> int:
        center = _region_glyph_center(region)
        if center is None:
            center = (region.x + region.w // 2, region.y + region.h // 2)
        lx = int(np.clip(center[0] - wx1, 0, ww - 1))
        ly = int(np.clip(center[1] - wy1, 0, wh - 1))
        if labels[ly, lx] > 0:
            return int(labels[ly, lx])
        if region.mask is not None and region.mask.shape[:2] == (region.h, region.w):
            rx1, ry1 = max(wx1, region.x), max(wy1, region.y)
            rx2, ry2 = min(wx2, region.x + region.w), min(wy2, region.y + region.h)
            if rx2 > rx1 and ry2 > ry1:
                own = (
                    region.mask[
                        ry1 - region.y : ry2 - region.y,
                        rx1 - region.x : rx2 - region.x,
                    ]
                    > 0
                )
                vals = labels[ry1 - wy1 : ry2 - wy1, rx1 - wx1 : rx2 - wx1][own]
                vals = vals[vals > 0]
                if vals.size:
                    counts = np.bincount(vals)
                    return int(np.argmax(counts))
        return 0

    la = _region_label(a)
    lb = _region_label(b)
    return la > 0 and lb > 0 and la != lb


def _render_crosses_panel_gutter(
    rendered_result: np.ndarray,
    result: np.ndarray,
    unit: RenderTextUnit,
    *,
    max_straddle_share: float = 0.55,
    bg_image: np.ndarray | None = None,
) -> bool:
    """Return True when a non-balloon render crosses a panel border or outer frame.

    Respects genuine multi-panel straddling when source glyphs split evenly
    across interior panels (``own_share < max_straddle_share``), while always
    rejecting overflow past an outer panel border into a blank white page margin.
    """
    changed = np.any(rendered_result != result, axis=2)
    ys, xs = np.nonzero(changed)
    if xs.size == 0:
        return False
    page_h, page_w = result.shape[:2]
    r = unit.region
    bx1 = min(int(xs.min()), r.x)
    by1 = min(int(ys.min()), r.y)
    bx2 = max(int(xs.max()) + 1, r.x + r.w)
    by2 = max(int(ys.max()) + 1, r.y + r.h)
    pad = max(96, int(max(bx2 - bx1, by2 - by1) * 0.5))
    wx1 = max(0, bx1 - pad)
    wy1 = max(0, by1 - pad)
    wx2 = min(page_w, bx2 + pad)
    wy2 = min(page_h, by2 + pad)
    gutter_img = bg_image if bg_image is not None else result
    crop = gutter_img[wy1:wy2, wx1:wx2]
    gutter = _combined_panel_gutter_barrier(result, bg_image, wx1, wy1, wx2, wy2)
    if gutter is None:
        return False

    free = (gutter == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(free, connectivity=4)
    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    own_comp, own_share, margins = _pick_own_panel_comp(
        labels=labels,
        crop_gray=crop_gray,
        region=r,
        win=(wx1, wy1, wx2, wy2),
        page_shape=(page_h, page_w),
    )
    if own_comp == 0:
        return False

    local_changed = changed[wy1:wy2, wx1:wx2]
    drawn_total = int(np.count_nonzero(local_changed))
    if drawn_total == 0:
        return False
    drawn_labels = labels[local_changed]

    # Never allow rendered text to spill past an outer panel border into a
    # blank white page margin when the unit belongs to a panel interior.
    if margins and own_comp not in margins:
        in_margin = int(np.count_nonzero(np.isin(drawn_labels, list(margins))))
        if in_margin > 12:
            return True

    if own_share < max_straddle_share:
        return False

    other_side = int(np.count_nonzero((drawn_labels > 0) & (drawn_labels != own_comp)))
    if other_side > 12:
        return True
    # Erode the 11x11 dilated barrier back to ±2 px around the exact black
    # border / white gutter so text drawn directly over a border is caught
    # even when a source glyph tip touched that border.
    core_gutter = cv2.erode(gutter, np.ones((7, 7), np.uint8)) > 0
    on_core = int(np.count_nonzero(local_changed & core_gutter))
    return on_core > 30


def _render_panel_clamped_sfx(
    *,
    result: np.ndarray,
    text: str,
    unit: RenderTextUnit,
    units: list[RenderTextUnit],
    unit_idx: int,
    renderable_unit_mask: list[bool],
    rendered_pixel_mask: np.ndarray,
    preserved_sfx_mask: np.ndarray | None = None,
    bg_image: np.ndarray | None = None,
) -> tuple[np.ndarray, bool]:
    """Place a non-balloon SFX clear of panel borders, balloons, preserved SFX, and earlier text."""
    if not any(ch.isalnum() for ch in text):
        return result, False
    page_h, page_w = result.shape[:2]
    r = unit.region
    center = _region_glyph_center(r) or (r.x + r.w // 2, r.y + r.h // 2)
    gx, gy = center

    pad_x = max(110, int(r.w * 1.2))
    pad_y = max(110, int(r.h * 1.0))
    wx1 = max(0, r.x - pad_x)
    wy1 = max(0, r.y - pad_y)
    wx2 = min(page_w, r.x + r.w + pad_x)
    wy2 = min(page_h, r.y + r.h + pad_y)
    gutter_img = bg_image if bg_image is not None else result
    crop = gutter_img[wy1:wy2, wx1:wx2]
    gutter = _combined_panel_gutter_barrier(result, bg_image, wx1, wy1, wx2, wy2)

    obstacles = _render_obstacle_mask(
        (page_h, page_w),
        unit,
        units,
        unit_idx,
        renderable_unit_mask,
        rendered_pixel_mask,
        preserved_sfx_mask=preserved_sfx_mask,
        balloon_pad=4,
    )
    free_mask = obstacles[wy1:wy2, wx1:wx2] == 0
    if gutter is not None:
        free_mask &= gutter == 0
    free = free_mask.astype(np.uint8)
    wh, ww = free.shape
    _, labels = cv2.connectedComponents(free, connectivity=4)
    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    own_comp, _, _ = _pick_own_panel_comp(
        labels=labels,
        crop_gray=crop_gray,
        region=r,
        win=(wx1, wy1, wx2, wy2),
        page_shape=(page_h, page_w),
    )
    if own_comp == 0:
        return result, False
    own_panel = labels == own_comp
    if int(np.count_nonzero(own_panel)) < 64:
        return result, False

    # Anchor candidate boxes to the in-panel portion of the source glyphs when
    # the source straddled a border, then shift clear of both vertical and
    # horizontal gutters inside own_panel.
    if r.mask is not None and r.mask.shape[:2] == (r.h, r.w):
        rx1, ry1 = max(wx1, r.x), max(wy1, r.y)
        rx2, ry2 = min(wx2, r.x + r.w), min(wy2, r.y + r.h)
        if rx2 > rx1 and ry2 > ry1:
            in_own = own_panel[ry1 - wy1 : ry2 - wy1, rx1 - wx1 : rx2 - wx1] & (
                r.mask[ry1 - r.y : ry2 - r.y, rx1 - r.x : rx2 - r.x] > 0
            )
            iys, ixs = np.nonzero(in_own)
            if ixs.size >= 16:
                gx = rx1 + int(round(float(np.mean(ixs))))
                gy = ry1 + int(round(float(np.mean(iys))))

    max_font = _source_glyph_font_size(unit)
    for w_scale, h_scale in ((1.4, 1.2), (2.2, 1.4), (3.0, 1.6)):
        cand_w = max(r.w + 24, int(round(r.w * w_scale)))
        cand_h = max(r.h + 12, int(round(r.h * h_scale)))
        # Measure available horizontal span in own_panel across the glyph band.
        band_y1 = max(0, min(wh - 1, (gy - r.h // 2) - wy1))
        band_y2 = min(wh, max(band_y1 + 1, (gy + r.h // 2) - wy1))
        band_cols = np.where(np.any(own_panel[band_y1:band_y2, :], axis=0))[0]
        if band_cols.size < 20:
            band_cols = np.where(np.any(own_panel, axis=0))[0]
        if band_cols.size < 20:
            continue
        panel_lx1, panel_lx2 = int(band_cols[0]), int(band_cols[-1]) + 1
        bx1 = gx - cand_w // 2
        bx2 = bx1 + cand_w
        p_x1, p_x2 = wx1 + panel_lx1, wx1 + panel_lx2
        if bx2 > p_x2:
            shift = bx2 - p_x2
            bx1 -= shift
            bx2 -= shift
        if bx1 < p_x1:
            shift = p_x1 - bx1
            bx1 += shift
            bx2 += shift
        bx1 = max(wx1, bx1)
        bx2 = min(wx2, bx2)
        if bx2 - bx1 < 24:
            continue
        # Shift vertically inside own_panel across the chosen x-span to clear
        # horizontal panel gutters too.
        band_rows = np.where(
            np.any(own_panel[:, bx1 - wx1 : bx2 - wx1], axis=1)
        )[0]
        if band_rows.size < 20:
            continue
        panel_ly1, panel_ly2 = int(band_rows[0]), int(band_rows[-1]) + 1
        by1 = gy - cand_h // 2
        by2 = by1 + cand_h
        p_y1, p_y2 = wy1 + panel_ly1, wy1 + panel_ly2
        if by2 > p_y2:
            shift = by2 - p_y2
            by1 -= shift
            by2 -= shift
        if by1 < p_y1:
            shift = p_y1 - by1
            by1 += shift
            by2 += shift
        by1 = max(wy1, by1)
        by2 = min(wy2, by2)
        if by2 - by1 < 20:
            continue
        sub = own_panel[by1 - wy1 : by2 - wy1, bx1 - wx1 : bx2 - wx1]
        comp = sub.astype(np.uint8) * 255
        if cv2.countNonZero(comp) < 128:
            continue
        drawn, ok = render_text_in_bubble(
            result,
            text,
            bx1,
            by1,
            comp,
            max_font_size=max_font,
            text_color=unit.text_color,
            page_height=page_h,
            min_stroke=2,
            bg_image=bg_image,
        )
        if ok:
            logger.debug(
                "Panel-clamped SFX render: box=(%d,%d,%d,%d) text='%s'",
                bx1,
                by1,
                bx2 - bx1,
                by2 - by1,
                " ".join(text.split())[:40],
            )
            return drawn, True
    return result, False


def _render_tilted_lettering(
    result: np.ndarray, text: str, unit: RenderTextUnit
) -> tuple[np.ndarray, bool]:
    """Draw ``text`` along a slanted unit's line, as its glyphs were drawn.

    The region is rotated upright (as for its OCR reading), the English is
    drawn in the straightened glyphs' box, and the drawing is rotated back
    and blended over the page.
    """
    region = unit.region
    if unit.tilt is None or region.mask is None:
        return result, False
    img_h, img_w = result.shape[:2]
    x1, y1 = max(0, region.x), max(0, region.y)
    x2, y2 = min(img_w, region.x + region.w), min(img_h, region.y + region.h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return result, False
    crop = result[y1:y2, x1:x2]
    mask = region.mask[y1 - region.y : y2 - region.y, x1 - region.x : x2 - region.x]
    h, w = crop.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), unit.tilt, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    rotated = cv2.warpAffine(
        crop, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    rotated_mask = cv2.warpAffine(mask, matrix, (new_w, new_h), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(rotated_mask)
    if ys.size == 0:
        return result, False
    bx1, by1, bx2, by2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    # The straightened glyph box acts as the "balloon": the balloon renderer
    # fits and centres the lines in it and picks black or white lettering
    # from the surface under it.
    drawn, did_render = render_text_in_bubble(
        rotated,
        text,
        bx1,
        by1,
        np.full((by2 - by1, bx2 - bx1), 255, dtype=np.uint8),
        max_font_size=_source_glyph_font_size(unit),
        text_color=unit.text_color,
        page_height=img_h,
    )
    if not did_render:
        return result, False

    inverse = cv2.invertAffineTransform(matrix)
    changed = np.any(drawn != rotated, axis=2).astype(np.float32)
    alpha = cv2.warpAffine(changed, inverse, (w, h), flags=cv2.INTER_LINEAR)[..., None]
    back = cv2.warpAffine(drawn, inverse, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    out = result.copy()
    blended = crop.astype(np.float32) * (1 - alpha) + back.astype(np.float32) * alpha
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    logger.debug(
        "Tilted render (%.0f deg): box=(%d,%d,%d,%d) text='%s'",
        unit.tilt,
        x1,
        y1,
        w,
        h,
        " ".join(text.split())[:40],
    )
    return out, True


def _lettering_erase_window(
    image: np.ndarray, unit: RenderTextUnit
) -> tuple[int, int, np.ndarray] | None:
    """Pixels erased for a unit (as `_restore_unit_source_text` sees them), as (x, y, mask)."""
    region = unit.region
    img_h, img_w = image.shape[:2]
    x1, y1 = max(0, int(region.x)), max(0, int(region.y))
    x2, y2 = min(img_w, int(region.x + region.w)), min(img_h, int(region.y + region.h))
    if x2 <= x1 or y2 <= y1:
        return None
    if region.mask is None or region.mask.shape[:2] != (region.h, region.w):
        return x1, y1, np.full((y2 - y1, x2 - x1), 255, dtype=np.uint8)
    full_mask = build_inpaint_mask(region.cropped, region.mask)
    return x1, y1, full_mask[y1 - region.y : y2 - region.y, x1 - region.x : x2 - region.x]


# Coloured lettering's strokes the detector mask missed: pixels of its ink
# colour (Lab distance) within this share of its region's thickness.
_INK_STROKE_REACH = 0.3
_INK_STROKE_MAX_DIFF = 30.0


def _hollow_white_lettering_chain(
    image: np.ndarray,
    unit: RenderTextUnit,
    foreign_mask: np.ndarray,
    win_box: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Detect hollow white-filled, black-outlined brush lettering and return ``(chained, own, dark)``.

    Hollow SFX (bright white stroke interiors wrapped in a thin closed black
    outline over coloured or shaded art, e.g. ``chotto/31``) are the topological
    dual of white-outlined dark SFX: each white stroke interior is bounded on
    almost its whole perimeter by dark ink, while the art outside the outline
    is shaded/coloured rather than plain white B&W paper.
    """
    region = unit.region
    if region.mask is None or region.mask.shape[:2] != (region.h, region.w):
        return None
    ink = _lettering_ink_lab(image, unit)
    if ink is not None and (
        float(np.hypot(ink[1] - 128.0, ink[2] - 128.0)) >= _LETTERING_MIN_CHROMA
    ):
        return None

    x1, y1, x2, y2 = win_box
    if x2 <= x1 or y2 <= y1:
        return None
    win = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)[:, :, 1]
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2Lab).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    own = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    rx1, ry1 = max(region.x, x1), max(region.y, y1)
    rx2, ry2 = min(region.x + region.w, x2), min(region.y + region.h, y2)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    own[ry1 - y1 : ry2 - y1, rx1 - x1 : rx2 - x1] = (
        region.mask[ry1 - region.y : ry2 - region.y, rx1 - region.x : rx2 - region.x] > 0
    )
    own_cnt = int(np.count_nonzero(own))
    if own_cnt == 0:
        return None

    white = (gray >= 200) & (sat <= 45)
    dark = (gray <= 95) & (chroma <= 25.0)
    own_w_cnt = int(np.count_nonzero(white & own))
    own_d_cnt = int(np.count_nonzero(dark & own))
    if own_w_cnt < 40 or own_d_cnt < 40:
        return None
    if own_w_cnt / own_cnt < 0.18 or own_d_cnt / own_cnt < 0.18:
        return None

    # Plain black text on a white B&W page has white everywhere outside the
    # letters too, so normal hollow SFX require coloured/shaded art outside
    # the dark outlines. Giant B&W hollow outline lettering (e.g. hige/33's
    # パンッ with thick white interiors and thin black outlines) is allowed on
    # white paper too, gated below on thick stroke interiors whose dark rims
    # make up the masked ink (unlike text inside an unboxed speech balloon).
    own_u8 = own.astype(np.uint8)
    outer_bg = (
        (cv2.dilate(own_u8, _ellipse(33)) > 0)
        & ~(cv2.dilate(own_u8, _ellipse(15)) > 0)
        & ~dark
    )
    shaded_outer = (
        int(np.count_nonzero(outer_bg)) >= 60
        and float(np.mean(~white[outer_bg])) >= 0.30
    )

    sh, sw = white.shape
    raw_gutter = _panel_gutter_barrier(win)
    gutter = (raw_gutter > 0) if raw_gutter is not None else np.zeros((sh, sw), dtype=bool)
    gutter &= ~(cv2.dilate(own_u8, np.ones((5, 5), np.uint8)) > 0)

    dark_near = cv2.erode(gray, _ellipse(5)) <= 105
    dist = cv2.distanceTransform(white.astype(np.uint8), cv2.DIST_L2, 5)
    dark_dist = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 5)
    dw_p90 = float(np.percentile(dist[white & own], 90))
    dd_p90 = float(np.percentile(dark_dist[dark & own], 90))
    # True hollow lettering has thick white stroke interiors bounded by a thin
    # black outline (dw_p90 >= 2.5 and >= 0.70 * dd_p90). Solid black brush
    # lettering with a thin white outer halo has thick dark cores and 1-2 px
    # white rims (dw_p90 <= 2.0, << dd_p90).
    if dw_p90 < 2.5 or dw_p90 < 0.70 * dd_p90:
        return None
    if not shaded_outer and (dw_p90 < 4.0 or dw_p90 < 1.8 * dd_p90):
        return None

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        white.astype(np.uint8), connectivity=8
    )
    box_area = max(1, region.w * region.h)

    # Confirm the masked white pixels actually sit inside closed dark-bounded
    # strokes (not an outer white halo whose outer rim touches coloured art)
    # and measure stroke half-width.
    own_comp_dists: list[tuple[float, int]] = []
    own_bounded_px = 0
    own_max_comp_area = 0
    own_rim_dark = np.zeros_like(white, dtype=bool)
    for c in range(1, n):
        cx, cy, cw, ch, area = (int(v) for v in stats[c])
        if area < 15:
            continue
        piece = labels == c
        oh = int(np.count_nonzero(piece & own))
        if oh == 0:
            continue
        touches_border = cx == 0 or cy == 0 or cx + cw == sw or cy + ch == sh
        p95 = float(np.percentile(dist[piece], 95))
        if touches_border and p95 > 18.0:
            continue
        rim = (cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~piece
        if int(np.count_nonzero(rim)) < 10:
            continue
        if float(np.mean(dark_near[rim])) >= 0.82:
            own_bounded_px += oh
            own_comp_dists.append((p95, area))
            own_max_comp_area = max(own_max_comp_area, area)
            if not shaded_outer:
                wide_rim = (cv2.dilate(piece.astype(np.uint8), _ellipse(5)) > 0) & ~piece
                own_rim_dark |= wide_rim & dark
    if (
        not own_comp_dists
        or own_bounded_px < 0.55 * own_w_cnt
        or own_bounded_px < 0.45 * own_d_cnt
        or own_bounded_px < 0.18 * own_cnt
    ):
        return None
    if not shaded_outer:
        own_dil = cv2.dilate(own_u8, _ellipse(5)) > 0
        rim_hits = int(np.count_nonzero(own_rim_dark & own_dil))
        if own_max_comp_area < 1200 or rim_hits < 0.45 * own_d_cnt:
            return None

    major_dists = [r for r, a in own_comp_dists if a >= 100]
    p75_r = float(np.percentile(major_dists or [r for r, _ in own_comp_dists], 75))
    max_stroke_r = max(15.0, min(32.0, 2.1 * p75_r))

    kept = np.zeros_like(white, dtype=np.uint8)
    for c in range(1, n):
        cx, cy, cw, ch, area = (int(v) for v in stats[c])
        if area < 15:
            continue
        piece = labels == c
        if np.any(piece & gutter):
            continue
        oh = int(np.count_nonzero(piece & own))
        if int(np.count_nonzero(piece & foreign_mask)) > oh:
            continue
        p95 = float(np.percentile(dist[piece], 95))
        if p95 > max_stroke_r:
            continue
        touches_border = cx == 0 or cy == 0 or cx + cw == sw or cy + ch == sh
        if oh == 0:
            if cw >= int(0.80 * sw) or ch >= int(0.80 * sh):
                continue
            if max(cw, ch) > int(0.85 * max(region.w, region.h)):
                continue
            if touches_border and area > 0.25 * box_area:
                continue
            if area > int(0.85 * box_area):
                continue
        rim = (cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~piece
        if int(np.count_nonzero(rim)) < 10:
            continue
        if float(np.mean(dark_near[rim])) < (0.55 if oh > 0 else 0.72):
            continue
        kept[piece] = 1

    if not np.any(kept):
        return None

    gap = int(np.clip(round(0.28 * min(region.w, region.h)), 14, 34))
    bridged = cv2.dilate(kept, _ellipse(2 * gap + 1))
    bridged[gutter] = 0
    _, lb = cv2.connectedComponents(bridged, connectivity=8)
    seed = cv2.dilate(own_u8, np.ones((5, 5), np.uint8)) > 0
    seed_ids = [int(i) for i in np.unique(lb[seed]) if i > 0]
    if not seed_ids:
        return None
    chained = np.isin(lb, seed_ids) & (kept > 0)
    if int(np.count_nonzero(chained)) < _MIN_COLORED_LETTERING_INK_PIXELS:
        return None
    return chained, own, dark


def _white_outlined_dark_chain(
    image: np.ndarray,
    unit: RenderTextUnit,
    foreign_mask: np.ndarray,
    win_box: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Detect white-outlined dark brush lettering and return ``(chained, own, white_halo)``.

    White-outlined dark SFX (thick black brush strokes wrapped in a bright
    white sticker halo over coloured or shaded art) are visually distinct from
    ordinary black art lines and from plain black text on a white B&W page.
    Returns ``None`` when the unit is chromatic, not dark, lacks a bright white
    halo around its strokes, or sits on a plain white background.
    """
    region = unit.region
    if region.mask is None or region.mask.shape[:2] != (region.h, region.w):
        return None
    ink = _lettering_ink_lab(image, unit)
    if ink is None:
        return None
    ink_chroma = float(np.hypot(ink[1] - 128.0, ink[2] - 128.0))
    if ink_chroma >= _LETTERING_MIN_CHROMA:
        return None
    if float(ink[0]) > 95.0:
        return None

    x1, y1, x2, y2 = win_box
    if x2 <= x1 or y2 <= y1:
        return None
    win = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)[:, :, 1]
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2Lab).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    own = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    rx1, ry1 = max(region.x, x1), max(region.y, y1)
    rx2, ry2 = min(region.x + region.w, x2), min(region.y + region.h, y2)
    if rx2 <= rx1 or ry2 <= ry1:
        return None
    own[ry1 - y1 : ry2 - y1, rx1 - x1 : rx2 - x1] = (
        region.mask[ry1 - region.y : ry2 - region.y, rx1 - region.x : rx2 - region.x] > 0
    )
    if int(np.count_nonzero(own)) == 0:
        return None

    # Use Lab chroma (not HSV saturation): near-black WebP pixels like
    # BGR=(0,0,2) have HSV S=255 despite being pure black (Lab chroma ~0.5).
    # Keep white_halo strict (sat <= 18) and reuse it for outer_bg so pale
    # skin/pastel art (sat ~20-44, e.g. kairoudou/4) counts as coloured art
    # while flat cream backgrounds without a white halo (urakan/28) never pass.
    # For dark muted-chromatic white-outlined lettering (e.g. karamitsuku/185's
    # dark olive-green 課長っ♡ with ink_chroma ~22), widen the dark chroma cap
    # so the coloured stroke interior chains alongside its black outline.
    max_dark_chroma = max(25.0, min(45.0, ink_chroma + 18.0))
    max_dark_gray = 110 if ink_chroma >= 15.0 else 95
    dark = (gray <= max_dark_gray) & (chroma <= max_dark_chroma)
    white_halo = (gray >= 220) & (sat <= 18)
    max_g = cv2.dilate(gray, _ellipse(7))
    min_s = cv2.erode(sat, _ellipse(7))
    has_white_halo = (max_g >= 220) & (min_s <= 18)
    own_core = dark & (cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if int(np.count_nonzero(own_core)) < 40:
        return None

    core_u8 = own_core.astype(np.uint8)
    own_rim = (cv2.dilate(core_u8, np.ones((3, 3), np.uint8)) > 0) & ~own_core
    if int(np.count_nonzero(own_rim)) < 30:
        return None
    if float(np.mean(has_white_halo[own_rim])) < 0.50:
        return None

    # Plain black text on a white B&W page has white everywhere outside the
    # halo too; require coloured/shaded art outside the white outline, or a
    # solid dark background (e.g. dark clothing/mask where ~dark removes the
    # background itself, karamitsuku/185's フゥ♡ / ハァ♡ / ハァ〜♡).
    outer_ring = (cv2.dilate(core_u8, _ellipse(33)) > 0) & ~(
        cv2.dilate(core_u8, _ellipse(15)) > 0
    )
    outer_bg = outer_ring & ~dark
    dark_bg_ok = (
        int(np.count_nonzero(outer_bg)) < 60
        and int(np.count_nonzero(outer_ring)) >= 60
        and float(np.mean(dark[outer_ring])) >= 0.70
        and float(np.mean(white_halo[outer_ring])) <= 0.15
    )
    if not dark_bg_ok:
        if int(np.count_nonzero(outer_bg)) < 60:
            return None
        if float(np.mean(~white_halo[outer_bg])) < 0.30:
            return None

    sh, sw = dark.shape
    raw_gutter = _panel_gutter_barrier(win)
    gutter = (
        (raw_gutter > 0)
        if raw_gutter is not None
        else np.zeros((sh, sw), dtype=bool)
    )
    gutter &= ~(cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    gutter[ry1 - y1 : ry2 - y1, rx1 - x1 : rx2 - x1] = False

    dark_clean = (
        dark.astype(np.uint8)
        if dark_bg_ok
        else cv2.morphologyEx(
            dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
        )
    )
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark_clean, connectivity=8)
    kept = np.zeros_like(dark_clean)
    box_area = max(1, region.w * region.h)
    for c in range(1, n):
        cx, cy, cw, ch, area = (int(v) for v in stats[c])
        if area < 12:
            continue
        piece = labels == c
        if np.any(piece & gutter):
            continue
        touches_border = cx == 0 or cy == 0 or cx + cw == sw or cy + ch == sh
        if touches_border and area > 2 * box_area:
            continue
        own_hits = int(np.count_nonzero(piece & own))
        if int(np.count_nonzero(piece & foreign_mask)) > own_hits:
            continue
        if own_hits == 0:
            if max(cw, ch) >= int(0.85 * max(sh, sw)) or area > int(1.2 * box_area):
                continue
            if max(cw, ch) > int(0.85 * max(region.w, region.h)):
                continue
            piece_u8 = piece.astype(np.uint8)
            rim_c = (cv2.dilate(piece_u8, np.ones((3, 3), np.uint8)) > 0) & ~piece
            if int(np.count_nonzero(rim_c)) < 10:
                continue
            if float(np.mean(has_white_halo[rim_c])) < 0.58:
                continue
        kept[piece] = 1

    if not np.any(kept):
        return None

    gap = int(np.clip(round(0.35 * min(region.w, region.h)), 12, 40))
    bridged = cv2.dilate(kept, _ellipse(2 * gap + 1))
    bridged[gutter] = 0
    _, lb = cv2.connectedComponents(bridged, connectivity=8)
    seed = cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    seed_ids = [int(i) for i in np.unique(lb[seed]) if i > 0]
    if not seed_ids:
        return None
    chained = np.isin(lb, seed_ids) & (kept > 0)
    if int(np.count_nonzero(chained)) < _MIN_COLORED_LETTERING_INK_PIXELS:
        return None
    return chained, own, white_halo


def _complete_near_chain_components(
    chained: np.ndarray,
    near: np.ndarray,
    own: np.ndarray,
    foreign: np.ndarray,
    max_comp_dim: int,
) -> np.ndarray:
    """Keep chained strokes in ``near`` plus whole compact components touching ``near``.

    Prevents the circular ``near`` boundary from slicing a trailing mark (such
    as a white-outlined ``♡`` right below ``しゅこ`` on ``kairoudou/10``) in
    half and leaving its lower curve behind.
    """
    extra = chained & near & ~own
    if not np.any(extra):
        return extra
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        chained.astype(np.uint8), connectivity=8
    )
    out = extra.copy()
    for c in range(1, n):
        cw = int(stats[c, cv2.CC_STAT_WIDTH])
        ch = int(stats[c, cv2.CC_STAT_HEIGHT])
        if max(cw, ch) > max_comp_dim:
            continue
        comp = labels == c
        if not np.any(comp & extra) or np.any(comp & foreign):
            continue
        out |= comp & ~own
    return out


def _lettering_ink_strokes(
    image: np.ndarray,
    unit: RenderTextUnit,
    all_units: list[RenderTextUnit] | None,
    preserved_regions: list[TextRegion] | tuple[TextRegion, ...] = (),
) -> tuple[int, int, np.ndarray] | None:
    """LaMa window for missed strokes of coloured or white-outlined dark lettering.

    The detector mask can miss thin strokes or dakuten (kaki/15: lower stroke
    of red ニ; tabisaki/19: white-outlined black dakuten of ぐいっ).  Only
    chromatic ink or white-outlined dark brush lettering is completed so plain
    black art lines are never grabbed.  A stroke lying more on another unit's
    mask or a preserved Japanese region than on this unit's is left alone.
    """
    region = unit.region
    if region.mask is None or region.mask.shape[:2] != (region.h, region.w):
        return None
    img_h, img_w = image.shape[:2]
    ink = _lettering_ink_lab(image, unit)
    ink_chroma = (
        float(np.hypot(ink[1] - 128.0, ink[2] - 128.0)) if ink is not None else 0.0
    )
    is_chromatic = ink_chroma >= _LETTERING_MIN_CHROMA
    is_pastel_chromatic = (not is_chromatic) and ink_chroma >= 18.0
    reach = (
        max(6, int(round(_INK_STROKE_REACH * min(region.w, region.h))))
        if is_chromatic
        else max(8, int(round(0.38 * min(region.w, region.h))))
        if is_pastel_chromatic
        else max(12, min(80, int(round(0.55 * min(region.w, region.h)))))
    )
    win_pad = (
        reach
        if (is_chromatic or is_pastel_chromatic)
        else max(reach, min(110, int(round(0.75 * max(region.w, region.h)))))
    )
    x1, y1 = max(0, region.x - win_pad), max(0, region.y - win_pad)
    x2 = min(img_w, region.x + region.w + win_pad)
    y2 = min(img_h, region.y + region.h + win_pad)
    local = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    rx1, ry1 = max(region.x, 0), max(region.y, 0)
    rx2, ry2 = min(region.x + region.w, img_w), min(region.y + region.h, img_h)
    local[ry1 - y1 : ry2 - y1, rx1 - x1 : rx2 - x1] = region.mask[
        ry1 - region.y : ry2 - region.y, rx1 - region.x : rx2 - region.x
    ]
    own = local > 0
    own_cnt = max(1, int(np.count_nonzero(own)))
    foreign = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    if all_units:
        for other in all_units:
            if other is unit or other.region.mask is None:
                continue
            # Do not protect standalone symbol-only units (e.g. a trailing ♡
            # that will be filtered as non-renderable) as foreign obstacles.
            if not _reading_core(other.source_text):
                continue
            or_ = other.region
            if or_.mask.shape[:2] != (or_.h, or_.w):
                continue
            ox1, oy1 = max(x1, or_.x), max(y1, or_.y)
            ox2, oy2 = min(x2, or_.x + or_.w), min(y2, or_.y + or_.h)
            if ox2 > ox1 and oy2 > oy1:
                foreign[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1] |= (
                    or_.mask[oy1 - or_.y : oy2 - or_.y, ox1 - or_.x : ox2 - or_.x] > 0
                )
    if preserved_regions:
        # Protect intentionally preserved Japanese regions (unsure/partial SFX)
        # so an adjacent unit's stroke completion never half-erases them (e.g.
        # karamitsuku/75's ガッ…イクッ… beside 全く… or basaki/41's hollow ちゅぽ
        # beside ガタ).
        pres = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        for pr in preserved_regions:
            if pr.mask is None or pr.mask.shape[:2] != (pr.h, pr.w):
                continue
            ox1, oy1 = max(x1, pr.x), max(y1, pr.y)
            ox2, oy2 = min(x2, pr.x + pr.w), min(y2, pr.y + pr.h)
            if ox2 <= ox1 or oy2 <= oy1:
                continue
            pm = pr.mask[oy1 - pr.y : oy2 - pr.y, ox1 - pr.x : ox2 - pr.x] > 0
            pcnt = int(np.count_nonzero(pm))
            if pcnt == 0:
                continue
            ov = int(
                np.count_nonzero(pm & own[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1])
            )
            if ov >= 0.5 * min(pcnt, own_cnt):
                continue
            pres[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1] |= (
                pm.astype(np.uint8) * 255
            )
        if cv2.countNonZero(pres) > 0:
            foreign |= cv2.dilate(pres, _ellipse(11)) > 0
    foreign &= ~own
    near = cv2.dilate((local > 0).astype(np.uint8), _ellipse(2 * reach + 1)) > 0

    if (is_chromatic or is_pastel_chromatic) and ink is not None:
        lab = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2Lab).astype(np.float32)
        if is_pastel_chromatic:
            bg_mask = ~(cv2.dilate(local, _ellipse(9)) > 0)
            if int(np.count_nonzero(bg_mask)) < 40:
                is_pastel_chromatic = False
            else:
                bg_lab = np.median(lab[bg_mask], axis=0)
                bg_chroma = float(np.hypot(bg_lab[1] - 128.0, bg_lab[2] - 128.0))
                bg_dist = float(np.linalg.norm(bg_lab - ink))
                if bg_chroma > 12.0 or bg_dist < 28.0:
                    is_pastel_chromatic = False
        if is_chromatic or is_pastel_chromatic:
            max_diff = _INK_STROKE_MAX_DIFF if is_chromatic else 22.0
            close = np.linalg.norm(lab - ink, axis=2) < max_diff
            strokes = (near & close).astype(np.uint8) * 255
            if np.any(foreign):
                n, labels = cv2.connectedComponents(strokes, connectivity=8)
                for c in range(1, n):
                    piece = labels == c
                    if np.count_nonzero(piece & foreign) > np.count_nonzero(piece & own):
                        strokes[piece] = 0
            if not np.any(strokes):
                return None
            # Their anti-aliased edges and glow too: LaMa continues any ink left at
            # the mask edge.
            dil = cv2.dilate(strokes, _ellipse(9))
            dil[foreign] = 0
            return (x1, y1, dil) if cv2.countNonZero(dil) > 0 else None

    # White-outlined dark chaining targets brush SFX and short muted-chromatic
    # calls (e.g. karamitsuku/185's 課長っ♡), not long typeset black dialogue
    # over dark hair/art (e.g. karamitsuku/75's 全く…オンナって連中は…), where
    # wide reach chains into dark hair and neighbouring art/SFX.
    _, _, kanji_count, _ = _script_profile(unit.source_text)
    core_len = len(_reading_core(unit.source_text))
    if (
        unit.style_hint != "sfx"
        and ink_chroma < 15.0
        and (kanji_count > 0 or core_len > 8)
    ):
        return None

    max_comp_dim = max(80, int(round(1.5 * min(region.w, region.h))))
    hollow = _hollow_white_lettering_chain(image, unit, foreign, (x1, y1, x2, y2))
    if hollow is not None:
        chained, _, dark_outline = hollow
        extra = _complete_near_chain_components(
            chained, near, own, foreign, max_comp_dim
        )
        if not np.any(extra):
            return None
        extra_u8 = extra.astype(np.uint8) * 255
        outline_add = dark_outline & (cv2.dilate(extra_u8, _ellipse(15)) > 0)
        combined = ((extra | outline_add) & ~foreign).astype(np.uint8) * 255
        if not np.any(combined):
            return None
        dil = cv2.dilate(combined, _ellipse(7))
        dil[foreign] = 0
        return (x1, y1, dil) if cv2.countNonZero(dil) > 0 else None

    chain = _white_outlined_dark_chain(image, unit, foreign, (x1, y1, x2, y2))
    if chain is None:
        return None
    chained, _, white_halo = chain
    extra = _complete_near_chain_components(
        chained, near, own, foreign, max_comp_dim
    )
    if not np.any(extra):
        return None
    extra_u8 = extra.astype(np.uint8) * 255
    halo_k = max(9, int(round(0.16 * min(region.w, region.h)))) | 1
    halo_k = min(21, halo_k)
    halo_add = white_halo & (cv2.dilate(extra_u8, _ellipse(halo_k)) > 0)
    combined = ((extra | halo_add) & ~foreign).astype(np.uint8) * 255
    if not np.any(combined):
        return None
    dil = cv2.dilate(combined, _ellipse(7))
    dil[foreign] = 0
    return (x1, y1, dil) if cv2.countNonZero(dil) > 0 else None


# Coloured lettering outside balloons whose detector mask covers under half of
# its connected same-coloured ink, and where even _lettering_ink_strokes would
# still leave a substantial chunk behind, is left untouched instead of being
# half-erased and translated from a partial crop.
_MIN_COLORED_LETTERING_MASK_COVERAGE = 0.50
_MIN_COLORED_LETTERING_REACH_COVERAGE = 0.85
_MIN_COLORED_LETTERING_HARD_REACH_COVERAGE = 0.70
_MIN_COLORED_LETTERING_INK_PIXELS = 40
_SPARSE_SFX_MAX_FILL = 0.12
_SPARSE_SFX_MAX_MASK_PIXELS = 1000
_MASKED_SFX_MIN_CHARS = 2
_MASKED_SFX_MAX_CHARS = 5
_EDGE_CLIP_MAX_CHARS = 3
_EDGE_CLIP_MAX_PAGE_SHARE = 0.08
_EDGE_CLIP_INK_MAX_DIFF = 45.0


def _is_page_edge_clipped_short_lettering(
    image: np.ndarray, unit: RenderTextUnit
) -> bool:
    """True when a tiny non-balloon SFX/moan is physically cut off by a page edge.

    When a 1-3 character moan on the art is sliced by y=0 (or another page
    border), the remaining half-glyph often resembles a different kana
    (dosei/18: top-clipped はぁ reads as よあ -> "YEAH"). Leave it untouched.
    """
    region = unit.region
    if unit.bubble is not None or region.mask is None:
        return False
    core = _reading_core(unit.source_text)
    if not (0 < len(core) <= _EDGE_CLIP_MAX_CHARS):
        return False
    ys, xs = np.nonzero(region.mask)
    if ys.size == 0:
        return False
    img_h, img_w = image.shape[:2]
    gx1, gy1 = region.x + int(xs.min()), region.y + int(ys.min())
    gx2, gy2 = region.x + int(xs.max()) + 1, region.y + int(ys.max()) + 1
    gw, gh = gx2 - gx1, gy2 - gy1
    if max(gw, gh) > max(64, int(round(img_h * _EDGE_CLIP_MAX_PAGE_SHARE))):
        return False
    margin = max(10, int(round(0.35 * min(gw, gh))))
    near_top = gy1 <= margin
    near_bottom = gy2 >= img_h - margin
    near_left = gx1 <= margin
    near_right = gx2 >= img_w - margin
    if not (near_top or near_bottom or near_left or near_right):
        return False

    ink = _lettering_ink_lab(image, unit)
    if ink is None:
        return False
    pad = max(6, int(round(0.25 * min(gw, gh))))
    sx1 = 0 if near_left else max(0, gx1 - pad)
    sy1 = 0 if near_top else max(0, gy1 - pad)
    sx2 = img_w if near_right else min(img_w, gx2 + pad)
    sy2 = img_h if near_bottom else min(img_h, gy2 + pad)
    lab = cv2.cvtColor(image[sy1:sy2, sx1:sx2], cv2.COLOR_BGR2Lab).astype(np.float32)
    close = (np.linalg.norm(lab - ink, axis=2) < _EDGE_CLIP_INK_MAX_DIFF).astype(np.uint8)
    own = np.zeros((sy2 - sy1, sx2 - sx1), dtype=np.uint8)
    rx1, ry1 = max(sx1, region.x), max(sy1, region.y)
    rx2, ry2 = min(sx2, region.x + region.w), min(sy2, region.y + region.h)
    own[ry1 - sy1 : ry2 - sy1, rx1 - sx1 : rx2 - sx1] = (
        region.mask[ry1 - region.y : ry2 - region.y, rx1 - region.x : rx2 - region.x] > 0
    ).astype(np.uint8)
    seed = cv2.dilate(own, np.ones((5, 5), np.uint8)) > 0
    bridged = cv2.dilate(close, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(bridged, connectivity=8)
    seed_ids = [int(i) for i in np.unique(labels[seed]) if i > 0]
    if not seed_ids:
        return False
    connected = np.isin(labels, seed_ids) & (close > 0)
    if near_top and sy1 == 0 and np.any(connected[:2, :]):
        return True
    if near_bottom and sy2 == img_h and np.any(connected[-2:, :]):
        return True
    if near_left and sx1 == 0 and np.any(connected[:, :2]):
        return True
    if near_right and sx2 == img_w and np.any(connected[:, -2:]):
        return True
    return False


def _colored_lettering_ink_coverage(
    image: np.ndarray,
    unit: RenderTextUnit,
    all_ocr_regions: list[tuple[int, TextRegion]],
    unsure_sibling_ids: set[int] | None = None,
    active_regions: list[TextRegion] | None = None,
    active_bubbles: list[BubbleMask] | None = None,
) -> tuple[float, float, int, bool] | None:
    """Share of a lettering unit's connected ink covered by its mask.

    Returns ``(mask_coverage, reach_coverage, beyond_reach_px, is_hollow)``
    where ``mask_coverage`` is the share inside ``unit.region.mask``,
    ``reach_coverage`` includes pixels within ``_INK_STROKE_REACH`` (what
    ``_lettering_ink_strokes`` can erase), ``beyond_reach_px`` is the count
    of chained ink pixels lying outside that erase reach, and ``is_hollow`` is
    True for hollow white-filled, black-outlined SFX.  Returns ``None`` when no
    reliable ink cluster is found.
    """
    region = unit.region
    if region.mask is None or region.mask.shape[:2] != (region.h, region.w):
        return None
    ink = _lettering_ink_lab(image, unit)
    is_chromatic = (
        ink is not None
        and float(np.hypot(ink[1] - 128.0, ink[2] - 128.0)) >= _LETTERING_MIN_CHROMA
    )

    img_h, img_w = image.shape[:2]
    max_pad = 120 if is_chromatic else 260
    pad = int(np.clip(round(0.8 * max(region.w, region.h)), 40, max_pad))
    x1, y1 = max(0, region.x - pad), max(0, region.y - pad)
    x2, y2 = min(img_w, region.x + region.w + pad), min(img_h, region.y + region.h + pad)
    if x2 <= x1 or y2 <= y1:
        return None

    own = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    rx1, ry1 = max(region.x, 0), max(region.y, 0)
    rx2, ry2 = min(region.x + region.w, img_w), min(region.y + region.h, img_h)
    own[ry1 - y1 : ry2 - y1, rx1 - x1 : rx2 - x1] = (
        region.mask[ry1 - region.y : ry2 - region.y, rx1 - region.x : rx2 - region.x] > 0
    )
    own_count = int(np.count_nonzero(own))
    if own_count == 0:
        return None

    # Pixels claimed by *other* detected OCR sub-regions (even those dropped as
    # unsure OCR) belong to neighbouring lettering, not missed ink of this unit.
    # Skip sub-regions whose mask mostly overlaps `own`, as well as dropped
    # unsure siblings split from the same parent region (those belong to the
    # same piece of lettering and must count as uncovered ink).
    foreign = np.zeros((y2 - y1, x2 - x1), dtype=bool)
    for other_parent_idx, other in all_ocr_regions:
        if (
            unsure_sibling_ids
            and other_parent_idx == unit.parent_region_index
            and id(other) in unsure_sibling_ids
        ):
            continue
        if other.mask is None or other.mask.shape[:2] != (other.h, other.w):
            continue
        ox1, oy1 = max(x1, other.x), max(y1, other.y)
        ox2, oy2 = min(x2, other.x + other.w), min(y2, other.y + other.h)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        om = other.mask[oy1 - other.y : oy2 - other.y, ox1 - other.x : ox2 - other.x] > 0
        other_count = int(np.count_nonzero(om))
        if other_count == 0:
            continue
        overlap = int(np.count_nonzero(om & own[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1]))
        if overlap >= 0.5 * min(other_count, own_count):
            continue
        foreign[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1] |= om
    foreign &= ~own

    if not is_chromatic:
        # White-outlined dark coverage checks target brush SFX, not full kanji
        # dialogue/narration on art sitting beside black balloon outlines
        # (e.g. basaki/39's 仕事で聞きたいことあったのに…).
        _, _, kanji_count, _ = _script_profile(unit.source_text)
        core_len = len(_reading_core(unit.source_text))
        if unit.style_hint != "sfx" and (kanji_count > 0 or core_len > 8):
            return None
        # For white-outlined dark lettering, only surviving neighbouring units
        # (and balloons + their dark outlines) count as foreign; dropped pieces
        # right below this SFX (e.g. almarosso/31's ビクッ♡ below ビクビク)
        # stay untouched on the page and must count as uncovered ink.
        if active_regions is not None:
            wl_foreign = np.zeros((y2 - y1, x2 - x1), dtype=bool)
            for other in active_regions:
                if other is region or other.mask is None or other.mask.shape[:2] != (
                    other.h,
                    other.w,
                ):
                    continue
                ox1, oy1 = max(x1, other.x), max(y1, other.y)
                ox2, oy2 = min(x2, other.x + other.w), min(y2, other.y + other.h)
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                om = (
                    other.mask[
                        oy1 - other.y : oy2 - other.y, ox1 - other.x : ox2 - other.x
                    ]
                    > 0
                )
                oc = int(np.count_nonzero(om))
                if oc == 0:
                    continue
                ov = int(
                    np.count_nonzero(
                        om & own[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1]
                    )
                )
                if ov >= 0.5 * min(oc, own_count):
                    continue
                wl_foreign[oy1 - y1 : oy2 - y1, ox1 - x1 : ox2 - x1] |= om
            if active_bubbles:
                for ob in active_bubbles:
                    ox1, oy1 = max(x1, ob.x - 4), max(y1, ob.y - 4)
                    ox2, oy2 = min(x2, ob.x + ob.w + 4), min(y2, ob.y + ob.h + 4)
                    if ox2 <= ox1 or oy2 <= oy1:
                        continue
                    bx1, by1 = max(x1, ob.x), max(y1, ob.y)
                    bx2, by2 = min(x2, ob.x + ob.w), min(y2, ob.y + ob.h)
                    if bx2 > bx1 and by2 > by1:
                        bm = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
                        bm[by1 - y1 : by2 - y1, bx1 - x1 : bx2 - x1] = (
                            ob.mask[
                                by1 - ob.y : by2 - ob.y, bx1 - ob.x : bx2 - ob.x
                            ]
                            > 0
                        ).astype(np.uint8)
                        wl_foreign |= cv2.dilate(bm, np.ones((9, 9), np.uint8)) > 0
            wl_foreign &= ~own
        else:
            wl_foreign = foreign
        chain = _hollow_white_lettering_chain(image, unit, wl_foreign, (x1, y1, x2, y2))
        is_hollow = chain is not None
        if chain is None:
            chain = _white_outlined_dark_chain(image, unit, wl_foreign, (x1, y1, x2, y2))
        if chain is None:
            return None
        chained, _, _ = chain
        total = int(np.count_nonzero(chained))
        covered = int(np.count_nonzero(chained & own))
        reach = max(12, min(80, int(round(0.55 * min(region.w, region.h)))))
        near_own = cv2.dilate(own.astype(np.uint8), _ellipse(2 * reach + 1)) > 0
        reach_covered = int(np.count_nonzero(chained & near_own))
        return covered / total, reach_covered / total, total - reach_covered, is_hollow

    assert ink is not None
    lab = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2Lab).astype(np.float32)
    close = (np.linalg.norm(lab - ink, axis=2) < _INK_STROKE_MAX_DIFF).astype(np.uint8)
    close = cv2.morphologyEx(close, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(close, connectivity=8)
    kept = np.zeros_like(close)
    box_area = max(1, region.w * region.h)
    sh, sw = close.shape
    for c in range(1, n):
        cx, cy, cw, ch, area = (int(v) for v in stats[c])
        if area < 8:
            continue
        piece = labels == c
        touches_border = cx == 0 or cy == 0 or cx + cw == sw or cy + ch == sh
        if touches_border and area > 2 * box_area:
            continue
        if np.count_nonzero(piece & foreign) > np.count_nonzero(piece & own):
            continue
        kept[piece] = 1

    if not np.any(kept):
        return None

    gap = int(np.clip(round(0.30 * min(region.w, region.h)), 10, 24))
    bridged = cv2.dilate(kept, _ellipse(2 * gap + 1))
    _, lb = cv2.connectedComponents(bridged, connectivity=8)
    seed = cv2.dilate(own.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    seed_ids = [int(i) for i in np.unique(lb[seed]) if i > 0]
    if not seed_ids:
        return None
    chained = np.isin(lb, seed_ids) & (kept > 0)

    total = int(np.count_nonzero(chained))
    if total < _MIN_COLORED_LETTERING_INK_PIXELS:
        return None
    covered = int(np.count_nonzero(chained & own))
    # If the matched colour does not even cover 10% of the unit's own mask,
    # _lettering_ink_lab picked up coloured skin/art leaking through thin
    # strokes (e.g. basaki/69's translucent はぁ ovals), not lettering ink.
    if covered < max(12, int(round(0.10 * own_count))):
        return None
    reach = max(3, int(round(_INK_STROKE_REACH * min(region.w, region.h))))
    near_own = cv2.dilate(own.astype(np.uint8), _ellipse(2 * reach + 1)) > 0
    reach_covered = int(np.count_nonzero(chained & near_own))
    return covered / total, reach_covered / total, total - reach_covered, False


def _translucent_oval_interior(
    image: np.ndarray | None, unit: RenderTextUnit
) -> tuple[int, int, np.ndarray] | None:
    """Return ``(wx1, wy1, interior_mask)`` when a high-confidence short kana
    unit sits inside a faint closed thin-outline oval balloon.

    Thin-outlined translucent breath/moan balloons (e.g. ``basaki/59``'s ``フーッ``
    and ``basaki/69``'s ``はぁ``) are often missed by RT-DETR-v2 and have thin
    strokes that trigger sparse-mask or sibling drop guards despite reading at
    ``conf >= 0.95``.  Detects a compact closed thin-contrast perimeter around
    the glyphs (clearing the unit's own mask so the text strokes don't fragment
    the interior, and rejecting thick brush SFX).
    """
    if image is None or unit.bubble is not None:
        return None
    if unit.ocr_confidence is None or unit.ocr_confidence < 0.95:
        return None
    core = _reading_core(unit.source_text)
    if not (1 <= len(core) <= 4) or not all(_is_kana_char(ch) for ch in core):
        return None
    r = unit.region
    if r.mask is None or r.mask.shape[:2] != (r.h, r.w):
        return None
    ys, xs = np.nonzero(r.mask > 0)
    if xs.size == 0:
        return None
    gx1, gy1 = int(r.x + xs.min()), int(r.y + ys.min())
    gx2, gy2 = int(r.x + xs.max()) + 1, int(r.y + ys.max()) + 1
    gw, gh = gx2 - gx1, gy2 - gy1
    img_h, img_w = image.shape[:2]
    max_oval = max(240, int(round(img_h * 0.16)))
    if max(gw, gh) > max_oval:
        return None
    pad = max(36, int(round(0.75 * max(gw, gh))))
    wx1, wy1 = max(0, gx1 - pad), max(0, gy1 - pad)
    wx2, wy2 = min(img_w, gx2 + pad), min(img_h, gy2 + pad)
    crop = image[wy1:wy2, wx1:wx2]
    if crop.shape[0] < 32 or crop.shape[1] < 32:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    loc_med = cv2.medianBlur(gray, 9)
    diff = np.abs(gray.astype(np.int16) - loc_med.astype(np.int16))
    thin_edge = (diff >= 11).astype(np.uint8)
    # Clear the unit's own text strokes so they do not break the oval interior,
    # and require thin delicate handwriting (rejecting thick brush SFX like
    # ぱんっ / ギシ that happen to sit inside art lines).
    rx1, ry1 = max(wx1, r.x), max(wy1, r.y)
    rx2, ry2 = min(wx2, r.x + r.w), min(wy2, r.y + r.h)
    if rx2 > rx1 and ry2 > ry1:
        own = (
            r.mask[ry1 - r.y : ry2 - r.y, rx1 - r.x : rx2 - r.x] > 0
        ).astype(np.uint8)
        sub_gray = gray[ry1 - wy1 : ry2 - wy1, rx1 - wx1 : rx2 - wx1]
        sub_dark = (sub_gray <= 115).astype(np.uint8)
        if np.any(sub_dark & (own > 0)):
            stroke_dist = cv2.distanceTransform(sub_dark, cv2.DIST_L2, 5)
            vals = stroke_dist[(sub_dark > 0) & (own > 0)]
            if vals.size >= 8 and (
                float(np.percentile(vals, 90)) > 2.2 or float(vals.max()) > 2.8
            ):
                return None
        own_dil = cv2.dilate(own, np.ones((3, 3), np.uint8)) > 0
        thin_edge[ry1 - wy1 : ry2 - wy1, rx1 - wx1 : rx2 - wx1][own_dil] = 0

    ch, cw = gray.shape
    ring = cv2.dilate(thin_edge, _ellipse(5))
    ff = (ring == 0).astype(np.uint8)
    ff_mask = np.zeros((ch + 2, cw + 2), dtype=np.uint8)
    for x in range(cw):
        if ff[0, x]:
            cv2.floodFill(ff, ff_mask, (x, 0), 2)
        if ff[ch - 1, x]:
            cv2.floodFill(ff, ff_mask, (x, ch - 1), 2)
    for y in range(ch):
        if ff[y, 0]:
            cv2.floodFill(ff, ff_mask, (0, y), 2)
        if ff[y, cw - 1]:
            cv2.floodFill(ff, ff_mask, (cw - 1, y), 2)
    enclosed = (ff == 1).astype(np.uint8)
    contours, _ = cv2.findContours(enclosed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cx = float(np.clip(round(float(xs.mean())) + r.x - wx1, 0, cw - 1))
    cy = float(np.clip(round(float(ys.mean())) + r.y - wy1, 0, ch - 1))
    best = None
    for cnt in contours:
        if cv2.pointPolygonTest(cnt, (cx, cy), False) >= 0:
            best = cnt
            break
    if best is None:
        return None
    bx, by, bw, bh = cv2.boundingRect(best)
    if (
        bx <= 1
        or by <= 1
        or bx + bw >= cw - 1
        or by + bh >= ch - 1
        or max(bw, bh) > max_oval
        or bw < max(24, int(gw * 0.7))
        or bh < max(24, int(gh * 0.7))
    ):
        return None
    area = cv2.contourArea(best)
    hull_area = cv2.contourArea(cv2.convexHull(best))
    fill_r = area / float(max(1, bw * bh))
    solidity = area / float(max(1.0, hull_area))
    if fill_r < 0.30 or solidity < 0.50:
        return None
    interior = np.zeros((ch, cw), dtype=np.uint8)
    cv2.drawContours(interior, [best], -1, 255, thickness=-1)
    return wx1, wy1, interior


def _is_translucent_oval_balloon(
    image: np.ndarray | None, unit: RenderTextUnit
) -> bool:
    """True when a high-confidence short kana unit sits inside a faint closed oval."""
    return _translucent_oval_interior(image, unit) is not None


def _complete_translucent_oval_mask(
    image: np.ndarray, unit: RenderTextUnit, oval_info: tuple[int, int, np.ndarray]
) -> None:
    """Expand a sparse translucent oval unit's mask to cover all strokes inside the oval.

    When ``comic-text-detector`` only masks one stroke of a wispy vertical
    breath sound (e.g. ``basaki/59``'s ``フーッ`` at ``fill=0.09``), erasing only
    ``region.mask`` leaves the unmasked ``フ`` / ``ッ`` behind under the English.
    Filling in all thin dark strokes inside the eroded oval interior erases all
    characters cleanly while preserving the oval's outline.
    """
    wx1, wy1, interior = oval_info
    ch, cw = interior.shape[:2]
    eroded = cv2.erode(interior, _ellipse(5)) > 0
    if int(np.count_nonzero(eroded)) < 64:
        return
    gray = cv2.cvtColor(image[wy1 : wy1 + ch, wx1 : wx1 + cw], cv2.COLOR_BGR2GRAY)
    loc_med = cv2.medianBlur(gray, 11)
    dark_strokes = (
        eroded
        & ((loc_med.astype(np.int16) - gray.astype(np.int16)) >= 18)
        & (gray <= 165)
    )
    if int(np.count_nonzero(dark_strokes)) < 20:
        return
    strokes_u8 = cv2.dilate(dark_strokes.astype(np.uint8), _ellipse(5)) * 255
    # Merge with existing unit.region.mask in a shared bbox covering both.
    r = unit.region
    ys_s, xs_s = np.nonzero(strokes_u8 > 0)
    if xs_s.size == 0:
        return
    sx1, sy1 = wx1 + int(xs_s.min()), wy1 + int(ys_s.min())
    sx2, sy2 = wx1 + int(xs_s.max()) + 1, wy1 + int(ys_s.max()) + 1
    img_h, img_w = image.shape[:2]
    nx1 = max(0, min(r.x, sx1 - 4))
    ny1 = max(0, min(r.y, sy1 - 4))
    nx2 = min(img_w, max(r.x + r.w, sx2 + 4))
    ny2 = min(img_h, max(r.y + r.h, sy2 + 4))
    nw, nh = nx2 - nx1, ny2 - ny1
    merged = np.zeros((nh, nw), dtype=np.uint8)
    if r.mask is not None and r.mask.shape[:2] == (r.h, r.w):
        merged[r.y - ny1 : r.y - ny1 + r.h, r.x - nx1 : r.x - nx1 + r.w] = r.mask
    ox1, oy1 = max(nx1, wx1), max(ny1, wy1)
    ox2, oy2 = min(nx2, wx1 + cw), min(ny2, wy1 + ch)
    if ox2 > ox1 and oy2 > oy1:
        merged[oy1 - ny1 : oy2 - ny1, ox1 - nx1 : ox2 - nx1] = np.maximum(
            merged[oy1 - ny1 : oy2 - ny1, ox1 - nx1 : ox2 - nx1],
            strokes_u8[oy1 - wy1 : oy2 - wy1, ox1 - wx1 : ox2 - wx1],
        )
    new_region = TextRegion(
        x=nx1,
        y=ny1,
        w=nw,
        h=nh,
        cropped=image[ny1:ny2, nx1:nx2].copy(),
        mask=merged,
    )
    unit.region = new_region
    unit.context_region = new_region


def _drop_partial_colored_lettering(
    units: list[RenderTextUnit],
    image: np.ndarray,
    all_ocr_regions: list[tuple[int, TextRegion]],
    unsure_sibling_regions: dict[int, list[TextRegion]] | None = None,
) -> tuple[list[RenderTextUnit], int]:
    """Leave partial lettering alone when its mask covers only a fragment of it.

    Handles two cases that otherwise half-erase lettering and draw English
    over unerased Japanese:
    1. A short non-balloon sub-region split from a parent whose adjacent
       sibling was dropped as unsure OCR (karamitsuku/164 bottom-left:
       飯買って来て!! split into unsure ！？ and partial そりゃ).
    2. Coloured lettering whose mask covers under half of its connected ink
       and whose stroke reach still leaves over 15% behind (dosei/30 left
       edge: 121 px on the top of pink ゔっ).

    Runs after ``_merge_lettering_fragments`` so mergeable fragments and
    distant SFX partners are handled first.
    """
    # Pass 1: drop page-edge clipped lettering and units with adjacent unsure
    # siblings first so Pass 2's coverage check knows which neighbours actually
    # survive (e.g. almarosso/31's dropped ビクッ♡ right below ビクビク).
    after_siblings: list[RenderTextUnit] = []
    dropped = 0
    for unit in units:
        core = _reading_core(unit.source_text)
        if unit.bubble is not None or not core:
            after_siblings.append(unit)
            continue
        if _is_page_edge_clipped_short_lettering(image, unit):
            logger.debug(
                "  Left lettering '%s' alone: short lettering clipped at page edge.",
                unit.source_text[:40],
            )
            dropped += 1
            continue
        siblings = (
            unsure_sibling_regions.get(unit.parent_region_index, ())
            if unsure_sibling_regions
            else ()
        )
        if siblings and len(core) <= _MAX_SFX_READING_CHARS:
            max_gap = max(
                24,
                int(
                    2.0
                    * max(
                        min(unit.region.w, unit.region.h),
                        *(min(s.w, s.h) for s in siblings),
                    )
                ),
            )
            if any(_box_gap(unit.region, sib) <= max_gap for sib in siblings):
                if _is_translucent_oval_balloon(image, unit):
                    logger.debug(
                        "  Kept translucent oval balloon '%s' (conf=%.2f) despite "
                        "adjacent unsure sibling.",
                        unit.source_text[:40],
                        unit.ocr_confidence or 0.0,
                    )
                else:
                    logger.debug(
                        "  Left lettering '%s' alone: split from a region with an "
                        "adjacent unsure sibling.",
                        unit.source_text[:40],
                    )
                    dropped += 1
                    continue
        after_siblings.append(unit)

    active_regions = [u.region for u in after_siblings]
    active_bubbles = [u.bubble for u in after_siblings if u.bubble is not None]
    kept: list[RenderTextUnit] = []
    for unit in after_siblings:
        core = _reading_core(unit.source_text)
        if unit.bubble is not None or not core or _is_translucent_oval_balloon(image, unit):
            kept.append(unit)
            continue
        siblings = (
            unsure_sibling_regions.get(unit.parent_region_index, ())
            if unsure_sibling_regions
            else ()
        )
        sibling_ids = {id(s) for s in siblings} if siblings else None
        coverage = _colored_lettering_ink_coverage(
            image,
            unit,
            all_ocr_regions,
            sibling_ids,
            active_regions=active_regions,
            active_bubbles=active_bubbles,
        )
        if coverage is not None:
            mask_cov, reach_cov, beyond_px, is_hollow = coverage
            compact_completable = (
                mask_cov >= 0.35
                and reach_cov >= 0.82
                and beyond_px < 450
            )
            if not compact_completable and (
                (
                    mask_cov < _MIN_COLORED_LETTERING_MASK_COVERAGE
                    and reach_cov < _MIN_COLORED_LETTERING_REACH_COVERAGE
                )
                or (
                    mask_cov < 0.60
                    and reach_cov < _MIN_COLORED_LETTERING_HARD_REACH_COVERAGE
                )
                or (is_hollow and mask_cov < 0.75 and beyond_px >= 600)
                or (
                    mask_cov < _MIN_COLORED_LETTERING_MASK_COVERAGE
                    and beyond_px >= 600
                )
            ):
                logger.debug(
                    "  Left lettering '%s' alone: mask covers %.0f%% of its ink "
                    "(%.0f%% within stroke reach, %d px beyond).",
                    unit.source_text[:40],
                    mask_cov * 100.0,
                    reach_cov * 100.0,
                    beyond_px,
                )
                dropped += 1
                continue
        kept.append(unit)
    return kept, dropped


_SMALL_TO_LARGE_HIRA = str.maketrans("ぁぃぅぇぉっゃゅょゎ", "あいうえおつやゆよわ")


def _to_hiragana(text: str) -> str:
    """Fold Katakana (ァ-ヶ) to Hiragana (ぁ-ゖ) for script-agnostic kana comparison."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


_DAKUTEN_BASE_HIRA = str.maketrans(
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽゔ",
    "かきくけこさしすせそたちつてとはひふへほはひふへほう",
)


def _drop_unmasked_sfx_lettering(
    units: list[RenderTextUnit],
    ocr_engine,
    image: np.ndarray | None = None,
    all_ocr_regions: list[tuple[int, TextRegion]] | None = None,
) -> tuple[list[RenderTextUnit], int]:
    """Leave short non-balloon kana SFX alone when the detector mask misses part of it.

    OCR crops are padded around ``region.mask``, so manga-ocr can read glyphs
    sitting outside the mask (e.g. ``hige/8`` reading ``むにゅ`` when only ``ゅ``
    is masked, ``almarosso/30`` reading ``ビクッ`` when ``ッ♡`` is unmasked, or
    ``karamitsuku/164`` reading ``フッ…`` from a slice of ``イラッ…``). Erasing
    only ``region.mask`` then leaves the unmasked characters behind.

    Drops three cases:
    1. Tiny sparse masks (``fill < 0.12`` and ``mask_px < 1000``).
    2. Short kana lettering whose masked-only OCR (everything outside a tight
       dilation of ``region.mask`` whited out) loses characters, drops below
       ``_MIN_SFX_OCR_CONFIDENCE``, shares no kana with the base reading, or
       loses dakuten/handakuten on non-completable (plain B&W) lettering.
    3. Short kana lettering whose axis-expanded crop (with neighbouring
       detected regions and balloons whited out) reads strictly more kana (or
       recovers a missing dakuten/handakuten on plain B&W lettering), e.g.
       ``takemama/17``'s ``モ`` above ``ミモミ`` or ``hige/38``'s ``○`` beside ``ハンッ``.
    """
    candidates: list[tuple[int, RenderTextUnit, np.ndarray, np.ndarray | None, bool]] = []
    kanji_candidates: list[tuple[int, RenderTextUnit, list[np.ndarray]]] = []
    drop_indices: set[int] = set()
    img_h, img_w = image.shape[:2] if image is not None else (0, 0)
    for idx, unit in enumerate(units):
        if unit.bubble is not None:
            continue
        region = unit.region
        if region.mask is None or region.mask.shape[:2] != (region.h, region.w):
            continue
        core = _reading_core(unit.source_text)
        if (
            image is not None
            and len(core) == 1
            and "\u4e00" <= core <= "\u9fff"
        ):
            ys_k, xs_k = np.nonzero(region.mask)
            if xs_k.size == 0:
                continue
            gx1 = region.x + int(xs_k.min())
            gy1 = region.y + int(ys_k.min())
            gx2 = region.x + int(xs_k.max()) + 1
            gy2 = region.y + int(ys_k.max()) + 1
            gw_k, gh_k = gx2 - gx1, gy2 - gy1
            if max(gw_k, gh_k) <= max(96, int(round(img_h * 0.08))):
                span = max(gw_k, gh_k)
                major_k = int(np.clip(round(2.5 * span), 80, 160))
                minor_k = int(np.clip(round(0.55 * span), 16, 48))
                crops_k: list[np.ndarray] = []
                for dx_k, dy_k in ((minor_k, major_k), (major_k, minor_k)):
                    ex1, ex2 = max(0, gx1 - dx_k), min(img_w, gx2 + dx_k)
                    ey1, ey2 = max(0, gy1 - dy_k), min(img_h, gy2 + dy_k)
                    if ex2 <= ex1 + gw_k and ey2 <= ey1 + gh_k:
                        continue
                    exp_k = image[ey1:ey2, ex1:ex2].copy()
                    own_k = np.zeros((ey2 - ey1, ex2 - ex1), dtype=bool)
                    rx1, ry1 = max(ex1, region.x), max(ey1, region.y)
                    rx2 = min(ex2, region.x + region.w)
                    ry2 = min(ey2, region.y + region.h)
                    if rx2 > rx1 and ry2 > ry1:
                        own_k[ry1 - ey1 : ry2 - ey1, rx1 - ex1 : rx2 - ex1] = (
                            region.mask[
                                ry1 - region.y : ry2 - region.y,
                                rx1 - region.x : rx2 - region.x,
                            ]
                            > 0
                        )
                    own_cnt_k = max(1, int(np.count_nonzero(own_k)))
                    foreign_k = np.zeros((ey2 - ey1, ex2 - ex1), dtype=bool)
                    for other_u in units:
                        if other_u is unit or other_u.bubble is None:
                            continue
                        ob = other_u.bubble
                        ox1, oy1 = max(ex1, ob.x), max(ey1, ob.y)
                        ox2, oy2 = min(ex2, ob.x + ob.w), min(ey2, ob.y + ob.h)
                        if ox2 > ox1 and oy2 > oy1:
                            foreign_k[oy1 - ey1 : oy2 - ey1, ox1 - ex1 : ox2 - ex1] |= (
                                ob.mask[
                                    oy1 - ob.y : oy2 - ob.y, ox1 - ob.x : ox2 - ob.x
                                ]
                                > 0
                            )
                    if all_ocr_regions:
                        for _, other_r in all_ocr_regions:
                            if other_r.mask is None or other_r.mask.shape[:2] != (
                                other_r.h,
                                other_r.w,
                            ):
                                continue
                            ox1, oy1 = max(ex1, other_r.x), max(ey1, other_r.y)
                            ox2 = min(ex2, other_r.x + other_r.w)
                            oy2 = min(ey2, other_r.y + other_r.h)
                            if ox2 <= ox1 or oy2 <= oy1:
                                continue
                            om = (
                                other_r.mask[
                                    oy1 - other_r.y : oy2 - other_r.y,
                                    ox1 - other_r.x : ox2 - other_r.x,
                                ]
                                > 0
                            )
                            oc = int(np.count_nonzero(om))
                            if oc == 0:
                                continue
                            ov = int(
                                np.count_nonzero(
                                    om
                                    & own_k[
                                        oy1 - ey1 : oy2 - ey1, ox1 - ex1 : ox2 - ex1
                                    ]
                                )
                            )
                            if ov >= 0.5 * min(oc, own_cnt_k):
                                continue
                            foreign_k[oy1 - ey1 : oy2 - ey1, ox1 - ex1 : ox2 - ex1] |= om
                    foreign_k &= ~own_k
                    if np.any(foreign_k):
                        fill_bgr = np.median(
                            exp_k[~foreign_k].reshape(-1, 3), axis=0
                        ).astype(np.uint8) if np.any(~foreign_k) else np.array([255, 255, 255], dtype=np.uint8)
                        exp_k[
                            cv2.dilate(
                                foreign_k.astype(np.uint8), np.ones((7, 7), np.uint8)
                            )
                            > 0
                        ] = fill_bgr
                    exp_gray_k = cv2.cvtColor(exp_k, cv2.COLOR_BGR2GRAY)
                    strip_k = ~(
                        cv2.dilate(own_k.astype(np.uint8), np.ones((11, 11), np.uint8))
                        > 0
                    )
                    med_g = int(np.median(exp_gray_k))
                    contrast_k = np.abs(exp_gray_k.astype(np.int16) - med_g) >= 45
                    if int(np.count_nonzero(strip_k & contrast_k)) >= 25:
                        crops_k.append(exp_k)
                if crops_k:
                    kanji_candidates.append((idx, unit, crops_k))
            continue
        if not (_MASKED_SFX_MIN_CHARS <= len(core) <= _MASKED_SFX_MAX_CHARS):
            continue
        if not all(_is_kana_char(ch) for ch in core):
            continue
        ys, xs = np.nonzero(region.mask)
        if xs.size == 0:
            continue
        gw = int(xs.max()) - int(xs.min()) + 1
        gh = int(ys.max()) - int(ys.min()) + 1
        mask_px = int(xs.size)
        fill = mask_px / float(max(1, gw * gh))
        if fill < _SPARSE_SFX_MAX_FILL and mask_px < _SPARSE_SFX_MAX_MASK_PIXELS:
            oval_info = _translucent_oval_interior(image, unit)
            if oval_info is not None and image is not None:
                _complete_translucent_oval_mask(image, unit, oval_info)
                logger.debug(
                    "  Kept translucent oval balloon '%s' (conf=%.2f, fill=%.2f, px=%d).",
                    unit.source_text[:40],
                    unit.ocr_confidence or 0.0,
                    fill,
                    mask_px,
                )
                continue
            logger.debug(
                "  Left lettering '%s' alone: sparse mask (fill=%.2f, px=%d).",
                unit.source_text[:40],
                fill,
                mask_px,
            )
            drop_indices.add(idx)
            continue
        # Check whether _lettering_ink_strokes can complete nearby dakuten/strokes
        # (chromatic or white-outlined dark lettering).  When a white-outlined
        # unit still leaves substantial ink beyond stroke reach (e.g. urakan/21's
        # small hollow ビュ with unmasked ーッ below it), still run the expanded
        # crop check for whole missing kana/choon.
        completable = False
        check_expanded_for_unreached = False
        if image is not None:
            ink = _lettering_ink_lab(image, unit)
            if ink is not None and (
                float(np.hypot(ink[1] - 128.0, ink[2] - 128.0)) >= _LETTERING_MIN_CHROMA
            ):
                completable = True
            else:
                pad_c = max(12, int(round(0.35 * min(gw, gh))))
                cx1, cy1 = max(0, region.x - pad_c), max(0, region.y - pad_c)
                cx2 = min(img_w, region.x + region.w + pad_c)
                cy2 = min(img_h, region.y + region.h + pad_c)
                empty_foreign = np.zeros((cy2 - cy1, cx2 - cx1), dtype=bool)
                if (
                    _hollow_white_lettering_chain(
                        image, unit, empty_foreign, (cx1, cy1, cx2, cy2)
                    )
                    is not None
                    or _white_outlined_dark_chain(
                        image, unit, empty_foreign, (cx1, cy1, cx2, cy2)
                    )
                    is not None
                ):
                    completable = True
                    cov = _colored_lettering_ink_coverage(
                        image,
                        unit,
                        all_ocr_regions or [],
                        active_regions=[u.region for u in units],
                        active_bubbles=[u.bubble for u in units if u.bubble is not None],
                    )
                    if cov is not None and (cov[1] < 0.90 or cov[2] >= 120):
                        check_expanded_for_unreached = True

        k = max(5, int(round(0.10 * min(gw, gh)))) | 1
        keep = cv2.dilate(
            (region.mask > 0).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        )
        masked_crop = region.cropped.copy()
        masked_crop[keep == 0] = 255

        expanded_crop: np.ndarray | None = None
        if image is not None and (not completable or check_expanded_for_unreached):
            gx1, gy1 = region.x + int(xs.min()), region.y + int(ys.min())
            gx2, gy2 = region.x + int(xs.max()) + 1, region.y + int(ys.max()) + 1
            glyph = ((gw * gh) / max(1, len(core))) ** 0.5
            major = int(np.clip(round(1.35 * glyph), 32, 110))
            minor = int(np.clip(round(0.40 * glyph), 14, 48))
            if gh >= gw:
                ex1, ex2 = max(0, gx1 - minor), min(img_w, gx2 + minor)
                ey1, ey2 = max(0, gy1 - major), min(img_h, gy2 + major)
            else:
                ex1, ex2 = max(0, gx1 - major), min(img_w, gx2 + major)
                ey1, ey2 = max(0, gy1 - minor), min(img_h, gy2 + minor)
            if ex2 > ex1 + gw or ey2 > ey1 + gh:
                exp = image[ey1:ey2, ex1:ex2].copy()
                # White out neighbouring balloons and other detected regions so
                # only unmasked strokes continuing this SFX remain visible.
                own_exp = np.zeros((ey2 - ey1, ex2 - ex1), dtype=bool)
                rx1, ry1 = max(ex1, region.x), max(ey1, region.y)
                rx2, ry2 = min(ex2, region.x + region.w), min(ey2, region.y + region.h)
                if rx2 > rx1 and ry2 > ry1:
                    own_exp[ry1 - ey1 : ry2 - ey1, rx1 - ex1 : rx2 - ex1] = (
                        region.mask[
                            ry1 - region.y : ry2 - region.y,
                            rx1 - region.x : rx2 - region.x,
                        ]
                        > 0
                    )
                own_cnt = max(1, int(np.count_nonzero(own_exp)))
                foreign_exp = np.zeros((ey2 - ey1, ex2 - ex1), dtype=bool)
                for other_u in units:
                    if other_u is unit or other_u.bubble is None:
                        continue
                    ob = other_u.bubble
                    ox1, oy1 = max(ex1, ob.x), max(ey1, ob.y)
                    ox2, oy2 = min(ex2, ob.x + ob.w), min(ey2, ob.y + ob.h)
                    if ox2 > ox1 and oy2 > oy1:
                        foreign_exp[oy1 - ey1 : oy2 - ey1, ox1 - ex1 : ox2 - ex1] |= (
                            ob.mask[oy1 - ob.y : oy2 - ob.y, ox1 - ob.x : ox2 - ob.x] > 0
                        )
                if all_ocr_regions:
                    for _, other_r in all_ocr_regions:
                        if other_r.mask is None or other_r.mask.shape[:2] != (
                            other_r.h,
                            other_r.w,
                        ):
                            continue
                        ox1, oy1 = max(ex1, other_r.x), max(ey1, other_r.y)
                        ox2 = min(ex2, other_r.x + other_r.w)
                        oy2 = min(ey2, other_r.y + other_r.h)
                        if ox2 <= ox1 or oy2 <= oy1:
                            continue
                        om = (
                            other_r.mask[
                                oy1 - other_r.y : oy2 - other_r.y,
                                ox1 - other_r.x : ox2 - other_r.x,
                            ]
                            > 0
                        )
                        oc = int(np.count_nonzero(om))
                        if oc == 0:
                            continue
                        ov = int(
                            np.count_nonzero(
                                om & own_exp[oy1 - ey1 : oy2 - ey1, ox1 - ex1 : ox2 - ex1]
                            )
                        )
                        if ov >= 0.5 * min(oc, own_cnt):
                            continue
                        foreign_exp[oy1 - ey1 : oy2 - ey1, ox1 - ex1 : ox2 - ex1] |= om
                foreign_exp &= ~own_exp
                if np.any(foreign_exp):
                    exp[cv2.dilate(foreign_exp.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] = 255
                # Only spend an OCR call when the expanded strip outside own_exp
                # actually contains dark ink strokes.
                exp_gray = cv2.cvtColor(exp, cv2.COLOR_BGR2GRAY)
                strip = ~(
                    cv2.dilate(own_exp.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
                )
                if int(np.count_nonzero(strip & (exp_gray < 100))) >= 25:
                    expanded_crop = exp

        candidates.append((idx, unit, masked_crop, expanded_crop, completable))

    if candidates or kanji_candidates:
        ocr_items: list[tuple[np.ndarray, np.ndarray | None]] = []
        masked_pos: list[int] = []
        expanded_pos: list[int | None] = []
        kanji_pos: list[list[int]] = []
        for _, unit, masked_crop, expanded_crop, _ in candidates:
            masked_pos.append(len(ocr_items))
            ocr_items.append((masked_crop, unit.region.mask))
            if expanded_crop is not None:
                expanded_pos.append(len(ocr_items))
                ocr_items.append((expanded_crop, None))
            else:
                expanded_pos.append(None)
        for _, _unit, crops_k in kanji_candidates:
            positions: list[int] = []
            for crop_k in crops_k:
                positions.append(len(ocr_items))
                ocr_items.append((crop_k, None))
            kanji_pos.append(positions)

        if hasattr(ocr_engine, "extract_readings_batch"):
            readings = ocr_engine.extract_readings_batch(ocr_items)
        else:
            workers = min(3, len(ocr_items))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    readings = list(
                        pool.map(
                            lambda item: ocr_engine.extract_reading(item[0], item[1]),
                            ocr_items,
                        )
                    )
            else:
                readings = [ocr_engine.extract_reading(ocr_items[0][0], ocr_items[0][1])]

        for ki, (idx, unit, _crops_k) in enumerate(kanji_candidates):
            base_kanji = _reading_core(unit.source_text)
            for pos in kanji_pos[ki]:
                expanded = readings[pos]
                if (
                    expanded.error
                    or expanded.confidence is None
                    or expanded.confidence < 0.70
                ):
                    continue
                exp_core = _reading_core(expanded.text)
                if len(exp_core) >= 2 and base_kanji in exp_core:
                    logger.debug(
                        "  Left isolated kanji '%s' alone: expanded crop read '%s' (conf=%.2f).",
                        unit.source_text[:40],
                        expanded.text[:40],
                        expanded.confidence,
                    )
                    drop_indices.add(idx)
                    break

        for ci, (idx, unit, _crop, _exp_crop, completable) in enumerate(candidates):
            masked = readings[masked_pos[ci]]
            if masked.error:
                continue
            base_hira = _to_hiragana(_reading_core(unit.source_text))
            masked_hira = _to_hiragana(_reading_core(masked.text))
            exact_kana_match = (
                base_hira.translate(_SMALL_TO_LARGE_HIRA)
                == masked_hira.translate(_SMALL_TO_LARGE_HIRA)
            )
            low_conf = (
                not exact_kana_match
                and masked.confidence is not None
                and masked.confidence < _MIN_SFX_OCR_CONFIDENCE
            )
            lost_chars = len(masked_hira) < len(base_hira)
            no_shared_kana = not (set(base_hira) & set(masked_hira))
            lost_dakuten = (
                not completable
                and masked_hira != base_hira
                and masked_hira.translate(_DAKUTEN_BASE_HIRA)
                == base_hira.translate(_DAKUTEN_BASE_HIRA)
            )
            if lost_chars or low_conf or no_shared_kana or lost_dakuten:
                logger.debug(
                    "  Left lettering '%s' alone: masked-only OCR read '%s' (conf=%s).",
                    unit.source_text[:40],
                    masked.text[:40],
                    "?" if masked.confidence is None else f"{masked.confidence:.2f}",
                )
                drop_indices.add(idx)
                continue

            epos = expanded_pos[ci]
            if epos is not None:
                expanded = readings[epos]
                if (
                    not expanded.error
                    and expanded.confidence is not None
                    and expanded.confidence >= _MIN_SFX_OCR_CONFIDENCE
                ):
                    exp_hira = _to_hiragana(_reading_core(expanded.text))
                    shared = bool(set(masked_hira) & set(exp_hira))
                    grew = shared and len(exp_hira) > len(masked_hira)
                    gained_choon = shared and (
                        expanded.text.count("ー") > masked.text.count("ー")
                    )
                    gained_dakuten = (
                        not completable
                        and exp_hira != masked_hira
                        and exp_hira.translate(_DAKUTEN_BASE_HIRA)
                        == masked_hira.translate(_DAKUTEN_BASE_HIRA)
                    )
                    if grew or gained_choon or gained_dakuten:
                        logger.debug(
                            "  Left lettering '%s' alone: expanded crop read '%s' (conf=%.2f) vs masked '%s'.",
                            unit.source_text[:40],
                            expanded.text[:40],
                            expanded.confidence,
                            masked.text[:40],
                        )
                        drop_indices.add(idx)

    if not drop_indices:
        return units, 0
    kept = [u for i, u in enumerate(units) if i not in drop_indices]
    return kept, len(drop_indices)


def _orphan_text_mask(
    text_mask: np.ndarray | None,
    units: list[RenderTextUnit],
    preserved_regions: list[TextRegion] = (),
) -> np.ndarray | None:
    """Detector text pixels that neither a surviving unit nor a preserved region took."""
    if text_mask is None:
        return None
    orphan = text_mask > 0
    page_h, page_w = orphan.shape
    for unit in units:
        r = unit.region
        if r.mask is None:
            continue
        x1, y1 = max(0, r.x), max(0, r.y)
        x2, y2 = min(page_w, r.x + r.w), min(page_h, r.y + r.h)
        if x2 <= x1 or y2 <= y1:
            continue
        claimed = r.mask[y1 - r.y : y2 - r.y, x1 - r.x : x2 - r.x] > 0
        orphan[y1:y2, x1:x2] &= ~claimed
    # Exclude the full padded bounding box of intentionally preserved Japanese
    # regions so a neighbouring SFX's _lettering_trailing_marks never eats
    # nearby strokes of a dropped region (e.g. basaki/59's フーッ oval).
    pad = 12
    for r in preserved_regions:
        x1, y1 = max(0, r.x - pad), max(0, r.y - pad)
        x2, y2 = min(page_w, r.x + r.w + pad), min(page_h, r.y + r.h + pad)
        if x2 > x1 and y2 > y1:
            orphan[y1:y2, x1:x2] = False
    return orphan


# Trailing marks of lettering (the dots after "ジャリ" or "ザザ"): pieces of the
# detector's mask that no unit took, continuing the column (or row) within
# this many glyph sizes of its end, each at most _TRAILING_MARK_MAX_SHARE of a
# glyph and within _TRAILING_MARK_LANE of the column's sides.
_TRAILING_MARK_REACH = 1.0
_TRAILING_MARK_MAX_SHARE = 0.7
_TRAILING_MARK_LANE = 0.3
_TRAILING_MARK_GROW = 0.12
_TRAILING_DOT_UNIT_MAX_SHARE = 1.2


def _lettering_trailing_marks(
    orphan_text: np.ndarray | None,
    unit: RenderTextUnit,
    dot_units: list[RenderTextUnit] = (),
) -> list[tuple[int, int, np.ndarray]]:
    """LaMa windows for marks continuing a lettering unit past its region.

    Besides unclaimed detector pixels, a punctuation-only unit counts when it
    is no bigger than about one glyph of this lettering ("。。。" after
    "カララ"); a bigger one is lettering of its own (a big "!" read as dots).
    """
    region = unit.region
    if orphan_text is None or region.mask is None:
        return []
    ys, xs = np.nonzero(region.mask)
    chars = len(_reading_core(unit.source_text)) or 1
    if ys.size == 0:
        return []
    gx1, gy1 = region.x + int(xs.min()), region.y + int(ys.min())
    gx2, gy2 = region.x + int(xs.max()) + 1, region.y + int(ys.max()) + 1
    glyph = ((gx2 - gx1) * (gy2 - gy1) / chars) ** 0.5
    vertical = gy2 - gy1 >= gx2 - gx1
    reach = glyph * _TRAILING_MARK_REACH
    lane = glyph * _TRAILING_MARK_LANE
    page_h, page_w = orphan_text.shape
    # Search box past the column's end (below) or the row's end (right).
    if vertical:
        sx1, sx2 = int(gx1 - lane), int(gx2 + lane)
        sy1, sy2 = int(gy2 - 0.3 * glyph), int(gy2 + 3 * reach)
    else:
        sx1, sx2 = int(gx2 - 0.3 * glyph), int(gx2 + 3 * reach)
        sy1, sy2 = int(gy1 - lane), int(gy2 + lane)
    sx1, sy1 = max(0, sx1), max(0, sy1)
    sx2, sy2 = min(page_w, sx2), min(page_h, sy2)
    if sx2 <= sx1 or sy2 <= sy1:
        return []
    marks = orphan_text[sy1:sy2, sx1:sx2].copy()
    direct_dot_windows: list[tuple[int, int, np.ndarray]] = []
    grow = max(3, int(round(glyph * _TRAILING_MARK_GROW)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    end = gy2 if vertical else gx2
    for dots in dot_units:
        r = dots.region
        if r.mask is None or r.mask.shape[:2] != (r.h, r.w):
            continue
        dys, dxs = np.nonzero(r.mask)
        if dxs.size == 0:
            continue
        dx1, dy1 = r.x + int(dxs.min()), r.y + int(dys.min())
        dx2, dy2 = r.x + int(dxs.max()) + 1, r.y + int(dys.max()) + 1
        dw, dh = dx2 - dx1, dy2 - dy1
        if max(dw, dh) <= min(60, int(round(glyph * 1.6))):
            # Standalone symbol-only trailing mark (e.g. a ♡ right below tiny
            # くちゅ on kairoudou/46): check it sits in the trailing lane and
            # within reach, then erase it whole instead of rejecting it under
            # the 0.7*glyph orphan-fragment cap.
            d_near = dy1 if vertical else dx1
            d_mid = (dx1 + dx2) * 0.5 if vertical else (dy1 + dy2) * 0.5
            in_lane = (
                (sx1 <= d_mid <= sx2)
                if vertical
                else (sy1 <= d_mid <= sy2)
            )
            if in_lane and -0.3 * glyph <= (d_near - end) <= max(reach, 24.0):
                dot_grow = max(grow, 5)
                dot_kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * dot_grow + 1, 2 * dot_grow + 1)
                )
                wx1, wy1 = max(0, dx1 - dot_grow), max(0, dy1 - dot_grow)
                wx2, wy2 = min(page_w, dx2 + dot_grow), min(page_h, dy2 + dot_grow)
                piece = np.zeros((wy2 - wy1, wx2 - wx1), dtype=np.uint8)
                piece[dy1 - wy1 : dy2 - wy1, dx1 - wx1 : dx2 - wx1] = (
                    r.mask[dy1 - r.y : dy2 - r.y, dx1 - r.x : dx2 - r.x] > 0
                ).astype(np.uint8) * 255
                direct_dot_windows.append((wx1, wy1, cv2.dilate(piece, dot_kernel)))
                continue
        if max(r.w, r.h) > glyph * _TRAILING_DOT_UNIT_MAX_SHARE:
            continue
        x1, y1 = max(sx1, r.x), max(sy1, r.y)
        x2, y2 = min(sx2, r.x + r.w), min(sy2, r.y + r.h)
        if x2 > x1 and y2 > y1:
            marks[y1 - sy1 : y2 - sy1, x1 - sx1 : x2 - sx1] |= (
                r.mask[y1 - r.y : y2 - r.y, x1 - r.x : x2 - r.x] > 0
            )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        marks.astype(np.uint8), connectivity=8
    )
    pieces = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < 4 or max(w, h) > glyph * _TRAILING_MARK_MAX_SHARE:
            continue
        # Cut by the search box: part of something bigger.
        if (x == 0 and sx1 > 0) or (y == 0 and sy1 > 0):
            continue
        if x + w == sx2 - sx1 or y + h == sy2 - sy1:
            continue
        near = (sy1 + y) if vertical else (sx1 + x)
        far = (sy1 + y + h) if vertical else (sx1 + x + w)
        pieces.append((near, far, k, x, y, w, h))
    pieces.sort()
    windows: list[tuple[int, int, np.ndarray]] = list(direct_dot_windows)
    for near, far, k, x, y, w, h in pieces:
        if near - end > reach:
            break
        x1, y1 = max(0, sx1 + x - grow), max(0, sy1 + y - grow)
        x2, y2 = min(page_w, sx1 + x + w + grow), min(page_h, sy1 + y + h + grow)
        piece = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        piece[
            sy1 + y - y1 : sy1 + y + h - y1, sx1 + x - x1 : sx1 + x + w - x1
        ] = (labels[y : y + h, x : x + w] == k).astype(np.uint8) * 255
        windows.append((x1, y1, cv2.dilate(piece, kernel)))
        end = max(end, far)
    if windows:
        logger.debug(
            "  Lettering '%s': %d trailing mark(s) past its region added to the LaMa mask.",
            unit.source_text[:20],
            len(windows),
        )
    return windows


def _drawn_text_area(rendered_pixel_mask: np.ndarray) -> np.ndarray:
    """Pixels covered by drawn text, letter fills included.

    The render loop marks only pixels that changed, so a white letter fill
    drawn over a white erase is not marked; it is enclosed by the letter's
    marked outline, so enclosed holes are added.
    """
    outside = np.pad((rendered_pixel_mask == 0).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(outside, None, (0, 0), 2)
    return (outside[1:-1, 1:-1] != 2)


def _paint_window(page_mask: np.ndarray, window: tuple[int, int, np.ndarray], value: int) -> None:
    """Set a window's masked pixels in a page-sized mask."""
    x, y, mask = window
    dst = page_mask[y : y + mask.shape[0], x : x + mask.shape[1]]
    dst[mask > 0] = value


def _restore_unit_source_text(
    result: np.ndarray,
    original: np.ndarray,
    unit: RenderTextUnit,
    protected_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Restore exactly the pixels erased for a unit whose rendering failed."""
    region = unit.region
    img_h, img_w = result.shape[:2]
    x1 = max(0, int(region.x))
    y1 = max(0, int(region.y))
    x2 = min(img_w, int(region.x + region.w))
    y2 = min(img_h, int(region.y + region.h))
    if x2 <= x1 or y2 <= y1:
        return result

    restored = result.copy()
    dst = restored[y1:y2, x1:x2]
    src = original[y1:y2, x1:x2]
    mask = region.mask
    if mask is None or mask.shape[:2] != (region.h, region.w):
        dst[:, :] = src
        return restored

    local_x1 = x1 - region.x
    local_y1 = y1 - region.y
    local_x2 = local_x1 + (x2 - x1)
    local_y2 = local_y1 + (y2 - y1)
    full_mask = build_inpaint_mask(region.cropped, mask)
    local_mask = full_mask[local_y1:local_y2, local_x1:local_x2]
    if cv2.countNonZero(local_mask) == 0:
        dst[:, :] = src
        return restored
    restore_pixels = local_mask > 0
    if protected_mask is not None and protected_mask.shape[:2] == result.shape[:2]:
        protected = protected_mask[y1:y2, x1:x2] > 0
        restore_pixels &= ~protected
    dst[restore_pixels] = src[restore_pixels]
    return restored


def _select_render_context_region(
    unit_region: TextRegion,
    parent_region: TextRegion,
    style_hint: str,
) -> TextRegion:
    """Choose a render context that preserves bubble geometry for dialogue."""
    if style_hint != "dialogue":
        return unit_region
    if (
        unit_region.x == parent_region.x
        and unit_region.y == parent_region.y
        and unit_region.w == parent_region.w
        and unit_region.h == parent_region.h
    ):
        return unit_region
    return parent_region


def _project_region_mask_into_context(
    unit_region: TextRegion,
    context_region: TextRegion,
) -> np.ndarray | None:
    """Paste a unit mask into the chosen context region for bubble anchoring."""
    if unit_region.mask is None:
        return None
    if unit_region.mask.shape[:2] != (unit_region.h, unit_region.w):
        return None
    if (
        unit_region.x == context_region.x
        and unit_region.y == context_region.y
        and unit_region.w == context_region.w
        and unit_region.h == context_region.h
    ):
        return unit_region.mask.copy()

    offset_x = unit_region.x - context_region.x
    offset_y = unit_region.y - context_region.y
    if offset_x < 0 or offset_y < 0:
        return None
    if offset_x + unit_region.w > context_region.w:
        return None
    if offset_y + unit_region.h > context_region.h:
        return None

    projected = np.zeros((context_region.h, context_region.w), dtype=np.uint8)
    projected[
        offset_y : offset_y + unit_region.h,
        offset_x : offset_x + unit_region.w,
    ] = unit_region.mask.astype(np.uint8)
    return projected


def _assign_render_context_regions(
    units: list[RenderTextUnit],
    parent_regions: list[TextRegion],
    image: np.ndarray,
    text_mask: np.ndarray,
) -> None:
    """Assign bubble-sized render contexts without sharing one huge parent box."""
    if not units:
        return

    units_by_parent: dict[int, list[RenderTextUnit]] = {}
    for unit in units:
        units_by_parent.setdefault(unit.parent_region_index, []).append(unit)

    for parent_idx, sibling_units in units_by_parent.items():
        if parent_idx < 0 or parent_idx >= len(parent_regions):
            continue
        parent_region = parent_regions[parent_idx]

        if len(sibling_units) <= 1:
            unit = sibling_units[0]
            selected = _select_render_context_region(
                unit_region=unit.region,
                parent_region=parent_region,
                style_hint=unit.style_hint,
            )
            if unit.style_hint == "dialogue":
                selected = _expand_single_dialogue_context_region(
                    selected,
                    image=image,
                    text_mask=text_mask,
                )
            unit.context_region = selected
            continue

        sibling_regions = [unit.region for unit in sibling_units]
        for unit in sibling_units:
            unit.context_region = _build_local_render_context_region(
                unit_region=unit.region,
                parent_region=parent_region,
                sibling_regions=sibling_regions,
                image=image,
                text_mask=text_mask,
                style_hint=unit.style_hint,
            )


def _expand_single_dialogue_context_region(
    region: TextRegion,
    image: np.ndarray,
    text_mask: np.ndarray,
) -> TextRegion:
    """Give isolated dialogue enough surrounding pixels to find its balloon."""
    img_h, img_w = image.shape[:2]
    # Wide multi-lobe balloons already contain most of their outline; aggressive
    # padding pulls in neighbouring balloons/SFX and breaks mask fitting.
    pad_x = min(140, max(28, int(region.w * 1.15), int(region.h * 0.32)))
    pad_y = min(110, max(20, int(region.h * 0.34), int(region.w * 0.22)))
    if region.w >= 280:
        pad_x = min(pad_x, max(24, int(region.w * 0.18)))
    if region.w * region.h >= 70_000:
        pad_x = min(pad_x, 72)
        pad_y = min(pad_y, 64)
    x1 = max(0, region.x - pad_x)
    y1 = max(0, region.y - pad_y)
    x2 = min(img_w, region.x + region.w + pad_x)
    y2 = min(img_h, region.y + region.h + pad_y)
    if x1 == region.x and y1 == region.y and x2 == region.x + region.w and y2 == region.y + region.h:
        return region

    return TextRegion(
        x=x1,
        y=y1,
        w=x2 - x1,
        h=y2 - y1,
        cropped=image[y1:y2, x1:x2].copy(),
        mask=text_mask[y1:y2, x1:x2].copy(),
    )


def _build_local_render_context_region(
    unit_region: TextRegion,
    parent_region: TextRegion,
    sibling_regions: list[TextRegion],
    image: np.ndarray,
    text_mask: np.ndarray,
    style_hint: str,
) -> TextRegion:
    """Expand a split OCR unit into a local, sibling-aware render context."""
    img_h, img_w = image.shape[:2]
    parent_x1 = max(0, parent_region.x)
    parent_y1 = max(0, parent_region.y)
    parent_x2 = min(img_w, parent_region.x + parent_region.w)
    parent_y2 = min(img_h, parent_region.y + parent_region.h)

    ux1 = unit_region.x
    uy1 = unit_region.y
    ux2 = unit_region.x + unit_region.w
    uy2 = unit_region.y + unit_region.h
    ucx = (ux1 + ux2) * 0.5
    ucy = (uy1 + uy2) * 0.5

    expand_x = max(14, int(unit_region.w * 0.85), int(parent_region.w * 0.04))
    expand_y = max(14, int(unit_region.h * 0.55), int(parent_region.h * 0.04))
    # Panel/page-sized parents must not inflate every local context toward the
    # sibling midpoint; that is the main source of merged adjacent renders.
    parent_area = max(1, parent_region.w * parent_region.h)
    if parent_area >= 250_000:
        expand_x = min(expand_x, max(18, int(unit_region.w * 0.70), 56))
        expand_y = min(expand_y, max(18, int(unit_region.h * 0.45), 48))
    if unit_region.h > unit_region.w * 1.45:
        expand_x = max(expand_x, min(90, int(unit_region.h * 0.20)))
    if unit_region.w > unit_region.h * 1.8:
        expand_y = max(expand_y, min(70, int(unit_region.w * 0.16)))
    if parent_area >= 250_000:
        expand_x = min(expand_x, 72)
        expand_y = min(expand_y, 64)

    x1 = max(parent_x1, ux1 - expand_x)
    y1 = max(parent_y1, uy1 - expand_y)
    x2 = min(parent_x2, ux2 + expand_x)
    y2 = min(parent_y2, uy2 + expand_y)

    left_limit = parent_x1
    right_limit = parent_x2
    top_limit = parent_y1
    bottom_limit = parent_y2
    for sibling in sibling_regions:
        if sibling is unit_region:
            continue

        sx1 = sibling.x
        sy1 = sibling.y
        sx2 = sibling.x + sibling.w
        sy2 = sibling.y + sibling.h
        scx = (sx1 + sx2) * 0.5
        scy = (sy1 + sy2) * 0.5

        y_overlap = max(0, min(uy2, sy2) - max(uy1, sy1))
        x_overlap = max(0, min(ux2, sx2) - max(ux1, sx1))
        if y_overlap >= max(8, int(min(unit_region.h, sibling.h) * 0.18)):
            boundary = int(round((ucx + scx) * 0.5))
            # Leave a small gutter so adjacent balloon renders don't share ink.
            gutter = max(4, int(min(unit_region.w, sibling.w) * 0.04))
            if scx < ucx:
                left_limit = max(left_limit, boundary + gutter)
            elif scx > ucx:
                right_limit = min(right_limit, boundary - gutter)

        if x_overlap >= max(8, int(min(unit_region.w, sibling.w) * 0.18)):
            boundary = int(round((ucy + scy) * 0.5))
            gutter = max(4, int(min(unit_region.h, sibling.h) * 0.04))
            if scy < ucy:
                top_limit = max(top_limit, boundary + gutter)
            elif scy > ucy:
                bottom_limit = min(bottom_limit, boundary - gutter)

    x1 = max(x1, left_limit)
    x2 = min(x2, right_limit)
    y1 = max(y1, top_limit)
    y2 = min(y2, bottom_limit)

    # Sibling gutters must never crop away the unit's own glyphs.  A clipped
    # context loses the paper balloon/caption interior and falls through to
    # "no safe non-bubble surface".
    x1 = min(x1, ux1)
    y1 = min(y1, uy1)
    x2 = max(x2, ux2)
    y2 = max(y2, uy2)
    x1 = max(parent_x1, x1)
    y1 = max(parent_y1, y1)
    x2 = min(parent_x2, x2)
    y2 = min(parent_y2, y2)

    min_w = min(parent_region.w, max(unit_region.w + 8, 28))
    min_h = min(parent_region.h, max(unit_region.h + 8, 24))
    if (x2 - x1) < min_w:
        half = min_w // 2
        x1 = max(parent_x1, int(round(ucx)) - half)
        x2 = min(parent_x2, x1 + min_w)
        x1 = max(parent_x1, x2 - min_w)
    if (y2 - y1) < min_h:
        half = min_h // 2
        y1 = max(parent_y1, int(round(ucy)) - half)
        y2 = min(parent_y2, y1 + min_h)
        y1 = max(parent_y1, y2 - min_h)

    if style_hint == "dialogue" and unit_region.h > unit_region.w * 1.35:
        current_w = x2 - x1
        target_w = min(
            parent_region.w,
            max(
                current_w,
                96,
                unit_region.w + min(140, int(unit_region.h * 0.42)),
            ),
        )
        if target_w > current_w:
            half = int(target_w // 2)
            candidate_x1 = max(parent_x1, int(round(ucx)) - half)
            candidate_x2 = min(parent_x2, candidate_x1 + int(target_w))
            candidate_x1 = max(parent_x1, candidate_x2 - int(target_w))
            candidate = image[int(y1) : int(y2), int(candidate_x1) : int(candidate_x2)]
            if _crop_has_neutral_dialogue_surface(candidate):
                x1, x2 = candidate_x1, candidate_x2

    if x2 <= x1 or y2 <= y1:
        return unit_region

    return TextRegion(
        x=int(x1),
        y=int(y1),
        w=int(x2 - x1),
        h=int(y2 - y1),
        cropped=image[int(y1) : int(y2), int(x1) : int(x2)].copy(),
        mask=text_mask[int(y1) : int(y2), int(x1) : int(x2)].copy(),
    )


def _crop_has_neutral_dialogue_surface(crop: np.ndarray) -> bool:
    """Return True for white/grey speech-balloon-like local crops.

    White glyphs on coloured art (e.g. free-floating narration on purple) can
    pull global saturation/gray statistics toward "neutral".  Require a real
    paper-like bright interior instead of only low average saturation.
    """
    if crop is None or crop.size == 0:
        return False
    if crop.shape[0] < 24 or crop.shape[1] < 24:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    bright_paper = (gray >= 198) & (sat <= 60)
    paper_ratio = float(np.mean(bright_paper))
    if paper_ratio >= 0.26:
        paper_sat = float(np.median(sat[bright_paper])) if np.any(bright_paper) else 255.0
        return paper_sat <= 55

    # Pale grey balloons without pure-white fill.
    mid_paper = (gray >= 155) & (gray < 198) & (sat <= 42)
    mid_ratio = float(np.mean(mid_paper))
    if mid_ratio >= 0.42:
        return float(np.median(sat)) <= 48

    return False


def _manga_reading_order(units: list[RenderTextUnit]) -> list[int]:
    """Unit indices in rough manga reading order.

    Units are grouped into rows from top to bottom; a unit joins a row when it
    overlaps the row's first unit vertically by at least half of the shorter
    height. Each row reads right to left.
    """
    boxes = sorted(
        (
            (index, unit.region.x, unit.region.y, unit.region.x + unit.region.w,
             unit.region.y + unit.region.h)
            for index, unit in enumerate(units)
        ),
        key=lambda box: box[2],
    )
    rows: list[tuple[int, int, list[tuple[int, int, int, int, int]]]] = []
    for box in boxes:
        _, _, y1, _, y2 = box
        for top, bottom, members in rows:
            overlap = min(bottom, y2) - max(top, y1)
            if overlap >= 0.5 * max(1, min(bottom - top, y2 - y1)):
                members.append(box)
                break
        else:
            rows.append((y1, y2, [box]))

    order: list[int] = []
    for _, _, members in rows:
        members.sort(key=lambda box: -(box[1] + box[3]))
        order.extend(box[0] for box in members)
    return order


def _build_translation_constraint(unit: RenderTextUnit) -> TranslationConstraint:
    """Derive concise translation budgets from the region most likely to be rendered."""
    if unit.bubble is not None and unit.page_height > 0:
        return _bubble_translation_constraint(unit.bubble, unit.page_height)
    render_region = unit.context_region or unit.region
    rw = render_region.w
    rh = render_region.h

    # Context expansion gives the renderer surrounding pixels for balloon
    # detection, but it should not make the translation budget panel-wide when
    # the original Japanese glyphs were a narrow vertical column.
    if unit.style_hint == "dialogue" and render_region is not unit.region:
        source_aspect = unit.region.h / float(max(1, unit.region.w))
        if source_aspect >= 1.20 and unit.region.w < 220:
            rw = min(
                rw,
                max(
                    56,
                    int(unit.region.w * 1.45),
                    unit.region.w + min(64, int(unit.region.h * 0.16)),
                ),
            )
            rh = min(rh, max(48, int(unit.region.h * 1.40)))

    area = max(1, int(rw * rh))
    aspect = rh / float(max(1, rw))

    if unit.style_hint == "sfx":
        return TranslationConstraint(style="sfx", max_words=3)

    # Very narrow regions (w < 60px) can only fit ~3-4 chars per line at min
    # readable font size (12px). Cap aggressively to avoid tiny unreadable text.
    if rw < 60:
        return TranslationConstraint(style="dialogue", max_words=5)
    if rw < 80:
        return TranslationConstraint(style="dialogue", max_words=7)
    if rw < 100:
        return TranslationConstraint(style="dialogue", max_words=8)

    # For normal-sized bubbles, use generous budgets — the renderer will handle
    # fitting. Only constrain tightly for very tall/narrow or very small regions.
    max_words = 14
    if aspect >= 1.75:
        max_words = 8 if rw < 120 or area < 24000 else 10
    elif aspect >= 1.35:
        max_words = 9 if area < 26000 else 12
    elif area < 18000:
        max_words = 10
    elif area < 32000:
        max_words = 12

    return TranslationConstraint(style="dialogue", max_words=max_words)


def _split_mixed_hollow_and_solid_region(
    region: TextRegion,
    binary: np.ndarray,
) -> list[TextRegion] | None:
    """Split a legacy region that mixes giant hollow white-filled SFX with solid lettering.

    Dense SFX panels (e.g. ``basaki/41``) pack solid black SFX (``ガタ``) right
    beside giant hollow white-filled SFX (``ちゅっぽ`` / ``ちゅぽ``).  When both
    land in one legacy mask region, bounding-box merging collapses them into a
    single giant crop where OCR reads only the crisp solid kana and the erase
    pass smears all the hollow glyphs into blank patches.  Separating hollow
    and solid components onto their own pixel masks lets each layer split and
    OCR independently without cross-contaminating masks.
    """
    if region.cropped is None or region.cropped.size == 0:
        return None
    gray = cv2.cvtColor(region.cropped, cv2.COLOR_BGR2GRAY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels < 3:
        return None

    hollow_mask = np.zeros_like(binary)
    solid_mask = np.zeros_like(binary)
    hollow_area = 0
    solid_area = 0
    for cid in range(1, num_labels):
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 15 or cw < 6 or ch < 6:
            continue
        comp = labels == cid
        is_hollow = False
        if area >= 600:
            white_px = comp & (gray >= 220)
            dark_px = comp & (gray <= 90)
            w_cnt = int(np.count_nonzero(white_px))
            d_cnt = int(np.count_nonzero(dark_px))
            if w_cnt >= 0.48 * area and d_cnt >= 0.14 * area:
                w_dt = cv2.distanceTransform(
                    white_px.astype(np.uint8), cv2.DIST_L2, 5
                )
                d_dt = cv2.distanceTransform(
                    dark_px.astype(np.uint8), cv2.DIST_L2, 5
                )
                wp90 = float(np.percentile(w_dt[white_px], 90))
                dp90 = float(np.percentile(d_dt[dark_px], 90))
                if wp90 >= 3.0 and wp90 >= 1.8 * dp90:
                    is_hollow = True
        if is_hollow:
            hollow_mask[comp] = 255
            hollow_area += area
        else:
            solid_mask[comp] = 255
            solid_area += area

    if hollow_area < 2500 or solid_area < 600:
        return None

    pad = max(2, int(min(region.w, region.h) * 0.02))
    out: list[TextRegion] = []
    for layer_mask in (solid_mask, hollow_mask):
        ys, xs = np.nonzero(layer_mask)
        if xs.size < 24:
            continue
        lx1 = max(0, int(xs.min()) - pad)
        ly1 = max(0, int(ys.min()) - pad)
        lx2 = min(region.w, int(xs.max()) + 1 + pad)
        ly2 = min(region.h, int(ys.max()) + 1 + pad)
        layer_region = TextRegion(
            x=region.x + lx1,
            y=region.y + ly1,
            w=lx2 - lx1,
            h=ly2 - ly1,
            cropped=region.cropped[ly1:ly2, lx1:lx2].copy(),
            mask=layer_mask[ly1:ly2, lx1:lx2].copy(),
        )
        out.extend(_split_region_for_ocr(layer_region, _allow_style_split=False))
    return out if len(out) >= 2 else None


def _split_region_for_ocr(
    region: TextRegion, *, _allow_style_split: bool = True
) -> list[TextRegion]:
    """
    Split a merged region into component-level OCR units.

    This reduces the chance that unrelated nearby text is OCR'd as one long line.
    """
    if region.mask is None or region.mask.shape[:2] != (region.h, region.w):
        return [region]

    if region.mask.max() > 1:
        _, binary = cv2.threshold(region.mask, 127, 255, cv2.THRESH_BINARY)
    else:
        binary = (region.mask > 0).astype(np.uint8) * 255

    if cv2.countNonZero(binary) < 24:
        return [region]

    # Remove tiny speckles without destroying text strokes.
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    if _allow_style_split:
        style_split = _split_mixed_hollow_and_solid_region(region, binary)
        if style_split is not None:
            return style_split

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 10:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 6 or h < 6:
            continue
        boxes.append((x, y, x + w, y + h))

    if len(boxes) < 2:
        return [region]

    region_area = region.w * region.h
    large_mixed_region = region_area >= 120_000 and len(boxes) >= 10

    bright_bubble_region = (
        not large_mixed_region and _context_region_has_bright_bubble(region)
    )
    if bright_bubble_region:
        bubble_text_boxes, remaining_boxes = _split_bright_bubble_text_groups(
            region=region,
            boxes=boxes,
        )
        if len(bubble_text_boxes) >= 2:
            merged_boxes = bubble_text_boxes + _merge_nearby_boxes(
                remaining_boxes,
                gap=max(8, int(min(region.w, region.h) * 0.04)),
            )
            merged_boxes = _refine_oversized_ocr_groups(
                merged_boxes=merged_boxes,
                component_boxes=boxes,
                region_w=region.w,
                region_h=region.h,
            )
        else:
            clustered_boxes = _split_bright_bubble_by_text_clusters(
                region=region,
                boxes=boxes,
            )
            if len(clustered_boxes) >= 2:
                merged_boxes = clustered_boxes
            else:
                # Last resort for touching adjacent balloons whose bright-paper
                # component could not be lobe-split: keep spatially separated
                # dialogue clusters as independent OCR units.  Returning the
                # whole region here concatenates both dialogues into one
                # translation and leaves one balloon empty after inpaint.
                adjacent_boxes = _split_adjacent_dialogue_clusters(
                    region=region,
                    boxes=boxes,
                )
                if len(adjacent_boxes) >= 2:
                    merged_boxes = adjacent_boxes
                else:
                    return [region]
    else:
        merged_boxes = []

    if large_mixed_region:
        # Panel-sized detections often contain several speech bubbles plus SFX.
        # The regular phrase-merging pass can chain those scattered components
        # into one giant OCR unit, which later renders as one enormous paragraph.
        merge_gap = max(8, int(min(region.w, region.h) * 0.025))
    else:
        merge_gap = max(8, int(min(region.w, region.h) * 0.06))

    if not large_mixed_region and region.h > region.w * 2.5:
        # Tall regions often contain multiple vertical text columns in one bubble.
        # Use a more generous merge gap so adjacent columns stay as one OCR unit.
        merge_gap = max(merge_gap, int(max(region.w, region.h) * 0.05))

    if large_mixed_region:
        if _crop_has_neutral_dialogue_surface(region.cropped):
            bubble_text_boxes, remaining_boxes = _split_bright_bubble_text_groups(
                region=region,
                boxes=boxes,
            )
            if len(bubble_text_boxes) < 2:
                # Bright morphology often joins touching balloons into one
                # component.  Fall back to spatial dialogue clusters so each
                # balloon stays its own OCR/render unit.
                adjacent_boxes = _split_adjacent_dialogue_clusters(
                    region=region,
                    boxes=boxes,
                )
                if len(adjacent_boxes) >= 2:
                    leftover: list[tuple[int, int, int, int]] = []
                    for box in boxes:
                        bx1, by1, bx2, by2 = box
                        bcx = (bx1 + bx2) * 0.5
                        bcy = (by1 + by2) * 0.5
                        claimed = False
                        for ax1, ay1, ax2, ay2 in adjacent_boxes:
                            if ax1 - 4 <= bcx <= ax2 + 4 and ay1 - 4 <= bcy <= ay2 + 4:
                                claimed = True
                                break
                        if not claimed:
                            leftover.append(box)
                    bubble_text_boxes = adjacent_boxes
                    remaining_boxes = leftover
            sfx_boxes = _merge_nearby_boxes(remaining_boxes, gap=merge_gap)
            merged_boxes = bubble_text_boxes + sfx_boxes
            merged_boxes = _refine_oversized_ocr_groups(
                merged_boxes=merged_boxes,
                component_boxes=boxes,
                region_w=region.w,
                region_h=region.h,
            )
        else:
            # Free-floating narration on coloured art: keep a tight merge so
            # vertical columns remain separable downstream.
            merge_gap = max(6, int(min(region.w, region.h) * 0.018))
            merged_boxes = _merge_nearby_boxes(boxes, gap=merge_gap)
    elif not bright_bubble_region:
        merged_boxes = _merge_nearby_boxes(boxes, gap=merge_gap)

    if not large_mixed_region and not bright_bubble_region:
        merged_boxes = _merge_aligned_ocr_boxes(
            merged_boxes,
            region_w=region.w,
            region_h=region.h,
        )
        merged_boxes = _merge_same_surface_vertical_ocr_boxes(
            merged_boxes,
            region=region,
        )
        merged_boxes = _merge_same_surface_horizontal_ocr_boxes(
            merged_boxes,
            region=region,
        )
    else:
        # Bubble-aware splits already separated neighbouring balloons.  Running
        # same-surface merges afterward re-glues those balloons whenever they
        # share one connected paper fill (dosei empty-bubble cases).
        merged_boxes = _resplit_merged_adjacent_dialogue_groups(
            merged_boxes=merged_boxes,
            component_boxes=boxes,
            region=region,
        )
    # Free-floating vertical narration (white text on dark art) often lands as
    # one wide OCR group.  Split those into column lanes before rendering so
    # each lane can use a safe mask-anchored box instead of a panel-wide crop.
    merged_boxes = _split_wide_vertical_text_columns(
        merged_boxes,
        component_boxes=boxes,
        region=region,
    )
    merged_boxes = [
        b
        for b in merged_boxes
        if (b[2] - b[0]) >= 12
        and (b[3] - b[1]) >= 12
        and ((b[2] - b[0]) * (b[3] - b[1])) >= 140
    ]

    if len(merged_boxes) < 2:
        return [region]
    if large_mixed_region:
        # Very large (panel/page-sized) regions legitimately contain dozens of
        # separate text units.  A fixed cap of 18 forced destructive chaining
        # merges that collapsed distinct bubbles into one giant OCR unit.
        max_split_count = min(48, max(18, int(region_area // 55_000)))
    else:
        max_split_count = 8
    if len(merged_boxes) > max_split_count:
        # Reduce with the smallest gap that fits the cap.  Starting with a big
        # gap (and only trying bigger ones) chained unrelated text across the
        # whole region into a single box, which then fell back to OCR-ing the
        # entire region at once.
        if large_mixed_region:
            gap_factors = (0.02, 0.03, 0.045, 0.06, 0.08, 0.12)
        else:
            gap_factors = (0.20,)
        chosen: list[tuple[int, int, int, int]] | None = None
        most_granular: list[tuple[int, int, int, int]] | None = None
        for factor in gap_factors:
            candidate = _merge_nearby_boxes(
                merged_boxes,
                gap=max(12, int(min(region.w, region.h) * factor)),
            )
            if most_granular is None and len(candidate) >= 2:
                most_granular = candidate
            if 2 <= len(candidate) <= max_split_count:
                chosen = candidate
                break
        if chosen is not None:
            merged_boxes = chosen
        elif most_granular is not None:
            # No gap fits the cap; keeping the most granular grouping is still
            # far better than OCR-ing the whole region as one unit.
            merged_boxes = most_granular
    if len(merged_boxes) < 2:
        return [region]

    pad = max(2, int(min(region.w, region.h) * 0.03))
    sorted_boxes = _sort_local_manga_order(merged_boxes, region_width=region.w)
    units: list[TextRegion] = []
    for x1, y1, x2, y2 in sorted_boxes:
        ux1 = max(0, x1 - pad)
        uy1 = max(0, y1 - pad)
        ux2 = min(region.w, x2 + pad)
        uy2 = min(region.h, y2 + pad)
        if ux2 <= ux1 or uy2 <= uy1:
            continue

        sub_mask = binary[uy1:uy2, ux1:ux2].copy()
        if cv2.countNonZero(sub_mask) < 18:
            continue
        sub_crop = region.cropped[uy1:uy2, ux1:ux2].copy()
        units.append(
            TextRegion(
                x=region.x + ux1,
                y=region.y + uy1,
                w=ux2 - ux1,
                h=uy2 - uy1,
                cropped=sub_crop,
                mask=sub_mask,
            )
        )

    return units if len(units) >= 2 else [region]


def _split_bright_bubble_text_groups(
    region: TextRegion,
    boxes: list[tuple[int, int, int, int]],
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    """Separate text inside bright speech bubbles from nearby outlined SFX."""
    if not boxes or region.cropped is None or region.cropped.size == 0:
        return [], boxes

    gray = cv2.cvtColor(region.cropped, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return [], boxes

    bright_threshold = int(np.clip(np.percentile(gray, 82), 205, 235))
    _, bright = cv2.threshold(gray, bright_threshold, 255, cv2.THRESH_BINARY)
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=2,
    )
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright,
        connectivity=8,
    )
    region_area = max(1, region.w * region.h)
    candidates: list[tuple[int, int, int, int, int, int]] = []
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        bbox_area = max(1, w * h)
        fill_ratio = area / float(bbox_area)
        edge_touches = int(x <= 1) + int(y <= 1)
        edge_touches += int((x + w) >= region.w - 1)
        edge_touches += int((y + h) >= region.h - 1)

        if area < max(900, int(region_area * 0.004)):
            continue
        if w < 42 or h < 42:
            continue
        # Touching adjacent balloons often fill most of a detector crop.  Keep
        # those oversized paper components so lobe-splitting can separate them;
        # only reject sparse page/panel backgrounds and mid-sized edge scrap.
        if bbox_area > int(region_area * 0.92) and fill_ratio < 0.55:
            continue
        if (
            edge_touches >= 2
            and bbox_area > int(region_area * 0.18)
            and bbox_area <= int(region_area * 0.85)
        ):
            continue
        if fill_ratio < 0.34:
            continue
        candidates.append((x, y, x + w, y + h, area, label))

    if not candidates:
        return [], boxes

    candidates.sort(key=lambda item: item[4], reverse=True)
    used: set[int] = set()
    bubble_groups: list[tuple[int, int, int, int]] = []
    for cx1, cy1, cx2, cy2, area, label in candidates:
        members: list[tuple[int, int, int, int]] = []
        for idx, box in enumerate(boxes):
            if idx in used:
                continue
            bx1, by1, bx2, by2 = box
            bcx = (bx1 + bx2) * 0.5
            bcy = (by1 + by2) * 0.5
            ix1, iy1 = max(cx1, bx1), max(cy1, by1)
            ix2, iy2 = min(cx2, bx2), min(cy2, by2)
            overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            box_area = max(1, (bx2 - bx1) * (by2 - by1))
            center_inside = cx1 - 3 <= bcx <= cx2 + 3 and cy1 - 3 <= bcy <= cy2 + 3
            if center_inside or overlap >= int(box_area * 0.30):
                members.append(box)

        if not members:
            continue
        if len(members) < 2 and area < 6000:
            continue

        component_bbox_area = max(1, (cx2 - cx1) * (cy2 - cy1))
        prefer_lobe_split = component_bbox_area >= int(region_area * 0.55)

        lobe_groups = _split_bright_component_into_text_lobes(
            component_mask=(labels == label).astype(np.uint8) * 255,
            component_box=(cx1, cy1, cx2, cy2),
            members=members,
        )
        if prefer_lobe_split and len(lobe_groups) >= 2:
            for group_members in lobe_groups:
                gx1 = min(item[0] for item in group_members)
                gy1 = min(item[1] for item in group_members)
                gx2 = max(item[2] for item in group_members)
                gy2 = max(item[3] for item in group_members)
                if (gx2 - gx1) < 12 or (gy2 - gy1) < 12:
                    continue
                bubble_groups.append((gx1, gy1, gx2, gy2))
            for idx, box in enumerate(boxes):
                if box in members:
                    used.add(idx)
            continue

        if _should_keep_bright_component_as_one_group(
            component_box=(cx1, cy1, cx2, cy2),
            component_area=area,
            region_w=region.w,
            region_h=region.h,
            members=members,
        ):
            gx1 = min(item[0] for item in members)
            gy1 = min(item[1] for item in members)
            gx2 = max(item[2] for item in members)
            gy2 = max(item[3] for item in members)
            if (gx2 - gx1) >= 12 and (gy2 - gy1) >= 12:
                bubble_groups.append((gx1, gy1, gx2, gy2))
                for idx, box in enumerate(boxes):
                    if box in members:
                        used.add(idx)
                continue

        if len(lobe_groups) >= 2:
            for group_members in lobe_groups:
                gx1 = min(item[0] for item in group_members)
                gy1 = min(item[1] for item in group_members)
                gx2 = max(item[2] for item in group_members)
                gy2 = max(item[3] for item in group_members)
                if (gx2 - gx1) < 12 or (gy2 - gy1) < 12:
                    continue
                bubble_groups.append((gx1, gy1, gx2, gy2))
            for idx, box in enumerate(boxes):
                if box in members:
                    used.add(idx)
            continue

        # Oversized multi-edge paper without separable lobes is usually two
        # touching balloons the morphology pass could not neck-split.  Leave
        # members for the text-cluster fallback instead of collapsing them.
        edge_hits = (
            int(cx1 <= 1)
            + int(cy1 <= 1)
            + int(cx2 >= region.w - 1)
            + int(cy2 >= region.h - 1)
        )
        if prefer_lobe_split and edge_hits >= 2:
            continue

        gx1 = min(item[0] for item in members)
        gy1 = min(item[1] for item in members)
        gx2 = max(item[2] for item in members)
        gy2 = max(item[3] for item in members)
        if (gx2 - gx1) < 12 or (gy2 - gy1) < 12:
            continue

        bubble_groups.append((gx1, gy1, gx2, gy2))
        for idx, box in enumerate(boxes):
            if box in members:
                used.add(idx)

    remaining = [box for idx, box in enumerate(boxes) if idx not in used]
    return bubble_groups, remaining


def _merge_same_surface_vertical_ocr_boxes(
    boxes: list[tuple[int, int, int, int]],
    region: TextRegion,
) -> list[tuple[int, int, int, int]]:
    """Merge vertical OCR columns that sit on one bright bubble/narration surface."""
    if len(boxes) < 2 or region.cropped is None or region.cropped.size == 0:
        return boxes

    gray = cv2.cvtColor(region.cropped, cv2.COLOR_BGR2GRAY)
    bright_threshold = int(np.clip(np.percentile(gray, 82), 205, 235))
    _, bright = cv2.threshold(gray, bright_threshold, 255, cv2.THRESH_BINARY)
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        iterations=2,
    )
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        bright,
        connectivity=8,
    )
    if num_labels <= 1:
        return boxes

    used: set[int] = set()
    merged: list[tuple[int, int, int, int]] = []
    region_area = max(1, region.w * region.h)

    for label in range(1, num_labels):
        cx1 = int(stats[label, cv2.CC_STAT_LEFT])
        cy1 = int(stats[label, cv2.CC_STAT_TOP])
        cw = int(stats[label, cv2.CC_STAT_WIDTH])
        ch = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(900, int(region_area * 0.004)):
            continue
        if cw < 42 or ch < 42:
            continue
        cx2, cy2 = cx1 + cw, cy1 + ch

        member_indices: list[int] = []
        members: list[tuple[int, int, int, int]] = []
        for idx, box in enumerate(boxes):
            if idx in used:
                continue
            bx1, by1, bx2, by2 = box
            bcx = (bx1 + bx2) * 0.5
            bcy = (by1 + by2) * 0.5
            ix1, iy1 = max(cx1, bx1), max(cy1, by1)
            ix2, iy2 = min(cx2, bx2), min(cy2, by2)
            overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            box_area = max(1, (bx2 - bx1) * (by2 - by1))
            center_inside = cx1 - 3 <= bcx <= cx2 + 3 and cy1 - 3 <= bcy <= cy2 + 3
            if center_inside or overlap >= int(box_area * 0.30):
                member_indices.append(idx)
                members.append(box)

        if not _should_keep_bright_component_as_one_group(
            component_box=(cx1, cy1, cx2, cy2),
            component_area=area,
            region_w=region.w,
            region_h=region.h,
            members=members,
        ):
            continue

        gx1 = min(item[0] for item in members)
        gy1 = min(item[1] for item in members)
        gx2 = max(item[2] for item in members)
        gy2 = max(item[3] for item in members)
        if (gx2 - gx1) < 12 or (gy2 - gy1) < 12:
            continue
        merged.append((gx1, gy1, gx2, gy2))
        used.update(member_indices)

    merged.extend(box for idx, box in enumerate(boxes) if idx not in used)
    return merged


def _merge_same_surface_horizontal_ocr_boxes(
    boxes: list[tuple[int, int, int, int]],
    region: TextRegion,
) -> list[tuple[int, int, int, int]]:
    """Merge row-aligned OCR fragments on one balloon surface."""
    if len(boxes) < 3 or region.cropped is None or region.cropped.size == 0:
        return boxes
    # This pass exists to rejoin fragments of a single phrase inside one
    # bubble-scale region.  On panel/page-scale regions its generous gap cap
    # chains distinct neighbouring bubbles into one panel-wide OCR unit, which
    # then renders one translation across several bubbles.
    if region.w * region.h > 400_000:
        return boxes
    if not _crop_has_neutral_dialogue_surface(region.cropped):
        return boxes

    sorted_boxes = sorted(boxes, key=lambda b: (b[1] + b[3]) * 0.5)
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted_boxes:
        cy = (box[1] + box[3]) * 0.5
        h = box[3] - box[1]
        if not rows:
            rows.append([box])
            continue
        row = rows[-1]
        row_cys = [(b[1] + b[3]) * 0.5 for b in row]
        row_h = float(np.median([b[3] - b[1] for b in row] + [h]))
        if abs(cy - float(np.median(row_cys))) <= max(18, min(70, int(row_h * 0.58))):
            row.append(box)
        else:
            rows.append([box])

    used: set[tuple[int, int, int, int]] = set()
    merged: list[tuple[int, int, int, int]] = []
    for row in rows:
        row = sorted(row, key=lambda b: b[0])
        cluster: list[tuple[int, int, int, int]] = []
        for box in row:
            if not cluster:
                cluster = [box]
                continue
            prev = cluster[-1]
            x_gap = max(0, box[0] - prev[2])
            heights = [b[3] - b[1] for b in cluster] + [box[3] - box[1]]
            median_h = float(np.median(heights))
            max_gap_cap = 180 if region.w >= 600 else 140
            max_gap = max(30, min(max_gap_cap, int(median_h * 1.6)))
            if x_gap <= max_gap:
                cluster.append(box)
                continue
            _append_horizontal_ocr_cluster(cluster, merged, used, region)
            cluster = [box]
        _append_horizontal_ocr_cluster(cluster, merged, used, region)

    merged.extend(box for box in boxes if box not in used)
    return merged


def _append_horizontal_ocr_cluster(
    cluster: list[tuple[int, int, int, int]],
    merged: list[tuple[int, int, int, int]],
    used: set[tuple[int, int, int, int]],
    region: TextRegion,
) -> None:
    if len(cluster) < 3:
        return
    x1 = min(b[0] for b in cluster)
    y1 = min(b[1] for b in cluster)
    x2 = max(b[2] for b in cluster)
    y2 = max(b[3] for b in cluster)
    w = x2 - x1
    h = y2 - y1
    if w < max(90, int(region.w * 0.24)):
        return
    if h > max(150, int(region.h * 0.88)):
        return
    center_ys = [(b[1] + b[3]) * 0.5 for b in cluster]
    median_h = float(np.median([b[3] - b[1] for b in cluster]))
    if (max(center_ys) - min(center_ys)) > max(34, median_h * 0.80):
        return
    largest_member = max((b[2] - b[0]) * (b[3] - b[1]) for b in cluster)
    union_area = max(1, w * h)
    if largest_member / float(union_area) > 0.55:
        return
    crop = region.cropped[y1:y2, x1:x2]
    if not _crop_has_neutral_dialogue_surface(crop):
        return
    merged.append((x1, y1, x2, y2))
    used.update(cluster)


def _should_keep_bright_component_as_one_group(
    *,
    component_box: tuple[int, int, int, int],
    component_area: int,
    region_w: int,
    region_h: int,
    members: list[tuple[int, int, int, int]],
) -> bool:
    """Return True when text boxes are columns in one bright text surface."""
    if len(members) < 2:
        return False

    cx1, cy1, cx2, cy2 = component_box
    cw = max(1, cx2 - cx1)
    ch = max(1, cy2 - cy1)
    bbox_area = max(1, cw * ch)
    fill_ratio = component_area / float(bbox_area)
    region_area = max(1, region_w * region_h)
    if fill_ratio < 0.42:
        return False

    # Touching adjacent balloons often share one connected paper component.
    # Never re-merge already-separated dialogue-sized clusters sitting on that
    # shared fill — that is the main source of empty sibling balloons.
    if _members_look_like_separate_dialogue_balloons(
        members,
        region_w=region_w,
        region_h=region_h,
    ):
        return False

    vertical_members = [
        box
        for box in members
        if _looks_like_vertical_text_box(box)
    ]
    if len(vertical_members) < 2:
        return False

    if bbox_area > int(region_area * 0.92) and fill_ratio < 0.74:
        return False
    if bbox_area > int(region_area * 0.92) and ch > cw * 1.65:
        center_ys = [(box[1] + box[3]) * 0.5 for box in vertical_members]
        if center_ys and (max(center_ys) - min(center_ys)) > ch * 0.55:
            return False

    sorted_members = sorted(vertical_members, key=lambda b: (b[0] + b[2]) * 0.5)
    max_allowed_gap = max(34, min(72, int(min(cw, ch) * 0.18)))
    close_pairs = 0
    for left, right in zip(sorted_members, sorted_members[1:]):
        x_gap = max(0, right[0] - left[2])
        y_overlap = max(0, min(left[3], right[3]) - max(left[1], right[1]))
        min_h = max(1, min(left[3] - left[1], right[3] - right[1]))
        if x_gap <= max_allowed_gap and y_overlap >= int(min_h * 0.20):
            close_pairs += 1

    clean_rect_surface = fill_ratio >= 0.74 and bbox_area >= int(region_area * 0.12)
    if clean_rect_surface and len(sorted_members) >= 3 and close_pairs >= 1:
        return True

    if len(sorted_members) >= 3:
        return close_pairs >= max(1, len(sorted_members) - 2)

    if close_pairs == 0:
        return False

    clean_rect_surface = fill_ratio >= 0.62 and bbox_area >= int(region_area * 0.12)
    tall_shared_surface = ch >= max(90, cw * 0.80) and fill_ratio >= 0.50
    return clean_rect_surface or tall_shared_surface


def _members_look_like_separate_dialogue_balloons(
    members: list[tuple[int, int, int, int]],
    *,
    region_w: int,
    region_h: int,
) -> bool:
    """True when member boxes form 2+ spatially separated dialogue clusters."""
    if len(members) < 2:
        return False

    gap = max(8, int(min(region_w, region_h) * 0.045))
    clusters = _merge_nearby_boxes(members, gap=gap)
    major = [
        box
        for box in clusters
        if ((box[2] - box[0]) * (box[3] - box[1]))
        >= max(3500, int(region_w * region_h * 0.028))
        or (box[3] - box[1]) >= max(80, int(region_h * 0.24))
    ]
    if len(major) < 2:
        # Even two already-merged dialogue boxes (post-refine) should stay apart.
        major = [
            box
            for box in members
            if ((box[2] - box[0]) * (box[3] - box[1])) >= 8_000
            and (box[3] - box[1]) >= 90
        ]
    if len(major) < 2:
        return False

    ordered = sorted(major, key=lambda b: ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5))
    for left, right in zip(ordered, ordered[1:]):
        lw = max(1, left[2] - left[0])
        lh = max(1, left[3] - left[1])
        rw = max(1, right[2] - right[0])
        rh = max(1, right[3] - right[1])
        lcx = (left[0] + left[2]) * 0.5
        rcx = (right[0] + right[2]) * 0.5
        lcy = (left[1] + left[3]) * 0.5
        rcy = (right[1] + right[3]) * 0.5
        x_gap = max(0, max(left[0], right[0]) - min(left[2], right[2]))
        y_gap = max(0, max(left[1], right[1]) - min(left[3], right[3]))
        x_overlap = max(0, min(left[2], right[2]) - max(left[0], right[0]))
        y_overlap = max(0, min(left[3], right[3]) - max(left[1], right[1]))

        # Same-bubble vertical columns stay together.
        if (
            max(lw, rw) <= 90
            and y_overlap >= int(min(lh, rh) * 0.55)
            and x_gap <= max(18, int(min(lw, rw) * 0.45))
            and abs(lcy - rcy) <= max(40, int(min(lh, rh) * 0.35))
        ):
            continue

        side_by_side = (
            abs(lcx - rcx) >= max(36, int(region_w * 0.12))
            and x_gap >= 4
            and y_overlap >= int(min(lh, rh) * 0.06)
        )
        stacked = (
            abs(lcy - rcy) >= max(36, int(region_h * 0.12))
            and y_gap >= 6
            and x_overlap >= int(min(lw, rw) * 0.06)
        )
        diagonal = (
            abs(lcx - rcx) >= max(28, int(region_w * 0.09))
            and abs(lcy - rcy) >= max(24, int(region_h * 0.08))
            and (x_gap + y_gap) >= 8
            and x_overlap < int(min(lw, rw) * 0.65)
            and y_overlap < int(min(lh, rh) * 0.65)
        )
        if side_by_side or stacked or diagonal:
            return True
    return False


def _looks_like_vertical_text_box(box: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = box
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    return h >= 28 and (h >= w * 1.18 or (w <= 78 and h >= 70))


def _split_bright_component_into_text_lobes(
    component_mask: np.ndarray,
    component_box: tuple[int, int, int, int],
    members: list[tuple[int, int, int, int]],
) -> list[list[tuple[int, int, int, int]]]:
    """Split touching speech-balloon paper into separate text lobe groups."""
    if component_mask.size == 0 or len(members) < 2:
        return []

    cx1, cy1, cx2, cy2 = component_box
    cw = max(1, cx2 - cx1)
    ch = max(1, cy2 - cy1)
    if cw < 90 and ch < 90:
        return []

    crop = component_mask[cy1:cy2, cx1:cx2].astype(np.uint8)
    comp_area = cv2.countNonZero(crop)
    if comp_area < 1200:
        return []

    # Erosion exposes the neck between adjacent balloons while usually keeping
    # a single balloon as one component. The selected lobes are dilated back
    # before text boxes are assigned to avoid losing edge glyphs.
    k = _odd(max(7, min(35, int(round(min(cw, ch) * 0.13)))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(crop, kernel, iterations=1)
    if cv2.countNonZero(eroded) < max(220, int(comp_area * 0.16)):
        return []

    num_lobes, lobe_labels, stats, _ = cv2.connectedComponentsWithStats(
        eroded,
        connectivity=8,
    )
    lobes: list[tuple[int, int, int, int, int, np.ndarray]] = []
    for label in range(1, num_lobes):
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(180, int(comp_area * 0.055)):
            continue
        if w < 22 or h < 22:
            continue
        lobe = (lobe_labels == label).astype(np.uint8) * 255
        lobe = cv2.dilate(lobe, kernel, iterations=1)
        lobe = cv2.bitwise_and(lobe, crop)
        if cv2.countNonZero(lobe) < max(220, int(comp_area * 0.07)):
            continue
        bbox = _mask_bbox_local(lobe)
        if bbox is None:
            continue
        lx1, ly1, lx2, ly2 = bbox
        lobes.append((lx1, ly1, lx2, ly2, cv2.countNonZero(lobe), lobe))

    if len(lobes) < 2:
        return []

    groups: list[list[tuple[int, int, int, int]]] = [[] for _ in lobes]
    for box in members:
        bx1, by1, bx2, by2 = box
        local_box = (
            max(0, bx1 - cx1),
            max(0, by1 - cy1),
            min(cw, bx2 - cx1),
            min(ch, by2 - cy1),
        )
        if local_box[2] <= local_box[0] or local_box[3] <= local_box[1]:
            continue

        bcx = (local_box[0] + local_box[2]) * 0.5
        bcy = (local_box[1] + local_box[3]) * 0.5
        best_idx = -1
        best_score = -1e9
        box_area = max(1, (local_box[2] - local_box[0]) * (local_box[3] - local_box[1]))
        for idx, (lx1, ly1, lx2, ly2, lobe_area, lobe_mask) in enumerate(lobes):
            crop_mask = lobe_mask[
                local_box[1] : local_box[3],
                local_box[0] : local_box[2],
            ]
            overlap = cv2.countNonZero(crop_mask)
            inside = lx1 - 3 <= bcx <= lx2 + 3 and ly1 - 3 <= bcy <= ly2 + 3
            lcx = (lx1 + lx2) * 0.5
            lcy = (ly1 + ly2) * 0.5
            dist = abs(lcx - bcx) + abs(lcy - bcy)
            score = overlap * 12.0 + (500.0 if inside else 0.0) - dist
            if overlap >= int(box_area * 0.08) and score > best_score:
                best_idx = idx
                best_score = score

        if best_idx >= 0:
            groups[best_idx].append(box)

    groups = [group for group in groups if group]
    if len(groups) < 2:
        return []

    centers: list[tuple[float, float]] = []
    for group in groups:
        gx1 = min(item[0] for item in group)
        gy1 = min(item[1] for item in group)
        gx2 = max(item[2] for item in group)
        gy2 = max(item[3] for item in group)
        centers.append(((gx1 + gx2) * 0.5, (gy1 + gy2) * 0.5))

    separated_pairs = 0
    for i, (ax, ay) in enumerate(centers):
        for bx, by in centers[i + 1 :]:
            if abs(ax - bx) >= max(28, cw * 0.16) or abs(ay - by) >= max(28, ch * 0.16):
                separated_pairs += 1
    if separated_pairs == 0:
        return []

    return groups


def _split_wide_vertical_text_columns(
    merged_boxes: list[tuple[int, int, int, int]],
    component_boxes: list[tuple[int, int, int, int]],
    region: TextRegion,
    _depth: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Split oversized OCR groups into separate vertical glyph columns."""
    if not merged_boxes or not component_boxes:
        return merged_boxes

    refined: list[tuple[int, int, int, int]] = []
    for group in merged_boxes:
        gx1, gy1, gx2, gy2 = group
        gw = gx2 - gx1
        gh = gy2 - gy1
        if gw < 110 or gh < 120 or gw < int(gh * 0.28):
            refined.append(group)
            continue

        members = [
            box
            for box in component_boxes
            if (
                gx1 <= (box[0] + box[2]) * 0.5 <= gx2
                and gy1 <= (box[1] + box[3]) * 0.5 <= gy2
            )
            or (
                max(0, min(gx2, box[2]) - max(gx1, box[0]))
                * max(0, min(gy2, box[3]) - max(gy1, box[1]))
                >= int(max(1, (box[2] - box[0]) * (box[3] - box[1])) * 0.45)
            )
        ]
        if len(members) < 3:
            refined.append(group)
            continue

        crop = region.cropped[gy1:gy2, gx1:gx2]
        # Prefer column split for free-floating narration on non-paper art.
        # Bright speech balloons keep their merged phrase groups even when wide.
        if _crop_has_neutral_dialogue_surface(crop):
            refined.append(group)
            continue

        centers = np.array([(b[0] + b[2]) * 0.5 for b in members], dtype=np.float32)
        widths = np.array([b[2] - b[0] for b in members], dtype=np.float32)
        median_w = float(np.median(widths)) if widths.size else 28.0
        # Histogram valleys between vertical Japanese columns.
        hist_bins = max(14, int(gw // max(8, int(median_w * 0.45))))
        hist, edges = np.histogram(centers, bins=hist_bins, range=(gx1, gx2))
        if hist.size < 3:
            refined.append(group)
            continue

        # Smooth lightly so single-glyph noise does not create fake valleys.
        kernel = np.array([1, 2, 1], dtype=np.float32)
        smooth = np.convolve(hist.astype(np.float32), kernel, mode="same")
        peak_floor = max(1.2, float(np.max(smooth)) * 0.15)
        valley_ceil = max(0.6, float(np.max(smooth)) * 0.10)

        cut_xs: list[float] = []
        in_peak = False
        for i in range(1, smooth.size - 1):
            if smooth[i] >= peak_floor:
                in_peak = True
            if (
                in_peak
                and smooth[i] <= valley_ceil
                and smooth[i] <= smooth[i - 1]
                and smooth[i] <= smooth[i + 1]
            ):
                cut_xs.append(float((edges[i] + edges[i + 1]) * 0.5))
                in_peak = False

        if not cut_xs:
            # Fallback: tight x-center clustering.
            members = sorted(members, key=lambda b: (b[0] + b[2]) * 0.5)
            columns: list[list[tuple[int, int, int, int]]] = []
            for box in members:
                cx = (box[0] + box[2]) * 0.5
                if not columns:
                    columns.append([box])
                    continue
                col = columns[-1]
                col_cx = float(np.median([(b[0] + b[2]) * 0.5 for b in col]))
                if abs(cx - col_cx) <= max(12, min(36, median_w * 0.75)):
                    col.append(box)
                else:
                    columns.append([box])
        else:
            boundaries = [gx1] + cut_xs + [gx2]
            columns = [[] for _ in range(len(boundaries) - 1)]
            for box in members:
                cx = (box[0] + box[2]) * 0.5
                placed = False
                for idx in range(len(boundaries) - 1):
                    if boundaries[idx] <= cx <= boundaries[idx + 1]:
                        columns[idx].append(box)
                        placed = True
                        break
                if not placed:
                    columns[-1].append(box)

        column_boxes: list[tuple[int, int, int, int]] = []
        for col in columns:
            if len(col) < 2:
                continue
            x1 = min(b[0] for b in col)
            y1 = min(b[1] for b in col)
            x2 = max(b[2] for b in col)
            y2 = max(b[3] for b in col)
            cw = x2 - x1
            ch = y2 - y1
            if cw < 8 or ch < max(55, int(gh * 0.22)):
                continue
            if ch < cw * 1.05 and cw > 90:
                continue
            column_boxes.append((x1, y1, x2, y2))

        if len(column_boxes) < 2:
            refined.append(group)
            continue

        column_boxes = sorted(column_boxes, key=lambda b: (b[0] + b[2]) * 0.5)
        gaps_ok = 0
        for left, right in zip(column_boxes, column_boxes[1:]):
            gap = right[0] - left[2]
            if gap >= 3 or abs(
                ((left[0] + left[2]) * 0.5) - ((right[0] + right[2]) * 0.5)
            ) >= max(18, median_w * 0.75):
                gaps_ok += 1
        if gaps_ok == 0:
            refined.append(group)
            continue

        # Overlap-based membership can rebuild a column identical to the
        # source group when one component box spans the whole group.  Such a
        # column is a fixed point: the refinement pass below would recurse on
        # it forever (RecursionError).  Reject splits that do not shrink.
        if any(col == group for col in column_boxes):
            refined.append(group)
            continue

        refined.extend(column_boxes)

    # Second pass: dense free-text blocks can still be wider than one column
    # after the first valley split.  Re-run only on remaining wide non-paper
    # groups so speech balloons are left alone.
    if refined == merged_boxes:
        return refined

    second: list[tuple[int, int, int, int]] = []
    changed = False
    for group in refined:
        gx1, gy1, gx2, gy2 = group
        gw = gx2 - gx1
        gh = gy2 - gy1
        # Depth cap guards against near-fixed-point cycles (A splits into B,
        # B splits back into A) that the exact-match guard above cannot see.
        if gw < 95 or gh < 140 or _depth >= 12:
            second.append(group)
            continue
        crop = region.cropped[gy1:gy2, gx1:gx2]
        if _crop_has_neutral_dialogue_surface(crop):
            second.append(group)
            continue
        sub = _split_wide_vertical_text_columns(
            [group], component_boxes, region, _depth + 1
        )
        if len(sub) >= 2:
            second.extend(sub)
            changed = True
        else:
            second.append(group)
    return second if changed else refined


def _split_adjacent_dialogue_clusters(
    region: TextRegion,
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Split a bright multi-balloon crop into dialogue-sized OCR clusters.

    Used when morphology-based lobe splitting fails on touching balloons.  This
    is intentionally stricter than general nearby-box merging so vertical glyph
    columns inside one balloon stay together.
    """
    if len(boxes) < 4 or region.w < 120 or region.h < 90:
        return []

    # Slightly tighter than the generic bubble-cluster gap so columns in one
    # balloon merge first, while separate balloons remain distinct.
    gap = max(10, int(min(region.w, region.h) * 0.055))
    clusters = _merge_nearby_boxes(boxes, gap=gap)
    clusters = [
        box
        for box in clusters
        if (box[2] - box[0]) >= 20
        and (box[3] - box[1]) >= 24
        and ((box[2] - box[0]) * (box[3] - box[1])) >= 900
    ]
    if len(clusters) < 2:
        return []

    def _area(box: tuple[int, int, int, int]) -> int:
        return max(1, (box[2] - box[0]) * (box[3] - box[1]))

    major = [
        box
        for box in clusters
        if _area(box) >= max(5000, int(region.w * region.h * 0.04))
        or (box[3] - box[1]) >= max(100, int(region.h * 0.30))
    ]
    if len(major) < 2:
        major = sorted(clusters, key=_area, reverse=True)[: min(3, len(clusters))]
    if len(major) < 2:
        return []

    # Confirm at least one pair looks like separate balloons rather than one
    # phrase split into columns.
    separated = False
    ordered = sorted(major, key=lambda b: ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5))
    for left, right in zip(ordered, ordered[1:]):
        lw = max(1, left[2] - left[0])
        lh = max(1, left[3] - left[1])
        rw = max(1, right[2] - right[0])
        rh = max(1, right[3] - right[1])
        lcx = (left[0] + left[2]) * 0.5
        rcx = (right[0] + right[2]) * 0.5
        lcy = (left[1] + left[3]) * 0.5
        rcy = (right[1] + right[3]) * 0.5
        x_gap = max(0, max(left[0], right[0]) - min(left[2], right[2]))
        y_gap = max(0, max(left[1], right[1]) - min(left[3], right[3]))
        x_overlap = max(0, min(left[2], right[2]) - max(left[0], right[0]))
        y_overlap = max(0, min(left[3], right[3]) - max(left[1], right[1]))

        side_by_side = (
            abs(lcx - rcx) >= max(44, int(region.w * 0.15))
            and x_gap >= 10
            and y_overlap >= int(min(lh, rh) * 0.10)
        )
        stacked = (
            abs(lcy - rcy) >= max(44, int(region.h * 0.15))
            and y_gap >= 8
            and x_overlap >= int(min(lw, rw) * 0.10)
        )
        diagonal = (
            abs(lcx - rcx) >= max(36, int(region.w * 0.12))
            and abs(lcy - rcy) >= max(32, int(region.h * 0.10))
            and (x_gap + y_gap) >= 12
            and x_overlap < int(min(lw, rw) * 0.60)
            and y_overlap < int(min(lh, rh) * 0.60)
        )
        # Reject classic same-bubble vertical columns: narrow, heavily
        # y-overlapping strips with a tiny x gap.
        same_bubble_columns = (
            max(lw, rw) <= 90
            and y_overlap >= int(min(lh, rh) * 0.55)
            and x_gap <= max(18, int(min(lw, rw) * 0.45))
            and abs(lcy - rcy) <= max(40, int(min(lh, rh) * 0.35))
        )
        if same_bubble_columns:
            continue
        if side_by_side or stacked or diagonal:
            separated = True
            break

    if not separated:
        return []
    return ordered


def _split_bright_bubble_by_text_clusters(
    region: TextRegion,
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Split side-by-side balloons when text clusters have a clear empty gap."""
    if len(boxes) < 4 or region.w < 110 or region.h < 70:
        return []

    gap = max(14, int(min(region.w, region.h) * 0.085))
    clusters = _merge_nearby_boxes(boxes, gap=gap)
    clusters = [
        box
        for box in clusters
        if (box[2] - box[0]) >= 18
        and (box[3] - box[1]) >= 18
        and ((box[2] - box[0]) * (box[3] - box[1])) >= 300
    ]
    if not (2 <= len(clusters) <= 5):
        return []

    def _cluster_area(box: tuple[int, int, int, int]) -> int:
        return max(1, (box[2] - box[0]) * (box[3] - box[1]))

    def _clusters_are_separate_dialogue(
        a: tuple[int, int, int, int],
        b: tuple[int, int, int, int],
    ) -> bool:
        """Return True for two substantial dialogue blocks in adjacent balloons."""
        aw = max(1, a[2] - a[0])
        ah = max(1, a[3] - a[1])
        bw = max(1, b[2] - b[0])
        bh = max(1, b[3] - b[1])
        if min(_cluster_area(a), _cluster_area(b)) < 3500:
            return False
        if min(ah, bh) < 70:
            return False

        acx = (a[0] + a[2]) * 0.5
        bcx = (b[0] + b[2]) * 0.5
        acy = (a[1] + a[3]) * 0.5
        bcy = (b[1] + b[3]) * 0.5
        x_gap = max(0, max(a[0], b[0]) - min(a[2], b[2]))
        y_gap = max(0, max(a[1], b[1]) - min(a[3], b[3]))
        x_overlap = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        y_overlap = max(0, min(a[3], b[3]) - max(a[1], b[1]))

        # Side-by-side balloons: modest horizontal gap, distinct centers.
        if (
            abs(acx - bcx) >= max(48, int(region.w * 0.16))
            and x_gap >= 12
            and y_overlap >= int(min(ah, bh) * 0.12)
        ):
            return True

        # Stacked balloons: modest vertical gap, distinct centers.
        if (
            abs(acy - bcy) >= max(48, int(region.h * 0.16))
            and y_gap >= 10
            and x_overlap >= int(min(aw, bw) * 0.12)
        ):
            return True

        # Diagonally offset adjacent balloons with little nesting.
        if (
            abs(acx - bcx) >= max(40, int(region.w * 0.14))
            and abs(acy - bcy) >= max(36, int(region.h * 0.12))
            and x_gap + y_gap >= 16
            and x_overlap < int(min(aw, bw) * 0.55)
            and y_overlap < int(min(ah, bh) * 0.55)
        ):
            return True
        return False

    clusters = sorted(clusters, key=lambda b: (b[0] + b[2]) * 0.5)
    clear_gap = False
    for left, right in zip(clusters, clusters[1:]):
        x_gap = right[0] - left[2]
        y_overlap = max(0, min(left[3], right[3]) - max(left[1], right[1]))
        min_h = max(1, min(left[3] - left[1], right[3] - right[1]))
        if x_gap >= max(38, int(region.w * 0.20)) and y_overlap >= int(min_h * 0.20):
            clear_gap = True
            break
        if _clusters_are_separate_dialogue(left, right):
            clear_gap = True
            break

    if not clear_gap:
        clusters_y = sorted(clusters, key=lambda b: (b[1] + b[3]) * 0.5)
        for upper, lower in zip(clusters_y, clusters_y[1:]):
            y_gap = lower[1] - upper[3]
            x_overlap = max(0, min(upper[2], lower[2]) - max(upper[0], lower[0]))
            min_w = max(1, min(upper[2] - upper[0], lower[2] - lower[0]))
            if y_gap >= max(38, int(region.h * 0.20)) and x_overlap >= int(min_w * 0.20):
                clear_gap = True
                break
            if _clusters_are_separate_dialogue(upper, lower):
                clear_gap = True
                break
        if clear_gap:
            clusters = clusters_y

    if not clear_gap:
        return []

    # Prefer dialogue-sized clusters; tiny SFX fragments stay separate only when
    # they are not nested inside a larger dialogue block.
    major = [
        box
        for box in clusters
        if _cluster_area(box) >= max(4500, int(region.w * region.h * 0.035))
        or (box[3] - box[1]) >= max(90, int(region.h * 0.28))
    ]
    if len(major) >= 2:
        return major
    return clusters


def _mask_bbox_local(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) < 20:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _odd(value: int) -> int:
    """Round up to an odd integer for morphology kernels."""
    return value if value % 2 == 1 else value + 1


def _refine_oversized_ocr_groups(
    merged_boxes: list[tuple[int, int, int, int]],
    component_boxes: list[tuple[int, int, int, int]],
    region_w: int,
    region_h: int,
) -> list[tuple[int, int, int, int]]:
    """Split oversized OCR groups that still span several speech bubbles."""
    if not merged_boxes or not component_boxes:
        return merged_boxes

    refined: list[tuple[int, int, int, int]] = []
    region_area = max(1, region_w * region_h)
    for group in merged_boxes:
        gx1, gy1, gx2, gy2 = group
        gw = gx2 - gx1
        gh = gy2 - gy1
        group_area = max(1, gw * gh)

        if (
            group_area < max(55_000, int(region_area * 0.14))
            or gw < 180
            or gh < 140
        ):
            refined.append(group)
            continue

        members: list[tuple[int, int, int, int]] = []
        for box in component_boxes:
            bx1, by1, bx2, by2 = box
            bcx = (bx1 + bx2) * 0.5
            bcy = (by1 + by2) * 0.5
            ix1, iy1 = max(gx1, bx1), max(gy1, by1)
            ix2, iy2 = min(gx2, bx2), min(gy2, by2)
            overlap = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            box_area = max(1, (bx2 - bx1) * (by2 - by1))
            center_inside = gx1 <= bcx <= gx2 and gy1 <= bcy <= gy2
            if center_inside or overlap >= int(box_area * 0.50):
                members.append(box)

        if len(members) < 3:
            refined.append(group)
            continue

        tight_gap = max(6, int(min(region_w, region_h) * 0.015))
        split = _merge_nearby_boxes(members, gap=tight_gap)
        split = [
            b
            for b in split
            if (b[2] - b[0]) >= 12
            and (b[3] - b[1]) >= 12
            and ((b[2] - b[0]) * (b[3] - b[1])) >= 140
        ]

        if 2 <= len(split) <= 10 and _members_look_like_separate_dialogue_balloons(
            split,
            region_w=region_w,
            region_h=region_h,
        ):
            refined.extend(split)
        elif 2 <= len(split) <= 10 and group_area >= max(95_000, int(region_area * 0.22)):
            refined.extend(split)
        else:
            refined.append(group)

    return refined


def _resplit_merged_adjacent_dialogue_groups(
    merged_boxes: list[tuple[int, int, int, int]],
    component_boxes: list[tuple[int, int, int, int]],
    region: TextRegion,
) -> list[tuple[int, int, int, int]]:
    """Undo same-surface merges that collapsed neighbouring balloons."""
    if len(merged_boxes) < 1 or len(component_boxes) < 4:
        return merged_boxes

    out: list[tuple[int, int, int, int]] = []
    changed = False
    for group in merged_boxes:
        gx1, gy1, gx2, gy2 = group
        gw = gx2 - gx1
        gh = gy2 - gy1
        if gw < 150 or gh < 120 or (gw * gh) < 40_000:
            out.append(group)
            continue

        members = [
            box
            for box in component_boxes
            if gx1 - 2 <= ((box[0] + box[2]) * 0.5) <= gx2 + 2
            and gy1 - 2 <= ((box[1] + box[3]) * 0.5) <= gy2 + 2
        ]
        if len(members) < 4:
            out.append(group)
            continue

        # Build a temporary local region so adjacent-cluster heuristics use the
        # group's own scale instead of the full parent panel.
        local = TextRegion(
            x=region.x + gx1,
            y=region.y + gy1,
            w=gw,
            h=gh,
            cropped=region.cropped[gy1:gy2, gx1:gx2],
            mask=None,
        )
        local_members = [
            (bx1 - gx1, by1 - gy1, bx2 - gx1, by2 - gy1)
            for bx1, by1, bx2, by2 in members
        ]
        split = _split_adjacent_dialogue_clusters(local, local_members)
        if len(split) < 2:
            out.append(group)
            continue
        changed = True
        for sx1, sy1, sx2, sy2 in split:
            out.append((sx1 + gx1, sy1 + gy1, sx2 + gx1, sy2 + gy1))

    return out if changed else merged_boxes


def _merge_aligned_ocr_boxes(
    boxes: list[tuple[int, int, int, int]],
    region_w: int,
    region_h: int,
) -> list[tuple[int, int, int, int]]:
    """Merge OCR boxes that are clearly one phrase split across tight columns/rows."""
    if len(boxes) < 2:
        return boxes

    x_gap_limit = max(12, int(region_w * 0.10))
    y_gap_limit = max(10, int(region_h * 0.05))

    def _should_merge(
        a: tuple[int, int, int, int],
        b: tuple[int, int, int, int],
    ) -> bool:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        aw = max(1, ax2 - ax1)
        ah = max(1, ay2 - ay1)
        bw = max(1, bx2 - bx1)
        bh = max(1, by2 - by1)

        x_overlap = max(0, min(ax2, bx2) - max(ax1, bx1))
        y_overlap = max(0, min(ay2, by2) - max(ay1, by1))
        x_gap = max(0, max(ax1, bx1) - min(ax2, bx2))
        y_gap = max(0, max(ay1, by1) - min(ay2, by2))

        x_overlap_ratio = x_overlap / float(max(1, min(aw, bw)))
        y_overlap_ratio = y_overlap / float(max(1, min(ah, bh)))

        same_column = x_overlap_ratio >= 0.65 and y_gap <= y_gap_limit
        side_by_side_columns = (
            y_overlap_ratio >= 0.55
            and x_gap <= min(x_gap_limit, int(max(aw, bw) * 0.30) + 6)
        )
        return same_column or side_by_side_columns

    merged = boxes.copy()
    changed = True
    while changed:
        changed = False
        next_boxes: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i, base in enumerate(merged):
            if used[i]:
                continue
            x1, y1, x2, y2 = base
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if not _should_merge((x1, y1, x2, y2), merged[j]):
                    continue
                ox1, oy1, ox2, oy2 = merged[j]
                x1 = min(x1, ox1)
                y1 = min(y1, oy1)
                x2 = max(x2, ox2)
                y2 = max(y2, oy2)
                used[j] = True
                changed = True
            next_boxes.append((x1, y1, x2, y2))
        merged = next_boxes

    return merged


def _sort_local_manga_order(
    boxes: list[tuple[int, int, int, int]],
    region_width: int,
) -> list[tuple[int, int, int, int]]:
    """Sort local boxes in rough manga order (right-to-left, top-to-bottom)."""
    if not boxes:
        return []

    columns = 3 if region_width >= 180 else 2
    col_w = max(1.0, region_width / float(columns))

    def sort_key(box: tuple[int, int, int, int]) -> tuple[int, int]:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        col = int(cx / col_w)
        col = columns - 1 - col
        return (col, int(cy))

    return sorted(boxes, key=sort_key)


def _infer_unit_style(source_text: str) -> str:
    """Coarse style hint: SFX for short sounds, dialogue for everything else."""
    clean = "".join(source_text.split())
    if not clean:
        return "sfx"

    script_total, kana_count, kanji_count, punct_count = _script_profile(clean)
    char_count = len(clean)
    has_sentence_punct = any(c in clean for c in "。！？?!")
    has_dialogue_comma = any(c in clean for c in "、,")

    if has_sentence_punct or kanji_count > 0 or kana_count >= 2:
        if has_dialogue_comma and kana_count >= 3:
            return "dialogue"
        if has_sentence_punct and kana_count >= 4:
            return "dialogue"
        if _is_elongated_kana_dialogue_like(clean, kana_count=kana_count):
            return "dialogue"
        if _is_effect_like_source(clean, kana_count=kana_count, kanji_count=kanji_count):
            return "sfx"
        return "dialogue"
    if script_total == 0 or char_count <= 2:
        return "sfx"
    return "dialogue"


def _is_elongated_kana_dialogue_like(clean: str, kana_count: int) -> bool:
    """Keep short elongated kana phrases in bubbles from being treated as SFX."""
    if kana_count < 4:
        return False
    if not any(ch in clean for ch in "ー〜～"):
        return False
    kana = "".join(ch for ch in clean if _is_kana_char(ch))
    if re.search(r"([\u3040-\u30ff])\1{1,}", kana):
        return False
    return True


def _is_effect_like_source(clean: str, kana_count: int, kanji_count: int) -> bool:
    """Detect compact kana effects by shape, not by manga-specific word lists."""
    if kanji_count > 0 or kana_count == 0:
        return False

    kana = "".join(ch for ch in clean if _is_kana_char(ch))
    if not kana or len(kana) != kana_count:
        return False

    if kana_count == 1:
        return True

    if kana_count <= 8 and any(ch in clean for ch in "っッぁぃぅぇぉァィゥェォー〜～"):
        return True

    if kana_count <= 8 and re.search(r"([\u3040-\u30ff])\1", kana) is not None:
        return True

    # One short sound said over and over (ニヤニヤ, ドキドキ). Small kana count
    # as large: OCR mixes them up (kaki/15: of two ニヤニヤニヤ rows read as
    # ニャニヤニヤ, one was taken for dialogue and drawn unlike the other).
    return (
        kana_count <= 12
        and re.fullmatch(r"(.{1,3})\1+", kana.translate(_SMALL_TO_LARGE_KANA)) is not None
    )


_SMALL_TO_LARGE_KANA = str.maketrans(
    "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ", "あいうえおつやゆよわアイウエオツヤユヨワ"
)


_SFX_LABEL_RE = re.compile(
    r"^\s*(?:[\[(]\s*(?:sfx|sound\s+effect)\s*[\])]\s*[:：\-–]?"
    r"|(?:sfx|sound\s+effect)\s*[:：\-–])\s*",
    re.IGNORECASE,
)


def _sanitize_translated_text(text: str) -> str:
    """Guard against untranslated CJK leakage before rendering."""
    clean = " ".join(text.replace("\r", " ").replace("\n", " ").split())
    # The model sometimes labels sound effects ("SFX: GOOD"); draw only the word.
    clean = _SFX_LABEL_RE.sub("", clean) or clean
    # First pass: replace common unsupported unicode chars with ASCII equivalents
    clean = _replace_unsupported_chars(clean)
    if not _contains_cjk(clean):
        # Still strip stray CJK punctuation / fullwidth chars even if no CJK text.
        stripped = _strip_cjk_chars(clean)
        return stripped if stripped else clean
    # Strip CJK characters but keep the English/Latin text.
    stripped = _strip_cjk_chars(clean)
    return stripped if stripped else "..."


_PLACEHOLDER_CIRCLES_RE = re.compile(r"[〇○◯]{2,}")


def _replace_unsupported_chars(text: str) -> str:
    """Replace common unicode chars that manga fonts can't render with ASCII equivalents."""
    text = _PLACEHOLDER_CIRCLES_RE.sub("XX", text)
    replacements = {
        # Smart quotes → ASCII
        "\u2018": "'", "\u2019": "'", "\u201A": "'",
        "\u201C": '"', "\u201D": '"', "\u201E": '"',
        # Dashes
        "\u2013": "-", "\u2014": "-", "\u2012": "-",
        # Ellipsis
        "\u2026": "...",
        # Geometric shapes (these cause □ tofu)
        "\u25A0": "", "\u25A1": "", "\u25AA": "", "\u25AB": "",
        "\u25B2": "", "\u25B3": "", "\u25B6": "", "\u25BC": "",
        "\u25CF": "", "\u25CB": "", "\u25FB": "", "\u25FC": "",
        "\u25FD": "", "\u25FE": "",
        # Misc symbols that cause tofu
        "\u2B1C": "", "\u2B1B": "",  # Large squares
        "\u2605": "*", "\u2606": "*",  # Stars
        "\u2022": "-",  # Bullet
        "\u00B7": ".",  # Middle dot
        # Arrows
        "\u2192": "->", "\u2190": "<-", "\u2191": "^", "\u2193": "v",
        # Musical notes
        "\u266A": "~", "\u266B": "~", "\u266C": "~",
        # Hearts/symbols that may not render
        "\u2665": "<3", "\u2764": "<3",
        # Tildes
        "\u301C": "~", "\uFF5E": "~",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def _strip_cjk_chars(text: str) -> str:
    """Remove CJK characters, CJK punctuation, fullwidth forms, and unsupported symbols."""
    out = []
    for ch in text:
        code = ord(ch)
        if (
            0x2500 <= code <= 0x25FF  # Box Drawing + Geometric Shapes (e.g. □, ■, △)
            or 0x2600 <= code <= 0x26FF  # Miscellaneous Symbols
            or 0x2700 <= code <= 0x27BF  # Dingbats
            or 0x3000 <= code <= 0x303F   # CJK symbols and punctuation (「」、。etc)
            or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
            or 0x31F0 <= code <= 0x31FF  # Katakana phonetic extensions
            or 0x3400 <= code <= 0x4DBF  # CJK Extension A
            or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0xF900 <= code <= 0xFAFF  # CJK Compatibility Ideographs
            or 0xFE30 <= code <= 0xFE4F  # CJK Compatibility Forms
            or 0xFF01 <= code <= 0xFF60  # Fullwidth Latin / punctuation
            or 0xFF61 <= code <= 0xFF9F  # Halfwidth Katakana
            or 0xFFE0 <= code <= 0xFFEF  # Fullwidth signs
        ):
            continue
        out.append(ch)
    result = " ".join("".join(out).split()).strip()
    return result


_BALLOON_MOAN_SYMBOLS_RE = re.compile(r"[♡♥〜～]")


def _is_renderable_unit(unit: RenderTextUnit, text: str) -> bool:
    """Render every translated Japanese unit except clear OCR/API noise."""
    if not _is_renderable_translation(text):
        return False

    _, kana_count, kanji_count, _ = _script_profile(unit.source_text)
    if (kana_count + kanji_count) == 0:
        # Confirmed speech balloons occasionally hold pure heart/tilde moans
        # (kaki/83: 〜…♡).  Keep them when the model produced a real English
        # moan instead of bare dots, while still filtering stray panel marks
        # or Latin art lettering outside balloons.
        if (
            unit.bubble is not None
            and unit.bubble.confirmed
            and _BALLOON_MOAN_SYMBOLS_RE.search(unit.source_text) is not None
            and any(ch.isascii() and ch.isalpha() for ch in text)
        ):
            return True
        return False

    # Detection and OCR are the ownership signal.  Do not silently discard
    # short/kana-only text, multi-word SFX, or narration printed on artwork:
    # translating those regions is a core requirement.  Rendering safety is
    # handled by the renderer and failed draws restore the original pixels.
    return True


_SPOKEN_DIALOGUE_WORDS = frozenset({
    "i", "me", "my", "mine", "you", "your", "yours", "we", "us", "our",
    "he", "him", "his", "she", "her", "they", "them", "this", "that",
    "what", "why", "who", "where", "when", "how", "am", "is", "are",
    "was", "were", "have", "has", "do", "does", "did", "not", "no", "yes",
    "mom", "dad", "please", "sorry", "thank", "thanks", "wait", "stop",
    "cum", "cumming", "coming", "gonna", "wanna", "more", "deeper",
    "harder", "faster", "again", "inside", "help", "okay", "fine",
    "really", "amazing", "feels", "good", "bad", "love", "hate",
})

_VOCALIZATION_COLLAPSED = frozenset({
    "a", "ah", "ha", "hah", "mh", "m", "mhm", "mph", "ngh", "nh", "n",
    "o", "oh", "u", "uh", "ugh", "hf", "hm", "huh", "ek", "eh", "kh",
    "gh", "aw", "ow", "hmph", "hmpf", "phew", "whew", "hehe", "heh",
    "haha", "yah", "yeah", "yea", "hey", "oi",
})


def _is_spoken_dialogue_translation(text: str) -> bool:
    """True when an English translation is clearly spoken dialogue, not an SFX."""
    clean = text.strip()
    if not clean:
        return False
    if "?" in clean or "," in clean:
        return True
    if re.search(r"[A-Za-z]'[A-Za-z]", clean) is not None:
        return True
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]+", clean)]
    if not tokens:
        return False
    if any(tok in _SPOKEN_DIALOGUE_WORDS for tok in tokens):
        return True
    # Elongated spoken words like "CUMMIIIIING" / "COMIIIIING"
    for tok in tokens:
        collapsed = re.sub(r"(.)\1+", r"\1", tok)
        if collapsed in {"cuming", "coming", "stop", "wait", "more", "please", "no", "yes"}:
            return True
    return False


def _is_vocalization_translation(text: str) -> bool:
    """True when an English translation is a human moan/breath/vocalization.

    Vocalizations (AH, HAH, MMH..., NGH, OH, UGH, HMPH) are speech inside
    missed/jagged balloons or beside a character's face and should stay
    horizontal upright rather than being rotated 90 degrees as vertical SFX.
    """
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z]+", text)]
    if not tokens:
        return False
    return all(re.sub(r"(.)\1+", r"\1", tok) in _VOCALIZATION_COLLAPSED for tok in tokens)


def _is_compact_sfx_render(text: str) -> bool:
    """Return True when translated SFX is short enough to render as lettering."""
    clean = text.strip()
    if not clean:
        return False

    tokens = re.findall(r"[A-Za-z]+", clean)
    if not tokens:
        return False

    letters = "".join(tokens)
    if len(tokens) > 3 or not (2 <= len(letters) <= 18):
        return False

    has_repeated_letter = re.search(r"([A-Za-z])\1", letters) is not None
    if len(tokens) > 1:
        return True
    return has_repeated_letter or len(letters) <= 5


def _context_region_has_bright_bubble(region: TextRegion) -> bool:
    """Return True when the local context contains a filled bright bubble area."""
    if region.cropped is None or region.cropped.size == 0:
        return False
    if region.w < 24 or region.h < 24:
        return False
    # Free-floating white lettering on coloured art can look "bright" after
    # closing, but it is not a speech balloon.  Require a paper-like surface
    # first so purple/dark narration regions take the column-split path.
    if not _crop_has_neutral_dialogue_surface(region.cropped):
        return False

    gray = cv2.cvtColor(region.cropped, cv2.COLOR_BGR2GRAY)
    if gray.size == 0:
        return False
    threshold = int(np.clip(np.percentile(gray, 82), 205, 235))
    _, bright = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    bright = cv2.morphologyEx(
        bright,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(
        bright,
        connectivity=8,
    )
    hsv = cv2.cvtColor(region.cropped, cv2.COLOR_BGR2HSV)

    context_area = max(1, region.w * region.h)
    # Multi-bubble parents are mostly art; each balloon is a small fraction of
    # the crop.  Once the surface is confirmed paper-like, accept compact
    # bright components instead of requiring panel-scale fill.
    min_area = max(500, int(context_area * (0.035 if context_area >= 120_000 else 0.12)))
    min_bbox = int(context_area * (0.03 if context_area >= 120_000 else 0.10))
    for label in range(1, num_labels):
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = int(stats[label, cv2.CC_STAT_AREA])
        bbox_area = max(1, w * h)
        fill_ratio = area / float(bbox_area)
        if area < min_area:
            continue
        if bbox_area < min_bbox:
            continue
        if w < 36 or h < 36:
            continue
        component_mask = _labels == label
        mean_sat = float(np.mean(hsv[:, :, 1][component_mask]))
        if mean_sat > 55:
            continue
        if fill_ratio >= 0.42:
            return True
    return False


def _is_renderable_translation(text: str) -> bool:
    """
    Return True if translation should be rendered on-page.

    Only reject empty strings and clear refusals.
    """
    cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split()).strip()
    if not cleaned:
        return False
    if _looks_like_refusal_text(cleaned):
        return False
    return True


def _script_profile(text: str) -> tuple[int, int, int, int]:
    """Return (script_total, kana_count, kanji_count, punct_count)."""
    kana_count = 0
    kanji_count = 0
    punct_count = 0
    script_total = 0

    for ch in text:
        code = ord(ch)
        is_kana = 0x3040 <= code <= 0x30FF and ch not in "・ー"
        is_kanji = 0x4E00 <= code <= 0x9FFF
        if is_kana:
            kana_count += 1
            script_total += 1
        elif is_kanji:
            kanji_count += 1
            script_total += 1
        elif ch.isalnum():
            script_total += 1
        elif ch in "…．．。、・,.:;!?！？♡♥❤～〜「」『』（）()[]【】<>＞＜+-*/=＿ー":
            punct_count += 1

    return script_total, kana_count, kanji_count, punct_count


def _is_kana_char(ch: str) -> bool:
    code = ord(ch)
    return 0x3040 <= code <= 0x30FF and ch not in "・ー"


def _merge_overlapping_detected_regions(
    regions: list[TextRegion],
    image: np.ndarray,
    text_mask: np.ndarray,
) -> list[TextRegion]:
    """Merge detected regions that overlap significantly (likely the same bubble)."""
    if len(regions) < 2:
        return regions

    page_area = max(1, int(image.shape[0] * image.shape[1]))

    def _iou(a: TextRegion, b: TextRegion) -> float:
        ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
        bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
        ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / float(max(1, union))

    def _intersection_over_smaller(a: TextRegion, b: TextRegion) -> float:
        ax1, ay1, ax2, ay2 = a.x, a.y, a.x + a.w, a.y + a.h
        bx1, by1, bx2, by2 = b.x, b.y, b.x + b.w, b.y + b.h
        ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        smaller = min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))
        return inter / float(max(1, smaller))

    def _contains_centroid(container: TextRegion, other: TextRegion) -> bool:
        cx = other.x + other.w // 2
        cy = other.y + other.h // 2
        return (
            container.x <= cx < container.x + container.w
            and container.y <= cy < container.y + container.h
        )

    def _is_vertical_column(r: TextRegion) -> bool:
        return r.h > r.w * 2.0 or (r.h > r.w * 1.5 and r.w < 200)

    def _union_area(a: TextRegion, b: TextRegion) -> int:
        x1 = min(a.x, b.x)
        y1 = min(a.y, b.y)
        x2 = max(a.x + a.w, b.x + b.w)
        y2 = max(a.y + a.h, b.y + b.h)
        return max(1, (x2 - x1) * (y2 - y1))

    def _merge_would_be_oversized(a: TextRegion, b: TextRegion, iou: float) -> bool:
        """Reject merges that glue unrelated panel/page chunks together."""
        union = _union_area(a, b)
        # Strong geometric overlap can still produce large unions (one balloon
        # wrapping another).  Weak overlaps must stay bubble-scale.
        if iou >= 0.35 or _intersection_over_smaller(a, b) >= 0.65:
            return union > int(page_area * 0.72)
        return union > int(page_area * 0.38)

    def _are_adjacent_columns(a: TextRegion, b: TextRegion) -> bool:
        # Only join two genuine vertical phrase columns.  Mixing a wide panel
        # detection with a tall column previously created page-sized mega-regions
        # that then absorbed every remaining bubble via centroid containment.
        if not (_is_vertical_column(a) and _is_vertical_column(b)):
            return False
        if max(a.w, b.w) > 280:
            return False
        h_gap = max(0, max(a.x, b.x) - min(a.x + a.w, b.x + b.w))
        max_h_gap = max(12, int(min(a.w, b.w) * 0.50))
        if h_gap > max_h_gap:
            return False
        y_overlap = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
        min_h = min(a.h, b.h)
        if y_overlap < int(min_h * 0.42):
            return False
        acy = a.y + a.h * 0.5
        bcy = b.y + b.h * 0.5
        if abs(acy - bcy) > max(90, min_h * 0.70):
            return False
        if _union_area(a, b) > int(page_area * 0.22):
            return False
        a_crop = image[a.y : a.y + a.h, a.x : a.x + a.w]
        b_crop = image[b.y : b.y + b.h, b.x : b.x + b.w]
        if not (
            _crop_has_neutral_dialogue_surface(a_crop)
            and _crop_has_neutral_dialogue_surface(b_crop)
        ):
            return False
        ux1 = max(0, min(a.x, b.x))
        uy1 = max(0, min(a.y, b.y))
        ux2 = min(image.shape[1], max(a.x + a.w, b.x + b.w))
        uy2 = min(image.shape[0], max(a.y + a.h, b.y + b.h))
        if ux2 <= ux1 or uy2 <= uy1:
            return False
        return _crop_has_neutral_dialogue_surface(image[uy1:uy2, ux1:ux2])

    def _should_merge_pair(a: TextRegion, b: TextRegion) -> bool:
        iou = _iou(a, b)
        if _merge_would_be_oversized(a, b, iou):
            return False
        if iou > 0.20:
            return True
        # Centroid containment needs real coverage of the smaller box.  Tiny
        # IoU (e.g. 0.02-0.05) previously chained distant panel chunks.
        if (
            (_contains_centroid(a, b) or _contains_centroid(b, a))
            and (
                iou >= 0.12
                or _intersection_over_smaller(a, b) >= 0.55
            )
        ):
            return True
        return _are_adjacent_columns(a, b)

    merged = regions.copy()
    changed = True
    while changed:
        changed = False
        next_regions: list[TextRegion] = []
        used = [False] * len(merged)
        for i, a in enumerate(merged):
            if used[i]:
                continue
            used[i] = True
            x1, y1, x2, y2 = a.x, a.y, a.x + a.w, a.y + a.h

            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                b = merged[j]
                if not _should_merge_pair(a, b):
                    continue
                x1, y1 = min(x1, b.x), min(y1, b.y)
                x2, y2 = max(x2, b.x + b.w), max(y2, b.y + b.h)
                used[j] = True
                changed = True

            nx, ny = max(0, x1), max(0, y1)
            nx2 = min(image.shape[1], x2)
            ny2 = min(image.shape[0], y2)
            if nx2 > nx and ny2 > ny:
                next_regions.append(
                    TextRegion(
                        x=nx,
                        y=ny,
                        w=nx2 - nx,
                        h=ny2 - ny,
                        cropped=image[ny:ny2, nx:nx2].copy(),
                        mask=text_mask[ny:ny2, nx:nx2].copy(),
                    )
                )
        merged = next_regions

    return merged


def _merge_same_surface_detected_regions(
    regions: list[TextRegion],
    image: np.ndarray,
    text_mask: np.ndarray,
) -> list[TextRegion]:
    """Merge detector fragments that are one phrase on the same bright surface."""
    if len(regions) < 2 or image is None or image.size == 0:
        return regions

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    paper = ((gray > 200) & (hsv[:, :, 1] < 90)).astype(np.uint8) * 255
    paper = cv2.morphologyEx(
        paper,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)),
        iterations=2,
    )
    paper = cv2.morphologyEx(
        paper,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        paper,
        connectivity=8,
    )
    if num_labels <= 1:
        return regions

    by_label: dict[int, list[int]] = {}
    for idx, region in enumerate(regions):
        cx = int(np.clip(region.x + region.w * 0.5, 0, image.shape[1] - 1))
        cy = int(np.clip(region.y + region.h * 0.5, 0, image.shape[0] - 1))
        label = int(labels[cy, cx])
        if label <= 0:
            label = _dominant_paper_label_for_region(
                labels=labels,
                region=region,
                stats=stats,
            )
        if label <= 0:
            continue
        component_area = int(stats[label, cv2.CC_STAT_AREA])
        if component_area < 2500:
            continue
        by_label.setdefault(label, []).append(idx)

    if not by_label:
        return regions

    clusters: list[list[int]] = []
    consumed: set[int] = set()
    for label, indices in by_label.items():
        if len(indices) < 2:
            continue
        members = [regions[i] for i in indices]
        row_clusters = _cluster_same_surface_row_regions(members, indices)
        for cluster in row_clusters:
            if len(cluster) < 2:
                continue
            if not _detected_region_cluster_should_merge(
                [regions[i] for i in cluster],
                image=image,
            ):
                continue
            clusters.append(cluster)
            consumed.update(cluster)

    if not clusters:
        return regions

    merged_regions: list[TextRegion] = []
    for cluster in clusters:
        x1 = max(0, min(regions[i].x for i in cluster))
        y1 = max(0, min(regions[i].y for i in cluster))
        x2 = min(image.shape[1], max(regions[i].x + regions[i].w for i in cluster))
        y2 = min(image.shape[0], max(regions[i].y + regions[i].h for i in cluster))
        if x2 <= x1 or y2 <= y1:
            continue
        merged_regions.append(
            TextRegion(
                x=x1,
                y=y1,
                w=x2 - x1,
                h=y2 - y1,
                cropped=image[y1:y2, x1:x2].copy(),
                mask=text_mask[y1:y2, x1:x2].copy(),
            )
        )

    for idx, region in enumerate(regions):
        if idx in consumed:
            continue
        merged_regions.append(region)

    return sorted(merged_regions, key=lambda r: (r.y, r.x))


def _dominant_paper_label_for_region(
    *,
    labels: np.ndarray,
    region: TextRegion,
    stats: np.ndarray,
) -> int:
    x1 = max(0, region.x)
    y1 = max(0, region.y)
    x2 = min(labels.shape[1], region.x + region.w)
    y2 = min(labels.shape[0], region.y + region.h)
    if x2 <= x1 or y2 <= y1:
        return 0
    crop = labels[y1:y2, x1:x2]
    values, counts = np.unique(crop[crop > 0], return_counts=True)
    if values.size == 0:
        return 0
    order = np.argsort(counts)[::-1]
    for pos in order:
        label = int(values[pos])
        component_area = int(stats[label, cv2.CC_STAT_AREA])
        if component_area >= 2500:
            return label
    return 0


def _cluster_same_surface_row_regions(
    members: list[TextRegion],
    indices: list[int],
) -> list[list[int]]:
    paired = sorted(
        zip(indices, members),
        key=lambda item: item[1].y + item[1].h * 0.5,
    )
    row_groups: list[list[tuple[int, TextRegion]]] = []
    current_row: list[tuple[int, TextRegion]] = []
    for idx, region in paired:
        cy = region.y + region.h * 0.5
        if not current_row:
            current_row = [(idx, region)]
            continue
        row_cys = [r.y + r.h * 0.5 for _, r in current_row]
        row_heights = [r.h for _, r in current_row] + [region.h]
        median_h = float(np.median(row_heights))
        if abs(cy - float(np.median(row_cys))) <= max(50, min(135, int(median_h * 0.75))):
            current_row.append((idx, region))
            continue
        row_groups.append(current_row)
        current_row = [(idx, region)]
    if current_row:
        row_groups.append(current_row)

    clusters: list[list[int]] = []
    for row in row_groups:
        row = sorted(row, key=lambda item: item[1].x)
        current: list[int] = []
        current_regions: list[TextRegion] = []

        for idx, region in row:
            if not current:
                current = [idx]
                current_regions = [region]
                continue

            prev = current_regions[-1]
            x_gap = max(0, region.x - (prev.x + prev.w))
            heights = [r.h for r in current_regions] + [region.h]
            median_h = float(np.median(heights))
            center_ys = [r.y + r.h * 0.5 for r in current_regions] + [region.y + region.h * 0.5]
            y_spread = max(center_ys) - min(center_ys)
            # Tall detections are normally complete vertical Japanese columns,
            # not fragments of one horizontal phrase.  A large height-based gap
            # chained unrelated columns across panels (and sometimes across the
            # whole page) into one OCR/translation unit.  Only join tall columns
            # when they are close enough to plausibly share one balloon.
            tall_pair = (
                prev.h > prev.w * 1.35
                or region.h > region.w * 1.35
            )
            if tall_pair:
                median_w = float(np.median([r.w for r in current_regions] + [region.w]))
                max_gap = max(18, min(70, int(median_w * 0.65)))
            else:
                max_gap = max(60, min(180, int(median_h * 1.35)))
            max_y_spread = max(45, min(140, int(median_h * 0.85)))
            if x_gap <= max_gap and y_spread <= max_y_spread:
                current.append(idx)
                current_regions.append(region)
                continue

            clusters.append(current)
            current = [idx]
            current_regions = [region]

        if current:
            clusters.append(current)
    return clusters


def _detected_region_cluster_should_merge(
    members: list[TextRegion],
    image: np.ndarray,
) -> bool:
    if len(members) < 3:
        return False
    if max(r.h for r in members) > 260:
        return False
    if max(r.w * r.h for r in members) > 50_000:
        return False
    x1 = max(0, min(r.x for r in members))
    y1 = max(0, min(r.y for r in members))
    x2 = min(image.shape[1], max(r.x + r.w for r in members))
    y2 = min(image.shape[0], max(r.y + r.h for r in members))
    if x2 <= x1 or y2 <= y1:
        return False

    union_w = x2 - x1
    union_h = y2 - y1
    if union_w < 80 or union_h < 35:
        return False
    if union_h > max(260, union_w * 1.15):
        return False

    crop = image[y1:y2, x1:x2]
    if not _crop_has_neutral_dialogue_surface(crop):
        return False

    member_area = sum(max(1, r.w * r.h) for r in members)
    union_area = max(1, union_w * union_h)
    if member_area / float(union_area) > 0.78:
        return False

    center_ys = [r.y + r.h * 0.5 for r in members]
    median_h = float(np.median([r.h for r in members]))
    if (max(center_ys) - min(center_ys)) > max(55, median_h * 0.90):
        return False

    return True


# ---------------------------------------------------------------------------
# Balloon/block units from the layout stage
# ---------------------------------------------------------------------------


def _region_from_group(image: np.ndarray, group: TextGroup) -> TextRegion:
    """TextRegion around a layout group, masked to the group's own glyphs."""
    img_h, img_w = image.shape[:2]
    pad = int(np.clip(round(min(group.w, group.h) * 0.2), 6, 24))
    x1 = max(0, group.x1 - pad)
    y1 = max(0, group.y1 - pad)
    x2 = min(img_w, group.x2 + pad)
    y2 = min(img_h, group.y2 + pad)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    mask[
        group.y1 - y1 : group.y1 - y1 + group.h,
        group.x1 - x1 : group.x1 - x1 + group.w,
    ] = group.text_mask
    return TextRegion(
        x=x1,
        y=y1,
        w=x2 - x1,
        h=y2 - y1,
        cropped=image[y1:y2, x1:x2].copy(),
        mask=mask,
    )


# The detector's mask can miss small marks of a balloon's text (the last dot
# of a vertical "・・・"), which then stay under the English after erasing.
_STRAY_MARK_MAX_SHARE = 0.45  # longest side, as a share of the glyph size
_STRAY_MARK_REACH = 1.5  # glyph sizes from the masked glyphs
_STRAY_MARK_INK_DROP = 80  # how much darker than the paper ink is
_STRAY_MARK_RING_TOLERANCE = 40  # paper next to a mark differs less than this


def _with_stray_marks(
    image: np.ndarray,
    text_mask: np.ndarray,
    region: TextRegion,
    bubble: BubbleMask,
    text: str,
) -> TextRegion:
    """Grow a balloon unit's region over small marks its glyph mask missed.

    A balloon's interior is plain paper, so a small dark blob next to the
    masked glyphs, surrounded by paper, is part of the text: a dot, a dakuten.
    """
    ys, xs = np.nonzero(region.mask)
    chars = sum(1 for ch in text if not ch.isspace())
    if ys.size == 0 or chars == 0:
        return region
    gx1, gy1 = region.x + int(xs.min()), region.y + int(ys.min())
    gx2, gy2 = region.x + int(xs.max()) + 1, region.y + int(ys.max()) + 1
    glyph = ((gx2 - gx1) * (gy2 - gy1) / chars) ** 0.5
    reach = int(round(glyph * _STRAY_MARK_REACH))
    max_side = glyph * _STRAY_MARK_MAX_SHARE

    box = (slice(bubble.y, bubble.y + bubble.h), slice(bubble.x, bubble.x + bubble.w))
    gray = cv2.cvtColor(image[box], cv2.COLOR_BGR2GRAY)
    page_text = text_mask[box] > 0
    # Away from the outline, so no piece of it counts as a mark.
    inside = cv2.erode(bubble.mask, np.ones((7, 7), np.uint8)) > 0
    paper_pixels = gray[inside & ~page_text]
    if paper_pixels.size == 0:
        return region
    paper = float(np.median(paper_pixels))
    ink = ((gray < paper - _STRAY_MARK_INK_DROP) & inside).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    page_h, page_w = image.shape[:2]
    marks: list[tuple[int, int, int, int, int]] = []
    for k in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[k])
        if area < 4 or max(w, h) > max_side:
            continue
        # Dot-shaped: art strokes (hair, speed lines) are thin and long.
        if max(w, h) > 2 * min(w, h) or area < 0.5 * w * h:
            continue
        blob = labels == k
        if page_text[blob].any():
            continue  # already some unit's glyphs
        px, py = bubble.x + x, bubble.y + y
        # In line with the text: in a column's line or in a row's line.
        cx, cy = px + w / 2.0, py + h / 2.0
        in_column = gx1 <= cx <= gx2 and gy1 - reach <= cy <= gy2 + reach
        in_row = gy1 <= cy <= gy2 and gx1 - reach <= cx <= gx2 + reach
        if not (in_column or in_row):
            continue
        # Clean paper all around. A piece of an art stroke (in a balloon over
        # the art) always has more ink or shading right next to it.
        ring = cv2.dilate(blob.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ring &= ~cv2.dilate(blob.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if not ring.any() or np.abs(gray[ring].astype(np.int16) - paper).max() >= _STRAY_MARK_RING_TOLERANCE:
            continue
        marks.append((k, px, py, w, h))
    if not marks:
        return region

    x1 = max(0, min([region.x] + [m[1] - 2 for m in marks]))
    y1 = max(0, min([region.y] + [m[2] - 2 for m in marks]))
    x2 = min(page_w, max([region.x + region.w] + [m[1] + m[3] + 2 for m in marks]))
    y2 = min(page_h, max([region.y + region.h] + [m[2] + m[4] + 2 for m in marks]))
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    mask[region.y - y1 : region.y - y1 + region.h, region.x - x1 : region.x - x1 + region.w] = region.mask
    for k, px, py, w, h in marks:
        blob = labels[py - bubble.y : py - bubble.y + h, px - bubble.x : px - bubble.x + w] == k
        mask[py - y1 : py - y1 + h, px - x1 : px - x1 + w][blob] = 255
    logger.debug("Balloon text at (%d,%d): %d stray mark(s) added to the erase mask.", region.x, region.y, len(marks))
    return TextRegion(x=x1, y=y1, w=x2 - x1, h=y2 - y1, cropped=image[y1:y2, x1:x2].copy(), mask=mask)


# Lettering on the art is often drawn at a slant (a book cover, a sign).
# manga-ocr reads only upright lines and turns a slanted one into plausible
# nonsense: dosei/2's cover tilted 25 degrees reads as an unrelated sentence
# (conf 0.56), and straightened reads correctly (conf 0.99).
_MIN_DESKEW_DEGREES = 6.0
_MAX_DESKEW_DEGREES = 40.0
# Variance ratio of the glyphs' long and short axes below which a block is
# too round for its slant to be measured.
_MIN_DESKEW_ELONGATION = 4.0
# The straightened reading must beat the plain one by this much.
_DESKEW_CONFIDENCE_GAIN = 0.1
# Only lines of text are read straightened for the general rule.  A short
# slanted SFX is rescued only when its plain reading fell below the SFX floor
# and the straightened katakana/effect reading clears it by at least this much.
_MIN_DESKEW_READING_CHARS = 5
_DESKEW_SFX_CONFIDENCE_GAIN = 0.03
_MIN_DESKEW_SFX_CHARS = 2


def _text_block_tilt(mask: np.ndarray) -> float | None:
    """Degrees a text block's long axis leans off the nearest image axis.

    Positive when it leans clockwise of the axis.  None when the block is
    upright, too round to tell, or leans so far that its axis is ambiguous.
    """
    ys, xs = np.nonzero(mask)
    if xs.size < 50:
        return None
    variances, axes = np.linalg.eigh(np.cov(np.stack([xs, ys]).astype(np.float64)))
    if variances[0] <= 0 or variances[1] / variances[0] < _MIN_DESKEW_ELONGATION:
        return None
    axis_x, axis_y = axes[:, 1]
    angle = float(np.degrees(np.arctan2(axis_y, axis_x)))
    tilt = (angle + 45.0) % 90.0 - 45.0
    if not _MIN_DESKEW_DEGREES <= abs(tilt) <= _MAX_DESKEW_DEGREES:
        return None
    return tilt


def _rotate_expanded(
    image: np.ndarray,
    degrees: float,
    border: int,
    border_value: tuple[int, ...] | int | None = None,
) -> np.ndarray:
    """Rotate an image counter-clockwise, growing the canvas to keep every pixel."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    kwargs: dict = {"flags": cv2.INTER_CUBIC, "borderMode": border}
    if border_value is not None:
        kwargs["borderValue"] = border_value
    return cv2.warpAffine(image, matrix, (new_w, new_h), **kwargs)


_MIN_BALLOON_DESKEW_TRIGGER = 0.55
_MIN_BALLOON_DESKEW_CHARS = 3
_BALLOON_DESKEW_ANGLES = (-10.0, 10.0, -20.0, 20.0)


def _balloon_paper_border_color(region: TextRegion) -> tuple[int, int, int]:
    """Median BGR paper colour of a balloon crop for clean rotated borders."""
    if region.mask is not None and region.mask.shape[:2] == region.cropped.shape[:2]:
        bg = region.cropped[region.mask == 0]
        if bg.size >= 12:
            med = np.median(bg.reshape(-1, 3), axis=0)
            return (int(med[0]), int(med[1]), int(med[2]))
    return (255, 255, 255)


def _balloon_deskew_angles(region: TextRegion) -> list[float]:
    """Candidate rotation angles for a failing/slanted confirmed balloon."""
    if region.mask is not None and region.mask.shape[:2] == region.cropped.shape[:2]:
        tilt = _text_block_tilt(region.mask > 0)
        if tilt is not None:
            return [tilt]
    return list(_BALLOON_DESKEW_ANGLES)


def _deskewed_balloon_reading(
    ocr_engine, region: TextRegion, reading: OCRReading
) -> OCRReading:
    """Retry a failing confirmed speech balloon rotated upright.

    Multi-column slanted handwritten balloons (e.g. almarosso/37's
    うへっ…マジヤベェ…) are too square for whole-block PCA tilt detection and
    drop below the balloon OCR confidence floor upright.  Only fires when a
    confirmed balloon is already failing (conf < 0.55).
    """
    base_conf = reading.confidence if reading.confidence is not None else 0.0
    if base_conf >= _MIN_BALLOON_DESKEW_TRIGGER:
        return reading
    border_bgr = _balloon_paper_border_color(region)
    best = reading
    best_conf = base_conf
    best_deg = 0.0
    has_mask = (
        region.mask is not None and region.mask.shape[:2] == region.cropped.shape[:2]
    )
    for deg in _balloon_deskew_angles(region):
        rot_crop = _rotate_expanded(
            region.cropped, deg, cv2.BORDER_CONSTANT, border_bgr
        )
        rot_mask = (
            _rotate_expanded(region.mask, deg, cv2.BORDER_CONSTANT)
            if has_mask
            else None
        )
        cand = ocr_engine.extract_reading(rot_crop, rot_mask)
        if (
            cand.confidence is None
            or len(_reading_core(cand.text)) < _MIN_BALLOON_DESKEW_CHARS
        ):
            continue
        if cand.confidence > best_conf:
            best = cand
            best_conf = cand.confidence
            best_deg = deg
            if (
                best_conf >= 0.62
                and best_conf >= base_conf + _DESKEW_CONFIDENCE_GAIN
            ):
                break
    if (
        best is not reading
        and best_conf >= max(_MIN_BALLOON_OCR_CONFIDENCE, base_conf + _DESKEW_CONFIDENCE_GAIN)
    ):
        logger.debug(
            "  Balloon at (%d,%d) rotated %.0f deg, read: '%s' (conf=%.2f) over '%s' (conf=%.2f).",
            region.x,
            region.y,
            best_deg,
            best.text[:40],
            best_conf,
            reading.text[:40],
            base_conf,
        )
        return best
    return reading


def _run_batched_ocr(
    ocr_engine,
    all_ocr_tasks: list[tuple[int, int, TextRegion]],
    lettering: dict[int, _Lettering],
    group_regions: list[TextRegion],
    groups: list[TextGroup],
) -> list[tuple[int, int, TextRegion, str, float | None, float | None, str | None, bool]]:
    """Run base, chromatic-view and deskewed OCR in batched GPU passes."""
    batch_inputs: list[tuple[np.ndarray, np.ndarray | None]] = []
    task_slices: list[tuple[int, int, int]] = []
    for region_idx, _sub_idx, ocr_region in all_ocr_tasks:
        base_idx = len(batch_inputs)
        batch_inputs.append((ocr_region.cropped, ocr_region.mask))
        refined = lettering.get(region_idx)
        view_start = len(batch_inputs)
        if refined is not None:
            for view in _lettering_ocr_views(ocr_region.cropped, refined.glyph_lab):
                batch_inputs.append((view, ocr_region.mask))
        task_slices.append((base_idx, view_start, len(batch_inputs)))

    all_readings = ocr_engine.extract_readings_batch(batch_inputs)

    chosen: list[tuple[OCRReading, str | None, bool]] = []
    deskew_jobs: list[tuple[int, float, bool, np.ndarray, np.ndarray | None]] = []
    for task_idx, ((region_idx, _sub_idx, ocr_region), (base_idx, view_start, view_end)) in enumerate(
        zip(all_ocr_tasks, task_slices)
    ):
        reading = all_readings[base_idx]
        service_error = reading.error
        views_agree = False
        if view_end > view_start:
            reading, views_agree = _vote_lettering_reading(
                all_readings[view_start:view_end] + [reading]
            )
        chosen.append((reading, service_error, views_agree))

        in_balloon = region_idx < len(group_regions) and groups[region_idx].bubble is not None
        in_confirmed_balloon = (
            in_balloon and groups[region_idx].bubble.confirmed
        )
        if (
            not in_balloon
            and ocr_region.mask is not None
            and ocr_region.mask.shape[:2] == ocr_region.cropped.shape[:2]
        ):
            tilt = _text_block_tilt(ocr_region.mask > 0)
            if tilt is not None:
                deskew_jobs.append(
                    (
                        task_idx,
                        tilt,
                        False,
                        _rotate_expanded(ocr_region.cropped, tilt, cv2.BORDER_REPLICATE),
                        _rotate_expanded(ocr_region.mask, tilt, cv2.BORDER_CONSTANT),
                    )
                )
        elif in_confirmed_balloon:
            base_conf = reading.confidence if reading.confidence is not None else 0.0
            if base_conf < _MIN_BALLOON_DESKEW_TRIGGER:
                border_bgr = _balloon_paper_border_color(ocr_region)
                has_mask = (
                    ocr_region.mask is not None
                    and ocr_region.mask.shape[:2] == ocr_region.cropped.shape[:2]
                )
                for deg in _balloon_deskew_angles(ocr_region):
                    deskew_jobs.append(
                        (
                            task_idx,
                            deg,
                            True,
                            _rotate_expanded(
                                ocr_region.cropped, deg, cv2.BORDER_CONSTANT, border_bgr
                            ),
                            _rotate_expanded(ocr_region.mask, deg, cv2.BORDER_CONSTANT)
                            if has_mask
                            else None,
                        )
                    )

    tilts: list[float | None] = [None] * len(all_ocr_tasks)
    if deskew_jobs:
        deskew_readings = ocr_engine.extract_readings_batch(
            [(crop, mask) for _, _, _, crop, mask in deskew_jobs]
        )
        best_balloon: dict[int, tuple[float, OCRReading]] = {}
        for (task_idx, tilt, is_balloon, _, _), straight in zip(deskew_jobs, deskew_readings):
            reading, service_error, views_agree = chosen[task_idx]
            base_conf = reading.confidence if reading.confidence is not None else 0.0
            if is_balloon:
                if (
                    straight.confidence is not None
                    and len(_reading_core(straight.text)) >= _MIN_BALLOON_DESKEW_CHARS
                    and straight.confidence
                    >= max(_MIN_BALLOON_OCR_CONFIDENCE, base_conf + _DESKEW_CONFIDENCE_GAIN)
                ):
                    prev = best_balloon.get(task_idx)
                    if prev is None or straight.confidence > prev[0]:
                        best_balloon[task_idx] = (straight.confidence, straight)
            elif _should_keep_deskewed_reading(reading, straight, tilt=tilt):
                chosen[task_idx] = (straight, service_error, views_agree)
                tilts[task_idx] = tilt
        for task_idx, (_, straight) in best_balloon.items():
            _, service_error, views_agree = chosen[task_idx]
            chosen[task_idx] = (straight, service_error, views_agree)

    results = []
    for (region_idx, sub_idx, ocr_region), (reading, service_error, views_agree), tilt in zip(
        all_ocr_tasks, chosen, tilts
    ):
        results.append(
            (
                region_idx,
                sub_idx,
                ocr_region,
                reading.text.strip(),
                reading.confidence,
                tilt,
                service_error,
                views_agree,
            )
        )
    return results


def _is_katakana_char(ch: str) -> bool:
    code = ord(ch)
    return 0x30A1 <= code <= 0x30FA


def _should_keep_deskewed_reading(
    reading: OCRReading,
    straight: OCRReading,
    *,
    tilt: float = 0.0,
) -> bool:
    """True when a straightened OCR reading clearly beats the plain one.

    For longer text (>= 5 core chars, e.g. slanted signs/covers), requires a
    +0.10 confidence jump.  For short slanted SFX whose plain reading fell
    below the lettering confidence floor (e.g. dotei2/14's 33-deg スリ… read
    plain as んぃ… at 0.70 and upright as スリ… at 0.74), keep the upright
    reading when it clears the floor with >= 2 core kana that are pure
    katakana or effect-shaped (guarding against random short hiragana guesses
    like この/そう on rotated art).  For already-accepted strongly slanted
    lettering (|tilt| >= 15 deg), also upgrade to a near-certain (>= 0.98)
    uniform-kana straightened reading when it beats the plain one by >= +0.05
    (e.g. kairoudou/30's 34-deg どくん♡ read upright as ジレん♡ at 0.92).
    """
    if straight.confidence is None:
        return False
    base_confidence = reading.confidence if reading.confidence is not None else 0.0
    straight_text = straight.text.strip()
    core = _reading_core(straight_text)
    if (
        len(core) >= _MIN_DESKEW_READING_CHARS
        and straight.confidence >= base_confidence + _DESKEW_CONFIDENCE_GAIN
    ):
        return True
    base_floor = _lettering_floor(reading.text.strip())
    if (
        len(core) >= _MIN_DESKEW_SFX_CHARS
        and base_confidence < base_floor
        and straight.confidence >= _lettering_floor(straight_text)
        and straight.confidence >= base_confidence + _DESKEW_SFX_CONFIDENCE_GAIN
    ):
        clean = "".join(straight_text.split())
        _, kana_count, kanji_count, _ = _script_profile(clean)
        is_pure_katakana = (
            kana_count > 0
            and kanji_count == 0
            and all(_is_katakana_char(ch) for ch in core)
        )
        if is_pure_katakana or _is_effect_like_source(
            clean, kana_count=kana_count, kanji_count=kanji_count
        ):
            return True
    if (
        len(core) >= _MIN_DESKEW_SFX_CHARS
        and abs(tilt) >= 15.0
        and base_confidence >= base_floor
        and straight.confidence >= 0.98
        and straight.confidence >= base_confidence + 0.05
    ):
        clean = "".join(straight_text.split())
        _, kana_count, kanji_count, _ = _script_profile(clean)
        if (
            kana_count > 0
            and kanji_count == 0
            and (
                all(_is_katakana_char(ch) for ch in core)
                or all("\u3040" <= ch <= "\u309f" for ch in core)
            )
        ):
            return True
    return False


def _deskewed_reading(
    ocr_engine, region: TextRegion, reading: OCRReading
) -> tuple[OCRReading, float | None]:
    """Read a slanted text block again straightened; keep the surer reading.

    Returns the reading and, when the straightened one won, the slant.
    """
    if region.mask is None or region.mask.shape[:2] != region.cropped.shape[:2]:
        return reading, None
    tilt = _text_block_tilt(region.mask > 0)
    if tilt is None:
        return reading, None
    straight = ocr_engine.extract_reading(
        _rotate_expanded(region.cropped, tilt, cv2.BORDER_REPLICATE),
        _rotate_expanded(region.mask, tilt, cv2.BORDER_CONSTANT),
    )
    if not _should_keep_deskewed_reading(reading, straight, tilt=tilt):
        logger.debug(
            "  Text at (%d,%d) tilted %.0f deg; straightened reading not surer (conf=%s): '%s'",
            region.x,
            region.y,
            tilt,
            "?" if straight.confidence is None else f"{straight.confidence:.2f}",
            straight.text[:40],
        )
        return reading, None
    logger.debug(
        "  Text at (%d,%d) tilted %.0f deg, read straightened: '%s' (conf=%.2f) over '%s'.",
        region.x,
        region.y,
        tilt,
        straight.text[:40],
        straight.confidence,
        reading.text[:40],
    )
    return straight, tilt


def _ocr_view_of_group_region(
    region: TextRegion,
    text_mask: np.ndarray,
    bubble: BubbleMask | None = None,
) -> TextRegion:
    """Copy of a group region with foreign glyphs and balloon borders painted out for OCR.

    Neighbouring balloons often intrude into a balloon's bounding box; OCR
    would otherwise read their text into this unit.  On bright confirmed
    balloons, jagged/spiky black balloon outlines intruding into the tight text
    bbox (e.g. almarosso/37's くはああんっ♡ reading a top border spike as 人, or
    うへっ…マジヤベェ… surrounded by spikes and pink skin) are also painted to
    paper colour and cleared from the OCR crop mask.
    """
    page_mask = text_mask[region.y : region.y + region.h, region.x : region.x + region.w]
    own = region.mask > 0
    cleaned = region.cropped.copy()
    cleaned_mask = region.mask.copy()
    changed = False

    foreign = (page_mask > 0) & ~own
    if np.any(foreign):
        foreign = cv2.dilate(foreign.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        foreign &= ~cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        background = region.cropped[(page_mask == 0)]
        if background.size > 0:
            paper = np.median(background.reshape(-1, 3), axis=0).astype(np.uint8)
            cleaned[foreign] = paper
            changed = True

    if bubble is not None and bubble.confirmed and bubble.area > 0:
        b_in_r = np.zeros((region.h, region.w), dtype=np.uint8)
        ix1, iy1 = max(region.x, bubble.x), max(region.y, bubble.y)
        ix2, iy2 = min(region.x + region.w, bubble.x + bubble.w), min(
            region.y + region.h, bubble.y + bubble.h
        )
        if ix2 > ix1 and iy2 > iy1:
            b_in_r[
                iy1 - region.y : iy2 - region.y, ix1 - region.x : ix2 - region.x
            ] = bubble.mask[
                iy1 - bubble.y : iy2 - bubble.y, ix1 - bubble.x : ix2 - bubble.x
            ]
        inside = b_in_r > 0
        bg_px = cleaned[inside & (page_mask == 0)]
        if bg_px.size >= 60:
            paper = np.median(bg_px.reshape(-1, 3), axis=0).astype(np.uint8)
            paper_gray = int(
                cv2.cvtColor(paper.reshape(1, 1, 3), cv2.COLOR_BGR2GRAY)[0, 0]
            )
            if paper_gray >= 200 and np.any(~inside):
                inner = cv2.erode(b_in_r, np.ones((5, 5), np.uint8)) > 0
                gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
                dark = gray < 180
                n_cc, lbls = cv2.connectedComponents(
                    dark.astype(np.uint8), connectivity=8
                )
                cleaned[~inside] = paper
                cleaned_mask[~inside] = 0
                for cid in range(1, n_cc):
                    comp = lbls == cid
                    if not np.any(comp & ~inside):
                        continue
                    # Remove dark strokes that sit >= 25% outside the eroded
                    # interior (balloon outline spikes / outside art), while
                    # keeping real glyphs deep inside the balloon intact.
                    if float(np.mean(~inner[comp])) >= 0.25:
                        cleaned[comp] = paper
                        cleaned_mask[comp] = 0
                if not np.any(cleaned_mask):
                    cleaned_mask = region.mask
                changed = True

    if not changed:
        return region
    return TextRegion(
        x=region.x,
        y=region.y,
        w=region.w,
        h=region.h,
        cropped=cleaned,
        mask=cleaned_mask,
    )


def _bubble_context_region(
    image: np.ndarray, text_mask: np.ndarray, bubble: BubbleMask
) -> TextRegion:
    x1, y1 = bubble.x, bubble.y
    x2, y2 = bubble.x + bubble.w, bubble.y + bubble.h
    return TextRegion(
        x=x1,
        y=y1,
        w=x2 - x1,
        h=y2 - y1,
        cropped=image[y1:y2, x1:x2].copy(),
        mask=text_mask[y1:y2, x1:x2].copy(),
    )


# A balloon line that renders under this factor of the readable minimum gets
# one shortening request (one model call per page for all such lines); the
# rewrite is kept only when it renders this much bigger.
_SHORTEN_SIZE_FACTOR = 1.25
_SHORTEN_GAIN = 1.15
_MIN_SHORTEN_WORD = 4


def _balloon_text_size(
    unit: RenderTextUnit, text: str, avoid_mask: np.ndarray | None, page_h: int
) -> int:
    bubble = unit.bubble
    assert bubble is not None
    return bubble_text_size(
        text,
        bubble.x,
        bubble.y,
        bubble.mask,
        page_h,
        max_font_size=_balloon_font_cap(unit, bubble, page_h),
        avoid_mask=avoid_mask,
        text_center=_region_glyph_center(unit.region),
    )


def _shorten_narrow_balloon_lines(
    units: list[RenderTextUnit],
    texts: list[str],
    renderable: list[bool],
    avoid_masks: dict[int, np.ndarray],
    page_h: int,
    cfg: Settings,
) -> list[str]:
    """Shorter wording for balloon lines that fit only near the floor size.

    In a narrow balloon the longest word sets the size ("YOURSELF" in an
    89 px balloon), and the first translation pass ignores width hints.  A
    focused follow-up asks for words a few letters shorter.
    """
    floor = bubble_min_font_size(page_h)
    candidates: list[tuple[int, int, int, int]] = []
    for idx, (unit, text, ok) in enumerate(zip(units, texts, renderable)):
        if not ok or unit.bubble is None or unit.style_hint == "sfx":
            continue
        words = re.findall(r"[A-Za-z']+", text)
        longest = max((len(w) for w in words), default=0)
        if not words:
            continue
        size = _balloon_text_size(unit, text, avoid_masks.get(idx), page_h)
        if size >= floor * _SHORTEN_SIZE_FACTOR:
            continue
        limit = max(_MIN_SHORTEN_WORD, longest - 2)
        total = 0
        if size <= floor:
            # Fits at no size or only at/below the readable floor: let the
            # balloon's width set the word and total-letter budgets so the
            # prompt names every too-long word and asks for fewer words too.
            per_line, total = bubble_letter_budget(
                unit.bubble.mask, page_h, avoid_masks.get(idx)
            )
            if per_line >= 2:
                target_line = (
                    per_line if size == 0 else max(_MIN_SHORTEN_WORD, per_line - 1)
                )
                limit = min(longest - 1, target_line)
            total = max(1, total if size == 0 else int(total * 0.85))
        elif longest <= _MIN_SHORTEN_WORD:
            continue
        if limit < 2:
            continue
        candidates.append((idx, size, limit, total))
    if not candidates:
        return texts

    rewrites = shorten_for_narrow_balloons(
        [
            (units[idx].source_text, texts[idx], limit, total)
            for idx, _, limit, total in candidates
        ],
        model=cfg.active_translation_model,
    )
    result = list(texts)
    for (idx, size, limit, _total), rewrite in zip(candidates, rewrites):
        rewrite = _sanitize_translated_text(text=rewrite) if rewrite else ""
        new_size = (
            _balloon_text_size(units[idx], rewrite, avoid_masks.get(idx), page_h)
            if rewrite
            else 0
        )
        keep = (
            new_size > 0
            and new_size >= max(size * _SHORTEN_GAIN, size + 2)
            and not _cuts_a_word_short(texts[idx], rewrite)
        )
        logger.debug(
            "  Narrow balloon line (size %d, max %d letters): '%s' -> '%s' (size %d)%s",
            size,
            limit,
            texts[idx][:50],
            rewrite[:50],
            new_size,
            "" if keep else ", kept the original",
        )
        if keep:
            result[idx] = rewrite
    return result


def _cuts_a_word_short(original: str, rewrite: str) -> bool:
    """True when ``rewrite`` trails off mid-word ("VAGINA..." as "VAG...")."""
    original_words = set(re.findall(r"[A-Z']+", original.upper()))
    for cut in re.findall(r"([A-Z']{2,})(?:\.\.\.|…)", rewrite.upper()):
        if cut not in original_words and any(
            word.startswith(cut) and word != cut for word in original_words
        ):
            return True
    return False


def _expand_balloon_erase_region(
    image: np.ndarray, unit: RenderTextUnit, units: list[RenderTextUnit]
) -> TextRegion:
    """Return an erase-only region including unmasked isolated marks inside a confirmed balloon.

    ``comic-text-detector`` occasionally misses long vertical elongation bars
    (``basaki/74`` / ``basaki/44`` ``は――っ``) or trailing hearts in a second
    lobe (``urakan/6`` ``パパーっ♡``).  Because art lines crossing see-through
    balloons touch the balloon border, only dark ink components strictly inside
    the eroded balloon interior (never touching its border or another unit) are
    added to the erase mask.  ``unit.region`` itself is left untouched so font
    sizing is unaffected.
    """
    r = unit.region
    bubble = unit.bubble
    if (
        bubble is None
        or not bubble.confirmed
        or r.mask is None
        or r.mask.shape[:2] != (r.h, r.w)
        or bubble.mask.shape[:2] != (bubble.h, bubble.w)
    ):
        return r
    eroded = cv2.erode(bubble.mask, _ellipse(9))
    eroded_area = int(np.count_nonzero(eroded))
    if eroded_area < 100:
        return r

    img_h, img_w = image.shape[:2]
    bx, by, bw, bh = bubble.x, bubble.y, bubble.w, bubble.h
    if bx < 0 or by < 0 or bx + bw > img_w or by + bh > img_h:
        return r

    own_in_b = np.zeros((bh, bw), dtype=np.uint8)
    ox1, oy1 = max(bx, r.x), max(by, r.y)
    ox2, oy2 = min(bx + bw, r.x + r.w), min(by + bh, r.y + r.h)
    if ox2 > ox1 and oy2 > oy1:
        own_in_b[oy1 - by : oy2 - by, ox1 - bx : ox2 - bx] = (
            r.mask[oy1 - r.y : oy2 - r.y, ox1 - r.x : ox2 - r.x] > 0
        ).astype(np.uint8) * 255
    own_ys, own_xs = np.nonzero(own_in_b > 0)
    if own_xs.size == 0:
        return r
    own_x1, own_x2 = int(own_xs.min()), int(own_xs.max())

    other_in_b = np.zeros((bh, bw), dtype=np.uint8)
    for other in units:
        if other is unit:
            continue
        or_ = other.region
        ix1, iy1 = max(bx, or_.x), max(by, or_.y)
        ix2, iy2 = min(bx + bw, or_.x + or_.w), min(by + bh, or_.y + or_.h)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        if or_.mask is not None and or_.mask.shape[:2] == (or_.h, or_.w):
            sub = (or_.mask[iy1 - or_.y : iy2 - or_.y, ix1 - or_.x : ix2 - or_.x] > 0).astype(
                np.uint8
            )
            other_in_b[iy1 - by : iy2 - by, ix1 - bx : ix2 - bx] |= sub * 255
        else:
            other_in_b[iy1 - by : iy2 - by, ix1 - bx : ix2 - bx] = 255
    if cv2.countNonZero(other_in_b) > 0:
        other_in_b = cv2.dilate(other_in_b, _ellipse(9))

    crop = image[by : by + bh, bx : bx + bw]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    own_dil = cv2.dilate(own_in_b, _ellipse(7)) > 0
    bg_mask = (eroded > 0) & (~own_dil) & (other_in_b == 0)
    bg_vals = gray[bg_mask]
    if bg_vals.size < 40:
        return r
    p10, p50, p90 = (float(v) for v in np.percentile(bg_vals, [10, 50, 90]))
    bright_paper_share = float(np.mean(bg_vals >= 225))
    is_pure_white_paper = (
        len(bubble.parts) < 2
        and p50 >= 235.0
        and p90 >= 245.0
        and bright_paper_share >= 0.65
    )
    is_uniform_paper = (
        len(bubble.parts) < 2 and p50 >= 205.0 and (p90 - p10) <= 30.0
    ) or is_pure_white_paper

    if is_uniform_paper:
        dark = (eroded > 0) & (gray <= p50 - 30.0)
    else:
        loc_med = cv2.medianBlur(gray, 15)
        dark = (
            (eroded > 0)
            & ((loc_med.astype(np.int16) - gray.astype(np.int16)) >= 20)
            & (gray <= 165)
        )
    if not np.any(dark):
        return r

    eroded_border = (eroded > 0) & (cv2.erode(eroded, np.ones((3, 3), np.uint8)) == 0)
    stroke_dist = (
        cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 5)
        if (not is_uniform_paper or is_pure_white_paper)
        else None
    )
    has_white_halo: np.ndarray | None = None
    if is_pure_white_paper:
        sat = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
        has_white_halo = (cv2.dilate(gray, _ellipse(9)) >= 225) & (
            cv2.erode(sat, _ellipse(9)) <= 18
        )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark.astype(np.uint8), connectivity=8
    )
    extra = np.zeros((bh, bw), dtype=np.uint8)
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 10 or area > int(0.30 * eroded_area):
            continue
        comp = labels == cid
        if not np.any(comp & ~own_dil):
            continue
        if np.any(comp & (other_in_b > 0)):
            continue
        if np.any(comp & eroded_border):
            # Thick jet-black brush lettering inside a pure white shout balloon
            # (e.g. tabisaki/39's ひゃあああっ) can graze the balloon border
            # where the flood fill wrapped around the strokes.  Include such a
            # component only when it is genuinely jet-black thick brush ink
            # framed by white paper/halo, never thin art lines or grey fills.
            if not is_pure_white_paper or has_white_halo is None or stroke_dist is None:
                continue
            if float(np.median(gray[comp])) > 55.0:
                continue
            if float(stroke_dist[comp].max()) < 4.5:
                continue
            rim = (
                cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ) & ~comp
            if not np.any(rim) or float(np.mean(has_white_halo[rim])) < 0.72:
                continue
        if not is_uniform_paper:
            cx1 = int(stats[cid, cv2.CC_STAT_LEFT])
            cx2 = cx1 + int(stats[cid, cv2.CC_STAT_WIDTH]) - 1
            if cx2 < own_x1 - 10 or cx1 > own_x2 + 10:
                continue
            assert stroke_dist is not None
            if float(stroke_dist[comp].max()) > 3.5:
                continue
        extra[comp] = 255

    if cv2.countNonZero(extra) == 0:
        return r
    extra_dil = cv2.dilate(extra, _ellipse(5))
    ey_s, ex_s = np.nonzero(extra_dil > 0)
    sx1, sy1 = bx + int(ex_s.min()), by + int(ey_s.min())
    sx2, sy2 = bx + int(ex_s.max()) + 1, by + int(ey_s.max()) + 1
    nx1 = max(0, min(r.x, sx1 - 2))
    ny1 = max(0, min(r.y, sy1 - 2))
    nx2 = min(img_w, max(r.x + r.w, sx2 + 2))
    ny2 = min(img_h, max(r.y + r.h, sy2 + 2))
    nw, nh = nx2 - nx1, ny2 - ny1
    merged = np.zeros((nh, nw), dtype=np.uint8)
    merged[r.y - ny1 : r.y - ny1 + r.h, r.x - nx1 : r.x - nx1 + r.w] = r.mask
    ex_x1, ex_y1 = max(nx1, bx), max(ny1, by)
    ex_x2, ex_y2 = min(nx2, bx + bw), min(ny2, by + bh)
    if ex_x2 > ex_x1 and ex_y2 > ex_y1:
        merged[ex_y1 - ny1 : ex_y2 - ny1, ex_x1 - nx1 : ex_x2 - nx1] = np.maximum(
            merged[ex_y1 - ny1 : ex_y2 - ny1, ex_x1 - nx1 : ex_x2 - nx1],
            extra_dil[ex_y1 - by : ex_y2 - by, ex_x1 - bx : ex_x2 - bx],
        )
    return TextRegion(
        x=nx1,
        y=ny1,
        w=nw,
        h=nh,
        cropped=image[ny1:ny2, nx1:nx2].copy(),
        mask=merged,
    )


def _balloon_protruding_brush_window(
    image: np.ndarray, unit: RenderTextUnit, units: list[RenderTextUnit]
) -> tuple[int, int, np.ndarray] | None:
    """Return a LaMa window for white-haloed thick brush strokes protruding from a white shout balloon.

    Oversized brush screams inside a confirmed white balloon (e.g.
    ``tabisaki/39``'s ``ひゃあああっ``) can poke across the balloon's edge onto
    coloured background art with a crisp white sticker halo.  Because
    ``inpaint_text_region`` clips to ``bubble.mask``, those protruding strokes
    stay behind unless rebuilt with LaMa.  Only jet-black thick brush strokes
    (``stroke_dist.max() >= 4.5``) wrapped in a bright white halo and chained
    directly to the balloon's own text are included, so ordinary art lines and
    character hair touching a balloon are never touched.
    """
    r = unit.region
    bubble = unit.bubble
    if (
        bubble is None
        or not bubble.confirmed
        or len(bubble.parts) >= 2
        or r.mask is None
        or r.mask.shape[:2] != (r.h, r.w)
        or bubble.mask.shape[:2] != (bubble.h, bubble.w)
    ):
        return None
    eroded = cv2.erode(bubble.mask, _ellipse(9))
    bubble_area = int(np.count_nonzero(bubble.mask))
    if int(np.count_nonzero(eroded)) < 100 or bubble_area < 200:
        return None

    img_h, img_w = image.shape[:2]
    bx, by, bw, bh = bubble.x, bubble.y, bubble.w, bubble.h
    if bx < 0 or by < 0 or bx + bw > img_w or by + bh > img_h:
        return None

    bcrop = image[by : by + bh, bx : bx + bw]
    bgray = cv2.cvtColor(bcrop, cv2.COLOR_BGR2GRAY)
    own_in_b = np.zeros((bh, bw), dtype=np.uint8)
    ox1, oy1 = max(bx, r.x), max(by, r.y)
    ox2, oy2 = min(bx + bw, r.x + r.w), min(by + bh, r.y + r.h)
    if ox2 <= ox1 or oy2 <= oy1:
        return None
    own_in_b[oy1 - by : oy2 - by, ox1 - bx : ox2 - bx] = (
        r.mask[oy1 - r.y : oy2 - r.y, ox1 - r.x : ox2 - r.x] > 0
    ).astype(np.uint8) * 255
    own_dark = (own_in_b > 0) & (bgray <= 85)
    if int(np.count_nonzero(own_dark)) < 80:
        return None
    own_dist = cv2.distanceTransform(own_dark.astype(np.uint8), cv2.DIST_L2, 5)
    if float(own_dist.max()) < 4.5:
        return None

    own_dil = cv2.dilate(own_in_b, _ellipse(7)) > 0
    bg_vals = bgray[(eroded > 0) & (~own_dil)]
    if bg_vals.size < 40:
        return None
    p50, p90 = (float(v) for v in np.percentile(bg_vals, [50, 90]))
    if p50 < 235.0 or p90 < 245.0 or float(np.mean(bg_vals >= 225)) < 0.65:
        return None

    pad = min(140, max(60, int(round(0.45 * min(bw, bh)))))
    wx1, wy1 = max(0, bx - pad), max(0, by - pad)
    wx2, wy2 = min(img_w, bx + bw + pad), min(img_h, by + bh + pad)
    win = image[wy1:wy2, wx1:wx2]
    wgray = cv2.cvtColor(win, cv2.COLOR_BGR2GRAY)
    wsat = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)[:, :, 1]
    wh, ww = wgray.shape

    b_in_w = np.zeros((wh, ww), dtype=np.uint8)
    b_in_w[by - wy1 : by - wy1 + bh, bx - wx1 : bx - wx1 + bw] = (
        bubble.mask > 0
    ).astype(np.uint8) * 255
    b_near = cv2.dilate(b_in_w, _ellipse(9)) > 0

    own_w = np.zeros((wh, ww), dtype=bool)
    rx1, ry1 = max(wx1, r.x), max(wy1, r.y)
    rx2, ry2 = min(wx2, r.x + r.w), min(wy2, r.y + r.h)
    if rx2 > rx1 and ry2 > ry1:
        own_w[ry1 - wy1 : ry2 - wy1, rx1 - wx1 : rx2 - wx1] = (
            r.mask[ry1 - r.y : ry2 - r.y, rx1 - r.x : rx2 - r.x] > 0
        )

    other_w = np.zeros((wh, ww), dtype=bool)
    for other in units:
        if other is unit or other.region.mask is None:
            continue
        or_ = other.region
        ix1, iy1 = max(wx1, or_.x), max(wy1, or_.y)
        ix2, iy2 = min(wx2, or_.x + or_.w), min(wy2, or_.y + or_.h)
        if ix2 > ix1 and iy2 > iy1 and or_.mask.shape[:2] == (or_.h, or_.w):
            other_w[iy1 - wy1 : iy2 - wy1, ix1 - wx1 : ix2 - wx1] |= (
                or_.mask[iy1 - or_.y : iy2 - or_.y, ix1 - or_.x : ix2 - or_.x] > 0
            )
    if np.any(other_w):
        other_w = cv2.dilate(other_w.astype(np.uint8), _ellipse(9)) > 0

    dark = wgray <= 85
    white_halo = (wgray >= 225) & (wsat <= 18)
    has_white_halo = (cv2.dilate(wgray, _ellipse(9)) >= 225) & (
        cv2.erode(wsat, _ellipse(9)) <= 18
    )
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        dark.astype(np.uint8), connectivity=8
    )
    cand = np.zeros((wh, ww), dtype=np.uint8)
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 40 or area > int(0.35 * bubble_area):
            continue
        comp = labels == cid
        if np.any(comp & other_w):
            continue
        in_b_px = int(np.count_nonzero(comp & b_near))
        if in_b_px < 120 and in_b_px < int(0.25 * area):
            continue
        dmax = float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max())
        if dmax < 4.5:
            continue
        rim = (cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~comp
        if not np.any(rim) or float(np.mean(has_white_halo[rim])) < 0.78:
            continue
        cand[comp] = 1

    if not np.any(cand):
        return None
    gap = int(np.clip(round(0.25 * min(bw, bh)), 24, 65))
    bridged = cv2.dilate(cand, _ellipse(2 * gap + 1))
    _, lb = cv2.connectedComponents(bridged, connectivity=8)
    seed = cv2.dilate(own_w.astype(np.uint8), _ellipse(9)) > 0
    seed_ids = [int(i) for i in np.unique(lb[seed]) if i > 0]
    if not seed_ids:
        return None
    chained = np.isin(lb, seed_ids) & (cand > 0)
    protruding = chained & ~(b_in_w > 0)
    if int(np.count_nonzero(protruding)) < 40:
        return None
    # Include the protruding strokes and their thin white sticker halo outside
    # the balloon mask, plus a small overlap into the balloon border so LaMa
    # blends the edge cleanly.
    prot_u8 = protruding.astype(np.uint8) * 255
    halo_out = white_halo & ~(b_in_w > 0) & (cv2.dilate(prot_u8, _ellipse(15)) > 0)
    erase = (protruding | halo_out | (chained & (cv2.dilate(prot_u8, _ellipse(9)) > 0)))
    erase &= ~other_w
    mask = cv2.dilate(erase.astype(np.uint8) * 255, _ellipse(9))
    mask[other_w] = 0
    if cv2.countNonZero(mask) == 0:
        return None
    return wx1, wy1, mask


def _bubble_clip_for_region(
    bubble: BubbleMask | None, region: TextRegion, image: np.ndarray | None = None
) -> np.ndarray | None:
    """Balloon interior (slightly grown) projected into ``region`` coordinates."""
    if bubble is None:
        return None
    # Not grown: the outline lies outside the flood-filled interior, so the
    # halo clean-up can never eat into balloon outlines or panel borders.
    grown = bubble.mask
    clip = np.zeros((region.h, region.w), dtype=np.uint8)
    x1 = max(region.x, bubble.x)
    y1 = max(region.y, bubble.y)
    x2 = min(region.x + region.w, bubble.x + bubble.w)
    y2 = min(region.y + region.h, bubble.y + bubble.h)
    if x2 > x1 and y2 > y1:
        clip[y1 - region.y : y2 - region.y, x1 - region.x : x2 - region.x] = grown[
            y1 - bubble.y : y2 - bubble.y, x1 - bubble.x : x2 - bubble.x
        ]
    # Glyphs (plus their antialiasing) are always erasable, even where the
    # balloon estimate falls short of them.
    if region.mask is not None:
        clip[cv2.dilate(region.mask, np.ones((3, 3), np.uint8)) > 0] = 255
    if image is not None:
        clip[_balloon_outline_ink(image, bubble, region) > 0] = 0
    return clip


def _clip_per_balloon_part(
    bubble: BubbleMask | None, region: TextRegion, clip: np.ndarray | None
) -> list[np.ndarray | None]:
    """``clip`` split by the nearest piece of a balloon cut in two.

    A line of the art can cut a see-through balloon into pieces on different
    surfaces (futari/37: a white sleeve over pink skin). One paper colour for
    both left pale blotches, so each piece's glyphs are erased on their own.
    """
    if bubble is None or clip is None or len(bubble.parts) < 2:
        return [clip]
    distances = []
    for part in bubble.parts:
        local = np.zeros((region.h, region.w), dtype=np.uint8)
        x1, y1 = max(region.x, bubble.x), max(region.y, bubble.y)
        x2 = min(region.x + region.w, bubble.x + bubble.w)
        y2 = min(region.y + region.h, bubble.y + bubble.h)
        if x2 > x1 and y2 > y1:
            local[y1 - region.y : y2 - region.y, x1 - region.x : x2 - region.x] = part[
                y1 - bubble.y : y2 - bubble.y, x1 - bubble.x : x2 - bubble.x
            ]
        if not np.any(local):
            continue
        distances.append(cv2.distanceTransform((local == 0).astype(np.uint8), cv2.DIST_L2, 3))
    if len(distances) < 2:
        return [clip]
    nearest = np.argmin(np.stack(distances), axis=0)
    clips = [np.where(nearest == k, clip, 0).astype(np.uint8) for k in range(len(distances))]
    return [c for c in clips if np.any(c)]


# How far (px) inside and outside the balloon interior's edge the outline is
# looked for, and how much of the edge one outline stroke must line.
_OUTLINE_BAND_PX = 3
_MIN_OUTLINE_SHARE = 0.25


def _balloon_outline_ink(
    image: np.ndarray, bubble: BubbleMask, region: TextRegion
) -> np.ndarray:
    """Balloon outline ink, in ``region`` coordinates.

    The balloon interior can take in part of the outline (the glyph footprint
    added to it is closed with a box, and fills leak into thin outlines), and
    the erase halo grown around the glyphs then cuts the outline and lets the
    art behind it into the balloon.  Ink outside the detector's glyph mask
    belongs to the outline when it joins one stroke lining a large share of
    the interior's edge.  Glyph pixels are left out, so a glyph touching the
    outline is still erased.  See-through balloons (an inset ellipse over the
    art) have no such stroke, so nothing is kept there.
    """
    page_h, page_w = image.shape[:2]
    out = np.zeros((region.h, region.w), dtype=np.uint8)
    pad = _OUTLINE_BAND_PX + 1
    bx1, by1 = max(0, bubble.x - pad), max(0, bubble.y - pad)
    bx2 = min(page_w, bubble.x + bubble.w + pad)
    by2 = min(page_h, bubble.y + bubble.h + pad)
    interior = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    interior[
        bubble.y - by1 : bubble.y - by1 + bubble.h, bubble.x - bx1 : bubble.x - bx1 + bubble.w
    ] = bubble.mask
    interior = (interior > 0).astype(np.uint8)
    gray = cv2.cvtColor(image[by1:by2, bx1:bx2], cv2.COLOR_BGR2GRAY)
    paper = gray[interior > 0]
    if paper.size == 0:
        return out
    ink = gray < float(np.percentile(paper, 90)) * 0.75

    band = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * _OUTLINE_BAND_PX + 1, 2 * _OUTLINE_BAND_PX + 1)
    )
    ring_out = (cv2.dilate(interior, band) > 0) & (interior == 0)
    glyphs = np.zeros_like(interior)
    gx1, gy1 = max(region.x, bx1), max(region.y, by1)
    gx2, gy2 = min(region.x + region.w, bx2), min(region.y + region.h, by2)
    if region.mask is not None and gx2 > gx1 and gy2 > gy1:
        glyphs[gy1 - by1 : gy2 - by1, gx1 - bx1 : gx2 - bx1] = region.mask[
            gy1 - region.y : gy2 - region.y, gx1 - region.x : gx2 - region.x
        ]
    glyphs = cv2.dilate(glyphs, np.ones((3, 3), np.uint8)) > 0
    candidates = (ink & ~glyphs).astype(np.uint8)
    count, labels = cv2.connectedComponents(candidates, connectivity=8)
    if count <= 1:
        return out
    contours, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(len(c) for c in contours)
    ring_counts = np.bincount(labels[ring_out], minlength=count)
    # A ring of _OUTLINE_BAND_PX pixels lines each perimeter pixel.
    outline_ids = np.flatnonzero(
        ring_counts >= _MIN_OUTLINE_SHARE * _OUTLINE_BAND_PX * perimeter
    )
    outline_ids = outline_ids[outline_ids > 0]
    if outline_ids.size == 0:
        return out
    keep = np.isin(labels, outline_ids)

    x1, y1 = max(region.x, bx1), max(region.y, by1)
    x2 = min(region.x + region.w, bx2)
    y2 = min(region.y + region.h, by2)
    if x2 > x1 and y2 > y1:
        out[y1 - region.y : y2 - region.y, x1 - region.x : x2 - region.x] = (
            keep[y1 - by1 : y2 - by1, x1 - bx1 : x2 - bx1].astype(np.uint8) * 255
        )
    return out


def _bubble_avoid_masks(
    units: list[RenderTextUnit],
    renderable: list[bool],
    page_shape: tuple[int, int],
) -> dict[int, np.ndarray]:
    """Per balloon unit, pixels it must not draw on.

    Balloon estimates (convex hulls of translucent balloons) can overlap a
    neighbour; the overlap and any other unit's source text area are kept
    free so translations never collide.
    """
    page_h, page_w = page_shape
    occupancy = np.zeros((page_h, page_w), dtype=np.uint16)
    others_text = np.zeros((page_h, page_w), dtype=np.uint8)
    for unit, ok in zip(units, renderable):
        if not ok:
            continue
        if unit.bubble is not None:
            b = unit.bubble
            occupancy[b.y : b.y + b.h, b.x : b.x + b.w] += (b.mask > 0).astype(np.uint16)

    avoid: dict[int, np.ndarray] = {}
    for idx, (unit, ok) in enumerate(zip(units, renderable)):
        if not ok or unit.bubble is None:
            continue
        b = unit.bubble
        shared = occupancy[b.y : b.y + b.h, b.x : b.x + b.w] > 1
        others_text[:] = 0
        for jdx, (other, ok2) in enumerate(zip(units, renderable)):
            if jdx == idx or not ok2 or other.region.mask is None:
                continue
            r = other.region
            if r.x >= b.x + b.w or r.x + r.w <= b.x or r.y >= b.y + b.h or r.y + r.h <= b.y:
                continue
            others_text[r.y : r.y + r.h, r.x : r.x + r.w] |= (r.mask > 0).astype(np.uint8)
        local_text = others_text[b.y : b.y + b.h, b.x : b.x + b.w]
        if np.any(local_text):
            local_text = cv2.dilate(local_text, np.ones((9, 9), np.uint8))
        mask = (shared | (local_text > 0)).astype(np.uint8) * 255
        if np.any(mask):
            avoid[idx] = mask
    return avoid


def _region_glyph_center(region: TextRegion) -> tuple[int, int] | None:
    """Page position of the centre of a region's glyph pixels."""
    mask = region.mask
    if mask is None:
        return None
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return (
        region.x + int(round((xs.min() + xs.max()) / 2.0)),
        region.y + int(round((ys.min() + ys.max()) / 2.0)),
    )


def _source_glyph_font_size(unit: RenderTextUnit) -> int:
    """Upper bound for the English size from the source glyph size.

    English lettering looks right at roughly the size of the Japanese glyphs
    it replaces; short exclamations would otherwise balloon to huge sizes.
    """
    mask = unit.region.mask
    chars = sum(1 for ch in unit.source_text if not ch.isspace())
    if mask is None or chars <= 0:
        return 40
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return 40
    area = float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
    glyph = (area / chars) ** 0.5
    return int(np.clip(round(glyph * 0.95), 14, 72))


# A balloon's own size can raise the glyph-size cap: short lines in big
# balloons would otherwise stay as small as the Japanese glyphs they replace.
_BALLOON_FONT_SHARE = 0.24  # of the balloon's height (width counts 1.5x)
_BALLOON_FONT_MAX_FACTOR = 2.6  # of the readable minimum for the page


def _balloon_font_cap(unit: RenderTextUnit, bubble: BubbleMask, page_h: int) -> int:
    """Largest English size for a balloon unit.

    The source glyph size alone keeps "MMH..." tiny in a big balloon; the
    balloon's size lets it grow, up to a ceiling so a short exclamation still
    looks like dialogue, not a title.
    """
    glyph_cap = _source_glyph_font_size(unit)
    room = int(_BALLOON_FONT_SHARE * min(bubble.h, 1.5 * bubble.w))
    ceiling = int(bubble_min_font_size(page_h) * _BALLOON_FONT_MAX_FACTOR)
    return max(glyph_cap, min(room, ceiling))


def _is_short_katakana_lettering(text: str) -> bool:
    """Short pure-katakana lettering drawn straight on art is a sound effect.

    Two-to-four character katakana SFX without small kana, prolongation marks,
    or repeats (e.g. ビキ, スリ, ギシ, ゴク, ニヤ) would otherwise be tagged as
    dialogue, skipping refined lettering erasure and vertical SFX rendering.
    """
    clean = "".join(text.split())
    if not clean or any(c in clean for c in "。！？?!、,"):
        return False
    core = _reading_core(clean)
    if not 2 <= len(core) <= 4:
        return False
    return all(_is_katakana_char(ch) for ch in core)


def _is_short_colored_lettering(text: str, region: TextRegion) -> bool:
    """Short, chromatic lettering drawn straight on the art is a sound effect.

    Dialogue and narration are lettered in black or white; OCR often misreads
    stylised SFX into plausible words, so the text alone cannot tell them apart.
    """
    chars = sum(1 for ch in text if not ch.isspace())
    if chars == 0 or chars > 6:
        return False
    _, kana_count, kanji_count, _ = _script_profile(text)
    if kanji_count > 0 or kana_count == 0:
        # Sound effects are kana; kanji means words (titles, names, signs).
        return False
    color = detect_text_color(region_image=region.cropped, region_mask=region.mask)
    if color is None:
        return False
    hsv = cv2.cvtColor(np.uint8([[color[::-1]]]), cv2.COLOR_BGR2HSV)[0, 0]
    return int(hsv[1]) >= 50 and int(hsv[2]) >= 60


def _bubble_translation_constraint(bubble: BubbleMask, page_h: int) -> TranslationConstraint:
    """Character budget for what fits a balloon at a comfortable size."""
    comfortable = bubble_min_font_size(page_h) * 1.15
    char_w = comfortable * 0.68
    line_pitch = comfortable * 1.25
    usable = bubble.area * 0.6
    max_chars = int(np.clip(usable / (char_w * line_pitch), 10, 120))
    max_words = max(3, int(max_chars / 5.5) + 1)
    return TranslationConstraint(style="dialogue", max_words=max_words)


@dataclass
class _Lettering:
    """Balloon-less lettering whose detector mask was tightened to its strokes."""

    erase_mask: np.ndarray  # region-local uint8 0/255: glyphs plus outline halo
    glyph_mask: np.ndarray  # region-local uint8 0/255: glyph strokes only
    glyph_lab: np.ndarray  # Lab centre of the glyph colour


def _ellipse(size: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


# Lab chroma below which lettering counts as black/white/gray.
_LETTERING_MIN_CHROMA = 25.0


def _refine_lettering_region(region: TextRegion) -> _Lettering | None:
    """Tighten a sloppy detector mask on free lettering to the real glyphs.

    The text detector's mask for SFX drawn on art is often a blob that is
    offset from the strokes and covers skin, hands or nearby lettering.  OCR,
    colour detection and inpainting all inherit that blob.  The mask pixels
    are clustered by colour; clusters that also dominate the surrounding ring
    are background, and the innermost remaining cluster is the glyph colour
    (outlines and halos sit at the edge of the mask, the fill inside).

    Returns ``None`` unless the glyphs are coloured (not black/white), the
    glyph colour is clearly separable and every other non-background colour
    hugs the glyphs as their outline, so multi-coloured or ambiguous regions
    keep their original mask.
    """
    crop, mask = region.cropped, region.mask
    if crop is None or mask is None or mask.shape[:2] != crop.shape[:2]:
        return None
    mask = (mask > 0).astype(np.uint8) * 255
    inside = mask > 0
    n = int(np.count_nonzero(inside))
    if n < 200:
        return None
    ring = (cv2.dilate(mask, _ellipse(15)) > 0) & ~(cv2.dilate(mask, _ellipse(7)) > 0)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab).astype(np.float32)
    ring_px = lab[ring]
    if len(ring_px) < 50:
        return None

    cv2.setRNGSeed(7)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(
        lab[inside], 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.ravel()
    depth = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 3)[inside]
    clusters = []
    for c in range(3):
        sel = labels == c
        share = float(sel.mean())
        bg_likeness = float((np.linalg.norm(ring_px - centres[c], axis=1) < 15).mean())
        inner = float(np.median(depth[sel])) if sel.any() else 0.0
        clusters.append((c, share, bg_likeness, inner))
    foreground = [cl for cl in clusters if cl[2] < 0.10 and cl[1] >= 0.08]
    if not foreground:
        return None
    glyph_c = max(foreground, key=lambda cl: cl[3])[0]
    # Only coloured lettering: black/white text keeps the detector mask that
    # the legacy box renderer's balloon heuristics are tuned on.
    chroma = float(np.hypot(centres[glyph_c][1] - 128.0, centres[glyph_c][2] - 128.0))
    if chroma < _LETTERING_MIN_CHROMA:
        return None
    separation = min(
        float(np.linalg.norm(centres[glyph_c] - centres[o])) for o in range(3) if o != glyph_c
    )
    if separation < 20:
        return None

    dist = np.stack([np.linalg.norm(lab - centres[c], axis=2) for c in range(3)], axis=2)
    near = cv2.dilate(mask, _ellipse(7)) > 0
    glyph = near & (np.argmin(dist, axis=2) == glyph_c) & (dist[:, :, glyph_c] < 25)
    glyph = cv2.morphologyEx(
        glyph.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    )
    glyph_px = int(np.count_nonzero(glyph))
    if glyph_px < max(60, int(0.10 * n)):
        return None

    # Other foreground colours must be the glyphs' outline/halo; a second
    # lettering colour elsewhere in the region means we would drop text.
    halo_zone = cv2.dilate(glyph, _ellipse(19)) > 0
    for c, share, bg_likeness, _ in clusters:
        if c == glyph_c or bg_likeness >= 0.10 or share < 0.08:
            continue
        sel = np.zeros_like(inside)
        sel[inside] = labels == c
        if np.count_nonzero(sel & ~halo_zone) > 0.3 * np.count_nonzero(sel):
            return None

    # Erase the strokes plus a halo scaled to the stroke width (the white or
    # dark outline lettering usually carries), never beyond the detector mask.
    stroke_dt = cv2.distanceTransform(glyph, cv2.DIST_L2, 3)[glyph > 0]
    stroke = 2.0 * float(np.percentile(stroke_dt, 90))
    radius = int(np.clip(round(stroke), 4, 9))
    erase = cv2.dilate(glyph, _ellipse(2 * radius + 1)) & cv2.dilate(mask, _ellipse(7))
    return _Lettering(erase_mask=erase, glyph_mask=glyph, glyph_lab=centres[glyph_c].copy())


def _with_mask(region: TextRegion, mask: np.ndarray) -> TextRegion:
    return TextRegion(
        x=region.x, y=region.y, w=region.w, h=region.h, cropped=region.cropped, mask=mask
    )


def _slice_parent_mask(parent: TextRegion, sub: TextRegion, mask: np.ndarray) -> np.ndarray:
    """Cut a parent-local mask down to a sub-region's box."""
    x0, y0 = sub.x - parent.x, sub.y - parent.y
    out = np.zeros((sub.h, sub.w), dtype=np.uint8)
    part = mask[max(0, y0) : y0 + sub.h, max(0, x0) : x0 + sub.w]
    oy, ox = max(0, -y0), max(0, -x0)
    out[oy : oy + part.shape[0], ox : ox + part.shape[1]] = part
    return out


def _lettering_ocr_views(crop: np.ndarray, glyph_lab: np.ndarray) -> list[np.ndarray]:
    """Clutter-free OCR inputs for lettering of a known colour.

    1. The real glyph pixels with their outline, everything else white.
    2. A synthetic dark-on-white rendering of the glyph colour.
    Every glyph-coloured stroke in the crop is kept, not only this unit's,
    because the detector mask often covers just part of an SFX.
    """
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2Lab).astype(np.float32)
    dist = np.linalg.norm(lab - glyph_lab, axis=2)
    strokes = cv2.morphologyEx(
        (dist < 25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)
    )
    natural = crop.copy()
    natural[cv2.dilate(strokes, _ellipse(9)) == 0] = 255
    ink = np.clip((32.0 - dist) / 18.0, 0.0, 1.0)
    synthetic = cv2.cvtColor((255 * (1.0 - ink)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return [natural, synthetic]


_OCR_PUNCT_RE = re.compile(r"[\s…．.。、・,:;!?！？♡♥❤～〜ー\-]+")


# Mean token probability below which manga-ocr's reading of lettering outside
# balloons is treated as a guess. Measured on almarosso/26+37, takemama/3 and
# dotei2/20: misread SFX and logos scored 0.12-0.58, correct reads 0.67+.
# A punctuation-only reading counts as a cut-off lettering piece when its box
# is at least this tall and wide (fraction of page height): dots are smaller.
_MIN_PUNCT_FRAGMENT_RATIO = 0.02
# Lettering this short beside such a piece is likely part of the same SFX.
_MAX_SFX_PIECE_CHARS = 3
# Multi-char dialogue blocks at least this long must not lose OCR confidence or
# gain zero characters when a punctuation-only fragment tries to merge into them.
_MIN_DIALOGUE_PUNCT_PROTECT_CHARS = 6
# A one-character SFX fragment that cannot be merged takes along short SFX
# lettering up to this many glyph sizes away (art can sit between the pieces),
# with glyphs at most this many times bigger or smaller and ink this close
# (Lab distance, OpenCV 8-bit scale).
_MAX_SFX_PARTNER_GAP = 4.0
_MAX_SFX_PARTNER_SIZE_RATIO = 1.6
_MAX_SFX_PARTNER_INK_DIFF = 25.0
# A merged lettering reading under this must read the same with the art
# whited out (_merge_reading_holds).
_MIN_SURE_MERGE_CONFIDENCE = 0.8
_MIN_AGREED_LETTERING_OCR_CONFIDENCE = 0.6
_MIN_LETTERING_OCR_CONFIDENCE = 0.67
# Long non-balloon readings (> 16 chars) allow hard kanji to pull the mean
# down slightly, but anything below 0.60 is still a hallucination on stylised
# brush calligraphy (karamitsuku/164: 18-char misread at 0.52).
_MIN_LONG_LETTERING_OCR_CONFIDENCE = 0.60
# Single-view (or disagreeing) readings of SFX-length lettering on the art
# need this much: wrong SFX reads reached 0.71, correct ones without agreeing
# views 0.72+ (see _lettering_floor).
_MIN_SFX_OCR_CONFIDENCE = 0.72
# Handwritten B&W panting SFX and vertical art contour lines can misread
# strokes as digits plus kana or a single kanji (e.g. almarosso/30's ハヘッ ->
# １１ヘッ at conf=0.81 -> "ELEVEN-HEH", urakan/19's spine lines -> １月 at
# conf=0.85 -> "JANUARY").  Short non-balloon readings mixing digits with kana
# (<= 6 chars) or kanji (<= 3 chars) need near-certain confidence.
_MIN_DIGIT_KANA_SFX_OCR_CONFIDENCE = 0.92
_DIGIT_KANA_SFX_RE = re.compile(
    r"^(?=.*[0-9０-９])(?=.*[ぁ-んァ-ヶー])[0-9０-９ぁ-んァ-ヶー]+$"
)
_SHORT_DIGIT_KANJI_LETTERING_RE = re.compile(
    r"^(?=.*[0-9０-９])(?=.*[\u4e00-\u9fff])[0-9０-９ぁ-んァ-ヶー\u4e00-\u9fff]+$"
)
_MAX_SHORT_DIGIT_KANJI_CHARS = 3
_MAX_SFX_READING_CHARS = 4
# Inside balloons dialogue reads at 0.77+ on the test pages; a short reading
# below this is lettering on the art that a balloon estimate took in
# (hige/7: プルル read as "それではなく、" at 0.44).
_MIN_BALLOON_OCR_CONFIDENCE = 0.5
# Longer readings are real lines (narration, captions), where a few hard
# kanji can pull the mean down without the line being wrong.
_MAX_UNSURE_LETTERING_CHARS = 16


def _reading_core(text: str) -> str:
    """The characters of an OCR reading without punctuation and marks."""
    return _OCR_PUNCT_RE.sub("", text)


def _box_gap(a: TextRegion, b: TextRegion) -> int:
    """Edge-to-edge distance between two boxes (0 when they touch or overlap)."""
    dx = max(b.x - (a.x + a.w), a.x - (b.x + b.w), 0)
    dy = max(b.y - (a.y + a.h), a.y - (b.y + b.h), 0)
    return max(dx, dy)


def _box_intersection_area(a: TextRegion, b: TextRegion) -> int:
    """Overlap area in pixels between two region bounding boxes."""
    ix = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    iy = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
    return ix * iy if ix > 0 and iy > 0 else 0


def _union_overlaps_other(
    fragment: RenderTextUnit,
    neighbour: RenderTextUnit,
    units: list[RenderTextUnit],
) -> bool:
    """True when merging `fragment` and `neighbour` newly intrudes onto a third unit.

    An axis-aligned union across a neighbouring column (e.g. a trailing `...`
    joining an adjacent dialogue block) pulls that third unit's glyphs into
    `union.cropped`, duplicating its lines and garbling OCR.
    """
    ux1 = min(fragment.region.x, neighbour.region.x)
    uy1 = min(fragment.region.y, neighbour.region.y)
    ux2 = max(
        fragment.region.x + fragment.region.w,
        neighbour.region.x + neighbour.region.w,
    )
    uy2 = max(
        fragment.region.y + fragment.region.h,
        neighbour.region.y + neighbour.region.h,
    )
    for other in units:
        if other is fragment or other is neighbour:
            continue
        if not _reading_core(other.source_text):
            continue
        ox1, oy1 = other.region.x, other.region.y
        ox2, oy2 = ox1 + other.region.w, oy1 + other.region.h
        ix = min(ux2, ox2) - max(ux1, ox1)
        iy = min(uy2, oy2) - max(uy1, oy1)
        if ix <= 0 or iy <= 0:
            continue
        ov_union = ix * iy
        ov_existing = max(
            _box_intersection_area(neighbour.region, other.region),
            _box_intersection_area(fragment.region, other.region),
        )
        other_area = max(1, other.region.w * other.region.h)
        if ov_union - ov_existing >= 0.05 * other_area:
            return True
    return False


def _union_region(image: np.ndarray, members: list[TextRegion]) -> TextRegion:
    """One region covering several regions, with their masks combined."""
    x1 = min(r.x for r in members)
    y1 = min(r.y for r in members)
    x2 = max(r.x + r.w for r in members)
    y2 = max(r.y + r.h for r in members)
    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    for r in members:
        local = mask[r.y - y1 : r.y - y1 + r.h, r.x - x1 : r.x - x1 + r.w]
        if r.mask is not None and r.mask.shape[:2] == (r.h, r.w):
            np.maximum(local, np.where(r.mask > 0, 255, 0).astype(np.uint8), out=local)
        else:
            local[:] = 255
    return TextRegion(
        x=x1, y=y1, w=x2 - x1, h=y2 - y1, cropped=image[y1:y2, x1:x2].copy(), mask=mask
    )


def _merge_lettering_fragments(
    units: list[RenderTextUnit],
    regions: list[TextRegion],
    image: np.ndarray,
    ocr_engine,
    inpaint_region_indices: set[int],
    unsure_sibling_regions: dict[int, list[TextRegion]] | None = None,
) -> tuple[list[RenderTextUnit], int]:
    """Join one-character lettering readings to the lettering next to them.

    The detector often cuts big SFX or a logo into pieces, and a piece read
    as one character ("ズ" of "ズニュッ", "会" of "タケママ委員会") gets
    translated alone, which half-erases the lettering.  Each such fragment
    outside balloons is merged with its nearest neighbour outside balloons
    and the union is read again.  The merge is kept when the new reading is
    confident and longer; otherwise the fragment is left untouched, and so is
    a lone one-character SFX.  Merged units get their own parent region
    (appended to `regions`).

    A glyph-sized piece read as punctuation only is a fragment too: the
    "シッ" of a "ギシッ" cut in two reads as "．．．" and stayed on the page
    next to the translated "ギ".  When its merge fails it stays a dot unit
    (never rendered), as before.

    Returns the new unit list and the number of fragments left untouched.
    """
    settled: set[int] = set()  # ids of fragments kept as they are
    min_glyph = max(16, int(image.shape[0] * _MIN_PUNCT_FRAGMENT_RATIO))

    def is_punct_piece(unit: RenderTextUnit) -> bool:
        return (
            not _reading_core(unit.source_text)
            and min(unit.region.w, unit.region.h) >= min_glyph
        )

    def is_fragment(unit: RenderTextUnit) -> bool:
        return (
            unit.bubble is None
            and id(unit) not in settled
            and (len(_reading_core(unit.source_text)) == 1 or is_punct_piece(unit))
        )

    if not any(is_fragment(u) for u in units):
        return units, 0

    result = list(units)
    left_alone = 0
    while True:
        fragment = next((u for u in result if is_fragment(u)), None)
        if fragment is None:
            break
        size = max(fragment.region.w, fragment.region.h)
        max_gap = max(12, int(size * 0.5))
        neighbours = [
            u
            for u in result
            if u is not fragment
            and u.bubble is None
            and _box_gap(u.region, fragment.region) <= max_gap
            and not _union_overlaps_other(fragment, u, result)
            and not _separated_by_panel_gutter(image, fragment.region, u.region)
        ]
        neighbour = min(
            neighbours, key=lambda u: _box_gap(u.region, fragment.region), default=None
        )
        merged: RenderTextUnit | None = None
        if neighbour is not None:
            union = _union_region(image, [neighbour.region, fragment.region])
            reading = ocr_engine.extract_reading(union.cropped, union.mask)
            text = reading.text.strip()
            core = _reading_core(text)
            neighbour_core_len = len(_reading_core(neighbour.source_text))
            punct_into_clean_dialogue = (
                is_punct_piece(fragment)
                and neighbour.style_hint == "dialogue"
                and neighbour_core_len >= _MIN_DIALOGUE_PUNCT_PROTECT_CHARS
            )
            dialogue_ok = not punct_into_clean_dialogue or (
                len(core) > neighbour_core_len
                and (
                    neighbour.ocr_confidence is None
                    or (
                        reading.confidence is not None
                        and reading.confidence >= neighbour.ocr_confidence
                    )
                )
            )
            if (
                reading.confidence is not None
                and len(core) >= 2
                and len(core) >= neighbour_core_len
                and dialogue_ok
                and not _is_unsure_lettering_reading(
                    text, reading.confidence, _lettering_floor(text)
                )
                and _merge_reading_holds(ocr_engine, union, core, reading.confidence)
            ):
                regions.append(union)
                parent_index = (
                    fragment.parent_region_index
                    if fragment.parent_region_index == neighbour.parent_region_index
                    else len(regions) - 1
                )
                inpaint_region_indices.add(len(regions) - 1)
                inferred_style = _infer_unit_style(text)
                merged_style = (
                    "sfx"
                    if (
                        inferred_style == "sfx"
                        or (
                            "sfx" in (fragment.style_hint, neighbour.style_hint)
                            and not is_punct_piece(fragment)
                            and len(_reading_core(text)) <= 6
                        )
                    )
                    else inferred_style
                )
                merged = RenderTextUnit(
                    region=union,
                    context_region=union,
                    source_text=text,
                    style_hint=merged_style,
                    parent_region_index=parent_index,
                    page_height=image.shape[0],
                    ocr_confidence=reading.confidence,
                )
                logger.debug(
                    "  Merged lettering fragment '%s' with '%s' -> '%s' (conf=%.2f).",
                    fragment.source_text,
                    neighbour.source_text[:20],
                    text[:40],
                    reading.confidence,
                )
            else:
                logger.debug(
                    "  Lettering fragment '%s' with '%s' read '%s' (conf=%s); not merged.",
                    fragment.source_text,
                    neighbour.source_text[:20],
                    text[:40],
                    "?" if reading.confidence is None else f"{reading.confidence:.2f}",
                )
        if merged is not None:
            position = min(result.index(fragment), result.index(neighbour))
            result = [u for u in result if u is not fragment and u is not neighbour]
            result.insert(position, merged)
            continue
        if (
            is_punct_piece(fragment)
            and neighbour is not None
            and len(_reading_core(neighbour.source_text)) <= _MAX_SFX_PIECE_CHARS
        ):
            # The piece and the short lettering beside it cannot be read
            # together, so the neighbour's reading covers only part of one
            # SFX ("キャ" of an unreadable "ギシッ"): leave both untouched
            # rather than half translate it.
            logger.debug(
                "  Left lettering '%s' alone: its piece '%s' does not read with it.",
                neighbour.source_text,
                fragment.source_text,
            )
            settled.add(id(fragment))
            if unsure_sibling_regions is not None:
                unsure_sibling_regions.setdefault(
                    neighbour.parent_region_index, []
                ).append(neighbour.region)
            result.remove(neighbour)
            left_alone += 1
            continue
        if is_punct_piece(fragment) or (neighbour is None and fragment.style_hint != "sfx"):
            # A lone one-character line (a moan such as "ん") is a real line;
            # dots stay for the trailing-mark erase.
            settled.add(id(fragment))
            continue
        logger.debug(
            "  Left lettering fragment '%s' alone (no confident merge).",
            fragment.source_text,
        )
        if unsure_sibling_regions is not None:
            unsure_sibling_regions.setdefault(
                fragment.parent_region_index, []
            ).append(fragment.region)
        result.remove(fragment)
        left_alone += 1
        partner = _distant_sfx_partner(fragment, result, image)
        if partner is not None:
            # The rest of the same SFX, drawn further along with art between
            # (dotei2/14: "ギ" and "シッ" around a body). Translating it alone
            # half replaces the SFX, and its reading is often wrong anyway.
            logger.debug(
                "  Left lettering '%s' alone too: same SFX as fragment '%s'.",
                partner.source_text,
                fragment.source_text,
            )
            if unsure_sibling_regions is not None:
                unsure_sibling_regions.setdefault(
                    partner.parent_region_index, []
                ).append(partner.region)
            result.remove(partner)
            left_alone += 1

    return result, left_alone


def _merge_reading_holds(
    ocr_engine, union: TextRegion, core: str, confidence: float
) -> bool:
    """True when a merged lettering reading is sure, or reads the same without the art.

    manga-ocr read a slanted ギシ… column as ギャン… (0.72); with the art
    around the strokes whited out it read ギャッ…, while a correct merge
    (あぁっ, 0.79) reads the same in every view.  Readings under
    _MIN_SURE_MERGE_CONFIDENCE must survive that second view.
    """
    if confidence >= _MIN_SURE_MERGE_CONFIDENCE:
        return True
    if union.mask is None or union.mask.shape[:2] != union.cropped.shape[:2]:
        return False
    keep = cv2.dilate((union.mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    view = union.cropped.copy()
    view[keep == 0] = 255
    second = ocr_engine.extract_reading(view, union.mask)
    agrees = _reading_core(second.text.strip()) == core
    if not agrees:
        logger.debug(
            "  Merged lettering read '%s' without the art, not '%s'.",
            second.text.strip()[:40],
            core,
        )
    return agrees


def _lettering_ink_lab(image: np.ndarray, unit: RenderTextUnit) -> np.ndarray | None:
    """Median Lab colour of a lettering unit's ink (the darker half of its mask)."""
    region = unit.region
    mask = unit.glyph_mask if unit.glyph_mask is not None else region.mask
    if mask is None or mask.shape[:2] != (region.h, region.w):
        return None
    crop = image[region.y : region.y + region.h, region.x : region.x + region.w]
    pixels = crop[mask > 0]
    if len(pixels) < 20:
        return None
    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2Lab).reshape(-1, 3)
    lab = lab.astype(np.float32)
    ink = lab[lab[:, 0] <= np.median(lab[:, 0])]
    return np.median(ink, axis=0)


def _distant_sfx_partner(
    fragment: RenderTextUnit, units: list[RenderTextUnit], image: np.ndarray
) -> RenderTextUnit | None:
    """Short SFX lettering that is likely the rest of a one-character fragment's SFX.

    A partner sits outside balloons within a few glyph sizes, reads as an
    SFX piece (2 or 3 characters), has glyphs of a similar size and ink of
    the same colour.  The nearest such unit is returned.
    """
    if fragment.bubble is not None or fragment.style_hint != "sfx":
        return None
    fragment_lab = _lettering_ink_lab(image, fragment)
    if fragment_lab is None:
        return None
    size = max(fragment.region.w, fragment.region.h)
    glyph = min(fragment.region.w, fragment.region.h)
    best: tuple[int, RenderTextUnit] | None = None
    for unit in units:
        if (
            unit is fragment
            or unit.bubble is not None
            or unit.style_hint != "sfx"
            or not 2 <= len(_reading_core(unit.source_text)) <= _MAX_SFX_PIECE_CHARS
        ):
            continue
        gap = _box_gap(unit.region, fragment.region)
        if gap > size * _MAX_SFX_PARTNER_GAP:
            continue
        ratio = min(unit.region.w, unit.region.h) / max(1, glyph)
        if not 1 / _MAX_SFX_PARTNER_SIZE_RATIO <= ratio <= _MAX_SFX_PARTNER_SIZE_RATIO:
            continue
        unit_lab = _lettering_ink_lab(image, unit)
        if unit_lab is None or np.linalg.norm(unit_lab - fragment_lab) > _MAX_SFX_PARTNER_INK_DIFF:
            continue
        if best is None or gap < best[0]:
            best = (gap, unit)
    return None if best is None else best[1]


def _is_unsure_lettering_reading(
    text: str, confidence: float | None, floor: float = _MIN_LETTERING_OCR_CONFIDENCE
) -> bool:
    """True when an OCR reading's confidence is too low (likely a guess)."""
    if confidence is None or confidence >= floor:
        return False
    if len(_OCR_PUNCT_RE.sub("", text)) <= _MAX_UNSURE_LETTERING_CHARS:
        return True
    return confidence < min(floor, _MIN_LONG_LETTERING_OCR_CONFIDENCE)


def _is_digit_kana_sfx(text: str) -> bool:
    """True for short non-balloon readings mixing digits with kana or kanji."""
    core = _reading_core(text)
    if not core:
        return False
    if len(core) <= 6 and _DIGIT_KANA_SFX_RE.match(core) is not None:
        return True
    return (
        len(core) <= _MAX_SHORT_DIGIT_KANJI_CHARS
        and _SHORT_DIGIT_KANJI_LETTERING_RE.match(core) is not None
    )


def _lettering_floor(text: str) -> float:
    """Confidence floor for a single-view reading of lettering on the art.

    SFX-length readings need more: stylised SFX misread as other kana came
    in at 0.60-0.71 (ぬぷっ as あぶっ, ずにゅう as いくらい), while correct
    SFX reads under 0.72 had views that agreed.
    """
    if _is_digit_kana_sfx(text):
        return _MIN_DIGIT_KANA_SFX_OCR_CONFIDENCE
    if 0 < len(_reading_core(text)) <= _MAX_SFX_READING_CHARS:
        return _MIN_SFX_OCR_CONFIDENCE
    return _MIN_LETTERING_OCR_CONFIDENCE


def _vote_lettering_reading(readings: list[OCRReading]) -> tuple[OCRReading, bool]:
    """_vote_lettering_ocr over OCR readings, keeping the confidence.

    When several views give the chosen text, the best confidence counts.
    When no two views agree, the surest SFX-like reading wins (the first
    view read ぬぷっ as あぶっ at 0.70, another view had ぬぷっ at 0.76).
    Returns the reading and whether two views agreed on it.
    """
    texts = [r.text.strip() for r in readings]
    norms = [_OCR_PUNCT_RE.sub("", t) for t in texts]
    agreed = any(
        norms[i] and norms[i] == norms[j]
        for i in range(len(norms))
        for j in range(i + 1, len(norms))
    )
    if not agreed:
        sfx_like = [
            r
            for r, norm in zip(readings, norms)
            if 2 <= len(norm) <= 6
            and all(_is_kana_char(ch) for ch in norm)
            and r.confidence is not None
        ]
        if sfx_like:
            best = max(sfx_like, key=lambda r: r.confidence or 0.0)
            return OCRReading(best.text.strip(), best.confidence), False
    chosen = _vote_lettering_ocr(texts)
    confidences = [
        r.confidence for r, t in zip(readings, texts) if t == chosen and r.confidence is not None
    ]
    return OCRReading(chosen, max(confidences) if confidences else None), agreed


def _vote_lettering_ocr(candidates: list[str]) -> str:
    """Pick an OCR reading for lettering from several views of it.

    manga-ocr is unstable on stylised SFX and each view fails on different
    units, but two views rarely agree on a wrong reading.  ``candidates`` is
    ordered natural view, synthetic view, original crop.
    """
    norms = [_OCR_PUNCT_RE.sub("", c) for c in candidates]
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            if norms[i] and norms[i] == norms[j]:
                return candidates[i]
    for cand, norm in zip(candidates, norms):
        if 2 <= len(norm) <= 6 and all(_is_kana_char(ch) for ch in norm):
            return cand
    return candidates[-1]

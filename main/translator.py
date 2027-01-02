"""Prompting, parsing, and post-processing for manga text translation."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import time
import unicodedata

from .config import settings
from .model_client import TruncatedResponseError, call_translation_model

logger = logging.getLogger(__name__)

# A whole page goes into one call, so the model sees every line of the scene
# when it decides who speaks and which pronouns fit. Only unusually busy pages
# are split.
_MAX_TRANSLATION_BATCH_SIZE = 40

# Shared rules for the first pass and the repair passes. Sections are marked
# so the model can find the rule it needs; keep them short and concrete.
_READING_RULES = """## Reading the Japanese
OCR punctuation:
- "…", "‥", "．．．" and "・・" are pauses. Write them as "...".
- In vertical text the two-dot pause "‥" is often misread as "：" or "；". Inside dialogue these are NEVER colons: treat them as "...". Never put a colon in a translation unless the source is clearly a list or a label.
- "っ" or "ッ" at the end of a line is a cut-off or gasp, "ー" is a long vowel, "♡" and "♥" mark a moaning or affectionate tone. Show the tone with words; never output the symbols.
- "XX" is a blank placeholder name (from 〇〇/○○); keep "XX" intact in the English as the name (e.g. "YO, XX", "XX'S SPERM").
- A single circle "○"/"〇"/"◯" inside or at the end of a Japanese word masks one censored character (e.g. まん○ = まんこ "PUSSY", ちん○ = ちんこ "DICK", ガ○ = ガキ "BRAT"); infer and translate the uncensored word naturally, never output "○" or drop the word.
- Stutters repeat the first sound: "い…言え" means "S-SAY IT", "キ…キス" means "K-KISS".
- OCR text can be noisy or cut. Translate the most likely meaning. Only pure noise with no meaning becomes "...".
- A lone trailing kana after ellipses (e.g. "……ク" right before "……ボク", a voice fading in) is a cut-off syllable, NEVER a romaji word. Render it as "..." or a faint English fade-in (e.g. "...EY..."), NEVER raw romaji like "KU" or "KU-".

Speakers, gender and pronouns (Japanese often leaves them out, so be careful):
- Read the whole page before translating any line. The lines are one scene in reading order, and neighbouring lines are often a conversation.
- First-person words show the speaker's gender: 俺, おれ, オレ, 僕, ぼく, ボク, わし are male speakers. あたし and endings like わ, かしら, のよ, わよ are usually female speakers. 私 is neutral.
- Watch for second-person vocative ボク / 僕: adults (especially mothers or women) often address a young boy as ボク ("SWEETIE", "HONEY", or "HEY"). When ボク / 僕 stands alone with ellipses or starts a line addressing someone else (e.g. "……ボク", "ボク…大丈夫？"), the speaker is calling the boy — translate it as "SWEETIE", "HONEY", or "HEY", NEVER as first-person "I".
- Family and role words fix gender: 母, お母さん, ママ, 娘, 姉, 妹, 奥さん, 女 are female; 父, お父さん, パパ, 息子, 兄, 弟, 旦那, 男 are male.
- Keep each name's gender the same on every line of the page.
- A thought or monologue about the speaker's own body or family uses "I", "ME" and "MY", not "HE" or "SHE".
- Never guess "he" or "she". When it is unclear who a line is about, use the name or role ("MOM", "THE KID", "THE INVESTIGATOR") or rephrase without a pronoun.
- A name or family word at the start of a line, followed by "っ", "！", "、" or "…", is the speaker calling that person: "お母さんっ行っちゃう" is "MOM, I'M GOING", not "MOM'S GOING".
- An omitted subject in a statement is usually "I". Endings like ね, よ and ぞ make statements, not questions."""

_WRITING_RULES = """## Writing the English
- Natural, idiomatic English with contractions ("I'M", "DON'T", "CAN'T") and the same tone as the source: casual, dramatic, comedic, vulgar, romantic, angry, desperate or embarrassed.
- Translate every line faithfully, including slang, mature language and sound effects. Do not soften, summarize or skip anything.
- Fit the bubble: concise but complete. The hint "~N words" is a soft size guide; only shorten when a line is far over it, and never drop meaning to hit it.
- ALL CAPS, as in professional English manga lettering.
- Trailing off and hesitation use three dots: "I... I CAN'T TAKE IT ANYMORE..."
- Drop Japanese honorifics (-SAN, -KUN, -CHAN, -SAMA, -SENPAI). "Tanaka-san" becomes "TANAKA" or "MR. TANAKA". 田中さんの奥さん is "MRS. TANAKA" (never "MRS. TANAKA'S WIFE"), 田中さんの娘 is "MR. TANAKA'S DAUGHTER".
- Translate set phrases by meaning: お疲れ様 is "GOOD WORK", いただきます is "LET'S EAT", やばい is "OH NO", "THIS IS BAD" or "DAMN", オラ is "HEY", "COME ON" or "TAKE THIS" (never "ORA"). In sexual scenes, 出す / 奥に出す / 出ちゃう means "CUM" / "SHOOT DEEP INSIDE" / "LET IT OUT" (never "PUT IT IN" or "COMING OUT THE BACK"), ゴム is "CONDOM", and breathy panting ふぅ / フゥ / フーッ is "HAAH" or "HFF" (never comic "PHEW").
- Never write romaji such as "GABAA", "ZUKI", "KAKU", "ORA", "EHE", "UHEH", "UHYE", "NUPH", "NEPH" or "NHOOO". Every Japanese word, laugh or sound becomes English.

## Sound effects (lines marked sfx, or plain sounds)
- Lines marked "sfx" are sound effects, NEVER conversational words like "HEY", "CRAP", "MASTER" or "SO".
- One to three punchy English words. Common ones (OCR often blurs small kana, e.g. ちゃっ for ちゅっ, きゃん for きゅん):
  ドキドキ "BA-DUMP", ドクン "THUMP", ゴクッ "GULP", ビクッ / ビクン "TWITCH", カクッ / ガクン "JOLT", ガタッ "CLATTER", バタン "SLAM", ガバッ "GRAB", ギュッ "SQUEEZE", きゅん / きゃん "SQUEEZE" or "THROB", もみ "GROPE", ペロ / れろ "LICK", ちゅっ / ちゃっ "SMOOCH", じゅる / ずず "SLURP", ぐちゅ / ぬぷ / ねぷ / ちゅぷ / ごしゃ "SQUELCH", パンパン "SLAP SLAP", ズキン "THROB", ゾクッ / ブル "SHIVER" or "TREMBLE", ミィ / ミイ / ぐぃ "STRETCH", ニヤ "GRIN", ハァハァ / ハへ / ハヘッ / ゼェ / フゥ / フーッ "PANT" or "HAAH", けけ / ひひ / えへ / うへあ "HEH HEH" or "HEHE", うひぇ "WHOA" or "YIKES", シーン "SILENCE".
- Moans and reactions are real lines, never "...": ん "MMH", あっ "AH", ひっ "EEK", くっ "NGH", んほぉ / んほお "OHHH", 〜…♡ / …♡ "MMH...", イク / イっちゃう "I'M COMING", だめ / ダメッ "NO" or "STOP"."""

_OUTPUT_RULES = """## Output format
- Exactly one output line per input line, with the same number: "[N] TRANSLATION". Never merge, split, reorder or skip lines.
- No notes, headers, reasoning or source text besides the CAST line below.
- Basic ASCII only: letters, digits, spaces and . , ! ? ' " - ~ ( ). Straight quotes, plain hyphens, three dots for an ellipsis.
- No markdown, asterisks, emoji, hearts, music notes or other symbols."""

_EXAMPLE = """## Example
Input:
[1] (dialogue, ~8 words) あれ．．．ボク．．．どうしちゃったんだろ
[2] (sfx, ~2 words) ドキドキ
[3] (dialogue, ~10 words) い：言え：お前は：誰なんだ？
[4] (dialogue, ~10 words) 母親なのに息子に見られて恥ずかしい．．．っ
Output:
CAST: [1] boy (uses ボク); [3] someone demanding a name; [4] mother thinking about her son
[1] HUH... WHAT'S WRONG WITH ME...?
[2] BA-DUMP BA-DUMP
[3] S-SAY IT... WHO... WHO ARE YOU?
[4] I'M HIS MOTHER, AND MY SON IS WATCHING... SO EMBARRASSING..."""

SYSTEM_PROMPT = f"""# Role
You are a professional manga translator and letterer. You turn Japanese manga and doujinshi text into natural English that fits speech bubbles. This is a professional localization workflow: translate the text as written, including slang, mature content, sound effects and OCR fragments. Do not add warnings or commentary.

## Input
One page of text, one numbered line per bubble or sound effect, in reading order (right to left, top to bottom):
[N] (type, ~size) Japanese text
- type is "dialogue" (speech, thoughts, narration) or "sfx" (sound effects and lettering drawn on the art).
- ~size is about how many English words fit.

{_READING_RULES}

{_WRITING_RULES}

{_OUTPUT_RULES}
- Start your reply with one line "CAST: ..." that says who speaks or is talked about on this page and their gender, with the evidence (pronoun, ending, family word, name). Then write the numbered lines, using that cast for every pronoun.

{_EXAMPLE}
"""

REPAIR_SYSTEM_PROMPT = f"""# Role
You are a professional manga translator doing a second pass on lines that failed the first time (missing, garbled, romaji, or still Japanese). Translate the text as written, including slang, mature content, sound effects and OCR fragments. Do not add warnings or commentary.

{_READING_RULES}

{_WRITING_RULES}

{_OUTPUT_RULES}
"""


GLOSSARY_SYSTEM_PROMPT = """# Role
You prepare character notes for a manga translator. You get the OCR text of a whole chapter, page by page, in reading order. Pages are later translated one at a time, so your notes are the only way a page learns who the characters are.

## What to write
Plain text, at most 15 lines, no markdown:
CHARACTERS:
- NAME OR ROLE (Japanese as written): gender; who they are to the others; the first-person word they use (俺, 僕, 私, あたし ...); what they call the others; how their lines sound (sentence endings, typical words), so a line without a name can be told apart
TERMS:
- Japanese: English (only names of places, groups or recurring objects; skip this section when there are none)

## Rules
- Use only what the text shows: pronouns, sentence endings, honorifics (-君 / -くん normally marks a male character), family words (母, 息子, 妻 ...), names and how people address each other. Give the evidence in a few words.
- When a gender or relation is unclear, write "unknown". Never guess.
- A family word can be said by either side: a mother may call herself お母さん, and her child calls her お母さん too. Say which way each character uses it.
- An adult (such as a mother) may also call a young boy ボク as a vocative ("ボク…大丈夫？"); do not mistake vocative ボク for a first-person pronoun.
- A character known only by a role (mother, son, boss) gets the role as their name, in English.
- Give names in English letters phonetically as they would appear in an English release, without honorifics (e.g. スイオ君 -> SUIO, never anglicizing into an unrelated opposite-gender name like "Sue").
- No summary of the plot, no translations of lines, no commentary."""

# The glossary call sees the whole chapter's OCR text; keep it bounded so a
# long chapter cannot blow the context of a small model.
_GLOSSARY_MAX_SOURCE_CHARS = 24000
_GLOSSARY_MAX_LINE_CHARS = 80
_GLOSSARY_MAX_OUTPUT_CHARS = 1500


def build_chapter_glossary(
    page_texts: list[list[str]],
    source_lang: str | None = None,
    model: str | None = None,
    max_retries: int = 2,
) -> str | None:
    """Ask the model for character notes over a whole chapter's OCR text.

    `page_texts` holds each page's OCR lines in reading order. Returns the
    notes, or None when there is too little text or the call fails: the
    pages are then translated without them, as before.
    """
    pages = [
        [normalize_ocr_text(t)[:_GLOSSARY_MAX_LINE_CHARS] for t in texts if t.strip()]
        for texts in page_texts
    ]
    pages = [lines for lines in pages if lines]
    if len(pages) < 2:
        return None

    lang_name = "Japanese" if (source_lang or settings.source_lang) == "ja" else "Chinese"
    blocks: list[str] = []
    used = 0
    for page_number, lines in enumerate(pages, start=1):
        block = f"Page {page_number}:\n" + "\n".join(lines)
        if used + len(block) > _GLOSSARY_MAX_SOURCE_CHARS:
            logger.debug(
                "Chapter notes: text cut after %d of %d pages.", page_number - 1, len(pages)
            )
            break
        blocks.append(block)
        used += len(block)
    if not blocks:
        return None

    user_message = (
        f"Here is the {lang_name} OCR text of a manga chapter ({len(blocks)} pages). "
        "Write the character notes.\n\n" + "\n\n".join(blocks)
    )
    model_name = model or settings.active_translation_model
    for attempt in range(max_retries):
        try:
            reply = call_translation_model(
                model_name, user_message, system_prompt=GLOSSARY_SYSTEM_PROMPT
            )
        except Exception as e:
            logger.warning(
                "Chapter notes attempt %d/%d failed: %s", attempt + 1, max_retries, e
            )
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            continue
        notes = _clean_glossary(reply)
        if notes:
            logger.info("Chapter notes:\n%s", notes)
            return notes
    return None


def _clean_glossary(reply: str) -> str:
    """Strip markdown fences and blank lines, and cap the length."""
    lines = [
        line.strip().strip("`").replace("**", "").rstrip()
        for line in reply.strip().splitlines()
    ]
    lines = [line for line in lines if line and not line.startswith("```")]
    notes = "\n".join(lines)
    if len(notes) > _GLOSSARY_MAX_OUTPUT_CHARS:
        notes = notes[:_GLOSSARY_MAX_OUTPUT_CHARS].rsplit("\n", 1)[0]
    return notes


def _glossary_section(glossary: str | None) -> str:
    if not glossary:
        return ""
    return (
        "Character notes for the whole chapter (use them for names, gender and "
        "pronouns; this page's own text wins if it clearly disagrees):\n"
        f"{glossary}\n\n"
    )


@dataclass(frozen=True)
class TranslationConstraint:
    """Optional per-line translation constraints."""

    style: str | None = None
    max_words: int | None = None


def translate_texts(
    texts: list[str],
    source_lang: str | None = None,
    model: str | None = None,
    max_retries: int = 3,
    constraints: list[TranslationConstraint] | None = None,
    glossary: str | None = None,
) -> list[str]:
    """
    Translate a batch of texts from Japanese/Chinese to English.

    Sends texts in small ordered batches so response omissions cannot corrupt a
    whole page.

    Args:
        texts: List of source language text strings.
        source_lang: Source language ("ja" or "zh"). Defaults to settings.
        model: Model override. Defaults to the configured MODEL setting.
        max_retries: Number of retries on failure.
        constraints: Optional per-line translation constraints.
        glossary: Optional chapter character notes (see build_chapter_glossary).

    Returns:
        List of translated English strings (same length as input).
    """
    if not texts:
        return []

    if len(texts) > _MAX_TRANSLATION_BATCH_SIZE:
        translated: list[str] = []
        for start in range(0, len(texts), _MAX_TRANSLATION_BATCH_SIZE):
            end = start + _MAX_TRANSLATION_BATCH_SIZE
            translated.extend(
                translate_texts(
                    texts[start:end],
                    source_lang=source_lang,
                    model=model,
                    max_retries=max_retries,
                    constraints=(constraints[start:end] if constraints is not None else None),
                    glossary=glossary,
                )
            )
        return translated

    # Filter out empty strings but track their positions. The model sees the
    # OCR text with its punctuation normalized (see normalize_ocr_text).
    indexed_texts = [
        (i, normalize_ocr_text(t)) for i, t in enumerate(texts) if t.strip()
    ]
    if not indexed_texts:
        return ["" for _ in texts]

    lang = source_lang or settings.source_lang
    lang_name = "Japanese" if lang == "ja" else "Chinese"
    model_name = model or settings.active_translation_model

    # Build the user message with numbered lines for batch translation
    numbered_lines = []
    for idx, (orig_idx, text) in enumerate(indexed_texts):
        constraint = (
            constraints[orig_idx]
            if constraints is not None and orig_idx < len(constraints)
            else None
        )
        tag = _constraint_tag(constraint)
        prefix = f"[{idx + 1}]"
        if tag:
            numbered_lines.append(f"{prefix} {tag} {text}")
        else:
            numbered_lines.append(f"{prefix} {text}")

    count_lines = len(numbered_lines)
    user_message = _glossary_section(glossary) + (
        f"Translate this {lang_name} manga page into English. "
        f"It has {count_lines} line{'s' if count_lines != 1 else ''}, in reading order. "
        f"Reply with the CAST line, then exactly {count_lines} numbered "
        f"line{'s' if count_lines != 1 else ''}, [1] to [{count_lines}].\n\n"
        + "\n".join(numbered_lines)
    )

    # Make API call with retries
    translated_map: dict[int, str] = {}
    for attempt in range(max_retries):
        try:
            response_text = call_translation_model(
                model_name,
                user_message,
                system_prompt=SYSTEM_PROMPT,
            )
            translated_map = _parse_numbered_response(response_text, len(indexed_texts))
            cast = next(
                (
                    line.strip()
                    for line in response_text.splitlines()
                    if _CAST_LINE_RE.match(line.strip())
                ),
                None,
            )
            if cast:
                logger.debug("Translation %s", cast[:300])
            break
        except TruncatedResponseError as e:
            logger.warning(
                "Translation attempt %d/%d truncated (finish_reason=%s): %s",
                attempt + 1,
                max_retries,
                e.finish_reason,
                e,
            )
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                # Keep lines completed before the cutoff; drop the truncated
                # last line so the repair pass re-translates it and any tail.
                translated_map = _parse_numbered_response(
                    e.partial_text, len(indexed_texts)
                )
                if translated_map:
                    translated_map.pop(max(translated_map), None)
        except Exception as e:
            logger.warning(
                "Translation attempt %d/%d failed: %s", attempt + 1, max_retries, e
            )
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.error("All translation attempts failed.")
                # Return original texts as fallback
                return texts

    # Repair pass for missing/unchanged/non-English outputs.
    repair_candidates: list[tuple[int, int, str]] = []
    for mapped_idx, (orig_idx, src_text) in enumerate(indexed_texts):
        candidate = translated_map.get(mapped_idx, "")
        if _needs_repair_translation(src_text, candidate):
            repair_candidates.append((mapped_idx, orig_idx, src_text))

    if repair_candidates:
        logger.debug(
            "Repair pass needed for %d/%d segments: %s",
            len(repair_candidates),
            len(indexed_texts),
            [src_text[:30] for _, _, src_text in repair_candidates],
        )
        repair_lines = []
        for i, (_, orig_idx, src_text) in enumerate(repair_candidates):
            constraint = (
                constraints[orig_idx]
                if constraints is not None and orig_idx < len(constraints)
                else None
            )
            tag = _constraint_tag(constraint)
            prefix = f"[{i + 1}]"
            if tag:
                repair_lines.append(f"{prefix} {tag} {src_text}")
            else:
                repair_lines.append(f"{prefix} {src_text}")

        repair_count = len(repair_lines)
        repair_message = _glossary_section(glossary) + (
            f"These {lang_name} manga lines failed to translate on the first pass "
            f"(missing, truncated, garbled, romaji, or still in Japanese). Translate each one "
            f"into natural English. Reply with exactly {repair_count} numbered "
            f"line{'s' if repair_count != 1 else ''}, [1] to [{repair_count}].\n\n"
            + "\n".join(repair_lines)
        )
        for attempt in range(max_retries):
            try:
                repair_response = call_translation_model(
                    model_name,
                    repair_message,
                    system_prompt=REPAIR_SYSTEM_PROMPT,
                )
                repaired_map = _parse_numbered_response(
                    repair_response, len(repair_candidates)
                )
                for repair_idx, (mapped_idx, _orig_idx, src_text) in enumerate(
                    repair_candidates
                ):
                    fixed = repaired_map.get(repair_idx, "").strip()
                    if fixed and not _needs_repair_translation(src_text, fixed):
                        translated_map[mapped_idx] = fixed
                break
            except TruncatedResponseError as e:
                if attempt < max_retries - 1:
                    logger.warning(
                        "Repair translation attempt %d/%d truncated: %s",
                        attempt + 1,
                        max_retries,
                        e,
                    )
                    time.sleep(2 ** attempt)
                else:
                    logger.warning("Repair translation pass truncated: %s", e)
                    repaired_map = _parse_numbered_response(
                        e.partial_text, len(repair_candidates)
                    )
                    if repaired_map:
                        repaired_map.pop(max(repaired_map), None)
                    for repair_idx, (mapped_idx, _orig_idx, src_text) in enumerate(
                        repair_candidates
                    ):
                        fixed = repaired_map.get(repair_idx, "").strip()
                        if fixed and not _needs_repair_translation(src_text, fixed):
                            translated_map[mapped_idx] = fixed
            except Exception as e:
                if attempt < max_retries - 1:
                    logger.warning(
                        "Repair translation attempt %d/%d failed: %s",
                        attempt + 1,
                        max_retries,
                        e,
                    )
                    time.sleep(2 ** attempt)
                else:
                    logger.warning("Repair translation pass failed: %s", e)

        # A batch repair can itself omit or misnumber a line.  Retry only the
        # still-broken entries one at a time so a single difficult bubble does
        # not silently fall back to Japanese and get restored on the page.
        for mapped_idx, orig_idx, src_text in repair_candidates:
            current = translated_map.get(mapped_idx, "")
            if not _needs_repair_translation(src_text, current):
                continue

            constraint = (
                constraints[orig_idx]
                if constraints is not None and orig_idx < len(constraints)
                else None
            )
            tag = _constraint_tag(constraint)
            tagged_source = f"{tag} {src_text}".strip()
            singleton_message = (
                f"Translate this {lang_name} manga line into natural English. "
                f"Reply with one line in the form [1] TRANSLATION.\n\n"
                f"[1] {tagged_source}"
            )
            for attempt in range(max_retries):
                try:
                    singleton_response = call_translation_model(
                        model_name,
                        singleton_message,
                        system_prompt=REPAIR_SYSTEM_PROMPT,
                    ).strip()
                    singleton_map = _parse_numbered_response(singleton_response, 1)
                    fixed = singleton_map.get(0, "").strip()
                    if fixed and not _needs_repair_translation(src_text, fixed):
                        translated_map[mapped_idx] = fixed
                        break
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.warning(
                            "Singleton repair failed for source '%s': %s",
                            src_text[:30],
                            e,
                        )
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)

    # Reconstruct the full results list (preserving empty string positions)
    results = ["" for _ in texts]
    for idx, (original_idx, _) in enumerate(indexed_texts):
        raw = translated_map.get(idx, texts[original_idx])
        results[original_idx] = _postprocess_translation(raw)

    return results


SHORTEN_SYSTEM_PROMPT = """# Role
You are a manga letterer fitting English translations into narrow speech balloons. Handle the text as written, including slang and mature content. Do not add warnings or commentary.

## Task
Each line gives the target longest word that fits its balloon, the Japanese source and the current English. Rephrase the line into shorter, natural English so it fits at a larger font size. Some lines also list words that are too wide and a total letter budget: rephrase the whole sentence idiomatically with fewer, shorter words rather than swapping words one-by-one.
- Always write natural, idiomatic, grammatical English. NEVER drop verb endings (-ING, -ED, -S), auxiliaries, or grammar to hit a letter cap (never "WE ARE WAIT!", "I AM WAIT!", "WE WAIT HERE!"). Prefer a punchy natural synonym or rephrasing with the same meaning ("WE'RE WAITING HERE!" -> "HURRY UP!" or "MOVE IT!", "DON'T STOP MOVING!" -> "KEEP GOING!", "BE CAREFUL!" -> "WATCH OUT!", "ACT NATURAL" -> "ACT COOL", "WITHOUT A SECOND THOUGHT" -> "ON SIGHT" or "COLD"). Strictly replace every word listed under "too long:" with a shorter word that fits the letter limit whenever a natural English option exists.
- Keep every key idea, including small words that carry meaning (TOO, ALSO, STILL, AGAIN, NOT), the speaker's tone and contractions.
- Drop only filler words. A character's name that has no shorter form stays.
- Never cut a word short or abbreviate it ("VAG...", "PLS"): pick a different, shorter word or rephrase.
- ALL CAPS, basic ASCII only, three dots for an ellipsis.

## Output format
Exactly one line per input line, with the same number: "[N] TEXT". No notes."""


def shorten_for_narrow_balloons(
    items: list[tuple[str, str, int, int]],
    model: str | None = None,
) -> list[str]:
    """Shorter English for lines that only fit their balloons at a tiny size.

    ``items`` holds (Japanese source, current English, longest word in
    letters, letters the whole balloon holds).  A total of 0 means the line
    fits already, only small; otherwise it fits at no size, and the prompt
    names its words that are too long.
    Returns one rewrite per item; an empty string where the reply was missing
    or unusable.  One model call; failures return all empty.
    """
    if not items:
        return []
    lines = []
    for i, (src, english, limit, total) in enumerate(items):
        hint = f"max {limit} letters per word"
        if total:
            # The line fits at no size or only at/below the floor: name the
            # words that must go, and cap the whole line when the balloon is
            # short as well.
            too_long = [
                w
                for w in re.findall(r"[A-Za-z']+", english)
                if len(w.replace("'", "")) > limit
            ]
            if too_long:
                hint += "; too long: " + ", ".join(dict.fromkeys(too_long))
            if len(re.sub(r"[^A-Za-z]", "", english)) > total:
                hint += f"; at most {total} letters in all"
        lines.append(f"[{i + 1}] ({hint}) {normalize_ocr_text(src)} | {english}")
    message = (
        f"Rephrase these {len(items)} lines into shorter, natural English. "
        f"Reply with exactly {len(items)} numbered lines.\n\n" + "\n".join(lines)
    )
    try:
        reply = call_translation_model(
            model or settings.active_translation_model,
            message,
            system_prompt=SHORTEN_SYSTEM_PROMPT,
        )
    except Exception as e:
        logger.warning("Shortening call for narrow balloons failed: %s", e)
        return ["" for _ in items]
    parsed = _parse_numbered_response(reply.strip(), len(items))
    results: list[str] = []
    for i, (src, _english, _limit, _total) in enumerate(items):
        text = parsed.get(i, "").strip()
        if not text or _needs_repair_translation(src, text):
            results.append("")
        else:
            results.append(_postprocess_translation(text))
    return results


# Pause marks in OCR text. manga-ocr reads the vertical two-dot pause "‥" as
# a colon or semicolon, and dot runs come out as fullwidth periods or
# middle dots. Colons practically never occur in manga dialogue.
_OCR_COLON_RE = re.compile(r"\s*[：；:;]+\s*")
_OCR_DOT_RUN_RE = re.compile(r"[．.・･‥…]{2,}|‥")
_OCR_TRAILING_DOT_RE = re.compile(r"[・･]$")
_OCR_ELLIPSIS_RUN_RE = re.compile(r"…{2,}")
# Reader-insert / blank-name placeholders (〇〇, ○○, ◯◯) are geometric/CJK
# circles that comic fonts cannot draw and that otherwise trigger repair loops
# before being stripped into empty holes.
_OCR_PLACEHOLDER_CIRCLES_RE = re.compile(r"[〇○◯]{2,}")


def _strip_unmatched_jp_quotes(text: str) -> str:
    """Drop stray unmatched quotes and parentheses from OCR text.

    manga-ocr occasionally reads a narrow gap between vertical columns as a
    lone 「 (e.g. dosei/30) or drops one side of thought parentheses （）
    (e.g. tabisaki/25), which the translator then copies as an unclosed quote
    or parenthesis.  Properly paired brackets are kept intact.
    """
    drop: set[int] = set()
    for opener, closer in (("「", "」"), ("『", "』"), ("（", "）"), ("(", ")")):
        stack: list[int] = []
        for idx, ch in enumerate(text):
            if ch == opener:
                stack.append(idx)
            elif ch == closer:
                if stack:
                    stack.pop()
                else:
                    drop.add(idx)
        drop.update(stack)
    if not drop:
        return text
    return "".join(ch for idx, ch in enumerate(text) if idx not in drop)


def normalize_ocr_text(text: str) -> str:
    """Normalize OCR pause marks, stray quotes and blank-name circle placeholders.

    Only text with Japanese or circle placeholders is touched; anything else
    passes through.
    """
    clean = text.strip()
    clean = _OCR_PLACEHOLDER_CIRCLES_RE.sub("XX", clean)
    if not _contains_cjk(clean):
        return clean
    clean = _strip_unmatched_jp_quotes(clean)
    clean = _OCR_COLON_RE.sub("…", clean)
    clean = _OCR_DOT_RUN_RE.sub("…", clean)
    clean = _OCR_TRAILING_DOT_RE.sub("…", clean)
    clean = _OCR_ELLIPSIS_RUN_RE.sub("…", clean)
    return clean


def _contains_cjk(text: str) -> bool:
    for c in text:
        code = ord(c)
        if (
            0x3040 <= code <= 0x30FF
            or 0x3400 <= code <= 0x4DBF
            or 0x4E00 <= code <= 0x9FFF
            or 0xF900 <= code <= 0xFAFF
        ):
            return True
    return False


def _needs_repair_translation(source: str, translated: str) -> bool:
    """Return True only for clearly broken translations."""
    tgt = translated.strip()
    src = source.strip()
    if not tgt:
        return True
    # Pure punctuation/symbol sources don't need repair regardless of translation
    _PUNCT_RE = r"[．。、・…‥\s\.\!\?！？♡♪～〜＊＾「」『』（）ッ♥]"
    if len(re.sub(_PUNCT_RE, "", src)) == 0:
        return False
    if tgt == src:
        return True
    if tgt in {"[", "]", "[8", "[9", ".."}:
        return True
    # "..." is only a failure if the source had real content (2+ kana/kanji,
    # catching rejections like ダメッ collapsing to bare "...").
    if tgt == "..." and len(re.sub(_PUNCT_RE, "", src)) >= 2:
        return True
    if _looks_like_refusal_text(tgt):
        return True
    if _contains_cjk(tgt):
        return True
    if _is_romaji_sfx(tgt):
        return True
    # Raw single-kana romaji transcription of a cut-off fragment ("……！ク" -> "...! KU-")
    src_core = re.sub(_PUNCT_RE, "", src)
    if len(src_core) == 1:
        tgt_words = [
            w.lower().strip(".,;:!?-~'\"()") for w in tgt.split()
        ]
        tgt_words = [w for w in tgt_words if w]
        if (
            len(tgt_words) == 1
            and (
                tgt_words[0] in _ROMAJI_KANA_FRAGMENTS
                or _collapse_repeats(tgt_words[0]) in _ROMAJI_KANA_FRAGMENTS
            )
        ):
            return True
    # Constraint violations are NOT repair triggers — the renderer handles truncation.
    # Translations with geometric/replacement characters need repair
    if any(ord(c) in range(0x2500, 0x2600) or c in '□■▪▫▲△●○〇◯' for c in tgt):
        return True
    # Suspiciously short translation for long source text
    if len(src) >= 8 and len(tgt) <= 1:
        return True
    # Mid-word truncated translation (e.g. "YOUR PUSSY IS CL", "... MY B")
    if _looks_truncated_translation(src, tgt):
        return True
    return False


def _constraint_tag(constraint: TranslationConstraint | None) -> str:
    """Serialize a constraint to an inline hint consumed by the translator prompt."""
    if constraint is None:
        return ""

    parts: list[str] = []
    if constraint.style in {"sfx", "dialogue"}:
        parts.append(constraint.style)
    if constraint.max_words is not None and constraint.max_words > 0:
        words = int(constraint.max_words)
        parts.append(f"~{words} word{'s' if words != 1 else ''}")
    if not parts:
        return ""

    return "(" + ", ".join(parts) + ")"


# Common romaji SFX that LLMs sometimes output instead of English equivalents.
# Matched after repeated letters are collapsed ("IKUUUN" -> "ikun").
_ROMAJI_SFX_SET = {
    "biku", "gaku", "bakku", "baku", "doki", "gata", "goku", "zuru",
    "piku", "gishi", "kachi", "pata", "bata",
    "zawa", "hiso", "shin", "pachi", "bashi", "dosa", "gara",
    "kuru", "suru", "nuru", "furu", "muku", "gyu", "gyun",
    "gin", "bin", "jiwa", "fuwa", "buro", "giro",
    "iku", "ikun", "ikuu", "gaba", "gakun", "doku", "dokun", "zuki", "zukin",
    "kaku", "kakun", "jiji", "zubu", "zupu", "nyuru", "nyupu", "pyu", "byu",
    "bikun", "kyun", "kyan", "mogu", "momi", "chupa", "jupo", "jupu", "paku",
    "cha", "chya", "chu", "chyu", "chupu", "nuchu", "kuchu", "guchu",
    "juru", "pero", "rero", "zoku", "niya", "bishi", "pishi",
    "mii", "gui", "gyui", "suri", "kasa", "gasa", "shuru", "sura", "shura", "fuu",
    "hahe", "keke", "hihi", "heko", "ora", "ehe", "eheh", "uhye", "uwhe", "uwhee",
    "uhe", "uheh", "uhea", "aheh", "ahea", "gehe", "nho",
    "nuph", "neph", "nup", "nep", "nupu", "nepu", "gosha", "gusha", "nupo",
}

# Unambiguous romaji interjections/laughs that must trigger repair anywhere in
# a dialogue line (e.g. "KEKE! YOU LOOK GREAT!", "ORA, LET HIM KISS YOU...",
# "EHE... IT'S FINE...", "UHYE! WOW!", "UHEH... INVESTIGATOR...", "NHOOO!!").
_ROMAJI_INTERJECTIONS = {
    "keke", "hahe", "hihi", "ora", "ehe", "eheh", "uhye", "uwhe", "uwhee",
    "uhe", "uheh", "uhea", "aheh", "ahea", "gehe", "nho",
}

# Unambiguous single-kana Japanese romaji syllables (not valid English words or
# interjections) that occasionally leak when a cut-off kana fragment ("……ク")
# is transliterated verbatim ("...! KU-").
_ROMAJI_KANA_FRAGMENTS = {
    "ka", "ki", "ku", "ke", "ko", "sa", "su", "se", "ta", "te", "ti", "tu",
    "nu", "ne", "fu", "ru", "ri", "re", "ro", "wa", "wo",
    "ga", "gi", "gu", "ge", "za", "zi", "zu", "ze", "zo", "da", "di", "du", "de",
    "bi", "bu", "pi", "pu", "pe", "po", "yu", "tsu", "shi", "chi",
    "kya", "kyu", "kyo", "sha", "shu", "sho", "cha", "chu", "cho",
    "nya", "nyu", "nyo", "hya", "hyu", "hyo", "mya", "myu", "myo",
    "rya", "ryu", "ryo",
}


def _collapse_repeats(word: str) -> str:
    return re.sub(r"(.)\1+", r"\1", word)


def _is_romaji_sfx(text: str) -> bool:
    """Return True if text looks like untranslated romaji SFX or contains a romaji interjection."""
    words = [w.lower().strip(".,;:!?-~'\"()") for w in text.split()]
    words = [w for w in words if w]
    if not words:
        return False
    if any(
        w in _ROMAJI_INTERJECTIONS or _collapse_repeats(w) in _ROMAJI_INTERJECTIONS
        for w in words
    ):
        return True
    if len(words) > 2:
        return False
    # Check if all words look like romaji patterns
    for w in words:
        if w in _ROMAJI_SFX_SET or _collapse_repeats(w) in _ROMAJI_SFX_SET:
            return True
        # Catch doubled romaji: BIKUBIKU, DOKIDOKI, etc.
        if len(w) >= 6 and w[:len(w)//2] == w[len(w)//2:]:
            half = w[:len(w)//2]
            if half in _ROMAJI_SFX_SET or (len(half) >= 3 and half[-1] in "aiueo"):
                return True
    return False


_CAST_LINE_RE = re.compile(r"^\W*cast\W*:", re.IGNORECASE)


def _parse_numbered_response(response: str, expected_count: int) -> dict[int, str]:
    """
    Parse a numbered response like:
        [1] Translated text one
        [2] Translated text two

    Returns a dict mapping 0-based index to translated text.
    """
    result: dict[int, str] = {}
    unnumbered: list[str] = []
    current_idx: int | None = None
    saw_number = False
    # "[3] ...", "[3]: TEXT", "3. TEXT" and "3) TEXT". After a bracketed
    # number only ":" or "-" followed by a space counts as a separator, so an
    # ellipsis such as "[3] ...I" keeps all three dots.
    marker = re.compile(
        r"^\s*(?:\[(\d+)\](?:\s*[:\-](?=\s))?|(\d+)[.):](?=\s))\s*(.*)$"
    )

    for raw_line in response.strip().splitlines():
        line = raw_line.strip()
        if not line or _CAST_LINE_RE.match(line):
            # The first pass opens with a "CAST:" note about the speakers.
            continue

        match = marker.match(line)
        if match:
            number_text = match.group(1) or match.group(2)
            idx = int(number_text) - 1
            if 0 <= idx < expected_count:
                saw_number = True
                current_idx = idx
                value = match.group(3).strip()
                if value:
                    # A repeated marker is best treated as a corrected value,
                    # not as an extra result that shifts every later bubble.
                    result[idx] = value
                continue

        if saw_number and current_idx is not None:
            # Models sometimes visually wrap a long translation despite being
            # asked for one line.  It belongs to the preceding numbered item.
            previous = result.get(current_idx, "")
            result[current_idx] = " ".join(part for part in (previous, line) if part)
        else:
            unnumbered.append(line)

    if not saw_number:
        for idx, line in enumerate(unnumbered[:expected_count]):
            result[idx] = line

    return result


_LETTER_QUALIFIERS = {
    "plan", "class", "type", "rank", "grade", "room", "size", "cup",
    "option", "part", "section", "team", "group", "floor", "building",
    "vitamin", "blood", "model", "series", "tier", "block", "zone",
    "gate", "side", "point", "level", "stage", "phase", "route", "line",
    "track", "door", "seat", "row", "column", "form", "set", "case",
    "test", "unit", "file", "code", "list", "mark", "spot", "wing",
    "ward", "hall", "lane", "exit", "lot", "bay", "pier", "deck",
    "letter", "number", "no", "channel", "ch", "studio", "course",
}

_VALID_VOWELLESS_EXACT = {
    "hm", "hmm", "hmmm", "mhm", "mm", "mmm", "mmh", "mmph", "mph",
    "ngh", "nngh", "nnn", "shh", "shhh", "tch", "tchk", "tsk",
    "hmph", "hmpf", "pff", "pfft", "grr", "grrr", "brr", "brrr",
    "zzz", "psst", "nth", "cwt", "crwth",
    "tv", "cd", "dvd", "pc", "dj", "mc", "hr", "pr", "mr", "ms", "dr",
    "jr", "sr", "vs", "pm", "km", "cm", "kg", "mg", "ml", "hp", "mp",
    "xp", "lv", "id", "ip", "uk", "us", "jp", "ng", "bg", "cg", "fx",
    "sf", "bl", "gl", "sm", "ol", "jk", "jd", "jc", "js", "av", "vr",
    "gg", "wp", "dm", "mv", "pv", "sns", "npc", "rpg", "fps",
    "gps", "sms", "mms", "pdf", "png", "jpg", "gif", "mp3", "mp4",
}

_VALID_VOWELLESS_COLLAPSED = {
    "hm", "mhm", "mh", "m", "mph", "ngh", "n", "tch", "tsk",
    "hmph", "hmpf", "pft", "pst", "bz",
}

_VALID_TWO_LETTER_WORDS = {
    # Standard English 2-letter words
    "am", "an", "as", "at", "be", "bi", "by", "do", "go", "he", "hi",
    "if", "in", "is", "it", "me", "my", "no", "of", "oh", "ok", "on",
    "or", "ox", "so", "to", "up", "us", "we",
    # Common manga interjections, moans, and slang
    "ah", "aw", "eh", "er", "ew", "ha", "hm", "ho", "hu", "la", "lo",
    "ma", "mm", "mu", "na", "nu", "oo", "ow", "oy", "pa", "uh", "um",
    "un", "ur", "ya", "ye", "yo", "za",
    # Common 2-letter abbreviations/nouns
    "ad", "ai", "av", "bg", "bl", "cd", "cg", "cm", "dj", "dr", "ex",
    "fx", "gg", "gl", "hp", "hr", "id", "ip", "jc", "jd", "jk", "jp",
    "jr", "js", "kg", "km", "lv", "mc", "mg", "ml", "mp", "mr", "ms",
    "ng", "ol", "pc", "pm", "pr", "sf", "sm", "sr", "tv", "uk", "us",
    "vr", "vs", "wp", "xp", "iq", "eq", "ko", "no",
}

_BAD_FINAL_DOUBLES = ("bb", "cc", "jj", "kk", "pp", "qq", "vv", "ww")
_VALID_FINAL_DOUBLES = {"app", "ebb", "lapp", "schlepp"}
_VALID_QJV_ENDINGS = {"rev", "gov", "dev", "suv", "raj", "haj", "iq", "faq", "shiv", "slav", "improv"}
_SRC_SENTENCE_END_RE = re.compile(r"[！？!?。…．・]+$")


_BE_CONTRACTIONS = {"i'm", "he's", "she's", "we're", "you're", "they're"}
_TRUNCATED_PARTICIPLE_STEMS = {
    "cum", "com", "go", "do", "tak", "mak", "get", "put", "mov", "feel",
}


def _looks_truncated_translation(source: str, translated: str) -> bool:
    """True when `translated` cuts off abruptly mid-word (bare or before `...`).

    Upstream LLMs occasionally end a numbered line mid-word on explicit or long
    dialogue (e.g. "AMAZING!! YOUR PUSSY IS CL", "... AHH... MY B", or
    "I'M CUM..."), even with finish_reason="stop".  Intentional manga stutters
    always end in "-".
    """
    tgt = translated.strip()
    if not tgt:
        return False

    has_ellipsis = tgt.endswith("...")
    check = tgt[:-3].rstrip() if has_ellipsis else tgt
    if not check or not (check[-1].isascii() and check[-1].isalpha()):
        return False

    words = check.split()
    if len(words) < 2:
        return False

    last_raw = words[-1]
    if not (last_raw.isascii() and last_raw.isalpha()):
        return False

    last = last_raw.lower()
    src_nfkc = unicodedata.normalize("NFKC", source)
    src_ascii_tokens = {tok.lower() for tok in re.findall(r"[A-Za-z]+", src_nfkc)}
    if last in src_ascii_tokens:
        return False

    prev_clean = words[-2].lower().strip(".,;:!?-~'\"()")

    # 0. Truncated present participle before ellipsis ("I'M CUM...", "I'M GO...")
    if has_ellipsis and prev_clean in _BE_CONTRACTIONS and last in _TRUNCATED_PARTICIPLE_STEMS:
        return True

    # 1. Bare single-letter trailing word ("... MY B", "IT'S A")
    if not has_ellipsis and len(last) == 1:
        if last == "i":
            return False
        if prev_clean in _LETTER_QUALIFIERS:
            return False
        return True

    # 2. Vowelless consonant cluster ("YOUR PUSSY IS CL", "STOP TH...")
    if len(last) >= 2 and not any(ch in "aeiouy" for ch in last):
        if last in _VALID_VOWELLESS_EXACT:
            return False
        if len(last) >= 3 and _collapse_repeats(last) in _VALID_VOWELLESS_COLLAPSED:
            return False
        if len(last) >= 3 and last.startswith("sh") and set(last[1:]) == {"h"}:
            return False
        if len(last) >= 3 and last.startswith("gr") and set(last[1:]) == {"r"}:
            return False
        if len(last) >= 3 and set(last) in ({"z"}, {"m"}, {"n"}):
            return False
        return True

    # 3. Bare 2-letter non-word on a longer punctuated Japanese sentence
    #    ("... MY BA", "GONNA CU", "KEEP PU")
    src_core = re.sub(r"[．。、・…‥\s\.\!\?！？♡♪～〜＊＾「」『』（）ッ♥]", "", source)
    if (
        not has_ellipsis
        and len(last) == 2
        and last not in _VALID_TWO_LETTER_WORDS
        and len(src_core) >= 8
        and _SRC_SENTENCE_END_RE.search(source.strip()) is not None
    ):
        return True

    # 4. Impossible word-final doubled consonants ("THROBB", "STOPP...") or q/j/v
    if len(last) >= 3:
        if last.endswith(_BAD_FINAL_DOUBLES) and last not in _VALID_FINAL_DOUBLES:
            return True
        if last[-1] in {"q", "j", "v"} and last not in _VALID_QJV_ENDINGS:
            return True

    return False


def _looks_like_refusal_text(text: str) -> bool:
    lower = text.lower()
    markers = (
        "i can't provide",
        "i cannot provide",
        "i can't assist",
        "i cannot assist",
        "i'm unable to",
        "i am unable to",
        "sorry, i can't",
        "sorry, i cannot",
    )
    return any(marker in lower for marker in markers)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------

_HONORIFIC_RE = re.compile(
    r"(?<=[A-Za-z])[-\s](?:san|kun|chan|sama|senpai|sensei|dono)\b",
    re.IGNORECASE,
)


_TWO_DOT_RE = re.compile(r"(?<!\.)\.\.(?!\.)")


def _clean_translation_parens(text: str) -> str:
    """Strip unmatched ASCII parentheses and redundant full-line outer parens.

    Japanese thought balloons often wrap an entire line in （...）, which in
    English comic fonts either leaves a stray closing ``)`` when the opener is
    lost or renders ``(AHH`` looking like ``CAHH``.  Balanced inline
    parentheticals (e.g. ``GICHIJIMA (WANTED CRIMINAL)``) are preserved.
    """
    if "(" not in text and ")" not in text:
        return text
    drop: set[int] = set()
    stack: list[int] = []
    for idx, ch in enumerate(text):
        if ch == "(":
            stack.append(idx)
        elif ch == ")":
            if stack:
                stack.pop()
            else:
                drop.add(idx)
    drop.update(stack)
    if drop:
        text = "".join(ch for idx, ch in enumerate(text) if idx not in drop).strip()
    while len(text) >= 2 and text[0] == "(" and text[-1] == ")":
        depth = 0
        wraps_whole = True
        for idx, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx < len(text) - 1:
                    wraps_whole = False
                    break
        if not wraps_whole:
            break
        text = text[1:-1].strip()
    return text


def _postprocess_translation(text: str) -> str:
    """Clean up common LLM output quirks after translation.

    1. Strip Japanese honorifics the model kept despite the prompt.
    2. Remove markdown asterisks from SFX (e.g. *Thud* → Thud).
    3. Turn two-dot ellipses into three dots.
    4. Strip unmatched or full-line wrapping parentheses.
    5. Uppercase very short exclamatory phrases to match pro style.
    """
    if not text or not text.strip():
        return text

    result = text.strip()

    # 1. Strip honorifics: "Satoshi-kun" → "Satoshi", "Tanaka-san" → "Tanaka"
    result = _HONORIFIC_RE.sub("", result)

    # 2. Remove wrapping asterisks from SFX: "*Thud*" → "Thud"
    if result.startswith("*") and result.endswith("*") and result.count("*") == 2:
        result = result[1:-1].strip()
    # Also strip isolated asterisks: "**Thud**" → "Thud"
    result = result.strip("*").strip()

    # 3. A two-dot "ellipsis" is a lost dot: "..I" -> "...I".
    result = _TWO_DOT_RE.sub("...", result)

    # 4. Drop stray unmatched parentheses and redundant outer thought parens.
    result = _clean_translation_parens(result)

    # 5. Standard manga lettering is ALL CAPS.
    result = result.upper()

    # 6. Convert remaining romaji SFX to ellipsis as last resort
    if _is_romaji_sfx(result):
        result = "..."

    return result

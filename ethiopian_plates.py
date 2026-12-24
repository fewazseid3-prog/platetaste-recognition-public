"""Ethiopian vehicle license plate reference data for current regional and unified formats.

Used by both PaddleOCR post-processing and the local Qwen vision model so recognition
understands Ethiopian plate layouts, category codes, regional/city codes, color schemes,
and common IR/camera OCR misreads.
"""

from __future__ import annotations

import re
from typing import Any

# Classic regional circled category codes (2002-2025 standard)
VEHICLE_CATEGORIES: dict[str, dict[str, str]] = {
    "1": {
        "name": "Taxi / Public Transport",
        "amharic": "ታክሲ / የህዝብ ማመላለሻ",
        "color": "red",
        "legacy_bg": "red or white with red circle/text",
        "description": "Taxis, minibuses (weyane/woyeyet), city buses, bajajs",
    },
    "2": {
        "name": "Private",
        "amharic": "የግል",
        "color": "blue",
        "legacy_bg": "white with blue circle/text (older: yellow/black or blue/white)",
        "description": "Privately owned passenger cars and SUVs",
    },
    "3": {
        "name": "Commercial / Business",
        "amharic": "ንግድ",
        "color": "green",
        "legacy_bg": "white with green circle/text (older: green)",
        "description": "Company, trade, truck, and goods-carrying commercial vehicles",
    },
    "4": {
        "name": "Government",
        "amharic": "መንግስት",
        "color": "black",
        "legacy_bg": "white with black/dark-blue circle/text (federal: ET)",
        "description": "Federal and regional government ministry/agency vehicles",
    },
    "5": {
        "name": "Aid / NGO / Civic",
        "amharic": "እርዳታ / መያድ",
        "color": "orange",
        "legacy_bg": "white with orange circle/text (older: orange)",
        "description": "NGOs, humanitarian aid, Red Cross, religious and civic organizations",
    },
}

# Special non-numeric categories (old, transitional, and Directive No. 1050/2025)
SPECIAL_CATEGORIES: dict[str, dict[str, str]] = {
    "CD": {"name": "Diplomatic Corps", "color": "red on white", "description": "Embassies and diplomats (CD + country code + serial)"},
    "UN": {"name": "United Nations", "color": "blue/white or black/white", "description": "UN agencies and UNECA"},
    "AU": {"name": "African Union", "color": "green/white or black/white", "description": "African Union Commission and officials"},
    "EC": {"name": "Economic Commission", "color": "white", "description": "Diplomatic/economic commission mission"},
    "POL": {"name": "Police", "color": "blue/white", "description": "Federal and regional police vehicles"},
    "DEF": {"name": "Defense / Military", "color": "olive-green", "description": "Ethiopian National Defense Force (often ETH prefix)"},
    "PD": {"name": "Persons with Disabilities", "color": "black on white", "description": "Directive 1050/2025: wheelchair symbol + PD"},
    "EV": {"name": "Electric / Green Transport", "color": "green on white", "description": "Directive 1050/2025: electric/renewable energy vehicles"},
    "TR": {"name": "Trailer (ተሳቢ)", "color": "black on white", "description": "Trailer plate marked Trailer / ተሳቢ"},
    "TMP": {"name": "Temporary / Transferable (ተላላፊ)", "color": "white", "description": "Dealers, importers, assemblers, transit"},
    "SME": {"name": "Special Mobile Equipment (ልተመ)", "color": "red on white", "description": "Construction and heavy machinery"},
    "MC": {"name": "Motorcycle", "color": "red on white", "description": "Directive 1050/2025: 3 letters + 3 digits"},
}

# All Ethiopian regional states & city administrations (legacy, classic, and post-2020 new regions)
REGIONS: dict[str, dict[str, Any]] = {
    "AA": {"name": "Addis Ababa", "amharic": ["አአ", "አ/አ"], "aliases": ["AA", "AB"]},
    "OR": {"name": "Oromia", "amharic": ["ኦሮ", "ኦ/ሮ"], "aliases": ["OR"]},
    "AM": {"name": "Amhara", "amharic": ["አማ", "አ/ማ"], "aliases": ["AM"]},
    "TG": {"name": "Tigray", "amharic": ["ትግ", "ት/ግ"], "aliases": ["TG"]},
    "SM": {"name": "Somali", "amharic": ["ሶማ", "ሶ/ማ"], "aliases": ["SM", "SO"]},
    "AF": {"name": "Afar", "amharic": ["አፋ", "አ/ፋ"], "aliases": ["AF"]},
    "BG": {"name": "Benishangul-Gumuz", "amharic": ["ቤጉ", "ቤ/ጉ"], "aliases": ["BG"]},
    "GM": {"name": "Gambela", "amharic": ["ጋም", "ጋ/ም"], "aliases": ["GM", "GA"]},
    "HR": {"name": "Harari", "amharic": ["ሐረ", "ሐ/ረ"], "aliases": ["HR", "HA"]},
    "DR": {"name": "Dire Dawa", "amharic": ["ድሬ", "ድ/ሬ"], "aliases": ["DR", "DD"]},
    "SN": {"name": "SNNPR (legacy)", "amharic": ["ደቡ", "ደ/ሕ", "ደ/ብ"], "aliases": ["SN", "SP", "DE"]},
    "SD": {"name": "Sidama (2020+)", "amharic": ["ሲዳ", "ሲዳማ"], "aliases": ["SD", "SI"]},
    "SW": {"name": "South West Ethiopia (2021+)", "amharic": ["ደምኢ", "ደ/ም/ኢ"], "aliases": ["SW", "SWER"]},
    "CN": {"name": "Central Ethiopia (2023+)", "amharic": ["መኢ", "መ/ኢ"], "aliases": ["CN", "CE"]},
    "SE": {"name": "South Ethiopia (2023+)", "amharic": ["ደኢ", "ደ/ኢ"], "aliases": ["SE"]},
    "ET": {"name": "Ethiopia / Federal", "amharic": ["ኢት"], "aliases": ["ET", "ETH"]},
}

# Build fast alias lookup -> canonical 2-letter region code
REGION_ALIAS_MAP: dict[str, str] = {}
for _code, _info in REGIONS.items():
    REGION_ALIAS_MAP[_code] = _code
    for _alias in _info["aliases"]:
        REGION_ALIAS_MAP[_alias] = _code

# Common single-letter right-edge region codes in B&W IR / low-res OCR
# On Addis Ababa plates, stacked A/A is almost always read as single "A" or "1" or "0" or "4"
REGION_CODES_SORTED = sorted(REGION_ALIAS_MAP.keys(), key=len, reverse=True)
KNOWN_RIGHT_REGIONS = {c for c in REGION_ALIAS_MAP if len(c) == 2}

# Common OCR misreads of the left-hand stacked Amharic region emblem (አአ / ኢት)
# appearing immediately BEFORE a valid classic regional serial (e.g. [A-Z]\d{5}AA)
AMHARIC_EMBLEM_NOISE_PREFIXES = (
    "9AAAA",
    "9AAA",
    "AAA",
    "ORA",
    "OTC",
    "OAC",
    "OAB",
    "ORB",
    "6AB",
    "6A",
    "OR",
    "OA",
    "OT",
    "RA",
    "RB",
    "R",
    "H",
    "O",
)

# Reference summary of Ethiopia's Directive No. 1050/2025 (2017 E.C.) unified national system
NEW_SYSTEM_SUMMARY = {
    "directive": "Directive No. 1050/2025 (2017 E.C.)",
    "national_identifier": "ETH / ኢት + map outline of Ethiopia",
    "standard_pattern": "3 Latin letters + 4 digits (e.g. AAL 8743)",
    "motorcycle_pattern": "3 Latin letters + 3 digits (white bg, red text)",
    "regional_codes": "Eliminated on new unified plates",
    "security_features": ["RFID chip", "QR code", "Hologram", "Watermark", "Micro-text"],
    "stickers_and_colors": {
        "private": "White plate, black text (no extra sticker)",
        "taxi": "White plate, black text + white sticker with red 'Taxi' text",
        "commercial": "White plate, black text + green-text sticker",
        "ev": "Green writing / 'Green Transport' sticker",
        "motorcycle": "White plate, red text",
        "sme": "White plate, red text",
        "pd": "White plate, black text + wheelchair symbol & 'PD'",
        "trailer": "White plate with 'Trailer' / 'ተሳቢ'",
        "temporary": "White plate with 'ተላላፊ'",
    },
}

# Pre-2003 / historical Ethiopian plate formats
HISTORICAL_FORMATS = [
    {"era": "1950s-1970s", "pattern": "AB 12345", "description": "2-letter prefix (AB=Addis Ababa) + 4-5 digits"},
    {"era": "1980s (Derg)", "pattern": "4 A/B 12345", "description": "Category digit + stacked letters + serial"},
    {"era": "Late 1990s", "pattern": "1 AB / 12345", "description": "Transitional stacked code/region over serial digits"},
    {"era": "2002-2025", "pattern": "(code) [Amharic] [Letter] 12345 [Region]", "description": "Circled 1-5 + Amharic region + optional prefix letter + 5-6 digits + stacked Latin region"},
    {"era": "2025-present", "pattern": "ETH/ኢት ABC 1234", "description": "Directive 1050/2025 unified national plate (no regional code)"},
]

# Precompiled regexes
_RE_CJK_AND_NOISE = re.compile(r"[^\x20-\x7E\u1200-\u137F]+")
_RE_NEW_UNIFIED = re.compile(r"^(?:ETH|ET)?([A-Z]{3})(\d{4})$")
_RE_NEW_MOTORCYCLE = re.compile(r"^(?:ETH|ET)?([A-Z]{3})(\d{3})$")
_RE_PREFIXED_REGIONAL_WITH_HINT = re.compile(r"^([A-Z])(\d{5,6})$")


def strip_non_plate_chars(text: str) -> str:
    """Remove CJK hallucinations (e.g. '京'), punctuation, and whitespace; keep ASCII alnum."""
    if not text:
        return ""
    cleaned = _RE_CJK_AND_NOISE.sub("", text)
    return "".join(ch for ch in cleaned.upper() if ch.isascii() and ch.isalnum())


def normalize_amharic_region(text: str) -> str:
    """Map Ge'ez/Amharic regional abbreviations to their 2-letter Latin region code."""
    if not text:
        return ""
    compact = re.sub(r"[\s/]+", "", text)
    for code, info in REGIONS.items():
        for amh in info["amharic"]:
            token = re.sub(r"[\s/]+", "", amh)
            if token and token in compact:
                return code
    return ""


def normalize_region_code(code: str) -> str:
    raw = (code or "").upper().strip()
    if raw in REGIONS:
        return raw
    if raw in REGION_ALIAS_MAP and raw != "AB":
        return REGION_ALIAS_MAP[raw]
    reversed_code = raw[::-1]
    if reversed_code in REGIONS:
        return reversed_code
    if reversed_code in REGION_ALIAS_MAP and reversed_code != "AB":
        return REGION_ALIAS_MAP[reversed_code]
    return ""


def _resolve_region(code: str, allow_single_a: bool = False) -> str:
    raw = (code or "").upper().strip()
    if not raw:
        return ""
    normalized = normalize_region_code(raw)
    if normalized:
        return normalized
    if allow_single_a and raw in {"A", "1", "0"}:
        # Stacked Addis Ababa "A/A" frequently gets read as single "A" or "1" on IR cameras
        return "AA"
    if len(raw) == 2 and raw == "A0":
        return "AA"
    if len(raw) == 2 and raw == "A1":
        return "AA"
    if len(raw) == 2 and raw == "AA":
        return "AA"
    return ""


def _strip_emblem_noise(prefix: str, has_aa_right: bool) -> str:
    """Strip common misreads of the left stacked Amharic emblem (አአ / ኢት).

    For example on Addis Ababa plates:
      - 'ORA70124A' -> emblem 'አአ' was read as 'OR', serial is 'A70124', right is 'AA'
      - 'ORB23250A' -> emblem 'አአ' was read as 'OR', serial is 'B23250', right is 'AA'
      - '6AB23250A0' -> emblem was read as '6A', serial is 'B23250', right is 'AA'
      - '9AAAAC78499' -> emblem was read as '9AAAA', serial is 'C78499'
      - 'HB20367AA' -> emblem 'ኢት' was read as 'H', serial is 'B20367', right is 'AA'
    """
    p = prefix.upper()
    if not p:
        return ""
    # Only strip OR/OA/R/etc. as emblem noise when we have strong evidence of a trailing AA/A
    if has_aa_right and p in {"OR", "OA", "OT", "RA", "RB", "H", "O", "R", "6A", "9A", "9AA", "9AAA", "9AAAA", "AAA", "AA", "A"}:
        return ""
    if p in {"H", "O", "R", "6A", "9A", "9AA", "9AAA", "9AAAA", "AAA"}:
        return ""
    return p


def build_ethiopian_result(
    *,
    canonical_plate: str,
    raw_cleaned: str,
    format_version: str,
    category_code: str = "",
    region_code: str = "",
    prefix_letter: str = "",
    digits: str = "",
    color: str = "",
    notes: str = "",
    is_valid: bool = True,
) -> dict[str, Any]:
    cat_info = VEHICLE_CATEGORIES.get(category_code) or SPECIAL_CATEGORIES.get(category_code) or {}
    reg_info = REGIONS.get(region_code) or {}
    cat_amharic = cat_info.get("amharic", "") if isinstance(cat_info, dict) else ""
    reg_amharic_values = reg_info.get("amharic", []) if isinstance(reg_info, dict) else []
    reg_amharic = reg_amharic_values[0] if reg_amharic_values else ""
    nums = digits or "".join(c for c in canonical_plate if c.isdigit())
    if format_version in {"new_unified", "new_motorcycle"}:
        reg_amharic = "ኢት"
        eth_plate_reading = f"{prefix_letter} {nums}" if prefix_letter else nums
    elif region_code:
        eth_plate_reading = f"{reg_amharic} / {prefix_letter or ''} {nums}".strip()
    else:
        eth_plate_reading = f"{prefix_letter or ''} {nums}".strip()
    letters = "".join(c for c in canonical_plate if c.isalpha())

    parts: list[str] = []
    if category_code:
        parts.append(f"Code {category_code} ({cat_info.get('name', category_code)})")
    if region_code:
        parts.append(f"{region_code} ({reg_info.get('name', region_code)})")
    if format_version == "new_unified":
        parts.append("New ETH 2025+")
    elif format_version == "new_motorcycle":
        parts.append("New Motorcycle")
    elif format_version == "regional_standard":
        parts.append("Regional (2002-2025)")

    return {
        "raw_cleaned": raw_cleaned,
        "canonical_plate": canonical_plate,
        "format_version": format_version,
        "category_code": category_code,
        "category_name": cat_info.get("name", ""),
        "category_name_amharic": cat_amharic,
        "region_code": region_code,
        "region_name": reg_info.get("name", ""),
        "region_name_amharic": reg_amharic,
        "prefix_letter": prefix_letter,
        "digits": nums,
        "letters": letters,
        "bilingual_plate_reading": f"{canonical_plate} / {eth_plate_reading}",
        "color": color or cat_info.get("color", ""),
        "is_valid_ethiopian": is_valid,
        "summary": " · ".join(parts),
        "notes": notes,
    }


def parse_ethiopian_plate(
    raw_text: str,
    *,
    category_hint: str = "",
    region_hint: str = "",
    color_hint: str = "",
    format_hint: str = "",
) -> dict[str, Any]:
    """Parse only current regional and unified Ethiopian vehicle plate formats."""
    amharic_region = normalize_amharic_region(raw_text)
    cleaned = strip_non_plate_chars(raw_text)
    cat_hint = str(category_hint or "").strip().upper()
    if cat_hint not in VEHICLE_CATEGORIES and cat_hint not in SPECIAL_CATEGORIES:
        cat_hint = ""
    reg_hint = _resolve_region(region_hint) or amharic_region
    color_clean = str(color_hint or "").strip().lower()
    fmt_hint = str(format_hint or "").strip().lower()

    if not cleaned:
        return build_ethiopian_result(
            canonical_plate="",
            raw_cleaned="",
            format_version="unknown",
            category_code=cat_hint,
            region_code=reg_hint,
            color=color_clean,
            is_valid=False,
        )

    # 1. Check specifically for current regional Addis Ababa IR noise pattern:
    #    e.g. '6AB23250A0', 'ORB23250A', 'ORA70124A', 'ORA86880A', 'HB20367AA', '9AAAAC78499', 'AB659491'
    #    where left side has noise from circled digit + stacked Amharic emblem (አአ / ኢት)
    #    and right side has stacked AA (often misread as A, 1, 0, A0, A1).
    #    Accept emblem-noise corrections only when a regional code can be recovered.
    special_aa = re.match(
        r"^(?:[1-69])?(9AAAA|9AAA|9AA4|AAAA|AAA|OR|OA|OT|RA|RB|AA|A|H|O|R)?([A-Z])(\d{5})(AA|A0|A1|A|1)?$",
        cleaned,
    )
    if special_aa and len(cleaned) >= 6:
        noise_tok, prefix_ch, digits_5, right_tok = special_aa.groups()
        unambiguous_noise = bool(noise_tok and noise_tok in {"9AAAA", "9AAA", "9AA4", "AAAA", "AAA"})
        if right_tok or unambiguous_noise:
            cat_code = cat_hint
            if not cat_code and cleaned[0] in {"1", "2", "3", "4", "5"} and not _RE_NEW_UNIFIED.match(cleaned):
                cat_code = cleaned[0]
            region = "AA" if right_tok in {"AA", "A0", "A1", "A", "1"} else reg_hint
            if region:
                canonical = f"{prefix_ch}{digits_5}{region}"
                note = f"Normalized from {cleaned}" if (right_tok in {"1", "A0", "A1"} or cleaned != canonical) else ""
                return build_ethiopian_result(
                    canonical_plate=canonical,
                    raw_cleaned=cleaned,
                    format_version="regional_standard",
                    category_code=cat_code,
                    region_code=region,
                    prefix_letter=prefix_ch,
                    digits=digits_5,
                    color=color_clean,
                    notes=note,
                    is_valid=True,
                )

    # 2. Recent regional plate: serial followed by the two-letter stacked region code.
    reg_any = re.match(
        r"^([1-5])?([A-Z])(\d{5,6})([A-Z]{2})$",
        cleaned,
    )
    if reg_any:
        cat_num, prefix_ch, digits_s, right_raw = reg_any.groups()
        region = _resolve_region(right_raw)
        if region and region != "ET":
            cat_code = cat_hint or (cat_num or "")
            return build_ethiopian_result(
                canonical_plate=f"{prefix_ch}{digits_s}{region}",
                raw_cleaned=cleaned,
                format_version="regional_standard",
                category_code=cat_code,
                region_code=region,
                prefix_letter=prefix_ch,
                digits=digits_s,
                color=color_clean,
                is_valid=True,
            )

    # A circled private-vehicle category "2" is sometimes recognized as O/0.
    # Treat that marker as category metadata only when the remaining regional
    # serial and suffix form an otherwise exact plate.
    uncertain_private_category = re.match(
        r"^[O0]([A-Z])(\d{5,6})([A-Z]{2})$",
        cleaned,
    )
    if uncertain_private_category:
        prefix_ch, digits_s, right_raw = uncertain_private_category.groups()
        region = _resolve_region(right_raw)
        if region:
            return build_ethiopian_result(
                canonical_plate=f"{prefix_ch}{digits_s}{region}",
                raw_cleaned=cleaned,
                format_version="regional_standard",
                category_code=cat_hint or "2",
                region_code=region,
                prefix_letter=prefix_ch,
                digits=digits_s,
                color=color_clean,
                notes="Circled category marker O/0 interpreted as code 2 from regional plate layout",
                is_valid=True,
            )

    # 3. New unified national plate (Directive No. 1050/2025): 3 letters + 4 digits.
    new_match = _RE_NEW_UNIFIED.match(cleaned)
    if new_match and fmt_hint != "regional":
        letters3, digits4 = new_match.groups()
        cat_code = cat_hint
        if not cat_code and "green" in color_clean:
            cat_code = "EV"
        elif not cat_code and "red" in color_clean:
            cat_code = "1"
        return build_ethiopian_result(
            canonical_plate=f"{letters3}{digits4}",
            raw_cleaned=cleaned,
            format_version="new_unified",
            category_code=cat_code,
            region_code="ET",
            prefix_letter=letters3,
            digits=digits4,
            color=color_clean,
            notes="Unified ETH national format",
            is_valid=True,
        )

    # 4. New unified motorcycle format: 3 letters + 3 digits.
    mc_match = _RE_NEW_MOTORCYCLE.match(cleaned)
    if mc_match:
        letters3, digits3 = mc_match.groups()
        return build_ethiopian_result(
            canonical_plate=f"{letters3}{digits3}",
            raw_cleaned=cleaned,
            format_version="new_motorcycle",
            category_code=cat_hint or "MC",
            region_code="ET",
            prefix_letter=letters3,
            digits=digits3,
            color=color_clean or "red on white",
            is_valid=True,
        )

    # A regional serial is accepted without its Latin suffix only when an Amharic
    # region marker was read from the same plate image.
    regional_with_hint = _RE_PREFIXED_REGIONAL_WITH_HINT.match(cleaned)
    if regional_with_hint and reg_hint:
        prefix_ch, digits_s = regional_with_hint.groups()
        canonical = f"{prefix_ch}{digits_s}{reg_hint}"
        return build_ethiopian_result(
            canonical_plate=canonical,
            raw_cleaned=cleaned,
            format_version="regional_standard",
            category_code=cat_hint,
            region_code=reg_hint,
            prefix_letter=prefix_ch,
            digits=digits_s,
            color=color_clean,
            is_valid=True,
        )

    # Everything except recent regional and new national formats is rejected.
    return build_ethiopian_result(
        canonical_plate=cleaned,
        raw_cleaned=cleaned,
        format_version="unknown",
        category_code=cat_hint,
        region_code=reg_hint,
        color=color_clean,
        is_valid=False,
    )


def score_ocr_candidate(text: str, confidence: float) -> float:
    """Rank PaddleOCR detections, favoring valid Ethiopian plate formats."""
    parsed = parse_ethiopian_plate(text)
    bonus = 0.0
    if parsed["is_valid_ethiopian"]:
        if parsed["format_version"] in {"new_unified", "new_motorcycle"}:
            bonus = 0.25
        elif parsed["format_version"] == "regional_standard":
            bonus = 0.22 if parsed["region_code"] else 0.15
        else:
            bonus = 0.12
    return confidence + bonus


def build_qwen_prompt(is_crop: bool = True) -> str:
    """Concise guidance for the two currently supported Ethiopian plate families."""
    target_desc = "this cropped Ethiopian license plate" if is_crop else "the Ethiopian vehicle license plate in this photo"
    return (
        f"Read {target_desc}. Recognize only the two current Ethiopian plate families; ignore pre-2003, diplomatic, police, defense, trailer, and temporary plates.\n"
        "New unified plates (Directive 1050/2025): a left ETH/ኢት identifier and a main serial of 3 Latin letters + 4 digits; new motorcycles use 3 letters + 3 digits. There is no regional suffix.\n"
        "Recent regional plates (2002-2025): the far left has a circled vehicle-category digit (1=taxi, 2=private, 3=commercial, 4=government, 5=aid/NGO), followed by an Amharic region marker; the main serial is a Latin letter plus 5-6 digits; the right edge has a two-letter Latin region code, often stacked vertically. The circled code is NOT part of the serial. If OCR reads the circled 2 as O/0, treat it as category 2 only when the circle is at the far left and the remaining plate is a valid regional serial. Read stacked letters strictly TOP TO BOTTOM, never bottom to top (O above R is OR; A above M is AM). The Amharic marker ኦሮ means Oromia/OR and is region information, not serial text; አአ means Addis Ababa/AA. Keep the left Amharic emblem separate from the serial.\n"
        "Use plate/text color only when color is visibly distinguishable. Infrared or monochrome images cannot establish the original color; return empty color rather than guessing. Use a clear circled category digit as the primary ownership clue and color only as supporting evidence.\n"
        "Read the full plate left-to-right, while reading vertically stacked region letters top-to-bottom. Return a plate only when its full serial matches a supported format; never guess from unrelated text.\n"
        'Return JSON ONLY with string fields: "plate_text" (main serial and, for regional plates, Latin region suffix; no spaces or Amharic), '
        '"category_code" (1-5, EV, MC, PD, or ""), '
        '"region_code" (AA, OR, AM, TG, SM, AF, BG, GM, HR, DR, SN, SD, SW, CN, SE, ET, or ""), '
        '"prefix_letter" (leading Latin letters of serial), '
        '"digits" (serial digits), '
        '"format_version" ("new_unified", "new_motorcycle", "regional_standard", or "unknown"), '
        '"color" (e.g. "white/black", "white/blue", "white/red", "white/green", "green", "orange", or ""). '
        "If unreadable, return empty strings instead of guessing."
    )


def get_reference_catalog() -> dict[str, Any]:
    """Return only plate families supported by OCR for the UI reference modal."""
    return {
        "categories": VEHICLE_CATEGORIES,
        "special_categories": {
            code: info for code, info in SPECIAL_CATEGORIES.items() if code in {"EV", "MC", "PD"}
        },
        "regions": REGIONS,
        "new_system": NEW_SYSTEM_SUMMARY,
        "historical_formats": [
            item for item in HISTORICAL_FORMATS if item["era"] in {"2002-2025", "2025-present"}
        ],
    }

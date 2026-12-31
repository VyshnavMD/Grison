"""Conservative data cleaning, mojibake repair, paragraph dedup, and science filter for Grison R5.

Design principles (Phase 3):
- Reversible mojibake repair only: attempts cp1252/latin-1 -> utf-8 round-trip only when
  verified mojibake markers are present, rejects any decode that adds U+FFFD or fails to
  strictly reduce mojibake markers, and leaves clean Unicode/equations/₹/×/÷ untouched.
- Removes navigation boilerplate, HTML debris, citation spam (`[12]`, `Retrieved ...`,
  `ISBN ...` tails), malformed table rows, and known download-paywall spam lines.
- Preserves meaningful Markdown (`**bold**`, headings, code fences), equations, units,
  Unicode math symbols, and legitimate punctuation.
- Provides normalized paragraph fingerprinting for near-duplicate paragraph detection.
- Science classifier covers biology, physics, chemistry, astronomy, Earth science,
  computing, and everyday mechanisms; prefers causal/explanatory prose and rejects
  keyword-only lists, indexes, and spam.
"""

from __future__ import annotations

import hashlib
import html
import re
from collections import Counter

# Verified UTF-8-as-CP1252/Latin-1 double-encoding markers (never matches valid English or ₹/×/÷).
_MOJIBAKE_STR_RE = re.compile(
    r"â€™|â€œ|â€\x9d|â€˜|â€”|â€“|â€¦|â€¢|â€\s|"
    r"Ã©|Ã¨|Ãª|Ã¡|Ã |Ã¢|Ã³|Ã²|Ã´|Ã¶|Ã¼|Ã±|Ã§|Ã­|Ã®|Ã¯|Ãº|Ã»|"
    r"Â©|Â®|Â°|Â·|Â±|Â½|Â¼|Â¾|Â\u00a0|âˆš|â‰¤|â‰¥|â‰ |â†’|âˆž|âˆ’|â‚¹"
)

_HTML_TAG_RE = re.compile(r"</?(?:div|span|table|thead|tbody|tfoot|tr|td|th|script|style|nav|footer|header|aside|form|button|input|iframe|svg|img|br|hr|p|a|ul|ol|li|font|center)\b[^>]*>", re.I)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_SPAM_LINE_RE = re.compile(
    r"(?:please\s+boost\s+your\s+plan\s+to\s+download|"
    r"upgrade\s+(?:your\s+)?(?:plan|account)\s+to\s+(?:download|continue|read)|"
    r"subscribe\s+to\s+our\s+newsletter|"
    r"sign\s+up\s+for\s+our\s+(?:free\s+)?newsletter|"
    r"accept\s+(?:all\s+)?cookies|cookies?\s+policy|privacy\s+policy|"
    r"all\s+rights\s+reserved\.?|terms\s+(?:of\s+service|and\s+conditions)|"
    r"click\s+here\s+to\s+(?:read|download|subscribe|learn)\s+more|"
    r"skip\s+to\s+(?:main\s+)?content|toggle\s+navigation|"
    r"table\s+of\s+contents\s*$)",
    re.I,
)
_NAV_BREADCRUMB_RE = re.compile(r"^(?:home\s*[>/»|]\s*){1,}[^\n]{0,120}$", re.I)
_ESSAY_MILL_DOC_RE = re.compile(
    r"(?:please\s+boost\s+your\s+plan\s+to\s+download\s+papers|"
    r"essay\s+writing\s+service|buy\s+(?:custom\s+)?essays?|order\s+now\s+for\s+plagiarism[- ]free|"
    r"\b(?:module|unit|week)\s+\d+\s+(?:case|slp|session\s+long)\s+assignment\b.{0,120}\bname\s+of\s+the\s+(?:writer|student)\b|"
    r"\bname\s+of\s+the\s+writer\s*:?\s*\n.{0,120}\bname\s+of\s+the\s+institution\b|"
    r"\bcourse\s+name\s*:\s*[^\n]{2,80}\n\s*(?:instructor|professor|tutor)\s*:|"
    r"download\s+this\s+(?:essay|term\s+paper|research\s+paper)\s+for\s+free|"
    r"get\s+your\s+custom\s+(?:essay|paper)\s+written)",
    re.I | re.S,
)
_WIKI_CITE_BRACKET_RE = re.compile(r"\[(?:\d{1,3}|citation needed|edit|verify|clarification needed)\]", re.I)
_RETRIEVED_LINE_RE = re.compile(r"\bRetrieved\s+(?:on\s+)?(?:\d{1,2}\s+[A-Z][a-z]+\s+\d{4}|[A-Z][a-z]+\s+\d{1,2},?\s+\d{4})\b")
_ISBN_SPAM_RE = re.compile(r"\bISBN(?:-1[03])?:?\s*[\dXx\-]{10,17}\b")
_WIKI_FOOTER_RE = re.compile(r"\n{1,2}(?:References|External links|See also|Further reading|Notes and references)\s*\n.*", re.S)
_MALFORMED_TABLE_LINE_RE = re.compile(r"^\s*\|?(?:[^|\n]*\|){4,}[^|\n]*\|?\s*$")
_MULTI_CARET_RE = re.compile(r"^\s*\^\s+[a-z0-9]\s+.*$", re.I)
_SPACE_RUN_RE = re.compile(r"[ \t]{2,}")

# Science domain taxonomy (7 subdomains requested in Phase 3)
SCIENCE_TOPICS: dict[str, re.Pattern[str]] = {
    "biology": re.compile(
        r"\b(cell|cells|mitosis|meiosis|photosynthesis|chlorophyll|dna|rna|chromosome|gene|genes|genetic|evolution|"
        r"natural selection|ecosystem|food web|organism|bacteria|virus|enzyme|protein|respiration|membrane|"
        r"neuron|immune system|hormone|species|adaptation|homeostasis|mitochondria|ribosome|biodiversity)\b",
        re.I,
    ),
    "physics": re.compile(
        r"\b(force|gravity|gravitational|velocity|acceleration|momentum|friction|inertia|newton|energy|"
        r"kinetic|potential energy|thermodynamics|entropy|wave|wavelength|frequency|electromagnetic|photon|"
        r"magnetic field|electric current|voltage|resistance|circuit|optics|refraction|reflection|quantum|pressure|density|buoyancy)\b",
        re.I,
    ),
    "chemistry": re.compile(
        r"\b(atom|atoms|atomic|molecule|molecules|element|periodic table|proton|neutron|electron|isotope|"
        r"chemical reaction|covalent|ionic|bond|acid|base|ph\b|oxidation|reduction|catalyst|molar|"
        r"solution|solvent|solute|compound|mixture|gas law|evaporation|condensation|combustion|polymer|valence)\b",
        re.I,
    ),
    "astronomy": re.compile(
        r"\b(solar system|planet|planets|orbit|orbital|galaxy|galaxies|star|stars|supernova|black hole|"
        r"nebula|comet|asteroid|eclipse|lunar|moon|sun|light-year|constellation|telescope|exoplanet|cosmology|big bang)\b",
        re.I,
    ),
    "earth_science": re.compile(
        r"\b(plate tectonics|earthquake|volcano|magma|erosion|weathering|sedimentary|igneous|metamorphic|"
        r"atmosphere|troposphere|stratosphere|climate|weather|water cycle|precipitation|evaporation|greenhouse effect|"
        r"fossil|mineral|glacier|ocean current|soil|biosphere|geology|seismic|mantle|crust)\b",
        re.I,
    ),
    "computing": re.compile(
        r"\b(algorithm|algorithms|binary|bit|byte|cpu|processor|memory|ram|transistor|logic gate|compiler|"
        r"operating system|network|packet|protocol|encryption|hash function|database|data structure|complexity|"
        r"recursion|pointer|cache|thread|process|distributed system|bandwidth|latency)\b",
        re.I,
    ),
    "everyday_mechanisms": re.compile(
        r"\b(lever|pulley|gear|gears|wedge|inclined plane|wheel and axle|engine|piston|turbine|refrigerator|"
        r"microwave|battery|transformer|motor|generator|brake|lens|camera|thermometer|barometer|insulation|"
        r"convection|conduction|radiation|siphon|pump|valve|thermostat)\b",
        re.I,
    ),
}
_EXPLAIN_RE = re.compile(
    r"\b(because|therefore|causes?|results? in|leads? to|occurs? when|happens? when|works? by|"
    r"is defined as|refers? to|is composed of|consists? of|for example|such as|in other words|"
    r"step \d+|as a result|consequently|allows? |prevents? |increases? |decreases? |converts? )\b",
    re.I,
)
_BAD_SCIENCE_CONTEXT_RE = re.compile(
    r"\b(horoscope|astrology|zodiac|tarot|healing crystal|chakra|manifesting|miracle cure|weight loss pill|"
    r"crypto|forex|betting|casino|essay writing service|assignment help|buy essays?)\b",
    re.I,
)


def _mojibake_count(text: str) -> int:
    return len(_MOJIBAKE_STR_RE.findall(text))


def repair_mojibake_conservative(text: str) -> tuple[str, bool]:
    """Conservatively repair UTF-8-decoded-as-CP1252/Latin-1 mojibake.

    Only applies when verified mojibake sequences appear, tries full-text and per-line
    reversible decode, refuses any change that introduces U+FFFD or fails to strictly
    reduce the mojibake marker count. Leaves legitimate Unicode (₹, ×, ÷, —, “”) intact.
    """
    before = _mojibake_count(text)
    if before == 0:
        return text, False

    def _try_fix(seg: str) -> str | None:
        seg_hits = _mojibake_count(seg)
        if seg_hits == 0:
            return None
        for enc in ("cp1252", "latin-1"):
            try:
                cand = seg.encode(enc, errors="strict").decode("utf-8", errors="strict")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            if "\ufffd" in cand and "\ufffd" not in seg:
                continue
            if _mojibake_count(cand) < seg_hits:
                return cand
        return None

    whole = _try_fix(text)
    if whole is not None and _mojibake_count(whole) < before:
        return whole, True

    # Fall back to line-by-line, then span-by-span repair (handles mixed clean ₹/×/÷ + corrupted â€™ on the same line!)
    changed = False
    out_lines = []
    for line in text.splitlines(keepends=True):
        fx = _try_fix(line)
        if fx is not None:
            out_lines.append(fx)
            changed = True
            continue
        if _mojibake_count(line) > 0:
            def _fix_span(m: re.Match[str]) -> str:
                tok = m.group(0)
                sp = _try_fix(tok)
                if sp is not None:
                    return sp
                # For 3-char CP1252 sequences whose 3rd byte was mapped to raw C1 control (e.g. \x9d -> U+009D)
                try:
                    cand = tok.encode("latin-1", errors="strict").decode("utf-8", errors="strict")
                    if "\ufffd" not in cand and _mojibake_count(cand) == 0:
                        return cand
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
                # Handle mixed CP1252 + C1 bytes like `â€\x9d` -> `”`
                try:
                    b = bytearray()
                    for ch in tok:
                        try:
                            b.extend(ch.encode("cp1252", errors="strict"))
                        except UnicodeEncodeError:
                            b.extend(ch.encode("latin-1", errors="strict"))
                    cand = b.decode("utf-8", errors="strict")
                    if "\ufffd" not in cand and _mojibake_count(cand) == 0:
                        return cand
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
                return tok
            fixed_line = _MOJIBAKE_STR_RE.sub(_fix_span, line)
            if fixed_line != line and _mojibake_count(fixed_line) < _mojibake_count(line):
                out_lines.append(fixed_line)
                changed = True
                continue
        out_lines.append(line)
    if not changed:
        return text, False
    joined = "".join(out_lines)
    if _mojibake_count(joined) < before:
        return joined, True
    return text, False


def _is_malformed_table_para(para: str) -> bool:
    lines = [ln for ln in para.splitlines() if ln.strip()]
    if not lines:
        return False
    # Preserve legitimate small Markdown tables that have a clean header separator (`| --- |`)!
    if any(re.match(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$", ln) for ln in lines):
        return False
    pipe_lines = sum(1 for ln in lines if _MALFORMED_TABLE_LINE_RE.match(ln))
    if pipe_lines >= 2 and pipe_lines / len(lines) >= 0.5:
        return True
    if len(lines) == 1 and len(para) < 300 and para.count("|") >= 5:
        return True
    return False


def clean_document_r5(text: str, source: str) -> tuple[str, dict[str, int]]:
    """Apply conservative R5 cleaning while preserving Markdown, equations, units & Unicode.

    Returns (cleaned_text, stats_dict).
    """
    stats = Counter()
    if not text:
        return "", dict(stats)

    s = text.replace("\r\n", "\n").replace("\r", "\n")

    # 0. Doc-level essay-mill / assignment-farm spam rejection (drops whole doc, not just header line)
    if source in ("dclm", "fineweb-edu", "fineweb_general", "fineweb_science") and _ESSAY_MILL_DOC_RE.search(s[:2000]):
        stats["essay_mill_doc_dropped"] += 1
        return "", dict(stats)

    # 1. Conservative HTML entity decode & HTML debris removal (for web/wiki sources, NOT code-heavy docs unless tags appear)
    if source in ("dclm", "fineweb-edu", "fineweb_general", "fineweb_science", "wiki_en", "simple_wiki", "openstax"):
        if _HTML_COMMENT_RE.search(s):
            s = _HTML_COMMENT_RE.sub("", s)
            stats["html_comments_removed"] += 1
        if _HTML_TAG_RE.search(s):
            s = _HTML_TAG_RE.sub(" ", s)
            stats["html_tags_removed"] += 1
        if "&" in s and re.search(r"&(?:nbsp|amp|quot|lt|gt|apos|#\d+|#x[0-9a-f]+);", s, re.I):
            s = html.unescape(s)
            stats["html_entities_decoded"] += 1

    # 2. Wiki footer sections (References / External links / See also / Further reading)
    if source in ("wiki_en", "simple_wiki"):
        mw = _WIKI_FOOTER_RE.search(s)
        if mw:
            s = s[: mw.start()].rstrip()
            stats["wiki_footer_trimmed"] += 1

    # 3. Reversible mojibake repair
    s, fixed_m = repair_mojibake_conservative(s)
    if fixed_m:
        stats["mojibake_repaired"] += 1

    # 4. Paragraph & line-level filtering (preserve fenced code blocks verbatim!)
    raw_paras = re.split(r"\n{2,}", s)
    kept_paras: list[str] = []
    in_fence = False
    for raw_p in raw_paras:
        p = raw_p.strip()
        if not p:
            continue
        fence_toggles = p.count("```")
        if in_fence or fence_toggles > 0:
            # Preserve code fences & legitimate Markdown blocks verbatim!
            kept_paras.append(p)
            if fence_toggles % 2 == 1:
                in_fence = not in_fence
            continue

        if _is_malformed_table_para(p):
            stats["malformed_tables_removed"] += 1
            continue

        # Check spam/nav lines inside paragraph
        out_lines = []
        cite_removed_here = 0
        for line in p.splitlines():
            ls = line.strip()
            if not ls:
                continue
            if _MULTI_CARET_RE.match(ls):
                stats["wiki_caret_lines_removed"] += 1
                continue
            if len(ls) < 220 and _SPAM_LINE_RE.search(ls):
                stats["spam_nav_lines_removed"] += 1
                continue
            if _NAV_BREADCRUMB_RE.match(ls):
                stats["nav_breadcrumbs_removed"] += 1
                continue
            # Remove wiki-style `[12]`, `[citation needed]` markers (keep `[a, b]` or math arrays!)
            if _WIKI_CITE_BRACKET_RE.search(ls):
                ls, n_sub = _WIKI_CITE_BRACKET_RE.subn("", ls)
                cite_removed_here += n_sub
            if source in ("wiki_en", "simple_wiki", "fineweb-edu", "fineweb_general", "fineweb_science", "dclm"):
                if len(ls) < 240 and _RETRIEVED_LINE_RE.search(ls):
                    stats["retrieved_lines_removed"] += 1
                    continue
                if len(ls) < 160 and _ISBN_SPAM_RE.search(ls) and ls.count("ISBN") >= 1 and len(ls.split()) <= 16:
                    stats["isbn_lines_removed"] += 1
                    continue
            # Collapse interior double-spaces (NOT leading indentation!)
            m_lead = len(ls) - len(ls.lstrip(" "))
            ls_clean = (" " * m_lead) + _SPACE_RUN_RE.sub(" ", ls[m_lead:]).strip()
            if ls_clean:
                out_lines.append(ls_clean)
        if cite_removed_here:
            stats["cite_brackets_removed"] += cite_removed_here
        if out_lines:
            kept_paras.append("\n".join(out_lines))

    cleaned = "\n\n".join(kept_paras).strip()
    return cleaned, dict(stats)


def paragraph_fingerprint(para: str, min_chars: int = 120) -> str | None:
    """Normalized SHA-1 fingerprint for near-duplicate/exact paragraph detection."""
    norm = re.sub(r"[^a-z0-9\s]", "", para.lower())
    norm = " ".join(norm.split())
    if len(norm) < min_chars:
        return None
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def detect_repeated_paragraphs(
    text: str,
    seen_para_fps: set[str],
    min_chars: int = 120,
    max_dup_frac: float = 0.50,
) -> tuple[bool, int, int]:
    """Check whether a document's long paragraphs repeat previously seen boilerplate/near-dups.

    Returns (is_dup_doc, n_dup_paras, n_long_paras). Does NOT mutate `seen_para_fps` when rejected.
    """
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    fps: list[str] = []
    for p in paras:
        fp = paragraph_fingerprint(p, min_chars=min_chars)
        if fp is not None:
            fps.append(fp)
    if not fps:
        return False, 0, 0
    dup = sum(1 for fp in fps if fp in seen_para_fps)
    is_dup = (dup >= 2 and dup / len(fps) >= max_dup_frac) or (len(fps) >= 1 and dup == len(fps))
    if not is_dup:
        seen_para_fps.update(fps)
    return is_dup, dup, len(fps)


def classify_science_passage(text: str) -> tuple[bool, dict]:
    """Classify accessible, explanatory science text while rejecting keyword lists & spam.

    Covers biology, physics, chemistry, astronomy, Earth science, computing, and everyday mechanisms.
    """
    if not text or len(text) < 250:
        return False, {"reason": "too_short"}
    if _BAD_SCIENCE_CONTEXT_RE.search(text):
        return False, {"reason": "bad_context"}

    words = text.split()
    n_words = len(words)
    if n_words < 55:
        return False, {"reason": "few_words"}

    # Reject list/index/glossary-only keyword dumps (high punctuation/newline ratio, low sentence structure)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullet_lines = sum(1 for ln in lines if re.match(r"^(?:[-*•]|\d+[.)])\s+", ln))
    if lines and bullet_lines / len(lines) > 0.55:
        return False, {"reason": "list_heavy"}

    sents = [s for s in re.split(r"[.!?]+(?:\s+|$)", text) if len(s.split()) >= 6]
    if len(sents) < 3:
        return False, {"reason": "insufficient_sentences"}

    topic_hits: dict[str, int] = {}
    unique_terms: set[str] = set()
    for topic, rx in SCIENCE_TOPICS.items():
        matches = [m.group(0).lower() for m in rx.finditer(text)]
        if matches:
            topic_hits[topic] = len(matches)
            unique_terms.update(matches)

    total_hits = sum(topic_hits.values())
    if len(unique_terms) < 2 or total_hits < 3:
        return False, {"reason": "low_science_signal", "unique_terms": len(unique_terms), "total_hits": total_hits}

    # Require genuine explanatory / causal prose (not just keyword occurrences in a catalog/syllabus!)
    explain_hits = len(_EXPLAIN_RE.findall(text))
    if explain_hits < 2:
        return False, {"reason": "lacks_explanation", "explain_hits": explain_hits}

    # Avoid overly dense research-paper jargon walls (excessive citations/LaTeX macros per 100 words)
    jargon_density = len(re.findall(r"\\(?:frac|int|sum|partial|nabla|mathcal|mathbb)\b|\b(?:et al\.|doi:|arxiv:)\b", text, re.I))
    if jargon_density >= 5:
        return False, {"reason": "too_technical", "jargon_density": jargon_density}

    primary_topic = max(topic_hits, key=lambda k: topic_hits[k])
    return True, {
        "reason": "ok",
        "primary_topic": primary_topic,
        "topic_hits": topic_hits,
        "unique_terms": len(unique_terms),
        "explain_hits": explain_hits,
    }

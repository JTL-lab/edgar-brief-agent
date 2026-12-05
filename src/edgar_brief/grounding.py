"""Deterministic verification of every cited claim.

An LLM can produce a convincing quote that is not in the source. This
module checks each quote against the passages the agent actually
retrieved, builds a link that opens the filing at the quote, and flags
specifics (numbers, names) that the cited passage does not contain. 
It uses plain string matching, so results are reproducible and free.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any
from urllib.parse import quote as url_quote

from edgar_brief.ingestion import SECTIONS
from edgar_brief.schemas import (
    AccountBrief,
    EvidenceCheck,
    OutreachEmail,
    Priority,
)

APPROXIMATE_THRESHOLD = 0.85
_FRAGMENT_WORDS = 5

_QUOTE_CHARS = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "‐": "-",
        "‑": "-",
        "–": "-",
        "—": "-",
        " ": " ",
    }
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD = re.compile(r"[A-Za-z][A-Za-z&'\-]*")
_SENTENCE_START = re.compile(r"(?:^|[.!?:;]\s+)[\"'(]*$")


def normalize(text: str) -> str:
    """Lower-case and unify quotes, dashes, and whitespace.

    Typography differs between a filing and a model's copy of it (curly
    versus straight quotes, line breaks), and those differences should
    not count as a mismatch.
    """
    text = text.translate(_QUOTE_CHARS).lower()
    text = text.replace("...", " ").replace("…", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \"'")


def quote_coverage(quote: str, passage: str) -> float:
    """Share of ``quote`` found as one contiguous run in ``passage``.

    Returns 1.0 for an exact (normalised) substring. Otherwise returns
    the length of the longest common run divided by the quote length,
    which stays high for a quote with a dropped word at either end and
    falls quickly for a paraphrase.
    """
    needle = normalize(quote)
    haystack = normalize(passage)
    if not needle:
        return 0.0
    if needle in haystack:
        return 1.0
    matcher = SequenceMatcher(None, needle, haystack, autojunk=False)
    match = matcher.find_longest_match(0, len(needle), 0, len(haystack))
    return match.size / len(needle)


def _status(coverage: float) -> str:
    """Map a coverage score to a verification status."""
    if coverage >= 1.0:
        return "verbatim"
    if coverage >= APPROXIMATE_THRESHOLD:
        return "approximate"
    return "unsupported"


def locate_quote(quote: str, passage: str) -> tuple[int, int] | None:
    """Find where ``quote`` sits in the original ``passage`` text.

    Matching ignores case, whitespace runs, and quote or dash style, but
    the returned offsets index the untouched passage, so the caller can
    highlight or copy the filing's own wording.

    Returns:
        ``(start, end)`` character offsets, or ``None`` if not found.
    """
    words = normalize(quote).split()
    if not words:
        return None
    parts = []
    for word in words:
        escaped = re.escape(word)
        escaped = escaped.replace("'", "['‘’]")
        escaped = escaped.replace('"', '["“”]')
        escaped = escaped.replace(r"\-", "[-‐‑–—]")
        parts.append(escaped)
    pattern = r"[\s ]+".join(parts)
    match = re.search(pattern, passage, flags=re.IGNORECASE)
    return (match.start(), match.end()) if match else None


def _encode_fragment(text: str) -> str:
    """Percent-encode text for a URL text fragment.

    ``-``, ``,`` and ``&`` are syntax inside a text directive, so they
    must be encoded along with everything else that is not a letter or
    digit.
    """
    return url_quote(text, safe="").replace("-", "%2D")


def build_deep_link(filing_url: str, quote: str, passage: str) -> str:
    """Link to the filing that scrolls to and highlights the quote.

    Uses the browser "text fragment" feature (``#:~:text=start,end``).
    The first and last few words are taken from the filing's own text,
    and the browser highlights everything between them. Browsers that
    do not support text fragments simply open the filing.

    Args:
        filing_url: URL of the filing document on sec.gov.
        quote: The verified quote.
        passage: The passage that contains it.

    Returns:
        The deep link, or ``filing_url`` unchanged if the quote cannot
        be located in the passage.
    """
    span = locate_quote(quote, passage)
    if span is None:
        return filing_url
    words = passage[span[0] : span[1]].split()
    if len(words) <= 2 * _FRAGMENT_WORDS:
        directive = _encode_fragment(" ".join(words))
    else:
        start = _encode_fragment(" ".join(words[:_FRAGMENT_WORDS]))
        end = _encode_fragment(" ".join(words[-_FRAGMENT_WORDS:]))
        directive = f"{start},{end}"
    return f"{filing_url}#:~:text={directive}"


def extract_specifics(text: str) -> list[str]:
    """Pull out the checkable specifics in a statement.

    Specifics are numbers and proper nouns: capitalised words that do
    not begin a sentence, excluding acronyms. These are the details a
    reader would want to
    cross-check and the ones a model is most likely to import from
    memory instead of from the filing.
    """
    specifics: list[str] = [m.group() for m in _NUMBER.finditer(text)]
    for match in _WORD.finditer(text):
        word = match.group()
        if not word[0].isupper():
            continue
        if word.replace("&", "").isupper():
            # Acronyms (ESG, R&D) usually abbreviate words the passage
            # spells out, so flagging them is mostly noise.
            continue
        if _SENTENCE_START.search(text[: match.start()]):
            continue
        specifics.append(word.removesuffix("'s").removesuffix("’s"))
    return list(dict.fromkeys(specifics))


def unsupported_specifics(
    claim: str, source: str, allowed: tuple[str, ...] = ()
) -> list[str]:
    """Return specifics in ``claim`` that ``source`` does not contain.

    This is a heuristic, not proof: it catches a name or figure that
    appears nowhere in the cited passage, and stays quiet about
    rewording.

    Args:
        claim: The statement to check.
        source: Text the claim should be drawn from.
        allowed: Extra text whose words are always acceptable, such as
            the company's own name and ticker.
    """
    haystack = normalize(source + " " + " ".join(allowed))
    return [
        item
        for item in extract_specifics(claim)
        if normalize(item) not in haystack
    ]


def _best_passage(
    quote: str, cited_id: str, passages: dict[str, dict[str, Any]]
) -> tuple[str | None, float]:
    """Find the passage that best contains ``quote``.

    The cited passage is tried first; if the quote is not fully there,
    every other retrieved passage is searched, since models sometimes
    quote correctly but cite the neighbouring passage.
    """
    best_id: str | None = None
    best_coverage = 0.0
    cited = passages.get(cited_id)
    if cited is not None:
        best_id = cited_id
        best_coverage = quote_coverage(quote, cited["text"])
    if best_coverage < 1.0:
        for passage_id, passage in passages.items():
            coverage = quote_coverage(quote, passage["text"])
            if coverage > best_coverage:
                best_id, best_coverage = passage_id, coverage
    return best_id, best_coverage


def verify_brief(
    brief: AccountBrief,
    passages: dict[str, dict[str, Any]],
    catalog_ids: set[str],
    *,
    company_terms: tuple[str, ...] = (),
) -> list[EvidenceCheck]:
    """Verify every claim in the brief and build its citation record.

    Args:
        brief: The agent's brief.
        passages: Retrieved passages keyed by ``passage_id``.
        catalog_ids: Valid topic ids.
        company_terms: The company's name and ticker, which a claim may
            mention without the passage containing them.

    Returns:
        One :class:`EvidenceCheck` per claim, numbered from 1 in the
        order overview, priorities, changes.
    """
    checks: list[EvidenceCheck] = []
    for number, (kind, _, claim) in enumerate(brief.claims(), start=1):
        passage_id, coverage = _best_passage(
            claim.evidence_quote, claim.passage_id, passages
        )
        status = _status(coverage)
        check = EvidenceCheck(
            number=number,
            kind=kind,
            claim_text=claim.text,
            quote=claim.evidence_quote,
            status=status,
            coverage=round(coverage, 3),
        )
        if isinstance(claim, Priority):
            check.unknown_topic_ids = [
                topic_id
                for topic_id in claim.recommended_topic_ids
                if topic_id not in catalog_ids
            ]
        if check.supported and passage_id is not None:
            passage = passages[passage_id]
            check.passage_id = passage_id
            check.citation_corrected = passage_id != claim.passage_id
            check.fiscal_year = int(passage["fiscal_year"])
            check.item = SECTIONS[passage["section"]][0]
            check.section_title = passage["section_title"]
            check.filing_url = passage["filing_url"]
            check.deep_link = build_deep_link(
                passage["filing_url"], claim.evidence_quote, passage["text"]
            )
            check.unsupported_specifics = unsupported_specifics(
                claim.text, passage["text"], company_terms
            )
        checks.append(check)
    return checks


def drop_unsupported(
    brief: AccountBrief, checks: list[EvidenceCheck]
) -> AccountBrief:
    """Return a copy of ``brief`` without claims that failed verification.

    The matching checks are marked ``removed`` in place, so the record
    of what the model originally claimed is kept.
    """
    keep: dict[str, list[Any]] = {"overview": [], "priority": [], "change": []}
    for (kind, _, claim), check in zip(brief.claims(), checks, strict=True):
        if check.supported:
            keep[kind].append(claim)
        else:
            check.removed = True
    return brief.model_copy(
        update={
            "overview": keep["overview"],
            "priorities": keep["priority"],
            "changes_since_last_year": keep["change"],
        }
    )


def check_email(
    email: OutreachEmail, evidence: list[str], allowed: tuple[str, ...] = ()
) -> list[str]:
    """Return numbers in the email that the evidence does not contain.

    Figures and years are where an email is most easily wrong and most
    embarrassing, so any number that cannot be traced to the verified
    claims is surfaced for the seller to check.

    Args:
        email: The drafted email.
        evidence: Texts the email was built from.
        allowed: Extra acceptable text, such as the fiscal year and the
            meeting length the prompt asks for.
    """
    haystack = normalize(" ".join(evidence) + " " + " ".join(allowed))
    text = f"{email.subject} {email.body}"
    numbers = dict.fromkeys(m.group() for m in _NUMBER.finditer(text))
    return [n for n in numbers if n not in haystack]

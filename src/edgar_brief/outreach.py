"""Draft a personalised outreach email from a brief's findings.

The email is written in three steps, and only the middle one uses the
language model:

1. *Choose an angle* (code). Pick one verified priority to lead with
   and the reason it stands out: the company stresses it more than
   peers, the wording is new this year, or it is a large theme.
2. *Write* (model). The model gets that one finding, the reason in
   plain words, and a fixed sequence of moves to make.
3. *Review* (code). Measurable style rules are checked, and a draft
   that breaks them is sent back once with the specific problems.

Selecting in code keeps the email to one point and makes the choice
explainable to the seller. Checking in code makes "fluent" something
that can be tested.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel

from edgar_brief.analytics.signals import signal_for
from edgar_brief.catalog import Topic
from edgar_brief.llm import message_text
from edgar_brief.prompts import get_prompt
from edgar_brief.schemas import EvidenceCheck, OutreachEmail, Priority

# TBD: better way to set appropriate subject lines, e.g. A/B testing
# for approach?
DEFAULT_SUBJECT = "A thought on your annual report"

# --- Angle selection -----------------------------------------------------
# A topic must fill at least this share of the risk section before a
# statistic about it is used; below that, percentages are noise.
MIN_SHARE = 0.02
# "More than peers" needs a top-two rank and this multiple of the
# peer median.
MIN_PEER_RATIO = 1.5
MIN_PEERS = 4
# "New this year" needs at least this fraction of the topic's wording
# to be new.
MIN_NEW_FRACTION = 0.5
# "A major theme" needs this share of the risk section.
MIN_EMPHASIS_SHARE = 0.05

ANGLE_LABELS = {
    "peers": "Stands out against peers",
    "new": "New this year",
    "emphasis": "A major theme",
    "finding": "From the filing",
}
_EVIDENCE_INSTRUCTIONS = {
    "peers": (
        "Then mention the comparison with peers in words, as something "
        "we noticed when reading their peers' reports. It describes "
        "the broader subject, not the single finding, so word it that "
        "way and do not make it sound precise."
    ),
    "new": (
        "Then mention that much of their wording on the broader "
        "subject is new compared with last year's report."
    ),
    "emphasis": (
        "Then mention how much of their risk discussion the broader "
        "subject takes up."
    ),
    "finding": "",
}

# --- Review --------------------------------------------------------------
MIN_WORDS, MAX_WORDS = 70, 130
MAX_QUOTED_WORDS = 12
MAX_SENTENCE_WORDS = 35
# With at least this many sentences, their lengths should differ.
MIN_SENTENCES_FOR_RHYTHM = 4
MIN_LENGTH_SPREAD = 4.0
# At least one sentence should be this short. Machine-written text
# tends to keep every sentence at a similar, medium length.
SHORT_SENTENCE_WORDS = 8
# Wording that readers have learned to associate with machine-written
# text, grouped by the habit it betrays. Each entry is a regular
# expression matched at a word boundary, so "underscor" also catches
# "underscores" and "underscoring". The groups are only for reading;
# the check treats them as one list.
BANNED_PATTERNS = (
    # Formulaic or over-polite openers and closers.
    r"i hope",
    r"my name is",
    r"i am writing",
    r"i'm writing",
    r"i wanted to",
    r"reach(?:ing)? out",
    r"touch base",
    r"in conclusion",
    r"certainly",
    r"looking forward",
    r"(?:do not|don't) hesitate",
    r"i(?: would|'d) love",
    r"thank you for your time",
    # Stiff transitions.
    r"additionally",
    r"furthermore",
    r"moreover",
    r"that said",
    r"in today's",
    # Buzzwords and formal fillers.
    r"delv\w*",
    r"tapestry",
    r"intricat\w*",
    r"underscor\w*",
    r"unlock\w*",
    r"leverag\w*",
    r"synerg\w*",
    r"robust",
    r"landscape",
    r"cutting[- ]edge",
    r"seamless\w*",
    r"holistic\w*",
    r"harness\w*",
    r"foster\w*",
    r"streamlin\w*",
    r"navigat\w*",
    r"realm",
    r"serves? as",
    r"stay(?:ing)? ahead",
    # Inflating importance, and hedging.
    r"crucial\w*",
    r"pivotal",
    r"vital",
    r"paramount",
    r"testament",
    r"especially",
    r"incredibly",
    r"truly",
    r"arguably",
    r"potentially",
    r"it is important to note",
    r"it's worth noting",
    # Explaining what the reader can see for themselves.
    r"which (?:means|signals|shows|highlights|suggests)",
    r"this (?:means|signals|shows|highlights|suggests)",
    r"in other words",
    r"how central",
)
GREETING = "Hi [First Name],"
SIGN_OFF = "[Your Name]"

_GREETING_LINE = re.compile(r"(hi|hello|dear)\b.{0,40}$", re.IGNORECASE)
_SIGNATURE_LINE = re.compile(r"[\[\w][\w\]\- ]{0,30}$")
_BANNED = re.compile(
    r"\b(?:" + "|".join(BANNED_PATTERNS) + r")\b", re.IGNORECASE
)
# "It is not just X, it is Y" and its relatives.
_CONTRAST = re.compile(
    r"\bnot (?:just|only|merely|simply)\b|\brather than\b"
    r"|\bisn't (?:just|only)\b|\bmore than just\b",
    re.IGNORECASE,
)
# A list of three: "a, b, and c", or "a, b and c" with a short middle
# item. The second form can also match an ordinary sentence with one
# comma, so it is kept narrow.
_TRIPLE = re.compile(
    r"\w,\s+[^,.;:?!]{1,40},\s+(?:and|or)\s"
    r"|\w,\s+(?:[\w'’]+\s){1,3}(?:and|or)\s",
    re.IGNORECASE,
)
# Em dash, en dash, and every kind of hyphen a model emits.
_LONG_DASH = re.compile(r"\s*[—–]\s*|\s+-{1,2}\s+")
_HYPHEN = re.compile(r"(?<=\w)[-‐‑](?=\w)")
_QUOTED = re.compile(r"[\"“]([^\"“”]+)[\"”]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_YOU = re.compile(r"\b(you|your|yours)\b", re.IGNORECASE)
_WE = re.compile(r"\b(i|we|our|ours|us|my)\b", re.IGNORECASE)


@dataclass(frozen=True)
class EmailAngle:
    """One finding to lead an email with, and why it stands out.

    Attributes:
        kind: ``"peers"``, ``"new"``, ``"emphasis"`` or ``"finding"``
            (no statistic available).
        claim_number: Citation number of the finding in the brief.
        statement: The verified finding.
        quote: The filing's wording that supports it.
        topic: The advisory topic to position.
        recipient_role: Who the email is addressed to.
        evidence: The statistic in plain words, for the model. Empty
            for the ``"finding"`` kind.
        basis: The exact statistic, for the seller.
    """

    kind: str
    claim_number: int
    statement: str
    quote: str
    topic: Topic
    recipient_role: str
    evidence: str = ""
    basis: str = ""

    @property
    def label(self) -> str:
        """Short description of the angle, shown to the seller."""
        return ANGLE_LABELS[self.kind]


def parse_email(text: str) -> OutreachEmail:
    """Split a model reply into subject and body.

    Tolerates a missing ``Subject:`` line and Markdown emphasis around
    it, because open models do not always follow format instructions.
    """
    lines = text.strip().splitlines()
    subject = DEFAULT_SUBJECT
    body_start = 0
    for position, line in enumerate(lines):
        stripped = line.strip().strip("*").strip()
        if stripped.lower().startswith("subject:"):
            subject = stripped[len("subject:") :].strip().strip("*").strip()
            body_start = position + 1
            break
        if stripped:
            break
    body = "\n".join(lines[body_start:]).strip()
    return OutreachEmail(subject=subject or DEFAULT_SUBJECT, body=body)


def standardize_frame(body: str) -> str:
    """Make the greeting and sign-off the placeholders a seller fills in.

    Models sometimes invent a recipient or sender name ("Hi Jane,").
    Fixing that in code is certain, where asking the model again is
    not, so a made-up name can never reach the seller.
    """
    lines = body.strip().splitlines()
    if lines and _GREETING_LINE.match(lines[0].strip()):
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines.pop()
    # A short last line with no sentence punctuation is a signature.
    if lines and _SIGNATURE_LINE.match(lines[-1].strip()):
        lines.pop()
    text = "\n".join(lines).strip()
    return f"{GREETING}\n\n{text}\n\n{SIGN_OFF}"


def _bullets(items: list[str]) -> str:
    """Format items as a dash list, or a placeholder if empty."""
    cleaned = [item.strip() for item in items if item and item.strip()]
    return "\n".join(f"- {item}" for item in cleaned) or "- (none given)"


def format_finding(statement: str, quote: str) -> str:
    """Render one verified claim with its supporting quote."""
    return f'{statement.strip()} (Quote: "{quote.strip()}")'


# --------------------------------------------------------------------------
# Step 1: choose an angle
# --------------------------------------------------------------------------
def _new_fraction(signal: dict[str, Any]) -> float:
    """Fraction of a topic's wording that is new since last year."""
    if not signal.get("has_prior_year") or not signal["share"]:
        return 0.0
    return min(1.0, signal["changed_share"] / signal["share"])


def angle_kinds(signal: dict[str, Any] | None) -> list[str]:
    """Reasons a topic stands out, strongest first.

    Returns ``["finding"]`` when there is no statistic strong enough to
    mention, so the email then rests on the filing text alone.
    """
    if signal is None or signal["share"] < MIN_SHARE:
        return ["finding"]
    kinds = []
    median = signal["peer_median"]
    well_above = median == 0 or signal["share"] / median >= MIN_PEER_RATIO
    if signal["n_peers"] >= MIN_PEERS and signal["peer_rank"] <= 2:
        if well_above:
            kinds.append("peers")
    if _new_fraction(signal) >= MIN_NEW_FRACTION:
        kinds.append("new")
    if signal["share"] >= MIN_EMPHASIS_SHARE:
        kinds.append("emphasis")
    return kinds or ["finding"]


def _times(ratio: float) -> str:
    """Say a ratio the way a person would."""
    if ratio < 1.8:
        return "about one and a half times"
    if ratio < 2.5:
        return "about twice"
    if ratio < 5.5:
        return f"about {round(ratio)} times"
    return "more than five times"


def plain_statistic(signal: dict[str, Any], kind: str, company: str) -> str:
    """State a signal in words an email can carry.

    Rounded and worded loosely on purpose: the comparison covers a
    handful of peers, and a precise-sounding figure would overstate it.
    The topic is named in full because the statistic describes the
    whole topic, which is broader than the single finding the email
    opens with.
    """
    subject = signal["topic_name"]
    if kind == "peers":
        peers = f"{signal['n_peers']} peer companies"
        if signal["peer_median"] == 0:
            return (
                f"Of the {peers} we compared, most do not discuss "
                f"{subject} in their risk factors at all."
            )
        ratio = signal["share"] / signal["peer_median"]
        return (
            f"{company} gives {_times(ratio)} as much of its "
            f"risk-factor discussion to {subject} as the typical one "
            f"of {peers} we compared."
        )
    if kind == "new":
        amount = "Most" if _new_fraction(signal) >= 0.75 else "More than half"
        return (
            f"{amount} of what {company} says about {subject} in its "
            "risk factors is new wording compared with last year's "
            "report."
        )
    if kind == "emphasis":
        return (
            f"{subject} takes up about {signal['share']:.0%} of "
            f"{company}'s risk-factor discussion, one of its largest "
            "themes."
        )
    return ""


def _basis(signal: dict[str, Any] | None, kind: str) -> str:
    """The exact numbers behind an angle, for the seller."""
    if signal is None or kind == "finding":
        return "Based on the filing text; no corpus statistic was used."
    parts = [
        f"{signal['topic_name']}: {signal['share']:.1%} of the risk "
        f"section, peer median {signal['peer_median']:.1%} (rank "
        f"{signal['peer_rank']} of {signal['n_peers'] + 1} in "
        f"{signal['peer_group']})"
    ]
    if signal.get("has_prior_year"):
        parts.append(f"{_new_fraction(signal):.0%} of that wording is new")
    return "; ".join(parts) + "."


def choose_angles(
    priorities: list[tuple[Priority, EvidenceCheck]],
    signals: list[dict[str, Any]],
    topics: list[Topic],
    *,
    company: str,
    fallback_role: str,
    limit: int = 2,
    used: frozenset[tuple[int, str]] = frozenset(),
) -> list[EmailAngle]:
    """Pick up to ``limit`` angles from the verified priorities.

    Priorities are ordered by their signal's priority score. The first
    angle is the top priority's strongest reason; the next comes from
    the second priority, and so on, so the drafts offered to the
    seller differ in substance and not only in wording.

    Args:
        priorities: Verified priorities with their citation records.
        signals: Corpus signals for the company (may be empty).
        topics: Advisory catalog.
        company: Company name, for the plain-words statistic.
        fallback_role: Recipient when the topic names no buyer role.
        limit: Maximum number of angles.
        used: ``(claim_number, angle label)`` pairs of drafts the
            seller already has. Other angles are preferred, so asking
            for new drafts brings up different findings or reasons.

    Returns:
        Angles in order of preference; empty if no priority has a
        topic from the catalog.
    """
    catalog = {topic.id: topic for topic in topics}
    candidates = []
    for priority, check in priorities:
        signal = signal_for(priority.recommended_topic_ids, signals)
        topic_ids = [signal["topic_id"]] if signal else []
        topic_ids += priority.recommended_topic_ids
        topic = next((catalog[t] for t in topic_ids if t in catalog), None)
        if topic is None:
            continue
        score = signal["score"] if signal else -1.0
        candidates.append((score, priority, check, signal, topic))
    candidates.sort(key=lambda candidate: -candidate[0])

    # Round-robin over priorities: every priority's best reason first,
    # then second-best reasons.
    angles: list[EmailAngle] = []
    for depth in range(len(ANGLE_LABELS)):
        for _, priority, check, signal, topic in candidates:
            kinds = angle_kinds(signal)
            if depth >= len(kinds):
                continue
            kind = kinds[depth]
            angles.append(
                EmailAngle(
                    kind=kind,
                    claim_number=check.number,
                    statement=priority.text,
                    quote=priority.evidence_quote,
                    topic=topic,
                    recipient_role=topic.buyer_role or fallback_role,
                    evidence=plain_statistic(signal, kind, company)
                    if signal
                    else "",
                    basis=_basis(signal, kind),
                )
            )
    # Angles the seller has not seen come first; order is otherwise kept.
    angles.sort(key=lambda angle: (angle.claim_number, angle.label) in used)
    return angles[:limit]


# --------------------------------------------------------------------------
# Step 3: review (defined before step 2, which uses it)
# --------------------------------------------------------------------------
def _outside_quotes(text: str, edit) -> str:  # noqa: ANN001
    """Apply ``edit`` to the text outside quotation marks only.

    A quotation is the filing's wording and must not be altered.
    """
    parts, last = [], 0
    for match in _QUOTED.finditer(text):
        parts += [edit(text[last : match.start()]), match.group()]
        last = match.end()
    return "".join([*parts, edit(text[last:])])


def remove_dashes(text: str) -> str:
    """Replace dashes and hyphens with commas, spaces, or "to".

    Dashes are the best-known mark of machine-written text, so none
    may survive in the final draft. The review asks the model to
    rephrase first; this is the guarantee if it does not. Quotations
    and the bracketed placeholders are left alone.
    """

    def edit(part: str) -> str:
        part = _LONG_DASH.sub(", ", part)
        part = re.sub(r"(?<=\d)[-‐‑](?=\d)", " to ", part)
        return _HYPHEN.sub(" ", part)

    return _outside_quotes(text, edit)


def _prose(body: str) -> str:
    """The email text without its greeting and sign-off lines."""
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    return " ".join(line for line in lines if line not in (GREETING, SIGN_OFF))


def review_email(email: OutreachEmail) -> list[str]:
    """List the measurable style problems in a draft.

    Each problem is phrased as an instruction, because the list is
    sent back to the model as feedback. The checks cover what makes a
    cold email feel stilted: stacked quotations, filler phrases, talk
    about "we" instead of "you", no question, and monotonous or
    overlong sentences. They also cover the habits readers associate
    with machine-written text: dashes and hyphens, "not just X but Y"
    contrasts, lists of three, buzzwords, inflated importance, and
    explaining the obvious.

    Returns:
        Problems found; an empty list means the draft passes.
    """
    body = email.body
    prose = _prose(body)
    lowered = prose.lower()
    sentences = [s for s in _SENTENCE_END.split(prose) if s.strip()]
    lengths = [len(sentence.split()) for sentence in sentences]
    issues = []

    n_words = len(prose.split())
    if n_words < MIN_WORDS:
        issues.append(f"Too short ({n_words} words); write 80 to 120.")
    if n_words > MAX_WORDS:
        issues.append(f"Too long ({n_words} words); cut to 80 to 120.")

    quoted = _QUOTED.findall(prose)
    if len(quoted) > 1:
        issues.append(
            f"Contains {len(quoted)} quotations; keep at most one and "
            "paraphrase the rest."
        )
    if any(len(q.split()) > MAX_QUOTED_WORDS for q in quoted):
        issues.append(
            f"A quotation is longer than {MAX_QUOTED_WORDS} words; "
            "shorten it or paraphrase."
        )

    banned = list(dict.fromkeys(_BANNED.findall(lowered)))
    if banned:
        issues.append("Remove these phrases: " + ", ".join(banned) + ".")
    unquoted = _outside_quotes(prose, lambda part: part)
    unquoted = _QUOTED.sub(" ", unquoted)
    if _LONG_DASH.search(unquoted) or _HYPHEN.search(unquoted):
        issues.append(
            "Remove every dash and hyphen: use a comma or two sentences "
            "in place of a dash, and plain words in place of a hyphenated "
            'one ("20 minutes", not "20-minute").'
        )
    if _CONTRAST.search(unquoted):
        issues.append(
            'Drop the "not just X but Y" or "rather than" contrast; say '
            "the one thing you mean."
        )
    if _TRIPLE.search(unquoted):
        issues.append(
            "Avoid a list of three; name one or two things, the ones "
            "that matter most."
        )
    if "?" not in prose:
        issues.append("Ask the reader one genuine question.")
    if len(_WE.findall(prose)) > len(_YOU.findall(prose)):
        issues.append('Talk more about "you" and less about "we" or "I".')

    if lengths and max(lengths) > MAX_SENTENCE_WORDS:
        issues.append(
            f"One sentence has {max(lengths)} words; split it so none "
            f"exceeds {MAX_SENTENCE_WORDS}."
        )
    if (
        len(lengths) >= MIN_SENTENCES_FOR_RHYTHM
        and statistics.pstdev(lengths) < MIN_LENGTH_SPREAD
    ):
        issues.append(
            "The sentences are all about the same length; add a short one."
        )
    if (
        len(lengths) >= MIN_SENTENCES_FOR_RHYTHM
        and min(lengths) > SHORT_SENTENCE_WORDS
    ):
        issues.append(
            f"Include one sentence of {SHORT_SENTENCE_WORDS} words or fewer."
        )

    if re.search(r"^\s*([-*•]|\d+\.)\s", body, flags=re.MULTILINE):
        issues.append("Write prose only; remove the list.")
    return issues


# --------------------------------------------------------------------------
# Step 2: write, then revise against the review
# --------------------------------------------------------------------------
def _framed(email: OutreachEmail) -> OutreachEmail:
    """Apply :func:`standardize_frame` to an email's body."""
    return email.model_copy(update={"body": standardize_frame(email.body)})


def compose_email(
    chat_model: BaseChatModel,
    angle: EmailAngle,
    *,
    company: str,
    fiscal_year: int,
    prompt_version: str = "v1",
    max_revisions: int = 1,
    avoid: tuple[str, ...] = (),
) -> OutreachEmail:
    """Write one email for an angle, revising it if it fails review.

    A revision replaces the draft only if it has no more problems than
    the draft had, so a rewrite can never make the result worse by the
    measured rules.

    Args:
        chat_model: Model used to write the email.
        angle: The finding to lead with, from :func:`choose_angles`.
        company: Company name.
        fiscal_year: Fiscal year of the latest filing.
        prompt_version: Which prompt set to use.
        max_revisions: Rewrites allowed after the first draft.
        avoid: Earlier drafts the seller wants something different
            from. The model writes at a low temperature, so without
            them the same request returns almost the same email.

    Returns:
        The email, annotated with its angle and any remaining issues.
    """
    evidence_line = (
        f"- What makes it stand out: {angle.evidence}\n"
        if angle.evidence
        else ""
    )
    instructions = get_prompt(prompt_version, "email_angle").format(
        company=company,
        fiscal_year=fiscal_year,
        recipient_role=angle.recipient_role.strip() or "executive team",
        statement=angle.statement.strip(),
        quote=angle.quote.strip(),
        evidence_line=evidence_line,
        evidence_instruction=_EVIDENCE_INSTRUCTIONS[angle.kind],
        topic_name=angle.topic.name,
        topic_description=angle.topic.description,
    )
    if avoid:
        instructions += get_prompt(prompt_version, "email_fresh").format(
            drafts="\n---\n".join(draft.strip() for draft in avoid)
        )
    email = _framed(parse_email(message_text(chat_model.invoke(instructions))))
    issues = review_email(email)
    for _ in range(max_revisions):
        if not issues:
            break
        prompt = get_prompt(prompt_version, "email_revise").format(
            instructions=instructions,
            subject=email.subject,
            body=email.body,
            issues=_bullets(issues),
        )
        revised = _framed(parse_email(message_text(chat_model.invoke(prompt))))
        revised_issues = review_email(revised)
        if len(revised_issues) <= len(issues):
            email, issues = revised, revised_issues
    # Whatever the model did, no dash reaches the seller.
    email = email.model_copy(
        update={
            "subject": remove_dashes(email.subject),
            "body": remove_dashes(email.body),
        }
    )
    issues = review_email(email)
    return email.model_copy(
        update={
            "recipient_role": angle.recipient_role,
            "angle": angle.label,
            "topic": angle.topic.name,
            "basis": angle.basis,
            "claim_number": angle.claim_number,
            "issues": issues,
        }
    )


def draft_email(
    chat_model: BaseChatModel,
    *,
    company: str,
    fiscal_year: int,
    recipient_role: str,
    findings: list[str],
    topics: list[str],
    prompt_version: str = "v1",
) -> OutreachEmail:
    """Write an email from a list of findings (the earlier approach).

    Used when no priority survives verification, so there is no angle
    to build on, and kept as the baseline that :func:`compose_email`
    is compared against.

    Args:
        chat_model: Model used to write the email.
        company: Company name.
        fiscal_year: Fiscal year of the latest filing.
        recipient_role: Who the email is addressed to, for example
            ``"Chief Information Officer"``.
        findings: One line per verified claim, from
            :func:`format_finding`.
        topics: Names of the advisory topics to position.
        prompt_version: Which email prompt to use.

    Returns:
        The parsed email.
    """
    prompt = get_prompt(prompt_version, "email").format(
        company=company,
        fiscal_year=fiscal_year,
        recipient_role=recipient_role.strip() or "executive team",
        findings=_bullets(findings),
        topics=_bullets(topics),
    )
    reply = chat_model.invoke(prompt)
    email = parse_email(message_text(reply))
    return email.model_copy(
        update={
            "recipient_role": recipient_role,
            "angle": "Summary of findings",
        }
    )

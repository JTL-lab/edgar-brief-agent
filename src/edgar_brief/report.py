"""Render a :class:`BriefResult` as a Markdown brief for a seller.

Every factual statement is followed by a numbered citation such as
``[2]``. The Sources section at the end lists, for each number, the
exact quote, where in the filing it comes from, and a link that opens
the filing at that quote.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from edgar_brief.catalog import Topic
from edgar_brief.grounding import locate_quote
from edgar_brief.schemas import BriefResult, EvidenceCheck

STATUS_LABELS = {
    "verbatim": "Verified word for word",
    "approximate": "Closely matches the filing",
    "unsupported": "NOT VERIFIED: quote not found in the filing",
}


def source_label(check: EvidenceCheck) -> str:
    """Describe where a citation points, such as ``FY2026 10-K, Item 1A``."""
    if not check.supported:
        return "Source not located"
    return f"FY{check.fiscal_year} 10-K, {check.item} {check.section_title}"


def highlight_quote_html(passage: str, quote: str) -> str:
    """Return the passage as HTML with the quote wrapped in ``<mark>``.

    Lets a reader see the quote in its surrounding context. All text is
    HTML-escaped. If the quote cannot be located, the passage is
    returned without a highlight.
    """
    span = locate_quote(quote, passage)
    if span is None:
        body = html.escape(passage)
    else:
        start, end = span
        body = (
            html.escape(passage[:start])
            + "<mark>"
            + html.escape(passage[start:end])
            + "</mark>"
            + html.escape(passage[end:])
        )
    return body.replace("\n", "<br>")


def _marker(check: EvidenceCheck) -> str:
    """Inline citation marker, linked to the quote in the filing."""
    if check.deep_link:
        return f"[[{check.number}]]({check.deep_link})"
    return f"[{check.number}, not verified]"


def _caution(check: EvidenceCheck) -> list[str]:
    """Reader warnings for one claim, if any."""
    notes = []
    if not check.supported:
        notes.append(f"- **{STATUS_LABELS['unsupported']}**")
    if check.unsupported_specifics:
        terms = ", ".join(check.unsupported_specifics)
        notes.append(
            f"- Check before use: not found in the cited passage: {terms}"
        )
    return notes


def render_markdown(result: BriefResult, topics: list[Topic]) -> str:
    """Build the Markdown brief.

    Args:
        result: Output of the pipeline for one company.
        topics: The advisory catalog, used to show topic names.

    Returns:
        A Markdown document.
    """
    topic_names = {topic.id: topic.name for topic in topics}
    company = result.company
    brief = result.brief
    years = ", ".join(f"FY{year}" for year in company["fiscal_years"])
    total = len(result.checks)
    verified = sum(check.supported for check in result.checks)
    removed = sum(check.removed for check in result.checks)

    evidence = (
        f"{verified} of {total} claims backed by a quote found in the filing"
    )
    if removed:
        evidence += f"; {removed} unverified claim(s) removed"

    lines = [
        f"# Account Brief: {company['name']} ({company['ticker']})",
        "",
        f"**Industry:** {company.get('industry') or 'n/a'}  ",
        f"**Source:** SEC Form 10-K, {years}  ",
        f"**Evidence check:** {evidence}",
        "",
        "Numbers in brackets are citations. Each links to the quoted "
        "text in the SEC filing; full details are under Sources.",
        "",
        "## Overview",
        "",
    ]
    overview_checks = result.shown_checks("overview")
    for statement, check in zip(brief.overview, overview_checks, strict=True):
        lines.append(f"- {statement.text} {_marker(check)}")
        lines += [f"  {note}" for note in _caution(check)]
    if not brief.overview:
        lines.append("_No verified overview statements._")

    lines += ["", "## Top priorities"]
    priority_checks = result.shown_checks("priority")
    for number, (priority, check) in enumerate(
        zip(brief.priorities, priority_checks, strict=True), start=1
    ):
        names = [
            topic_names.get(topic_id, f"{topic_id} (not in catalog)")
            for topic_id in priority.recommended_topic_ids
        ]
        lines += [
            "",
            f"### {number}. {priority.title}",
            "",
            f"{priority.text} {_marker(check)}",
            "",
            f"> {priority.evidence_quote}",
            "",
            f"- **Source:** {source_label(check)}",
            *_caution(check),
            f"- **Recommended topics:** {'; '.join(names) or 'none'}",
            f"- **Why:** {priority.topic_rationale}",
        ]
    if not brief.priorities:
        lines += ["", "_No verified priorities._"]

    if brief.changes_since_last_year:
        lines += ["", "## What changed since last year", ""]
        change_checks = result.shown_checks("change")
        for statement, check in zip(
            brief.changes_since_last_year, change_checks, strict=True
        ):
            lines.append(f"- {statement.text} {_marker(check)}")
            lines += [f"  {note}" for note in _caution(check)]

    lines += [
        "",
        "## Draft outreach email",
        "",
        f"**To:** {brief.recipient_role}  ",
        f"**Subject:** {result.email.subject}",
        "",
        result.email.body,
    ]
    if result.email_flags:
        flagged = ", ".join(result.email_flags)
        lines += [
            "",
            f"_Check before sending: these numbers are not in the cited "
            f"evidence: {flagged}_",
        ]

    lines += ["", "## Sources", ""]
    for check in result.checks:
        if check.removed:
            continue
        lines.append(f"**[{check.number}]** {source_label(check)}  ")
        lines.append(f'"{check.quote}"  ')
        if check.supported:
            note = STATUS_LABELS[check.status]
            if check.citation_corrected:
                note += "; passage reference corrected automatically"
            lines.append(
                f"{note}. [Open the filing at this quote]"
                f"({check.deep_link}) (passage `{check.passage_id}`)"
            )
        else:
            lines.append(f"**{STATUS_LABELS['unsupported']}**")
        lines.append("")

    removed_checks = [check for check in result.checks if check.removed]
    if removed_checks:
        lines += ["## Removed claims", ""]
        lines.append(
            "The model made these claims, but their quotes could not be "
            "found in the filing, so they were left out of the brief:"
        )
        lines.append("")
        for check in removed_checks:
            lines.append(f'- {check.claim_text} (quoted: "{check.quote}")')
        lines.append("")

    lines += [
        "---",
        "",
        f"_Generated {result.metadata.get('generated_at', '')} with "
        f"{result.metadata.get('llm_model', 'unknown model')}, prompt "
        f"{result.metadata.get('prompt_version', '')}, "
        f"{len(result.tool_calls)} tool calls. Draft for human review; "
        "verify before sending._",
        "",
    ]
    return "\n".join(lines)


def brief_paths(directory: Path, ticker: str) -> tuple[Path, Path]:
    """Return the ``(markdown, json)`` paths for a company's brief."""
    stem = f"{ticker}_brief"
    return directory / f"{stem}.md", directory / f"{stem}.json"


def save_brief(
    result: BriefResult, topics: list[Topic], directory: Path
) -> tuple[Path, Path]:
    """Write the brief as Markdown (for people) and JSON (for analysis).

    Returns:
        ``(markdown_path, json_path)``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    markdown_path, json_path = brief_paths(
        directory, result.company["ticker"] or str(result.company["cik"])
    )
    markdown_path.write_text(render_markdown(result, topics))
    json_path.write_text(json.dumps(result.to_dict(), indent=2, default=str))
    return markdown_path, json_path


def load_brief(directory: Path, ticker: str) -> BriefResult | None:
    """Load a previously saved brief, or ``None`` if there is none.

    A file written by an older, incompatible version is treated as
    missing so the caller can regenerate it.
    """
    _, json_path = brief_paths(directory, ticker)
    if not json_path.exists():
        return None
    try:
        return BriefResult.from_dict(json.loads(json_path.read_text()))
    except (ValueError, KeyError, TypeError):
        return None

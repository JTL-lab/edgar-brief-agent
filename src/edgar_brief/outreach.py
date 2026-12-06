"""Draft a personalised outreach email from a brief's findings."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from edgar_brief.llm import message_text
from edgar_brief.prompts import get_prompt
from edgar_brief.schemas import OutreachEmail


# TBD: better way to set appropriate subject lines, e.g. A/B testing for approach? 
DEFAULT_SUBJECT = "A thought on your annual report"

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


def _bullets(items: list[str]) -> str:
    """Format items as a dash list, or a placeholder if empty."""
    cleaned = [item.strip() for item in items if item and item.strip()]
    return "\n".join(f"- {item}" for item in cleaned) or "- (none given)"


def format_finding(statement: str, quote: str) -> str:
    """Render one verified claim with its supporting quote."""
    return f'{statement.strip()} (Quote: "{quote.strip()}")'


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
    """Ask the model for a short first-touch email.

    The email is written only from claims that passed verification, and
    the fiscal year is supplied explicitly so the model does not guess
    which report it is referring to.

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
    return parse_email(message_text(reply))

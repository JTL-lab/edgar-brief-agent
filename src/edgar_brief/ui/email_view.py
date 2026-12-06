"""The outreach drafts: pick one, see why it says what it says, edit."""

from __future__ import annotations

from collections.abc import Callable

import streamlit as st

from edgar_brief.outreach import MAX_WORDS, MIN_WORDS, review_email
from edgar_brief.schemas import BriefResult, OutreachEmail
from edgar_brief.ui.theme import card


def _choose_draft(result: BriefResult) -> int:
    """Let the seller pick a draft; returns its position."""
    emails = result.emails
    if len(emails) == 1:
        return 0
    labels = {
        position: " · ".join(
            part
            for part in (f"Draft {position + 1}", email.topic, email.angle)
            if part
        )
        for position, email in enumerate(emails)
    }
    return st.radio(
        "Draft",
        list(labels),
        format_func=labels.get,
        key=f"draft_{result.company['ticker']}",
        help="Each draft leads with a different finding. Pick the one "
        "that fits the person you are writing to.",
    )


def _show_reasoning(result: BriefResult, email: OutreachEmail) -> None:
    """Why this draft leads with this finding, and where it comes from."""
    st.html('<p class="eyebrow">Why this draft</p>')
    if email.angle:
        st.badge(email.angle, color="blue")
    if email.topic:
        st.markdown(f"**{email.topic}**")
    if email.basis:
        st.write(email.basis)
    check = next(
        (c for c in result.checks if c.number == email.claim_number), None
    )
    if check is not None:
        st.markdown(f"> {check.quote}")
        if check.deep_link:
            st.link_button(
                f"Open the filing at citation {check.number}",
                check.deep_link,
                icon=":material/open_in_new:",
            )
    st.caption(
        "The statistic and the quotation stay with you. The email "
        "paraphrases them, so it reads as a note and not as a report."
    )


def _show_checks(email: OutreachEmail, subject: str, body: str) -> None:
    """Style and fact checks, recomputed on the text as edited."""
    st.html('<p class="eyebrow">Checks on the current text</p>')
    issues = review_email(OutreachEmail(subject=subject, body=body))
    if issues:
        for issue in issues:
            st.markdown(f":material/edit_note: {issue}")
    else:
        st.markdown(
            ":material/check_circle: Passes the style checks: one point, "
            f"{MIN_WORDS} to {MAX_WORDS} words, a question for the reader, "
            "no stacked quotations, and none of the usual marks of "
            "machine-written text (dashes, lists of three, buzzwords, "
            '"not just X but Y").'
        )
    if email.unsourced_numbers:
        flagged = ", ".join(email.unsourced_numbers)
        st.warning(
            "Check before sending. These numbers are not in the cited "
            f"evidence: {flagged}",
            icon=":material/warning:",
        )


def _draft_keys(ticker: str, position: int) -> tuple[str, str, str]:
    """Widget keys for one draft's recipient, subject and body boxes.

    The first draft keeps the plain keys; others get their own, so
    switching drafts does not show stale text.
    """
    suffix = ticker if position == 0 else f"{ticker}_{position}"
    return f"to_{suffix}", f"subject_{suffix}", f"body_{suffix}"


def _load_new_drafts(result: BriefResult) -> None:
    """Put freshly written drafts into the boxes, once.

    A text box keeps what it last showed, even when the email behind
    it has been replaced, because the browser holds the box's value.
    Writing the new text into the session before the boxes are drawn
    is the supported way to change it. Without this the new drafts
    were saved but the old text stayed on screen.
    """
    outcome = st.session_state.get("redraft_outcome") or {}
    ticker = result.company["ticker"]
    if outcome.get("ticker") != ticker or not outcome.get("refresh_boxes"):
        return
    outcome["refresh_boxes"] = False
    for position, email in enumerate(result.emails):
        to_key, subject_key, body_key = _draft_keys(ticker, position)
        st.session_state[to_key] = (
            email.recipient_role or result.brief.recipient_role
        )
        st.session_state[subject_key] = email.subject
        st.session_state[body_key] = email.body
    if len(result.emails) > 1:
        st.session_state[f"draft_{ticker}"] = 0


def _show_redraft_outcome(ticker: str) -> None:
    """Say what the last "Write new drafts" click did, here in the tab.

    The outcome is left in the session by the app's redraft action. It
    is shown next to the button that caused it, because a message at
    the top of the page is out of sight from this tab.
    """
    outcome = st.session_state.get("redraft_outcome")
    if not outcome or outcome["ticker"] != ticker:
        return
    if outcome["error"]:
        st.error(outcome["error"], icon=":material/error:")
    else:
        st.success(
            f"New drafts written at {outcome['time']}. They lead with "
            "different findings or reasons than the previous ones.",
            icon=":material/check_circle:",
        )


def show_email_tab(
    result: BriefResult, on_redraft: Callable[[], None] | None = None
) -> None:
    """The drafts, editable before copying.

    Args:
        result: The brief whose emails are shown.
        on_redraft: Called when the user asks for new drafts. It runs
            while a progress message is shown beside the button.
    """
    ticker = result.company["ticker"]
    st.caption(
        "Written only from claims that passed the evidence check. Edit "
        "freely before sending."
    )
    _load_new_drafts(result)
    _show_redraft_outcome(ticker)
    position = _choose_draft(result)
    email = result.emails[position]
    to_key, subject_key, body_key = _draft_keys(ticker, position)

    left, right = st.columns([3, 2], gap="large")
    with left, card("email"):
        st.text_input(
            "To",
            email.recipient_role or result.brief.recipient_role,
            key=to_key,
        )
        subject = st.text_input("Subject", email.subject, key=subject_key)
        body = st.text_area("Body", email.body, height=440, key=body_key)
        download, rewrite = st.columns(2)
        download.download_button(
            "Download email",
            f"Subject: {subject}\n\n{body}",
            file_name=f"{ticker}_email.txt",
            icon=":material/download:",
        )
        redraft = rewrite.button(
            "Write new drafts",
            icon=":material/refresh:",
            key=f"redraft_{ticker}",
            disabled=on_redraft is None,
            help="Asks the model for fresh emails from the same verified "
            "findings, on different angles where there are any. The "
            "research is not repeated.",
        )
        if redraft and on_redraft is not None:
            with st.spinner(
                "Writing new drafts. On the free model tier this takes "
                "30 to 90 seconds..."
            ):
                on_redraft()
    with right:
        with card("email_why"):
            _show_reasoning(result, email)
        with card("email_checks"):
            _show_checks(email, subject, body)

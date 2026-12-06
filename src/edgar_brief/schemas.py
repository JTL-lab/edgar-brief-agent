"""Typed data contracts for the agent's output.

The central rule is encoded in the types: every factual statement in a
brief is a :class:`CitedStatement` (or a :class:`Priority`, which
extends it), so a claim cannot exist without a quote and a passage id.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

ClaimKind = Literal["overview", "priority", "change"]
Status = Literal["verbatim", "approximate", "unsupported"]


class CitedStatement(BaseModel):
    """One factual statement and the quote that supports it."""

    text: str = Field(
        description=(
            "One or two sentences stating a fact about the company. Say "
            "only what the quote supports: no names, figures, or dates "
            "that do not appear in the cited passage."
        )
    )
    evidence_quote: str = Field(
        description=(
            "A verbatim quote of at most 40 words, copied exactly from "
            "one retrieved passage, that supports the statement."
        )
    )
    passage_id: str = Field(
        description="The passage_id of the passage the quote came from."
    )


class Priority(CitedStatement):
    """A business priority: a cited statement plus matched topics."""

    title: str = Field(
        description="Short name of the priority, at most 10 words."
    )
    recommended_topic_ids: list[str] = Field(
        description=(
            "One or two topic ids from search_advisory_topics that best "
            "address this priority."
        )
    )
    topic_rationale: str = Field(
        description="One sentence on why those topics fit this priority."
    )


class AccountBrief(BaseModel):
    """The structured brief the agent must return."""

    overview: list[CitedStatement] = Field(
        description=(
            "Two or three cited statements on what the company does and "
            "its current situation."
        )
    )
    priorities: list[Priority] = Field(
        description="The company's top business priorities."
    )
    changes_since_last_year: list[CitedStatement] = Field(
        default_factory=list,
        description=(
            "Up to two cited statements on what is new or different in "
            "the latest filing versus the prior year. Empty if only one "
            "year is available or nothing notable changed."
        ),
    )
    recipient_role: str = Field(
        default="executive team",
        description=(
            "Title of the executive best placed to act on these "
            "priorities, for example 'Chief Information Officer'."
        ),
    )

    def claims(self) -> list[tuple[ClaimKind, int, CitedStatement]]:
        """List every cited statement as ``(kind, index, statement)``.

        The order (overview, priorities, changes) is the order claims
        are numbered in the rendered brief.
        """
        groups: list[tuple[ClaimKind, list[Any]]] = [
            ("overview", self.overview),
            ("priority", self.priorities),
            ("change", self.changes_since_last_year),
        ]
        return [
            (kind, index, statement)
            for kind, statements in groups
            for index, statement in enumerate(statements)
        ]


class OutreachEmail(BaseModel):
    """A drafted first-touch email and the reasoning behind it.

    Only ``subject`` and ``body`` are meant to be sent. The other
    fields tell the seller why the draft says what it says.

    Attributes:
        subject: Subject line.
        body: Email text, including greeting and sign-off.
        recipient_role: Who the draft is addressed to.
        angle: Short label for why this finding leads the email.
        topic: Name of the advisory topic the draft positions.
        basis: The finding and statistic the draft is built on.
        claim_number: Citation number of the finding in the brief.
        issues: Style problems that remained after revision.
        unsourced_numbers: Figures in the draft that are not in the
            evidence it was written from.
    """

    subject: str
    body: str
    recipient_role: str = ""
    angle: str = ""
    topic: str = ""
    basis: str = ""
    claim_number: int | None = None
    issues: list[str] = Field(default_factory=list)
    unsourced_numbers: list[str] = Field(default_factory=list)


class EvidenceCheck(BaseModel):
    """A claim's citation record and the result of verifying it.

    Attributes:
        number: Citation number shown in the brief, starting at 1.
        kind: Which part of the brief the claim belongs to.
        claim_text: The statement being supported.
        quote: The quote the model gave as evidence.
        status: ``verbatim`` if the quote appears exactly in a retrieved
            passage, ``approximate`` if nearly all of it does, and
            ``unsupported`` otherwise.
        coverage: Share of the quote found as one contiguous run in the
            best-matching passage (0 to 1).
        passage_id: The passage that actually contains the quote, which
            may differ from the one the model cited.
        citation_corrected: True if the model cited the wrong passage.
        fiscal_year: Fiscal year of the source filing.
        item: 10-K item of the source, for example ``"Item 1A"``.
        section_title: Title of that item.
        filing_url: Link to the filing on sec.gov.
        deep_link: ``filing_url`` plus a text fragment that makes the
            browser scroll to and highlight the quote.
        unsupported_specifics: Numbers and proper nouns in the claim
            that do not appear in the cited passage (a heuristic).
        unknown_topic_ids: Recommended ids that are not in the catalog.
        removed: True if the claim was removed from the brief because
            its quote could not be verified.
    """

    number: int
    kind: ClaimKind
    claim_text: str
    quote: str
    status: Status
    coverage: float
    passage_id: str | None = None
    citation_corrected: bool = False
    fiscal_year: int | None = None
    item: str | None = None
    section_title: str | None = None
    filing_url: str | None = None
    deep_link: str | None = None
    unsupported_specifics: list[str] = Field(default_factory=list)
    unknown_topic_ids: list[str] = Field(default_factory=list)
    removed: bool = False

    @property
    def supported(self) -> bool:
        """True if the quote was found in the filing."""
        return self.status != "unsupported"


@dataclass
class BriefResult:
    """Everything produced for one company.

    Attributes:
        company: Name, ticker, CIK, industry, and fiscal years covered.
        brief: The brief as shown to the user. Under the ``drop``
            policy, claims with unverified quotes have been removed.
        email: The recommended outreach email.
        email_alternatives: Other drafts, each built on a different
            angle, for the seller to choose from.
        checks: One citation record per claim the model made, including
            any that were removed.
        email_flags: Numbers in the email that are not in the evidence.
        passages: Retrieved passages keyed by ``passage_id``.
        tool_calls: Ordered trace of the agent's tool use.
        metadata: Settings that produced this result, for reproducibility.
        signals: Corpus statistics shown to the agent (top topics by
            priority score); empty if no analytics were available.
    """

    company: dict[str, Any]
    brief: AccountBrief
    email: OutreachEmail
    checks: list[EvidenceCheck]
    email_flags: list[str] = field(default_factory=list)
    passages: dict[str, dict[str, Any]] = field(default_factory=dict)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    signals: list[dict[str, Any]] = field(default_factory=list)
    email_alternatives: list[OutreachEmail] = field(default_factory=list)

    @property
    def emails(self) -> list[OutreachEmail]:
        """Every draft, recommended one first."""
        return [self.email, *self.email_alternatives]

    @property
    def grounded_share(self) -> float:
        """Share of the model's claims whose quote was found.

        Computed over every claim the model made, including removed
        ones, so it measures the model and not the clean-up.
        """
        if not self.checks:
            return 0.0
        return sum(c.supported for c in self.checks) / len(self.checks)

    def shown_checks(self, kind: ClaimKind) -> list[EvidenceCheck]:
        """Citation records for the claims of ``kind`` still in the brief.

        The i-th record corresponds to the i-th statement of that kind
        in :attr:`brief`.
        """
        return [c for c in self.checks if c.kind == kind and not c.removed]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return {
            "company": self.company,
            "brief": self.brief.model_dump(),
            "email": self.email.model_dump(),
            "checks": [check.model_dump() for check in self.checks],
            "grounded_share": self.grounded_share,
            "email_flags": self.email_flags,
            "passages": self.passages,
            "tool_calls": self.tool_calls,
            "metadata": self.metadata,
            "signals": self.signals,
            "email_alternatives": [
                email.model_dump() for email in self.email_alternatives
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BriefResult:
        """Rebuild a result saved with :meth:`to_dict`."""
        return cls(
            company=data["company"],
            brief=AccountBrief.model_validate(data["brief"]),
            email=OutreachEmail.model_validate(data["email"]),
            checks=[EvidenceCheck.model_validate(c) for c in data["checks"]],
            email_flags=data.get("email_flags", []),
            passages=data.get("passages", {}),
            tool_calls=data.get("tool_calls", []),
            metadata=data.get("metadata", {}),
            signals=data.get("signals", []),
            email_alternatives=[
                OutreachEmail.model_validate(email)
                for email in data.get("email_alternatives", [])
            ],
        )

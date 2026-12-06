"""Tests for how the outreach email is planned, written and checked.

The email is produced in three steps. First the project itself (not
the AI) chooses one finding to lead with and a reason it stands out.
Then the AI writes the email. Finally the project checks the draft
against a list of measurable style rules and, if any are broken, asks
the AI once to fix them.

Only the middle step involves the AI, and here it is replaced by the
pretend AI from ``conftest.py``, so these tests need no connection.

Assumption: these tests confirm the rules are applied. They cannot
tell whether an email is persuasive; that needs a human reader.
"""

from dataclasses import replace

from langchain_core.messages import AIMessage

from edgar_brief.catalog import load_catalog
from edgar_brief.outreach import (
    EmailAngle,
    angle_kinds,
    choose_angles,
    compose_email,
    plain_statistic,
    remove_dashes,
    review_email,
    standardize_frame,
)
from edgar_brief.pipeline import generate_brief, redraft_emails
from edgar_brief.report import render_markdown
from edgar_brief.schemas import EvidenceCheck, OutreachEmail, Priority
from tests.conftest import ScriptedChatModel
from tests.test_pipeline import scripted_model

TOPICS = load_catalog()
CYBER_TOPIC = next(topic for topic in TOPICS if topic.id == "cybersecurity")

# An email that follows every style rule: about 90 words, one question,
# mostly about "you", sentences of different lengths, no quotations.
GOOD_BODY = (
    "Hi [First Name],\n\n"
    "Your fiscal year 2025 annual report says that a single supplier "
    "provides the sensors your robots depend on. That stood out. Few "
    "of the companies we compared describe a dependency this "
    "directly, and you spend more of your risk discussion on it than "
    "they do.\n\n"
    "If that supplier stumbled next quarter, how long could your "
    "production lines keep running? We help operations leaders map "
    "where a second source is worth its cost and where it is not.\n\n"
    "Would you have 20 minutes in the coming weeks to compare notes?\n\n"
    "[Your Name]"
)
# The kind of email the earlier version produced: three long
# quotations joined by filler words, nothing asked of the reader.
STILTED_BODY = (
    'I hope this finds you well. The report states that "we depend on '
    "a single supplier of lidar sensors and any disruption could halt "
    'production for an extended period of time". Additionally, the '
    'report states that "cybersecurity incidents could compromise '
    'customer data". Furthermore, we believe our services leverage '
    "deep expertise and we would like to tell you about our offerings "
    "and our team and our approach to these matters in a call."
)


def signal(**overrides):
    """One topic's statistics for a company, as the analytics give them.

    The default describes a topic that clearly stands out: 12% of the
    risk section against a typical 4% for seven peers, ranked first,
    with most of the wording new this year.
    """
    values = {
        "topic_id": "cybersecurity",
        "topic_name": "Cybersecurity Program and Threat Resilience",
        "share": 0.12,
        "peer_median": 0.04,
        "peer_rank": 1,
        "n_peers": 7,
        "peer_group": "Robot makers",
        "changed_share": 0.09,
        "has_prior_year": True,
        "score": 0.9,
        "rank": 1,
    }
    return {**values, **overrides}


def priority(title, topic_id, number):
    """A verified priority from a brief, with its fact-check record."""
    claim = Priority(
        title=title,
        text=f"{title} is a concern.",
        evidence_quote="quoted words from the filing",
        passage_id="p1",
        recommended_topic_ids=[topic_id],
        topic_rationale="Fits.",
    )
    check = EvidenceCheck(
        number=number,
        kind="priority",
        claim_text=claim.text,
        quote=claim.evidence_quote,
        status="verbatim",
        coverage=1.0,
    )
    return claim, check


def test_angle_kinds_lists_reasons_a_topic_stands_out():
    """The project decides which statistics are strong enough to mention.

    A statistic is only worth putting in an email if it is clear-cut.

    What is checked:

    * A topic far above its peers, mostly new, and large qualifies for
      all three reasons, strongest first: more than peers, new this
      year, a major theme.
    * A topic only slightly above the typical peer is not described as
      standing out against peers.
    * A topic that takes up a tiny part of the risk section gets no
      statistic at all, and neither does a company with no analytics.
      The email then relies on the filing's words alone.
    """
    assert angle_kinds(signal()) == ["peers", "new", "emphasis"]
    assert "peers" not in angle_kinds(signal(peer_median=0.10))
    assert angle_kinds(signal(share=0.01, changed_share=0.0)) == ["finding"]
    assert angle_kinds(None) == ["finding"]


def test_plain_statistic_uses_words_not_precise_figures():
    """Statistics are put into everyday words before they reach the AI.

    The comparison covers only a handful of peers, so a figure like
    "3.02 times" would sound more exact than it is.

    What is checked:

    * 12% against a typical 4% is described as "about 3 times".
    * When most peers do not mention the subject at all, the sentence
      says so instead of dividing by zero.
    * Wording that is mostly new is described as "Most of what...".
    * The topic is named in full, so the reader is not told that the
      statistic is about the one sentence being quoted.
    """
    text = plain_statistic(signal(), "peers", "Acme")
    assert "about 3 times as much" in text
    assert "Cybersecurity Program and Threat Resilience" in text
    assert "7 peer companies" in text

    none_do = plain_statistic(signal(peer_median=0.0), "peers", "Acme")
    assert "most do not discuss" in none_do

    assert plain_statistic(signal(), "new", "Acme").startswith("Most of")


def test_choose_angles_leads_with_the_strongest_priority():
    """Each draft offered to the seller opens with a different finding.

    Setup: a brief with two verified priorities. Supply chain has the
    higher priority score; cybersecurity the lower.

    What is checked:

    * The first angle is the supply-chain priority and the second is
      cybersecurity, so the two drafts differ in substance.
    * Each email is addressed to the executive who owns that topic
      (supply chain officer, security officer), not to one general
      contact.
    * The note for the seller carries the exact figures.
    * Asking for only one draft returns only the strongest.
    * A priority whose topic is not in the catalog is skipped.
    """
    priorities = [
        priority("Cyber threats", "cybersecurity", 3),
        priority("Single supplier", "supply-chain-resilience", 4),
        priority("Unknown", "not-a-topic", 5),
    ]
    signals = [
        signal(score=0.7, rank=2),
        signal(
            topic_id="supply-chain-resilience",
            topic_name="Supply Chain Resilience",
            score=0.95,
        ),
    ]
    angles = choose_angles(
        priorities, signals, TOPICS, company="Acme", fallback_role="CEO"
    )
    assert [a.claim_number for a in angles] == [4, 3]
    assert angles[0].recipient_role == "Chief Supply Chain Officer"
    assert angles[1].recipient_role == "Chief Information Security Officer"
    assert angles[0].kind == "peers"
    assert "12.0% of the risk section" in angles[0].basis

    only = choose_angles(
        priorities,
        signals,
        TOPICS,
        company="Acme",
        fallback_role="CEO",
        limit=1,
    )
    assert [a.claim_number for a in only] == [4]


def test_choose_angles_prefers_angles_the_seller_has_not_seen():
    """Asking for new drafts brings up different findings, not the same ones.

    Found in use: clicking "Write new drafts" returned almost the same
    emails, because the same findings were chosen again.

    Setup: the two priorities from the previous test. The seller
    already has a draft on the supply-chain finding that leads with
    the comparison against peers.

    What is checked: the next pair of angles starts with ones the
    seller has not seen (cybersecurity, and supply chain for a
    different reason), and the one already used is no longer among
    them.
    """
    priorities = [
        priority("Cyber threats", "cybersecurity", 3),
        priority("Single supplier", "supply-chain-resilience", 4),
    ]
    signals = [
        signal(score=0.7, rank=2),
        signal(
            topic_id="supply-chain-resilience",
            topic_name="Supply Chain Resilience",
            score=0.95,
        ),
    ]
    used = frozenset({(4, "Stands out against peers")})
    angles = choose_angles(
        priorities,
        signals,
        TOPICS,
        company="Acme",
        fallback_role="CEO",
        used=used,
    )
    assert [(a.claim_number, a.label) for a in angles] == [
        (3, "Stands out against peers"),
        (4, "New this year"),
    ]


def test_review_email_passes_a_fluent_draft_and_explains_a_stilted_one():
    """The style check tells a natural email from a stilted one.

    What is checked:

    * A short, direct email with one question passes with no
      complaints.
    * An email made of stacked quotations is rejected with specific,
      fixable reasons: too many quotations, a quotation that is too
      long, filler phrases to remove, no question for the reader, and
      too much about "we".
    * A sentence of more than 35 words is reported with its length.
    """
    assert review_email(OutreachEmail(subject="s", body=GOOD_BODY)) == []

    issues = " ".join(
        review_email(OutreachEmail(subject="s", body=STILTED_BODY))
    )
    assert "2 quotations" in issues
    assert "longer than 12 words" in issues
    assert "i hope" in issues and "additionally" in issues
    assert "genuine question" in issues
    assert 'less about "we"' in issues

    long_sentence = "You " + "really " * 40 + "should call. Why not?"
    wordy = review_email(OutreachEmail(subject="s", body=long_sentence))
    assert any("One sentence has 43 words" in issue for issue in wordy)


def issues_for(sentence):
    """Style problems found when one sentence is added to the good email."""
    body = GOOD_BODY.replace("That stood out.", sentence)
    return " ".join(review_email(OutreachEmail(subject="s", body=body)))


def test_review_email_flags_marks_of_machine_written_text():
    """Habits that make text read as machine-written are caught.

    Readers have learned to spot certain habits of AI writing, and an
    email that shows them is likely to be ignored. Each habit below is
    planted, one at a time, in an otherwise good email.

    What is checked: each of these is reported with an instruction on
    how to fix it.

    * A long dash, and a hyphenated word such as "20-minute".
    * A "not just X but Y" contrast, and "rather than".
    * A list of three things.
    * Buzzwords ("delve", "underscores"), inflated importance
      ("crucial"), and explaining the obvious ("which shows").

    And one thing that must not be reported: a hyphen inside a
    quotation from the filing, because the company's own words are
    never altered.
    """
    assert "dash and hyphen" in issues_for("That stood out — a lot.")
    assert "dash and hyphen" in issues_for("A 20-minute call would help.")
    assert "contrast" in issues_for("It is not just a cost, it is a risk.")
    assert "contrast" in issues_for("You buy rather than build.")
    assert "list of three" in issues_for("It touches cost, speed, and safety.")
    words = issues_for(
        "We delve into this, which shows it is crucial and underscores it."
    )
    for word in ("delve", "which shows", "crucial", "underscores"):
        assert word in words

    quoted = issues_for('You call it "a well-known risk" yourself.')
    assert "dash and hyphen" not in quoted


def test_remove_dashes_guarantees_none_are_left():
    """No dash or hyphen can reach the seller, whatever the AI writes.

    The AI is asked to avoid them and asked again if it does not. This
    is the final safety net, applied by the project itself.

    What is checked:

    * A long dash becomes a comma.
    * A hyphenated word becomes two words, and a range such as "3-5"
      becomes "3 to 5".
    * Words inside quotation marks are left exactly as the company
      wrote them, and the "[First Name]" placeholder is untouched.
    """
    cleaned = remove_dashes(
        "Hi [First Name], we saw “a well-known risk” here — a tough "
        "trade-off for a 20-minute call in 3-5 days."
    )
    assert cleaned == (
        "Hi [First Name], we saw “a well-known risk” here, a tough "
        "trade off for a 20 minute call in 3 to 5 days."
    )


def test_standardize_frame_removes_invented_names():
    """A made-up name can never reach the seller.

    Seen in a live run: the AI opened with "Hi Jane," and signed off
    as "Alex", although it was told to leave placeholders.

    What is checked: whatever greeting and signature the AI wrote are
    replaced by "Hi [First Name]," and "[Your Name]", an email with
    neither gets both, and the text in between is untouched.
    """
    fixed = standardize_frame("Hi Jane,\n\nOne point. A question?\n\nAlex")
    assert fixed == (
        "Hi [First Name],\n\nOne point. A question?\n\n[Your Name]"
    )
    bare = standardize_frame("One point. A question?")
    assert bare.startswith("Hi [First Name],")
    assert bare.endswith("[Your Name]")


def make_angle():
    """An angle to write an email about, as ``choose_angles`` builds it."""
    return EmailAngle(
        kind="peers",
        claim_number=3,
        statement="Acme depends on one sensor supplier.",
        quote="a single supplier of lidar sensors",
        topic=CYBER_TOPIC,
        recipient_role="Chief Information Security Officer",
        evidence="Acme gives about twice as much...",
        basis="exact figures",
    )


def reply(body):
    """What the pretend AI says back when asked for an email."""
    return AIMessage(content=f"Subject: One supplier\n\n{body}")


def test_compose_email_asks_for_one_rewrite_when_a_draft_is_stilted():
    """A draft that breaks the style rules is sent back once.

    Setup: the pretend AI first writes the stilted email, then, when
    asked again, the fluent one.

    What is checked:

    * The AI is asked twice, and the second request lists the
      problems found in the first draft.
    * The fluent rewrite is the one that is kept, with no problems
      left.
    * The email records who it is for and why it leads with this
      finding, for the seller to see.
    """
    seen = []

    class Recorder(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append(messages[0].content)
            return super()._generate(messages, *args, **kwargs)

    model = Recorder(responses=[reply(STILTED_BODY), reply(GOOD_BODY)])
    email = compose_email(
        model, make_angle(), company="Acme", fiscal_year=2025
    )
    assert len(seen) == 2
    assert "What makes it stand out: Acme gives about twice" in seen[0]
    assert "Problems to fix" in seen[1] and "quotations" in seen[1]
    assert email.issues == []
    assert "single supplier" in email.body
    assert email.angle == "Stands out against peers"
    assert email.recipient_role == "Chief Information Security Officer"
    assert email.claim_number == 3


def test_compose_email_keeps_the_first_draft_if_the_rewrite_is_worse():
    """A rewrite can never make the email worse.

    Setup: the pretend AI first writes the fluent email with one small
    flaw added (a filler phrase), then answers the rewrite request
    with the stilted email.

    What is checked: the first draft is kept, and its one remaining
    problem is recorded so the seller can see it. A fluent draft with
    no problems is not sent back at all.
    """
    flawed = GOOD_BODY.replace("That stood out.", "That is a robust point.")
    model = ScriptedChatModel(responses=[reply(flawed), reply(STILTED_BODY)])
    email = compose_email(
        model, make_angle(), company="Acme", fiscal_year=2025
    )
    assert "robust point" in email.body
    assert email.issues == ["Remove these phrases: robust."]

    clean = ScriptedChatModel(responses=[reply(GOOD_BODY)])
    compose_email(clean, make_angle(), company="Acme", fiscal_year=2025)
    assert clean.calls == 1


def test_compose_email_strips_dashes_the_ai_refuses_to_drop():
    """If the AI keeps using a dash after being asked not to, it is removed.

    Setup: the pretend AI writes the good email with a long dash in
    it, and gives the same answer each time it is asked to fix it.

    What is checked: the AI is asked three times in all (the first
    draft and the two rewrites allowed), and the email handed to the
    seller has a comma where the dash was and no remaining problems.
    """
    dashed = GOOD_BODY.replace("That stood out.", "That stood out — a lot.")
    model = ScriptedChatModel(responses=[reply(dashed)])
    email = compose_email(
        model,
        make_angle(),
        company="Acme",
        fiscal_year=2025,
        max_revisions=2,
    )
    assert model.calls == 3
    assert "—" not in email.body
    assert "That stood out, a lot." in email.body
    assert email.issues == []


def test_redraft_emails_rewrites_without_repeating_the_research(
    settings, filing_index
):
    """Fresh emails can be written from a saved brief at little cost.

    The research takes dozens of AI requests; an email takes one or
    two. A seller who wants another draft should not have to wait for
    the research again.

    Setup: a brief is produced as usual, then new emails are requested
    with a pretend AI that writes the fluent email.

    What is checked:

    * Only one AI request is made (the email; no research steps).
    * That request includes the current draft with an instruction to
      write something different, so the new draft is not a repeat.
    * The brief's claims and fact-check results are untouched.
    * The new email replaces the old one, and the saved report shows
      it together with the reason for its angle.
    """
    records = filing_index.records
    mdna_id = records[records["text"].str.contains("Cloud computing costs")][
        "chunk_id"
    ].iloc[0]
    result = generate_brief(
        "ACME",
        settings,
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )
    seen = []

    class Recorder(ScriptedChatModel):
        def _generate(self, messages, *args, **kwargs):
            seen.append(messages[0].content)
            return super()._generate(messages, *args, **kwargs)

    writer = Recorder(responses=[reply(GOOD_BODY)])
    updated = redraft_emails(result, settings, chat_model=writer)
    # The AI is shown the current draft and told to write something else.
    assert "wants something different" in seen[0]
    assert "Peers saved 30%" in seen[0]

    assert writer.calls == 1
    assert updated.checks == result.checks
    assert updated.email.subject == "One supplier"
    assert updated.email.issues == []
    assert updated.email_flags == []
    report = render_markdown(updated, TOPICS)
    assert "**To:** Chief Information Officer" in report
    assert "Why this angle (From the filing)" in report


def test_alternative_drafts_are_saved_and_shown(settings, filing_index):
    """When there are two drafts, both survive saving and appear in the report.

    Setup: a finished brief is given a second, alternative email.

    What is checked: after converting the result to its saved form and
    back, both emails are still there in order, and the report lists
    the second under an "Alternative" heading with its topic.
    """
    from edgar_brief.schemas import BriefResult

    records = filing_index.records
    mdna_id = records[records["text"].str.contains("Cloud computing costs")][
        "chunk_id"
    ].iloc[0]
    result = generate_brief(
        "ACME",
        settings,
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )
    second = OutreachEmail(
        subject="Another angle",
        body=GOOD_BODY,
        topic="Supply Chain Resilience",
        angle="New this year",
    )
    result = replace(result, email_alternatives=[second])

    restored = BriefResult.from_dict(result.to_dict())
    assert [e.subject for e in restored.emails] == [
        "Your cloud costs",
        "Another angle",
    ]
    report = render_markdown(restored, TOPICS)
    assert "### Alternative: Supply Chain Resilience · New this year" in report

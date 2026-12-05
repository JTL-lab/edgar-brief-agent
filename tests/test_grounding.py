"""Tests for the fact-check on every claim in a brief ("grounding").

To safeguard against hallucinations, every statement in a brief must 
come with a quote, and a plain text comparison checks that the quote 
really appears in the filing. Each claim gets one of three verdicts:

* "verbatim": the quote is in the filing word for word.
* "approximate": almost word for word (at least 85% of it matches as
  one unbroken run).
* "unsupported": the quote cannot be found. The claim is not trusted.

These tests use two short invented passages from a pretend Acme
filing, labelled A-1 and A-2, so we know exactly which quotes are
genuine.
"""

from urllib.parse import unquote

from edgar_brief.grounding import (
    build_deep_link,
    check_email,
    drop_unsupported,
    extract_specifics,
    locate_quote,
    normalize,
    quote_coverage,
    unsupported_specifics,
    verify_brief,
)
from edgar_brief.schemas import (
    AccountBrief,
    CitedStatement,
    OutreachEmail,
    Priority,
)

# Web address of the pretend filing.
URL = "https://www.sec.gov/Archives/acme-2025.htm"
# The two passages the agent is assumed to have read during research.
# A-1 comes from Risk Factors (Item 1A of an annual report) and A-2
# from Management's Discussion (Item 7). A-2 deliberately contains
# curly quotation marks and a line break in the middle of a sentence,
# as real filings do.
PASSAGES = {
    "A-1": {
        "text": "We rely on a single supplier of lidar sensors.",
        "fiscal_year": 2025,
        "section": "risk_factors",
        "section_title": "Risk Factors",
        "filing_url": URL,
    },
    "A-2": {
        "text": (
            "Cloud costs rose sharply as we trained “larger” "
            "models,\nreducing gross margin by 2 points in fiscal 2025."
        ),
        "fiscal_year": 2025,
        "section": "mdna",
        "section_title": "Management's Discussion and Analysis",
        "filing_url": URL,
    },
}


def priority(quote, passage_id="A-1", topics=("cloud-cost",), text="S"):
    """Build one "priority" claim as the agent would write it.

    Only the parts a test cares about need to be given: the quote, the
    passage the agent says it came from, the advisory topics it
    recommends, and the statement itself. The rest are placeholders.
    """
    return Priority(
        title="T",
        text=text,
        evidence_quote=quote,
        passage_id=passage_id,
        recommended_topic_ids=list(topics),
        topic_rationale="R",
    )


def check(quote, **kwargs):
    """Fact-check a single claim and return its verdict.

    Wraps the claim in a minimal brief and runs the real verification
    on it. The only valid advisory topic in these tests is
    "cloud-cost".
    """
    brief = AccountBrief(overview=[], priorities=[priority(quote, **kwargs)])
    return verify_brief(brief, PASSAGES, {"cloud-cost"})[0]


def test_normalize_unifies_typography():
    """Differences in punctuation style and spacing are ignored.

    Before comparing a quote with the filing, both are put into one
    standard form: lower case, straight quotation marks instead of
    curly ones, and single spaces instead of line breaks or gaps.

    What is checked: a phrase with curly quotes, a line break and
    extra spaces comes out in that standard form.
    """
    assert normalize("“Hello” \n  World’s") == "hello\" world's"


def test_exact_quote_is_verbatim_despite_case_and_whitespace():
    """A genuine quote passes even if capitals or spacing differ.

    What is checked: the quote is copied from passage A-1 but with
    extra spaces and one word in capitals. It is still judged
    "verbatim" with a full match (1.0 means 100%), it is attributed
    to A-1, and no correction to the citation was needed.
    """
    result = check("a single   SUPPLIER of lidar sensors")
    assert (result.status, result.coverage) == ("verbatim", 1.0)
    assert result.passage_id == "A-1"
    assert not result.citation_corrected


def test_supported_claim_gets_full_source_details():
    """A verified claim comes with everything needed to look it up.

    What is checked: once a quote is found, the result records the
    fiscal year (2025), the part of the annual report (Item 1A, Risk
    Factors), the web address of the filing, and a "deep link": the
    same address with extra text on the end that makes a web browser
    jump to the quote and highlight it.
    """
    result = check("single supplier of lidar sensors")
    assert (result.fiscal_year, result.item) == (2025, "Item 1A")
    assert result.section_title == "Risk Factors"
    assert result.filing_url == URL
    assert result.deep_link.startswith(URL + "#:~:text=")


def test_curly_quotes_do_not_break_matching():
    """Straight versus curly quotation marks do not cause a mismatch.

    What is checked: the filing prints “larger” with curly marks and
    the agent's quote uses straight ones. The quote is still accepted as
    word for word.
    """
    result = check('trained "larger" models', passage_id="A-2")
    assert result.status == "verbatim"


def test_wrong_citation_is_corrected():
    """A real quote attributed to the wrong passage is fixed, not failed.

    AI models sometimes quote correctly but point at a neighbouring
    passage.

    What is checked: the quote is from A-2 but the claim says A-1. The
    check searches the other passages the AI read, finds the quote in
    A-2, marks it verified, records that the citation was corrected,
    and reports the right part of the report (Item 7).
    """
    result = check("Cloud costs rose sharply", passage_id="A-1")
    assert result.status == "verbatim"
    assert result.passage_id == "A-2"
    assert result.citation_corrected
    assert result.item == "Item 7"


def test_unknown_passage_id_still_finds_quote():
    """A real quote with a made-up passage label is still traced.

    What is checked: the claim cites a passage id that does not exist.
    Because the quote itself is genuine, the check finds where it
    really comes from and notes that the citation was corrected.
    """
    result = check("single supplier of lidar", passage_id="made-up")
    assert result.status == "verbatim"
    assert result.citation_corrected


def test_near_quote_is_approximate():
    """A quote with a small slip is labelled "approximate", not exact.

    What is checked: the quote matches passage A-1 except for one
    extra word added at the end ("today"). It is accepted, but with
    the weaker label "approximate" and a match score between 85% and
    100%, so a reader can see it is not exact.
    """
    result = check("We rely on a single supplier of lidar sensors today")
    assert result.status == "approximate"
    assert 0.85 <= result.coverage < 1


def test_paraphrase_is_unsupported_and_has_no_source():
    """A reworded "quote" is rejected.

    What is checked: this "quote" means roughly the same as passage
    A-1 but uses different words, so it is not a quote at all. It is
    judged "unsupported", and it is given no source and no link,
    because there is nothing genuine to point to.

    Why it matters: this is the case the whole check exists for, an AI
    presenting its own wording as if it were the company's.
    """
    result = check("The company depends heavily on one vendor for parts")
    assert result.status == "unsupported"
    assert not result.supported
    assert result.passage_id is None
    assert result.deep_link is None


def test_unknown_topic_ids_are_flagged():
    """Advisory topics that do not exist in the catalog are flagged.

    What is checked: the claim recommends two topics, one real
    ("cloud-cost") and one the AI invented. Only the invented one is
    reported as unknown.
    """
    result = check("lidar sensors", topics=("cloud-cost", "invented-topic"))
    assert result.unknown_topic_ids == ["invented-topic"]


def test_empty_quote_has_zero_coverage():
    """A blank quote counts as no evidence.

    What is checked: a quote made only of spaces scores 0% against any
    text, so a claim cannot pass the check by leaving its quote empty.
    """
    assert quote_coverage("  ", "anything") == 0.0


def test_all_claim_kinds_are_checked_and_numbered():
    """Every kind of statement in a brief is checked, not just some.

    A brief has three kinds of statement: overview points, priorities,
    and changes since last year.

    What is checked: with one of each, all three are checked and
    numbered 1, 2, 3 in the order they appear. Those numbers become
    the citation numbers a reader sees, like [1]. All three are
    genuine here, so all pass.
    """
    statement = CitedStatement(
        text="Acme relies on one lidar supplier.",
        evidence_quote="single supplier of lidar sensors",
        passage_id="A-1",
    )
    brief = AccountBrief(
        overview=[statement],
        priorities=[priority("Cloud costs rose sharply", passage_id="A-2")],
        changes_since_last_year=[statement],
    )
    checks = verify_brief(brief, PASSAGES, {"cloud-cost"})
    assert [(c.number, c.kind) for c in checks] == [
        (1, "overview"),
        (2, "priority"),
        (3, "change"),
    ]
    assert all(c.supported for c in checks)


def test_locate_quote_returns_offsets_into_original_text():
    """The exact position of a quote in the filing can be found.

    To highlight a quote, we need to know where it starts and ends in
    the filing's own text.

    What is checked:

    * The AI's version of the quote (straight quotes, capitals, a
      space where the filing has a line break) is located, and the
      text at that position is the filing's own wording, curly quotes
      and line break included.
    * A phrase that is not in the text returns "not found".
    """
    text = PASSAGES["A-2"]["text"]
    start, end = locate_quote('trained "larger" MODELS, reducing gross', text)
    assert text[start:end] == "trained “larger” models,\nreducing gross"
    assert locate_quote("not in there", text) is None


def test_deep_link_uses_filing_wording_and_encodes_syntax():
    """The link that opens a filing at a quote is built correctly.

    Modern browsers can open a page and jump to a phrase if the
    address ends with ``#:~:text=first words,last words``. The browser
    highlights everything between the two.

    What is checked:

    * For a long quote, the link uses the first five and last five
      words, taken from the filing's own text.
    * There is exactly one plain comma, the one that separates start
      from end. Commas, hyphens and "&" have special meanings in this
      kind of link, so any inside the quoted words are written in
      coded form (for example a space becomes ``%20``).
    * For a short quote, the whole quote is used.
    * If the quote cannot be found, the link is just the ordinary
      address of the filing, which still opens.

    Assumption: this confirms the link is formed correctly. Whether a
    particular browser then scrolls and highlights is up to the
    browser and is not tested here.
    """
    text = PASSAGES["A-2"]["text"]
    quote = (
        'Cloud costs rose sharply as we trained "larger" models, '
        "reducing gross margin by 2 points"
    )
    link = build_deep_link(URL, quote, text)
    fragment = link.split("#:~:text=")[1]
    start, end = fragment.split(",")  # exactly one unencoded comma
    # "unquote" turns the coded form back into ordinary words.
    assert unquote(start) == "Cloud costs rose sharply as"
    assert unquote(end) == "gross margin by 2 points"
    assert "-" not in fragment and "&" not in fragment

    short = build_deep_link(URL, "single supplier", PASSAGES["A-1"]["text"])
    assert short == URL + "#:~:text=single%20supplier"
    assert build_deep_link(URL, "absent text", text) == URL


def test_extract_specifics_finds_numbers_and_proper_nouns():
    """The checkable details in a sentence are picked out.

    "Specifics" are the details a reader would want to double-check:
    numbers, and names (capitalised words in the middle of a
    sentence).

    What is checked: from the sample sentence we get the two numbers
    and the two-word company name. Not picked out:

    * "Margin" and "The", which are capitalised only because they
      start a sentence.
    * "R&D" and "ESG". Abbreviations are skipped on purpose: a filing
      usually spells the words out ("research and development"), so
      flagging them would raise false alarms.
    """
    text = "Margin fell 2 points. The firm bought Activision Blizzard in 2023 to grow R&D and ESG work."
    assert extract_specifics(text) == ["2", "2023", "Activision", "Blizzard"]


def test_unsupported_specifics_flags_imported_facts():
    """Numbers and names that are not in the cited passage are flagged.

    A quote can be genuine while the agent's sentence around it adds a
    detail from its own general knowledge. This check catches that.

    What is checked, against passage A-2:

    * A sentence using only details found in the passage, plus the
      company's own name (always allowed), raises no flags.
    * A sentence mentioning "40%" and "Initech", neither of which is
      in the passage, has both flagged.
    * The same check runs as part of the full fact-check: a claim with
      a genuine quote but an added name gets "Initech" flagged.

    Assumption: this is a rule of thumb, not proof. It cannot tell
    whether a sentence is a fair reading of the passage, only whether
    its numbers and names appear there.
    """
    source = PASSAGES["A-2"]["text"]
    assert (
        unsupported_specifics(
            "Acme's cloud costs cut margin by 2 points.", source, ("Acme Inc",)
        )
        == []
    )
    flagged = unsupported_specifics(
        "Costs rose 40% after the Initech deal.", source
    )
    assert flagged == ["40", "Initech"]

    result = check(
        "Cloud costs rose sharply",
        passage_id="A-2",
        text="Costs rose after the Initech deal.",
    )
    assert result.unsupported_specifics == ["Initech"]


def test_drop_unsupported_removes_claims_and_marks_checks():
    """Claims that fail the fact-check are taken out of the brief.

    The pretend brief has three claims: an overview point with an
    invented quote, a priority with a genuine quote, and a priority
    with an invented quote.

    What is checked:

    * The cleaned brief has no overview points and one priority: only
      the genuine claim is left.
    * Each failed claim is marked "removed" in the record of checks,
      so the reader can still be told what was taken out and why.
    * The agent's original brief is left as it was; the cleaning produces
      a separate copy.
    """
    brief = AccountBrief(
        overview=[
            CitedStatement(
                text="Invented.", evidence_quote="not real", passage_id="A-1"
            )
        ],
        priorities=[
            priority("single supplier of lidar"),
            priority("we will triple revenue by acquiring rivals"),
        ],
    )
    checks = verify_brief(brief, PASSAGES, {"cloud-cost"})
    cleaned = drop_unsupported(brief, checks)

    assert cleaned.overview == []
    assert len(cleaned.priorities) == 1
    assert [c.removed for c in checks] == [True, False, True]
    assert len(brief.priorities) == 2  # original is untouched


def test_check_email_flags_untraceable_numbers():
    """Numbers in the draft email that have no source are flagged.

    A wrong figure in an email to a customer is the most embarrassing
    kind of mistake, so every number in the draft is traced.

    What is checked: the email contains four numbers.

    * "2025" and "20" are expected (the fiscal year, and the length of
      the meeting the email asks for), so they are allowed.
    * "2" appears in the evidence ("2 points"), so it is fine.
    * "35" appears nowhere in the evidence, so it alone is flagged for
      the seller to check before sending.
    """
    email = OutreachEmail(
        subject="Your FY2025 report",
        body="Margin fell 2 points. Peers cut costs 35%. Free for 20 minutes?",
    )
    flags = check_email(
        email, evidence=[PASSAGES["A-2"]["text"]], allowed=("2025", "20")
    )
    assert flags == ["35"]

"""Headless tests of the Streamlit app using Streamlit's AppTest.

The app is the point-and-click web page for the project. "Headless"
means these tests run the app without opening a browser window:
Streamlit's testing tool loads the page in memory and lets us read
what would be on screen and press its buttons from code.

The app is pointed at a temporary folder containing the invented Acme
and Globex companies, and no real AI is contacted.

Assumption: these tests confirm what the page contains and how it
responds. They cannot judge how the page looks.
"""

from pathlib import Path

import pytest

from edgar_brief.catalog import load_catalog
from edgar_brief.pipeline import generate_brief, list_companies
from edgar_brief.report import highlight_quote_html, save_brief
from tests.test_pipeline import scripted_model

# Skip this whole file if Streamlit is not installed (it is an optional
# extra, needed only for the demo app).
pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture
def app_env(settings, filing_index, monkeypatch):
    """Point the app at a temporary data directory with one saved index.

    The index holds the two invented companies. The app finds its data
    and output folders through two settings, which are redirected here
    to throwaway folders so no real data is read or changed.
    """
    filing_index.save(settings.index_dir)
    monkeypatch.setenv("EDGAR_BRIEF_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("EDGAR_BRIEF_OUTPUT_DIR", str(settings.output_dir))
    return settings


def all_text(app):
    """Gather all the visible wording on the page into one piece of text.

    Covers headings, paragraphs, captions and any information, warning
    or error boxes, so a test can simply ask "does the page say X?".
    """
    parts = [e.value for e in [*app.markdown, *app.caption, *app.title]]
    parts += [e.value for e in [*app.info, *app.warning, *app.error]]
    return "\n".join(str(p) for p in parts)


def test_list_companies(app_env, settings, tmp_path):
    """The app's company menu lists exactly what has been downloaded.

    What is checked:

    * Both invented companies are listed, in alphabetical order by
      company name.
    * Acme shows the two years of reports available, newest first.
    * With no data at all (an empty folder), the list is simply empty
      instead of causing an error.
    """
    companies = list_companies(app_env)
    assert list(companies["ticker"]) == ["ACME", "GBX"]
    acme = companies.set_index("ticker").loc["ACME"]
    assert acme["fiscal_years"] == [2025, 2024]
    from dataclasses import replace

    empty = list_companies(replace(settings, data_dir=tmp_path / "none"))
    assert empty.empty


def test_highlight_quote_html_marks_and_escapes():
    """A quote is highlighted inside its surrounding passage, safely.

    In the app, a reader can expand a claim to see the quote
    highlighted within the paragraph it came from.

    What is checked:

    * The quote is wrapped in highlight markers, using the filing's
      own capitalisation even though the search wording differed.
    * Characters that mean something to a web browser (``<`` and
      ``>``) are made harmless, so text from a filing can never be
      mistaken for page code. This is a standard safety measure.
    * Line breaks in the passage are kept as line breaks on the page.
    * If the quote is not in the passage, nothing is highlighted.
    """
    html = highlight_quote_html(
        "Costs <rose> sharply.\nMargin fell.", "margin FELL"
    )
    assert "<mark>Margin fell</mark>" in html
    assert "&lt;rose&gt;" in html and "<br>" in html
    assert "<mark>" not in highlight_quote_html("abc", "zzz")


def test_app_prompts_to_generate_when_no_brief_saved(app_env):
    """With companies but no briefs yet, the app invites you to make one.

    What is checked: the page opens without any error, the company
    menu offers both companies by name and ticker, and the page says
    that there is no saved brief for this company yet.
    """
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert app.selectbox[0].options == [
        "Acme Robotics Inc (ACME)",
        "Globex Bank Corp (GBX)",
    ]
    assert "No saved brief for this company yet" in all_text(app)


def test_app_shows_saved_brief_with_citations(app_env, filing_index):
    """A saved brief is displayed in full, with its citations and email.

    Setup: a brief for Acme is produced with the scripted AI from
    ``test_pipeline.py`` (five claims, two of them invented) and saved,
    exactly as a real run would save it. Then the app is opened.

    What is checked on the page:

    * The title is the company's name.
    * The summary figures read "3 of 5" claims verified and "2"
      unverified claims removed.
    * The verified priority appears with its heading, its genuine
      quote, and a numbered citation linking to the SEC filing.
    * The warning about the unsourced figure "30" in the email is
      shown.
    * The email's subject and body appear in boxes the user can edit.
    * At least one table (the list of sources) is shown.
    """
    records = filing_index.records
    mdna_id = records[records["text"].str.contains("Cloud computing costs")][
        "chunk_id"
    ].iloc[0]
    result = generate_brief(
        "ACME",
        app_env,
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )
    save_brief(result, load_catalog(), app_env.briefs_dir)

    # Open the app now that a saved brief exists.
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    text = all_text(app)

    assert app.title[0].value == "Acme Robotics Inc (ACME)"
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Claims verified"] == "3 of 5"
    assert metrics["Unverified claims removed"] == "2"
    assert "#### 1. Rising cloud costs" in text
    assert "[[3]](https://www.sec.gov/" in text  # inline citation link
    assert "Cloud computing costs rose sharply" in text
    assert "these numbers are not in the cited evidence: 30" in text.lower()
    assert app.text_input(key="subject_ACME").value == "Your cloud costs"
    assert "Peers saved 30%" in app.text_area(key="body_ACME").value
    assert len(app.dataframe) >= 1


def test_app_handles_empty_index(settings, monkeypatch):
    """A brand-new installation shows guidance, not an error.

    What is checked: with nothing downloaded at all, the page still
    opens without error and tells the user that no companies are
    indexed yet.
    """
    monkeypatch.setenv("EDGAR_BRIEF_DATA_DIR", str(settings.data_dir))
    monkeypatch.setenv("EDGAR_BRIEF_OUTPUT_DIR", str(settings.output_dir))
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert "No companies are indexed yet" in all_text(app)


def test_app_explains_a_failed_generation_and_offers_other_models(
    app_env, monkeypatch
):
    """When generating a brief fails, the app says why and what to do.

    Guards against a problem found in real use: generating a brief for
    JPMorgan showed only "Generation failed". The actual cause, that
    the free AI service's daily allowance had run out, was hidden.

    How: the AI step is replaced with one that always fails with the
    same "daily limit reached" error the real service gives. The test
    then presses the Generate button.

    What is checked:

    * The settings offer a choice of AI models, including a second
      one to switch to.
    * After the failure, the page itself does not crash.
    * A plain-English message says the daily allowance for the model
      is used up and suggests switching to another model.
    * The original technical message is still available for anyone
      who needs it (we look for the usage figure it contains).
    """

    def out_of_quota(*args, **kwargs):
        raise RuntimeError(
            "Error code: 429 - tokens per day (TPD): Limit 200000, Used "
            "199052. Please try again in 6m36s. rate_limit_exceeded"
        )

    # A dummy key and fixed model choice, so the test does not depend
    # on the settings of the computer it runs on.
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr("edgar_brief.pipeline.run_agent", out_of_quota)
    monkeypatch.setattr(
        "edgar_brief.pipeline.load_or_build_index",
        lambda settings, embedder=None: _saved_index(settings),
    )

    app = AppTest.from_file(APP, default_timeout=30).run()
    model_picker = next(s for s in app.selectbox if s.label == "Model")
    assert "openai/gpt-oss-20b" in model_picker.options

    # Press the "Generate" button and let the page update.
    generate = next(b for b in app.button if "Generate" in b.label)
    app = generate.click().run()
    assert not app.exception
    errors = " ".join(e.value for e in app.error)
    assert "free daily allowance for openai/gpt-oss-120b is used up" in errors
    assert "Switch to another model" in errors
    assert any("199052" in c.value for c in app.code)  # raw detail kept


def _saved_index(settings):
    """Load the sample search index using the stand-in language model.

    Used by the test above so the app does not try to download the
    real model.
    """
    from edgar_brief.index import VectorIndex
    from tests.conftest import HashingEmbedder

    return VectorIndex.load(settings.index_dir, HashingEmbedder())


def build_robot_corpus(app_env):
    """Give the app analytics for the invented "robot makers" corpus.

    The same six companies as in ``test_analytics.py``: identical risk
    text in 2024, and in 2025 only Acme changes (it edits its cyber
    paragraph and adds a climate paragraph).
    """
    from dataclasses import replace

    import pandas as pd

    from edgar_brief.analytics.signals import build_signals
    from edgar_brief.ingestion import FILING_COLUMNS
    from tests.conftest import HashingEmbedder
    from tests.test_analytics import (
        CLIMATE,
        CYBER,
        CYBER_EDITED,
        SUPPLY,
        TALENT,
        UNIVERSE,
        risk_row,
    )

    base = [CYBER, SUPPLY, TALENT]
    rows = []
    for cik, ticker in enumerate(UNIVERSE["Robot makers"], start=1):
        rows.append(risk_row(cik, ticker, 2024, base))
        latest = [CYBER_EDITED, SUPPLY, TALENT, CLIMATE] if cik == 1 else base
        rows.append(risk_row(cik, ticker, 2025, latest))
    app_env.filings_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=FILING_COLUMNS).to_parquet(
        app_env.filings_path, index=False
    )
    loose = replace(app_env, topic_min_z=0.5, change_match_threshold=0.6)
    build_signals(loose, HashingEmbedder(), universe=UNIVERSE)


def test_app_shows_insights_when_analytics_exist(app_env, monkeypatch):
    """The Insights view shows a company's statistics and a chart.

    Setup: the app is given analytics for the invented six-company
    "robot makers" corpus from ``test_analytics.py``. In that corpus
    Acme is the one company whose risk text changed in its latest
    year. No brief has been saved, so the app shows the Insights view
    on its own.

    What is checked:

    * The page opens without error and has an Insights heading.
    * It states how much of Acme's risk text is new or reworded, and
      the typical figure across all companies (0%, since nobody else
      changed anything).
    * A chart comparing Acme with its peers is drawn.
    * A table lists the ranked topics with their priority scores.
    """
    build_robot_corpus(app_env)

    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    assert "Insights" in [h.value for h in app.header]
    metrics = {m.label: m.value for m in app.metric}
    assert metrics["Risk wording that is new"] not in ("0%", "")
    assert metrics["Typical across all companies"] == "0%"
    kinds = {element.type for element in app.main}
    assert any("vega" in kind for kind in kinds), kinds
    table = app.dataframe[0].value
    assert list(table["Rank"]) == sorted(table["Rank"])
    assert "Priority score" in table.columns
    assert "Company-specific wording" in metrics


def test_app_portfolio_view_ranks_accounts_for_a_topic(app_env):
    """The Portfolio view lists the accounts to contact about a topic.

    Setup: the same invented corpus. The page is opened through a link
    that names the Portfolio view, the way a bookmark would.

    What is checked:

    * The page opens without error on the Portfolio view.
    * It shows how many accounts raise the chosen topic.
    * A chart is drawn, and the ranking table lists companies with
      their priority score, best first.
    * Choosing sustainability, which only Acme writes about, leaves
      exactly one account in the table.
    """
    build_robot_corpus(app_env)

    app = AppTest.from_file(APP, default_timeout=30)
    app.query_params["view"] = "Portfolio"
    app.run()
    assert not app.exception
    assert app.title[0].value == "Targeted Account Outreach by Topic"
    assert "Accounts that raise it" in {m.label for m in app.metric}
    kinds = {element.type for element in app.main}
    assert any("vega" in kind for kind in kinds), kinds
    table = app.dataframe[0].value
    assert table["Priority score"].is_monotonic_decreasing

    picker = next(s for s in app.selectbox if s.label == "Advisory topic")
    picker.select("sustainability").run()
    assert not app.exception
    assert list(app.dataframe[0].value["Ticker"]) == ["ACME"]


def test_app_email_tab_explains_the_draft(app_env, filing_index):
    """The email tab shows why the draft says what it says.

    Setup: a saved Acme brief, produced with the scripted AI.

    What is checked: beside the editable email the page shows the
    angle the draft takes, the quotation from the filing it rests on,
    and the result of the style checks on the current text (the
    scripted email is very short, so it is told it is too short). A
    button offers to write new drafts.
    """
    records = filing_index.records
    mdna_id = records[records["text"].str.contains("Cloud computing costs")][
        "chunk_id"
    ].iloc[0]
    result = generate_brief(
        "ACME",
        app_env,
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )
    save_brief(result, load_catalog(), app_env.briefs_dir)

    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    text = all_text(app)
    assert "Based on the filing text" in text
    assert "Too short" in text
    assert app.text_input(key="to_ACME").value == "Chief Information Officer"
    assert any("Write new drafts" in b.label for b in app.button)


def test_app_write_new_drafts_replaces_the_email_and_says_so(
    app_env, filing_index, monkeypatch
):
    """Clicking "Write new drafts" shows new emails and confirms it.

    Found in use: the button appeared to do nothing. The progress
    message was at the bottom of the page, out of sight, and the new
    drafts were nearly identical to the old ones.

    Setup: a saved Acme brief. The email writer is replaced by a
    stand-in, first one that returns a new email, then one that fails
    the way the free AI service does when its allowance is used up.

    What is checked:

    * After a successful click, the subject box shows the new subject
      and a confirmation with the time appears on the page.
    * After a failed click, the old email is still there and the
      reason for the failure is shown, instead of nothing happening.
    """
    from dataclasses import replace

    from edgar_brief.schemas import OutreachEmail

    records = filing_index.records
    mdna_id = records[records["text"].str.contains("Cloud computing costs")][
        "chunk_id"
    ].iloc[0]
    result = generate_brief(
        "ACME",
        app_env,
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )
    save_brief(result, load_catalog(), app_env.briefs_dir)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("LLM_PROVIDER", "groq")

    def new_drafts(saved, settings, **kwargs):
        fresh = OutreachEmail(subject="A fresh subject", body="New body?")
        return replace(saved, email=fresh, email_alternatives=[])

    monkeypatch.setattr("edgar_brief.pipeline.redraft_emails", new_drafts)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert app.text_input(key="subject_ACME").value == "Your cloud costs"
    next(b for b in app.button if "Write new drafts" in b.label).click().run()
    assert not app.exception
    assert app.text_input(key="subject_ACME").value == "A fresh subject"
    assert any("New drafts written at" in s.value for s in app.success)

    def out_of_quota(saved, settings, **kwargs):
        raise RuntimeError("Rate limit reached on tokens per day (TPD)")

    monkeypatch.setattr("edgar_brief.pipeline.redraft_emails", out_of_quota)
    next(b for b in app.button if "Write new drafts" in b.label).click().run()
    assert not app.exception
    assert app.text_input(key="subject_ACME").value == "A fresh subject"
    assert any(
        "allowance" in e.value or "Rate limit" in e.value for e in app.error
    )

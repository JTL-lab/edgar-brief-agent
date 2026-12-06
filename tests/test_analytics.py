"""Tests for the corpus analytics (the "data science" layer).

The agent reads one company's filing. The analytics look across many
companies' filings and turn the Risk Factors text into numbers:

* emphasis: what share of a company's risk text is about each
  advisory topic,
* peer comparison: how that share compares with similar companies,
* change: how much of the text is new or reworded since last year,
* a priority score that combines the three.

No AI language model is involved in any of this, and nothing is
downloaded. The tests use either tiny hand-made tables, where the
right answer can be worked out by hand, or a small invented corpus of
six robot makers with two years of risk text each.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from edgar_brief import cli
from edgar_brief.analytics.change import (
    change_summary,
    classify_units,
    detect_changes,
    peer_match_similarity,
)
from edgar_brief.analytics.peers import ALL_COMPANIES, benchmark, peer_groups
from edgar_brief.analytics.portfolio import (
    rank_accounts,
    sectors,
    topic_overview,
)
from edgar_brief.analytics.scoring import score_topics, weight_sensitivity
from edgar_brief.analytics.signals import (
    account_signals,
    build_signals,
    describe_signal,
    load_signals,
)
from edgar_brief.analytics.specificity import nearest_company_similarity
from edgar_brief.analytics.topics import (
    NO_TOPIC,
    assign_topics,
    standardize,
    topic_shares,
)
from edgar_brief.analytics.units import build_units, split_units
from edgar_brief.analytics.validation import keyword_precision
from edgar_brief.catalog import load_catalog
from edgar_brief.embeddings import CachedEmbedder
from edgar_brief.ingestion import FILING_COLUMNS
from edgar_brief.pipeline import generate_brief
from edgar_brief.report import render_markdown
from tests.conftest import make_row
from tests.test_pipeline import scripted_model


def paragraph(sentence):
    """Repeat a sentence so it is long enough to count as a paragraph."""
    return " ".join([sentence] * 4)


# Building blocks for invented risk sections. Each is one paragraph
# about one subject, worded to share vocabulary with the matching
# advisory topic in the catalog.
CYBER = paragraph(
    "Cybersecurity threats such as ransomware and security breaches "
    "could disrupt our systems and expose sensitive data."
)
SUPPLY = paragraph(
    "Our supply chain depends on a few suppliers, and supplier "
    "disruption or logistics constraints could halt production."
)
TALENT = paragraph(
    "We compete to hire and retain skilled employees, and losing "
    "talent or key skills could slow our growth."
)
TAX = paragraph(
    "Changes in tax law or in our effective tax rate could reduce "
    "our earnings and cash flows in future periods."
)
CLIMATE = paragraph(
    "Climate change, emissions rules and sustainability reporting "
    "requirements could raise our costs and affect our operations."
)
# The cyber paragraph with one sentence added: the same paragraph,
# edited.
CYBER_EDITED = CYBER + (
    " In the past year we also saw more attacks that used artificial "
    "intelligence tools against our employees."
)

# The invented sector used for peer comparison.
UNIVERSE = {"Robot makers": ["ACME", "BOLT", "CIRC", "DYNA", "ERGO", "FLUX"]}


def risk_row(cik, ticker, year, paragraphs):
    """One company's Risk Factors section for one year."""
    return make_row(
        cik,
        ticker,
        f"{ticker} Corp",
        year,
        "risk_factors",
        "\n\n".join(paragraphs),
    )


@pytest.fixture
def corpus_settings(settings):
    """Settings pointing at an invented six-company corpus on disk.

    Every company has the same three paragraphs in 2024. In 2025:

    * ACME edits its cyber paragraph and adds a new climate paragraph
      (so ACME is the company whose text changed),
    * the other five companies repeat 2024 word for word.

    The thresholds are loosened because the stand-in embedder (which
    just counts shared words) gives lower similarity numbers than the
    real model.
    """
    base = [CYBER, SUPPLY, TALENT]
    rows = []
    for cik, ticker in enumerate(UNIVERSE["Robot makers"], start=1):
        rows.append(risk_row(cik, ticker, 2024, base))
        latest = [CYBER_EDITED, SUPPLY, TALENT, CLIMATE] if cik == 1 else base
        rows.append(risk_row(cik, ticker, 2025, latest))
    settings.filings_path.parent.mkdir(parents=True)
    pd.DataFrame(rows, columns=FILING_COLUMNS).to_parquet(
        settings.filings_path, index=False
    )
    return replace(settings, topic_min_z=0.5, change_match_threshold=0.6)


@pytest.fixture
def store(corpus_settings, embedder):
    """The analytics computed on the invented corpus."""
    return build_signals(corpus_settings, embedder, universe=UNIVERSE)


# --- Units: cutting a risk section into paragraphs -----------------------


def test_split_units_follows_paragraphs_and_cleans_artefacts():
    """A risk section is cut into sensible paragraph-sized pieces.

    The made-up section below has the awkward features of real
    filings.

    What is checked:

    * A short heading is attached to the paragraph it introduces
      instead of standing alone (a heading by itself says too little).
    * A stray page number ("27") between paragraphs is thrown away.
    * A sentence cut in half by a page break (the next piece starts
      with a lower-case letter) is stitched back together.
    * A very long paragraph is split into pieces no longer than the
      limit, so each fits the size the language model can read.
    """
    body = "The company faces intense competition in its markets. " * 6
    text = (
        "COMPETITION RISKS\n\n"
        + body.strip()
        + "\n\n27\n\ncontinued after the page break.\n\n"
        + "A very long paragraph sentence. " * 120
    )
    units = split_units(text, min_chars=250, max_chars=1600)

    assert units[0].startswith("COMPETITION RISKS\nThe company faces")
    assert units[0].endswith("continued after the page break.")
    assert not any(unit.strip() == "27" for unit in units)
    assert "27" not in units[0]
    assert len(units) > 2  # the long paragraph became several units
    assert max(len(unit) for unit in units) <= 1600


def test_build_units_labels_each_unit_with_its_source(filings):
    """Every unit records which company, year and filing it came from.

    Uses the shared sample filings (Acme and Globex).

    What is checked: only the Risk Factors section is used; each unit
    has a unique, readable id such as ``ACME-2025-risk_factors-u0000``;
    and each keeps the web address of its filing so it can be traced.
    """
    units = build_units(filings, min_chars=50)
    assert set(units["section"]) == {"risk_factors"}
    assert units["unit_id"].is_unique
    assert "ACME-2025-risk_factors-u0000" in set(units["unit_id"])
    assert units["filing_url"].notna().all()
    assert (units["n_chars"] == units["text"].str.len()).all()


# --- Topics: which advisory topic is a paragraph about? ------------------


def test_standardize_removes_the_advantage_of_broad_topics():
    """A topic that is "close to everything" does not win by default.

    Background: each paragraph gets a similarity number for each
    topic. A very general topic scores fairly high against every
    paragraph, so simply picking the highest number would label almost
    everything with that topic.

    The fix is to ask a fairer question: is this paragraph unusually
    close to the topic, compared with how close paragraphs normally
    are to it? (Statisticians call this a z-score.)

    The made-up numbers: topic A is broad (always around 0.8), topic B
    is specific (around 0.3, but 0.7 for the last paragraph).

    What is checked: on the raw numbers the last paragraph would be
    labelled A (0.8 beats 0.7). After the adjustment it is labelled B,
    because 0.7 is far above B's usual level while 0.8 is ordinary for
    A. The same adjustment can be reapplied later to new paragraphs.
    """
    similarity = np.array(
        [[0.80, 0.30], [0.82, 0.28], [0.78, 0.32], [0.80, 0.70]]
    )
    assert similarity[3].argmax() == 0  # raw numbers pick the broad topic

    z_scores, stats = standardize(similarity)
    assert z_scores[3].argmax() == 1  # adjusted numbers pick the specific one
    again, _ = standardize(similarity[:2], stats)
    assert np.allclose(again, z_scores[:2])


def test_assign_topics_leaves_weak_matches_unassigned():
    """A paragraph gets a topic only if the match is strong enough.

    Much of a risk section (tax, lawsuits, share price) is not about
    any advisory topic, and forcing a label on it would create noise.

    What is checked, with a required strength of 2.0: a paragraph
    scoring 2.5 for the first topic gets that topic; a paragraph whose
    best score is only 1.2 gets no topic at all.
    """
    z_scores = np.array([[2.5, 0.1], [0.4, 1.2]])
    topics, best = assign_topics(z_scores, ["a", "b"], min_z=2.0)
    assert topics == ["a", NO_TOPIC]
    assert best.tolist() == [2.5, 1.2]


def test_topic_shares_are_weighted_by_length_and_include_zeros():
    """Topic emphasis is the share of text, and absent topics count as 0.

    The hand-made filing has three paragraphs: 300 characters on
    topic "a", 100 on topic "b", and 600 with no topic.

    What is checked:

    * Topic "a" gets 30% (300 of 1,000 characters) and "b" gets 10%.
      Length is used, not the number of paragraphs, so a long
      discussion counts for more than a passing mention.
    * Topic "c", which the filing never mentions, still appears with
      0%. Without that row, a comparison across companies would
      silently leave out everyone who ignores the topic.
    """
    units = pd.DataFrame(
        {
            "unit_id": ["u1", "u2", "u3"],
            "cik": [1, 1, 1],
            "fiscal_year": [2025, 2025, 2025],
            "topic_id": ["a", "b", NO_TOPIC],
            "n_chars": [300, 100, 600],
        }
    )
    shares = topic_shares(units, ["a", "b", "c"]).set_index("topic_id")
    assert shares["share"].round(3).to_dict() == {"a": 0.3, "b": 0.1, "c": 0.0}
    assert shares.loc["a", "n_units"] == 1


def test_keyword_precision_compares_thresholds():
    """A rough quality check shows the trade-off in the topic threshold.

    Nobody has yet labelled paragraphs by hand, so there is no answer
    key. As a stand-in: a paragraph assigned to "cybersecurity" should
    nearly always contain a word like "cyber". The share that do is a
    rough measure of how often the assignment is right.

    The hand-made data has three paragraphs whose best topic is
    cybersecurity, with match strengths 3.0, 2.2 and 1.1. The two
    strong ones mention "cyber"; the weak one is really about tax.

    What is checked:

    * With a strict requirement (2.0), only the two strong ones are
      assigned and both pass the keyword check: 100% "precision", but
      only two thirds of the text is covered.
    * With a loose requirement (1.0), all three are assigned, so more
      text is covered but one assignment is wrong: precision drops.

    This is the trade-off used to choose the setting. It is an
    approximation, not a substitute for hand-labelled data.
    """
    units = pd.DataFrame(
        {
            "text": [
                "A cyber attack could harm us.",
                "Ransomware and cyber threats are rising.",
                "Tax rates may change.",
            ],
            "n_chars": [100, 100, 100],
        }
    )
    z_scores = np.array([[3.0], [2.2], [1.1]])
    report = keyword_precision(
        units, z_scores, ["cybersecurity"], [2.0, 1.0]
    ).set_index("min_z")
    assert report.loc[2.0, "precision"] == 1.0
    assert report.loc[2.0, "coverage"] == pytest.approx(2 / 3)
    assert report.loc[1.0, "precision"] == pytest.approx(2 / 3)
    assert report.loc[1.0, "coverage"] == 1.0


# --- Peers: how does a company compare with similar companies? -----------


def test_peer_groups_prefer_curated_sector_then_fall_back():
    """Each company is compared with the most suitable group available.

    What is checked, requiring at least two other companies in a
    group:

    * Three companies listed together in the hand-picked sector list
      are grouped under that sector.
    * Three companies not in the list, but sharing the same official
      industry description, are grouped by that industry.
    * A company with neither falls back to "all companies", because a
      comparison group of one or two would be meaningless.
    """
    companies = pd.DataFrame(
        {
            "cik": [1, 2, 3, 4, 5, 6, 7],
            "ticker": ["A", "B", "C", "D", "E", "F", "G"],
            "industry": ["x", "y", "z", "Mining", "Mining", "Mining", "w"],
        }
    )
    groups = peer_groups(
        companies, {"Robots": ["A", "B", "C"]}, min_peers=2
    ).to_dict()
    assert groups[1] == groups[2] == groups[3] == "Robots"
    assert groups[4] == groups[5] == groups[6] == "Mining"
    assert groups[7] == ALL_COMPANIES


def test_benchmark_compares_each_company_with_the_others():
    """A company is measured against its peers, not against itself.

    Four companies in one group give a topic 10%, 2%, 4% and 6% of
    their risk text.

    What is checked for the first company (10%):

    * Its peers' middle value (median) is 4%, calculated from the
      other three only. Including the company itself would drag the
      benchmark towards its own number.
    * The gap is therefore 6 percentage points.
    * It ranks 1st of the four, and 100% of its peers are below it.

    And for the company at 4%: only one of its three peers (the one
    at 2%) is below it, giving one third.
    """
    shares = pd.DataFrame(
        {
            "cik": [1, 2, 3, 4],
            "topic_id": ["a"] * 4,
            "share": [0.10, 0.02, 0.04, 0.06],
        }
    )
    groups = pd.Series("G", index=[1, 2, 3, 4], name="peer_group")
    result = benchmark(shares, groups).set_index("cik")

    top = result.loc[1]
    assert top["n_peers"] == 3
    assert top["peer_median"] == pytest.approx(0.04)
    assert top["peer_gap"] == pytest.approx(0.06)
    assert top["peer_rank"] == 1
    assert top["peer_percentile"] == 1.0
    assert result.loc[3, "peer_percentile"] == pytest.approx(1 / 3)


# --- Change: what is new since last year? --------------------------------


def test_classify_units_separates_unchanged_modified_and_new(embedder):
    """Each paragraph is labelled unchanged, modified, or new.

    Last year's filing has three paragraphs (cyber, supply chain,
    tax). This year's has: the supply chain paragraph word for word,
    the cyber paragraph with a sentence added, and a brand-new climate
    paragraph. They are also in a different order.

    What is checked:

    * The identical paragraph is "unchanged".
    * The edited paragraph is "modified", and it is paired with last
      year's cyber paragraph even though it moved position.
    * The climate paragraph is "new".
    * Looking the other way, last year's tax paragraph has no
      counterpart this year, so it is marked as removed.
    """
    old = [CYBER, SUPPLY, TAX]
    new = [SUPPLY, CYBER_EDITED, CLIMATE]
    labels, removed = classify_units(
        new,
        old,
        embedder.embed_documents(new),
        embedder.embed_documents(old),
        match_threshold=0.6,
    )
    assert labels["status"].tolist() == ["unchanged", "modified", "new"]
    assert labels["match_index"].tolist()[:2] == [1, 0]
    assert removed.tolist() == [False, False, True]


def test_change_summary_measures_how_much_text_changed(embedder):
    """Change is reported as a share of the latest filing's text.

    One company, two years. In the second year one paragraph is
    unchanged, one is edited, and one is new.

    What is checked:

    * The earliest year has no label, because there is nothing before
      it to compare with.
    * The three shares (new, modified, unchanged) add up to 100%.
    * "Change intensity" is the share of the wording that is new:
      all of a new paragraph, the added part of an edited one, and
      none of an unchanged one. Here that is over 30%.
    * One paragraph (tax) is counted as removed.
    """
    rows = [
        risk_row(1, "ACME", 2024, [CYBER, SUPPLY, TAX]),
        risk_row(1, "ACME", 2025, [SUPPLY, CYBER_EDITED, CLIMATE]),
    ]
    units = build_units(pd.DataFrame(rows, columns=FILING_COLUMNS))
    vectors = embedder.embed_documents(units["text"].tolist())
    units, removed = detect_changes(units, vectors, match_threshold=0.6)

    assert set(units.loc[units["fiscal_year"] == 2024, "status"]) == {""}
    summary = change_summary(units, removed).iloc[0]
    total = (
        summary["share_new"]
        + summary["share_modified"]
        + summary["share_unchanged"]
    )
    assert total == pytest.approx(1.0)
    assert summary["change_intensity"] > 0.3
    assert summary["n_removed"] == 1


def test_peer_match_similarity_gives_a_reference_for_the_threshold(store):
    """There is a yardstick for deciding what counts as "the same".

    To decide whether a paragraph has a counterpart in last year's
    filing, we need to know how similar two paragraphs can look when
    they are merely about the same subject. Comparing one company's
    filing with a different company's filing shows exactly that.

    What is checked: the comparison returns a set of similarity values
    between 0 and 1, one per sampled paragraph, and the sample size
    can be capped.
    """
    units = store.units
    vectors = np.eye(len(units), 8, dtype="float32")  # arbitrary vectors
    groups = pd.Series("G", index=units["cik"].unique())
    reference = peer_match_similarity(units, vectors, groups, sample=5)
    assert 0 < reference.size <= 5
    assert ((reference >= 0) & (reference <= 1)).all()


# --- Scoring: combining the signals into one ranking ---------------------


def scoring_features():
    """Hand-made signals for two companies and three topics each."""
    return pd.DataFrame(
        {
            "cik": [1, 1, 1, 2, 2, 2],
            "topic_id": ["a", "b", "c"] * 2,
            "share": [0.20, 0.05, 0.00, 0.02, 0.03, 0.01],
            "peer_gap": [0.15, 0.01, 0.00, 0.00, 0.01, 0.00],
            "changed_share": [0.10, 0.00, 0.00, 0.00, 0.02, 0.00],
        }
    )


def test_score_ranks_topics_and_ignores_absent_ones():
    """Topics are ranked by a score built from the three signals.

    What is checked:

    * For company 1, topic "a" is highest on all three signals, so it
      ranks first.
    * Topic "c", which company 1 does not write about at all (0%),
      gets no score. A topic must not rank well merely because
      competitors ignore it too.
    * Every score is between 0 and 1.
    * Changing the weights to count only "change" still gives valid
      scores, showing that the weights are adjustable.
    """
    scored = score_topics(scoring_features()).set_index(["cik", "topic_id"])
    assert scored.loc[(1, "a"), "rank"] == 1
    assert np.isnan(scored.loc[(1, "c"), "score"])
    valid = scored["score"].dropna()
    assert ((valid > 0) & (valid <= 1)).all()

    change_only = score_topics(
        scoring_features(), {"emphasis": 0, "peer_gap": 0, "change": 1}
    )
    assert change_only["score"].dropna().between(0, 1).all()


def test_weight_sensitivity_shows_how_robust_a_ranking_is():
    """We measure whether the ranking depends on the chosen weights.

    The weights in the score are a judgement call. To check that the
    result does not hinge on them, the ranking is recalculated 200
    times with randomly chosen weights, and we count how often each
    topic stays at the top.

    What is checked:

    * Topic "a" for company 1 leads on every signal, so it is first
      under every weighting (stability of 100%).
    * A topic the company does not mention is never first (0%).
    * Running the check twice gives the same answer, because the
      random choices are fixed by a "seed".
    """
    features = scoring_features()
    result = weight_sensitivity(features, top_n=1, n_draws=200, seed=1)
    stability = result.set_index(["cik", "topic_id"])["stability"]
    assert stability[(1, "a")] == 1.0
    assert stability[(1, "c")] == 0.0
    again = weight_sensitivity(features, top_n=1, n_draws=200, seed=1)
    assert result.equals(again)


# --- Embedding cache ------------------------------------------------------


def test_cached_embedder_embeds_each_text_only_once(embedder, tmp_path):
    """Text that has been processed before is not processed again.

    Turning text into numbers is the slowest step, and most filing
    text repeats from year to year.

    How: a counting wrapper records how many texts the underlying
    model is actually asked to process.

    What is checked:

    * Three texts, two of them identical: only two are processed.
    * Asking again for a known text plus one new text: only the new
      one is processed.
    * A fresh cache pointed at the same folder (as after restarting
      the program) processes nothing, and returns the same numbers.
    """
    processed = []

    class Counting:
        name = embedder.name

        def embed_documents(self, texts):
            processed.extend(texts)
            return embedder.embed_documents(texts)

        def embed_query(self, text):
            return embedder.embed_query(text)

    cached = CachedEmbedder(Counting(), tmp_path)
    first = cached.embed_documents(["alpha beta", "gamma", "alpha beta"])
    assert len(processed) == 2
    assert np.allclose(first[0], first[2])

    cached.embed_documents(["gamma", "delta"])
    assert processed == ["alpha beta", "gamma", "delta"]

    reopened = CachedEmbedder(Counting(), tmp_path)
    again = reopened.embed_documents(["alpha beta", "gamma", "alpha beta"])
    assert len(processed) == 3  # nothing new was processed
    assert np.allclose(first, again)


# --- The full analytics run ----------------------------------------------


def test_build_signals_end_to_end(store, corpus_settings):
    """The whole analysis runs on the invented corpus and finds the story.

    Reminder of the corpus: six robot makers with identical risk text
    in 2024. In 2025 only ACME changes: it edits its cyber paragraph
    and adds a climate paragraph.

    What is checked:

    * Every company gets a row for every topic in the catalog.
    * Change detection finds the story: ACME's 2025 filing has a clear
      share of new wording, and every other company's is 0.
    * ACME's new climate paragraph makes sustainability a topic where
      ACME stands above its peers, whose typical share is 0.
    * The results are saved and can be loaded back unchanged.
    """
    n_topics = len(load_catalog())
    signals = store.topic_signals
    assert len(signals) == 6 * n_topics
    assert store.meta["n_companies"] == 6
    assert store.meta["n_filings"] == 12

    changes = store.change_summary.set_index("ticker")["change_intensity"]
    assert changes["ACME"] > 0.2
    assert (changes.drop("ACME") == 0).all()

    acme = signals[signals["ticker"] == "ACME"].set_index("topic_id")
    climate = acme.loc["sustainability"]
    assert climate["share"] > 0
    assert climate["peer_median"] == 0
    assert climate["peer_rank"] == 1
    assert climate["changed_share"] > 0

    loaded = load_signals(corpus_settings)
    assert loaded.meta == store.meta
    assert len(loaded.topic_signals) == len(signals)


def test_account_signals_are_ranked_and_readable(store):
    """A company's top signals come out ranked and in plain words.

    What is checked for ACME:

    * At most the requested number of topics is returned, in rank
      order starting from 1.
    * Sustainability, the subject ACME newly added, is among them.
    * The one-sentence description mentions the share of the risk
      section, the peer group by name, how much of the text changed,
      and the priority score.
    * A company that was never analysed gives an empty list, not an
      error.
    """
    signals = account_signals(store, 1, top_n=3)
    assert [s["rank"] for s in signals] == [1, 2, 3]
    assert "sustainability" in [s["topic_id"] for s in signals]

    text = describe_signal(signals[0])
    assert "of the FY2025 risk section" in text
    assert "Robot makers" in text
    assert "wording is new" in text
    assert "priority score" in text
    assert account_signals(store, 999) == []


def test_load_signals_returns_none_when_nothing_is_built(settings):
    """Asking for analytics before building them is handled calmly.

    What is checked: with no analytics on disk, loading returns
    "nothing" instead of failing, so the rest of the project can carry
    on without them.
    """
    assert load_signals(settings) is None


def test_cli_signals_command(store, corpus_settings, monkeypatch, capsys):
    """The command line can show a company's signals.

    What is checked:

    * ``signals ACME`` prints the company and its ranked topics.
    * Asking for a company that was not analysed ends with a clear
      message listing the companies that are available.
    """
    monkeypatch.setattr(
        cli, "load_settings", lambda **overrides: corpus_settings
    )
    assert cli.main(["signals", "acme"]) == 0
    out = capsys.readouterr().out
    assert "ACME Corp (ACME)" in out and "1. " in out

    assert cli.main(["signals", "NOPE"]) == 2
    assert "Available: ACME" in capsys.readouterr().out


# --- The agent uses the signals ------------------------------------------


def test_brief_includes_signals_and_agent_is_offered_them(
    settings, filing_index, store
):
    """A brief made with analytics available carries the statistics.

    Setup: the scripted "AI" from ``test_pipeline.py`` writes a brief
    for Acme (company number 1), this time with the analytics for the
    invented corpus supplied. Its script is given one extra first
    step, in which it asks to see the signals.

    What is checked:

    * The AI was offered a fourth tool, ``get_account_signals``, and
      the trace shows it used it first.
    * The statistics (up to five topics) are stored with the result,
      best first. They come straight from the analytics tables and
      never pass through the AI, so the AI cannot misquote them.
    * The written report has a "Risk-language signals" table.
    * The saved result can be read back with the statistics intact.
    """
    records = filing_index.records
    mdna_id = records[records["text"].str.contains("Cloud computing costs")][
        "chunk_id"
    ].iloc[0]
    model = scripted_model(mdna_id)
    first_step = AIMessage(
        content="",
        tool_calls=[{"name": "get_account_signals", "args": {}, "id": "0"}],
    )
    model.responses.insert(0, first_step)

    result = generate_brief(
        "ACME",
        settings,
        filing_index=filing_index,
        chat_model=model,
        signal_store=store,
    )
    assert result.tool_calls[0]["tool"] == "get_account_signals"
    assert 1 <= len(result.signals) <= settings.signals_top_n
    assert result.signals[0]["rank"] == 1

    markdown = render_markdown(result, load_catalog())
    assert "## Risk-language signals" in markdown
    assert "| Rank | Topic | Share of risk text |" in markdown
    assert type(result).from_dict(result.to_dict()).signals == result.signals


def test_brief_without_analytics_is_unchanged(result_without_signals):
    """Without analytics, a brief works exactly as before.

    What is checked: when no analytics exist, the AI is not offered
    the signals tool, the result holds no statistics, and the report
    has no signals section.
    """
    result = result_without_signals
    assert "get_account_signals" not in [c["tool"] for c in result.tool_calls]
    assert result.signals == []
    assert "Risk-language signals" not in render_markdown(
        result, load_catalog()
    )


@pytest.fixture
def result_without_signals(settings, filing_index):
    """A brief for Acme generated with no analytics on disk."""
    records = filing_index.records
    mdna_id = records[records["text"].str.contains("Cloud computing costs")][
        "chunk_id"
    ].iloc[0]
    return generate_brief(
        "ACME",
        settings,
        filing_index=filing_index,
        chat_model=scripted_model(mdna_id),
    )


def test_specificity_separates_shared_wording_from_unique_wording():
    """Wording that other companies also use scores low; unique wording high.

    The idea: a paragraph that several other companies have almost
    word for word is boilerplate. One that no other company comes
    close to says something particular about this company.

    Setup, using made-up direction arrows in place of real text: three
    companies share one identical paragraph. The first company also
    has a second paragraph that points in a direction nobody else
    uses.

    What is checked:

    * The shared paragraph has the highest possible similarity to
      other companies (1.0) for every company.
    * The first company's unique paragraph has a similarity of 0.
    * A company is never compared with itself: with only one company
      there is nothing to compare with, and no score is given.
    """
    shared, unique = [1.0, 0.0], [0.0, 1.0]
    vectors = np.array([shared, unique, shared, shared])
    companies = np.array([1, 1, 2, 3])
    similarity = nearest_company_similarity(vectors, companies, k=2)
    assert similarity.tolist() == [1.0, 0.0, 1.0, 1.0]

    alone = nearest_company_similarity(vectors[:2], np.array([1, 1]))
    assert np.isnan(alone).all()


def test_specificity_is_part_of_the_analysis(store):
    """The full analysis scores every paragraph and every topic.

    Reminder of the corpus: six robot makers share the same paragraphs;
    only ACME adds a climate paragraph in 2025.

    What is checked:

    * Every paragraph gets a score between 0 and 1.
    * ACME's climate paragraph, which no other company has, scores
      higher than the supply-chain paragraph that all six share.
    * The score is carried through to the per-topic results that the
      app and the email writer use.
    """
    units = store.units
    assert units["specificity"].between(0, 1).all()
    acme = units[(units["ticker"] == "ACME") & (units["fiscal_year"] == 2025)]
    climate = acme[acme["text"].str.contains("climate", case=False)]
    supply = acme[acme["text"].str.contains("supplier", case=False)]
    assert (
        climate["peer_similarity"].iloc[0] < supply["peer_similarity"].iloc[0]
    )
    signals = account_signals(store, 1, top_n=3)
    assert all(s["specificity"] is not None for s in signals)


def test_rank_accounts_orders_companies_for_one_topic(store):
    """For a chosen topic, the accounts are ranked from most to least relevant.

    This is the seller's "who should I contact about this?" view.

    What is checked on the invented corpus:

    * For sustainability, only ACME is listed, because it is the only
      company that writes about it.
    * For a topic all six companies write about, all six are listed,
      best score first.
    * Restricting to a sector that does not exist gives an empty
      list, not an error.
    * The overview across topics counts, for each topic, how many
      companies write about it.
    """
    climate = rank_accounts(store, "sustainability")
    assert climate["ticker"].tolist() == ["ACME"]
    assert climate["peer_rank"].iloc[0] == 1

    shared_topic = (
        store.topic_signals.groupby("topic_id")["share"]
        .apply(lambda share: (share > 0).all())
        .loc[lambda everyone: everyone]
        .index[0]
    )
    ranked = rank_accounts(store, shared_topic)
    assert len(ranked) == 6
    assert ranked["score"].is_monotonic_decreasing
    assert rank_accounts(store, shared_topic, sector="No such").empty

    overview = topic_overview(store).set_index("topic_id")
    assert overview.loc["sustainability", "n_accounts"] == 1
    assert overview.loc[shared_topic, "n_accounts"] == 6
    assert sectors(store) == ["Robot makers"]


def test_company_without_a_sector_is_compared_with_everyone():
    """A company outside every sector is measured against all the others.

    Found on real data: one company belonged to no sector, and was
    being compared with nobody, which made every topic look like
    "rank 1 of 1".

    Setup: four companies in a sector and a fifth in the catch-all
    group, with shares of 1%, 2%, 3%, 4% and 10%.

    What is checked: the fifth company is compared with all four
    others. Their typical share is 2.5% and it ranks first of five.
    """
    shares = pd.DataFrame(
        {
            "cik": [1, 2, 3, 4, 5],
            "topic_id": "t",
            "share": [0.01, 0.02, 0.03, 0.04, 0.10],
        }
    )
    groups = pd.Series(
        ["S", "S", "S", "S", ALL_COMPANIES],
        index=pd.Index([1, 2, 3, 4, 5], name="cik"),
        name="peer_group",
    )
    result = benchmark(shares, groups).set_index("cik")
    assert result.loc[5, "n_peers"] == 4
    assert result.loc[5, "peer_median"] == pytest.approx(0.025)
    assert result.loc[5, "peer_rank"] == 1
    assert result.loc[1, "n_peers"] == 3  # sector members: each other only


def test_cli_accounts_command(store, corpus_settings, monkeypatch, capsys):
    """The ``accounts`` command prints the ranking for a topic.

    What is checked: asking for sustainability prints the topic's full
    name and lists ACME; asking for a topic that does not exist prints
    an error and the list of valid topic names.
    """
    monkeypatch.setattr(
        cli, "settings_from_args", lambda args: corpus_settings
    )
    assert cli.main(["accounts", "sustainability"]) == 0
    out = capsys.readouterr().out
    assert "Sustainability" in out and "ACME" in out

    assert cli.main(["accounts", "nonsense"]) == 2
    assert "unknown topic" in capsys.readouterr().out

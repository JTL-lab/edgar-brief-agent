"""Command-line interface.

Examples:
    edgar-brief run "Microsoft" "JPMorgan Chase" "Caterpillar"
    edgar-brief ingest MSFT PFE --years 2
    edgar-brief index
    edgar-brief brief "Microsoft"
    edgar-brief corpus --years 3
    edgar-brief analyze
    edgar-brief signals MSFT
    edgar-brief accounts cybersecurity --sector Banks
    edgar-brief email MSFT
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from edgar_brief.agent import BriefGenerationError
from edgar_brief.analytics.peers import load_universe
from edgar_brief.analytics.portfolio import rank_accounts
from edgar_brief.analytics.signals import (
    account_signals,
    build_signals,
    describe_signal,
    load_signals,
)
from edgar_brief.catalog import load_catalog
from edgar_brief.companies import MissingIdentityError
from edgar_brief.config import Settings, load_settings
from edgar_brief.ingestion import (
    IngestReport,
    coverage_table,
    ingest_companies,
)
from edgar_brief.llm import MissingCredentialsError, explain_llm_error
from edgar_brief.pipeline import (
    CompanyNotIngestedError,
    build_index,
    generate_brief,
    load_embedder,
    redraft_emails,
    run_pipeline,
)
from edgar_brief.report import load_brief, render_markdown, save_brief
from edgar_brief.schemas import BriefResult

_USER_ERRORS = (
    MissingIdentityError,
    MissingCredentialsError,
    CompanyNotIngestedError,
    BriefGenerationError,
    FileNotFoundError,
)


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="edgar-brief",
        description=(
            "Turn SEC 10-K filings into evidence-cited account briefs "
            "and outreach drafts."
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Show progress logs."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def add_ingest_options(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "companies", nargs="+", help="Company names or tickers."
        )
        sub.add_argument(
            "--years",
            type=int,
            default=None,
            help="Annual reports to fetch per company (default 2).",
        )
        sub.add_argument(
            "--refresh",
            action="store_true",
            help="Re-download companies that are already stored.",
        )

    def add_brief_options(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--k", type=int, default=None, help="Passages per search."
        )
        sub.add_argument(
            "--model", default=None, help="Override the LLM model id."
        )
        sub.add_argument(
            "--quiet",
            action="store_true",
            help="Save briefs without printing them.",
        )

    run = commands.add_parser(
        "run", help="Download, index, and brief the given companies."
    )
    add_ingest_options(run)
    add_brief_options(run)

    ingest = commands.add_parser(
        "ingest", help="Download 10-K sections for the given companies."
    )
    add_ingest_options(ingest)

    commands.add_parser("index", help="Chunk and embed all stored filings.")

    brief = commands.add_parser(
        "brief", help="Brief companies that are already indexed."
    )
    brief.add_argument(
        "companies", nargs="+", help="Tickers or names already ingested."
    )
    add_brief_options(brief)

    corpus = commands.add_parser(
        "corpus",
        help="Download the bundled peer universe (50 companies, 6 sectors).",
    )
    corpus.add_argument(
        "--sector", default=None, help="Download one sector only."
    )
    corpus.add_argument(
        "--years",
        type=int,
        default=3,
        help="Annual reports per company (default 3).",
    )
    corpus.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download companies that are already stored.",
    )

    commands.add_parser(
        "analyze",
        help="Compute topic, peer, and change signals for all filings.",
    )
    signals = commands.add_parser(
        "signals", help="Show the computed signals for one company."
    )
    signals.add_argument("ticker", help="Ticker of an analysed company.")

    accounts = commands.add_parser(
        "accounts", help="Rank all analysed companies for one topic."
    )
    accounts.add_argument("topic", help="Topic id, e.g. cybersecurity.")
    accounts.add_argument(
        "--sector", default=None, help="Keep one peer group only."
    )
    accounts.add_argument(
        "--top", type=int, default=15, help="Rows to show (default 15)."
    )

    email = commands.add_parser(
        "email",
        help="Rewrite the outreach emails of a saved brief (a few small "
        "model calls; the research is not repeated).",
    )
    email.add_argument("ticker", help="Ticker of a company with a brief.")
    email.add_argument("--model", default=None, help="Override the LLM id.")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    """Apply command-line overrides on top of environment settings."""
    overrides: dict[str, object] = {}
    if getattr(args, "years", None):
        overrides["filings_per_company"] = args.years
    if getattr(args, "k", None):
        overrides["retrieval_k"] = args.k
    if getattr(args, "model", None):
        overrides["llm_model"] = args.model
    return load_settings(**overrides)


def print_ingest_report(report: IngestReport) -> None:
    """Show what was downloaded and any data-quality problems."""
    for ref in report.resolved:
        note = " (cached)" if ref.ticker in report.reused else ""
        print(f"  '{ref.query}' -> {ref.name} ({ref.ticker}){note}")
    for name, reason in report.failures.items():
        print(f"  FAILED '{name}': {reason}")
    for note in report.skipped_sections:
        print(f"  WARNING {note}")
    ciks = [ref.cik for ref in report.resolved]
    table = coverage_table(report.filings[report.filings["cik"].isin(ciks)])
    if not table.empty:
        print("\nCharacters stored per section:")
        print(table.fillna(0).astype(int).to_string())


def output_brief(result: BriefResult, settings: Settings, quiet: bool) -> None:
    """Save a brief and optionally print it."""
    topics = load_catalog()
    markdown_path, json_path = save_brief(result, topics, settings.briefs_dir)
    if not quiet:
        print("\n" + render_markdown(result, topics))
    print(f"Saved {markdown_path} and {json_path}")


def run_corpus(args: argparse.Namespace, settings: Settings) -> int:
    """Download the peer universe one sector at a time.

    Saving after each sector means an interrupted run keeps what it
    has already downloaded.
    """
    universe = load_universe()
    if args.sector:
        if args.sector not in universe:
            options = ", ".join(universe)
            print(f"Error: unknown sector. Choose from: {options}")
            return 2
        universe = {args.sector: universe[args.sector]}
    failed = False
    for sector, tickers in universe.items():
        print(f"\n== {sector} ==")
        report = ingest_companies(tickers, settings, refresh=args.refresh)
        print_ingest_report(report)
        failed = failed or bool(report.failures)
    return 1 if failed else 0


def run_analyze(settings: Settings) -> int:
    """Build the analytics tables and print a summary."""
    store = build_signals(settings, load_embedder(settings))
    meta = store.meta
    summary = store.change_summary
    print(
        f"Analysed {meta['n_units']} risk-section units from "
        f"{meta['n_filings']} filings of {meta['n_companies']} companies."
    )
    print(
        f"  {meta['share_of_text_with_topic']:.0%} of risk text matched "
        "an advisory topic."
    )
    if not summary.empty:
        median_change = summary["change_intensity"].median()
        print(
            "  Median share of a risk section's wording that is new "
            f"since the prior year: {median_change:.0%}."
        )
    print(f"Saved to {settings.analytics_dir}")
    return 0


def run_signals(ticker: str, settings: Settings) -> int:
    """Print one company's ranked signals."""
    store = load_signals(settings)
    if store is None:
        print("Error: no analytics found. Run `edgar-brief analyze` first.")
        return 2
    rows = store.topic_signals
    match = rows[rows["ticker"].str.upper() == ticker.upper()]
    if match.empty:
        available = ", ".join(sorted(rows["ticker"].unique()))
        print(f"Error: '{ticker}' is not analysed. Available: {available}")
        return 2
    signals = account_signals(
        store, int(match["cik"].iloc[0]), top_n=settings.signals_top_n
    )
    print(f"{match['company'].iloc[0]} ({ticker.upper()})")
    for signal in signals:
        print(
            f"  {int(signal['rank'])}. {signal['topic_name']}: "
            f"{describe_signal(signal)}"
        )
    return 0


def run_accounts(args: argparse.Namespace, settings: Settings) -> int:
    """Print the accounts ranked for one advisory topic."""
    store = load_signals(settings)
    if store is None:
        print("Error: no analytics found. Run `edgar-brief analyze` first.")
        return 2
    topics = {topic.id: topic.name for topic in load_catalog()}
    if args.topic not in topics:
        print(f"Error: unknown topic '{args.topic}'. Topic ids:")
        print("  " + ", ".join(sorted(topics)))
        return 2
    ranked = rank_accounts(store, args.topic, sector=args.sector)
    print(f"{topics[args.topic]}: {len(ranked)} accounts write about it")
    for position, row in enumerate(ranked.head(args.top).itertuples(), 1):
        new = (
            ""
            if row.new_wording != row.new_wording
            else (f", {row.new_wording:.0%} new wording")
        )
        print(
            f"  {position:>2}. {row.ticker:<5} score {row.score:.2f}  "
            f"{row.share:.1%} of risk text (peer median "
            f"{row.peer_median:.1%}, rank {int(row.peer_rank)} of "
            f"{int(row.n_peers) + 1} in {row.peer_group}){new}"
        )
    return 0


def run_email(ticker: str, settings: Settings) -> int:
    """Rewrite and print the emails of a saved brief."""
    result = load_brief(settings.briefs_dir, ticker)
    if result is None:
        print(
            f"Error: no saved brief for '{ticker}'. Run `edgar-brief "
            f"brief {ticker}` first."
        )
        return 2
    result = redraft_emails(result, settings)
    save_brief(result, load_catalog(), settings.briefs_dir)
    for email in result.emails:
        print(f"\n--- {email.angle} (to: {email.recipient_role}) ---")
        print(f"Subject: {email.subject}\n\n{email.body}")
        print(f"\nBasis: {email.basis}")
        for issue in email.issues:
            print(f"Style check: {issue}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # edgartools logs every section boundary at INFO; keep -v readable.
    logging.getLogger("edgar").setLevel(logging.WARNING)
    settings = settings_from_args(args)

    try:
        if args.command == "ingest":
            report = ingest_companies(
                args.companies, settings, refresh=args.refresh
            )
            print_ingest_report(report)
            return 0 if not report.failures else 1

        if args.command == "index":
            index = build_index(settings)
            print(f"Indexed {len(index)} chunks into {settings.index_dir}")
            return 0

        if args.command == "corpus":
            return run_corpus(args, settings)

        if args.command == "analyze":
            return run_analyze(settings)

        if args.command == "signals":
            return run_signals(args.ticker, settings)

        if args.command == "accounts":
            return run_accounts(args, settings)

        if args.command == "email":
            return run_email(args.ticker, settings)

        if args.command == "brief":
            failed = False
            for company in args.companies:
                try:
                    result = generate_brief(company, settings)
                except _USER_ERRORS:
                    raise
                except Exception as exc:  # noqa: BLE001 - keep going
                    logging.getLogger(__name__).debug(
                        "Brief failed", exc_info=True
                    )
                    reason = explain_llm_error(exc, settings.llm_model)
                    print(
                        f"  FAILED '{company}': {reason or exc}",
                        file=sys.stderr,
                    )
                    failed = True
                    continue
                output_brief(result, settings, args.quiet)
            return 1 if failed else 0

        results, report, errors = run_pipeline(
            args.companies, settings, refresh=args.refresh
        )
        print_ingest_report(report)
        for result in results:
            output_brief(result, settings, args.quiet)
        for name, reason in errors.items():
            if name not in report.failures:
                print(f"  FAILED '{name}': {reason}")
        return 0 if not errors else 1
    except _USER_ERRORS as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

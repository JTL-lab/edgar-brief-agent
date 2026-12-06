"""Command-line interface.

Examples:
    edgar-brief run "Microsoft" "JPMorgan Chase" "Caterpillar"
    edgar-brief ingest MSFT PFE --years 2
    edgar-brief index
    edgar-brief brief "Microsoft"
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from edgar_brief.agent import BriefGenerationError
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
    run_pipeline,
)
from edgar_brief.report import render_markdown, save_brief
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

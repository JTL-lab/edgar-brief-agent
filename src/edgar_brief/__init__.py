"""Evidence-cited account briefs from SEC 10-K filings.

Typical use::

    from edgar_brief import load_settings, run_pipeline

    results, report, errors = run_pipeline(
        ["Microsoft", "Caterpillar"], load_settings()
    )
"""

from edgar_brief.config import Settings, load_settings
from edgar_brief.ingestion import ingest_companies
from edgar_brief.pipeline import build_index, generate_brief, run_pipeline
from edgar_brief.report import render_markdown, save_brief

__all__ = [
    "Settings",
    "build_index",
    "generate_brief",
    "ingest_companies",
    "load_settings",
    "render_markdown",
    "run_pipeline",
    "save_brief",
]
__version__ = "0.1.0"

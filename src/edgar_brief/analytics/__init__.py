"""Corpus analytics: what a company's risk language says in numbers.

The agent reads one filing at a time. This package looks across many
filings to compute three signals per company and advisory topic, and
combines them into a priority score:

* emphasis: how much of the risk section is about the topic
  (:mod:`~edgar_brief.analytics.topics`),
* peer gap: how that compares with industry peers
  (:mod:`~edgar_brief.analytics.peers`),
* change: how much of that text is new or reworded since last year
  (:mod:`~edgar_brief.analytics.change`).

Two further modules build on those: how company-specific each paragraph
is (:mod:`~edgar_brief.analytics.specificity`) and rankings across all
accounts (:mod:`~edgar_brief.analytics.portfolio`).

Everything here is deterministic and uses only local embeddings, so it
costs no LLM calls. :mod:`~edgar_brief.analytics.signals` runs the
steps in order and stores the results.
"""

from edgar_brief.analytics.signals import (
    SignalStore,
    account_signals,
    build_signals,
    describe_signal,
    load_signals,
    signal_for,
)

__all__ = [
    "SignalStore",
    "account_signals",
    "build_signals",
    "describe_signal",
    "load_signals",
    "signal_for",
]

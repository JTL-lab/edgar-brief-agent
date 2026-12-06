"""Streamlit views for the demo app.

``app.py`` owns the page shell, cached resources and actions. Each
module here draws one part of the page, so a view can be read and
changed without scrolling past the others:

* :mod:`~edgar_brief.ui.theme`: shared styling and small layout helpers
* :mod:`~edgar_brief.ui.charts`: every chart
* :mod:`~edgar_brief.ui.brief_view`: the brief, its sources and trace
* :mod:`~edgar_brief.ui.insights_view`: one company's statistics
* :mod:`~edgar_brief.ui.email_view`: the outreach drafts
* :mod:`~edgar_brief.ui.portfolio_view`: all accounts for one topic

Importing this package requires Streamlit (the ``app`` extra).
"""

"""Shared styling for the app.

Most of the look comes from ``.streamlit/config.toml``. The CSS here
covers what the theme file cannot express: the page header band, card
surfaces, quotations and small labels. Rules are attached to container
keys (Streamlit turns ``key="hero"`` into the class ``st-key-hero``),
which is a supported hook and does not depend on internal class names.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager

import streamlit as st

# Chart colours: slots 1 and 2 of a colour-blind-checked categorical
# palette, as (light theme, dark theme).
COMPANY_COLOR = ("#257de0", "#338ced")
PEER_COLOR = ("#f47230", "#e76624")
# Light-to-dark steps of the same blue, for magnitude (heat map).
SEQUENTIAL = (
    ["#eef4fd", "#b9d5f6", "#74abea", "#257de0", "#114a8f"],
    ["#172238", "#1d3f6e", "#2563ae", "#338ced", "#a9cdf8"],
)

STATUS_COLORS = {
    "verbatim": "green",
    "approximate": "orange",
    "unsupported": "red",
}

# Surface colours the theme file has no slot for, as (light, dark).
_CARD = ("#ffffff", "#141a2a")
_HERO = (
    "linear-gradient(120deg, #e9effd 0%, #f1ecfd 55%, #fdf1ea 100%)",
    "linear-gradient(120deg, #18233f 0%, #201a3d 55%, #2a1d1c 100%)",
)
_SHADOW = (
    "0 1px 2px rgba(20,26,43,.05), 0 6px 20px rgba(20,26,43,.05)",
    "none",
)

_CSS = """
<style>
.block-container {{ padding-top: 4.6rem; max-width: 1280px; }}

/* Header band at the top of each page. */
.st-key-hero {{
  background: {hero};
  border: 1px solid rgba(127,127,127,.18);
  border-radius: 1.1rem;
  padding: 1.5rem 1.75rem 1.2rem;
  margin-bottom: .4rem;
}}
.st-key-hero h1 {{ padding: .1rem 0 .2rem; letter-spacing: -.02em; }}

/* Cards: any container whose key starts with "card". */
[class*="st-key-card"] {{
  background: {card};
  box-shadow: {shadow};
}}

/* Small upper-case label above a heading. */
.eyebrow {{
  font-size: .72rem; font-weight: 650; letter-spacing: .09em;
  text-transform: uppercase; opacity: .62; margin: 0;
}}
/* Numbered circle beside a priority. */
.step {{
  display: inline-flex; align-items: center; justify-content: center;
  width: 1.7rem; height: 1.7rem; border-radius: 50%;
  background: {accent}; color: #fff; font-weight: 650; font-size: .85rem;
  margin-right: .55rem;
}}
/* Text taken from the filing. */
blockquote {{
  border-left: 3px solid {accent} !important;
  background: rgba(127,127,127,.07);
  border-radius: 0 .6rem .6rem 0;
  padding: .7rem 1rem !important; margin: .6rem 0 !important;
  font-style: normal;
}}
/* Compact facts under a heading: "14.8% of risk text · peers 5.1%". */
.facts {{ display: flex; flex-wrap: wrap; gap: .4rem; margin: .2rem 0 .5rem; }}
.fact {{
  border: 1px solid rgba(127,127,127,.25); border-radius: 999px;
  padding: .12rem .65rem; font-size: .8rem; white-space: nowrap;
}}
.fact b {{ font-weight: 650; }}

[data-testid="stMetric"] {{ background: {card}; box-shadow: {shadow}; }}
[data-testid="stSidebar"] h2 {{ letter-spacing: -.01em; }}
</style>
"""


def display_name(company: str) -> str:
    """A company name without SEC registry suffixes such as ``/DE/``."""
    return re.sub(r"\s*/[A-Z]{2,4}/?$", "", company).strip()


def is_dark() -> bool:
    """True when the viewer is using the dark theme."""
    return getattr(st.context.theme, "type", "light") == "dark"


def apply_theme() -> None:
    """Add the app's CSS to the page. Call once per run."""
    dark = is_dark()
    st.html(
        _CSS.format(
            hero=_HERO[dark],
            card=_CARD[dark],
            shadow=_SHADOW[dark],
            accent=COMPANY_COLOR[dark],
        )
    )


@contextmanager
def hero(eyebrow: str) -> Iterator[None]:
    """A header band; put the page title and caption inside it."""
    with st.container(key="hero"):
        st.html(f'<p class="eyebrow">{eyebrow}</p>')
        yield


def card(key: str):  # noqa: ANN201 - Streamlit container
    """A bordered surface. ``key`` must be unique on the page."""
    return st.container(border=True, key=f"card_{key}")


def facts(items: list[tuple[str, str]]) -> None:
    """Show short "value label" facts as a row of pills."""
    pills = "".join(
        f'<span class="fact"><b>{value}</b> {label}</span>'
        for value, label in items
    )
    st.html(f'<div class="facts">{pills}</div>')

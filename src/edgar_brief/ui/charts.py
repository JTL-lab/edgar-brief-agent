"""Charts used by the app.

Each function takes plain data and returns an Altair chart, so the
views decide where a chart goes and this module decides how it looks.
Colours come from :mod:`edgar_brief.ui.theme`.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

from edgar_brief.ui.theme import (
    COMPANY_COLOR,
    PEER_COLOR,
    SEQUENTIAL,
    is_dark,
)

ROW_HEIGHT = 38
# Space the legend and the x axis take, added to the rows' height.
CHART_MARGIN = 110


def bullet_chart(
    frame: pd.DataFrame,
    *,
    label: str,
    value_name: str = "This company",
    extra_tooltip: tuple[str, ...] = (),
) -> alt.LayerChart:
    """Bar per row for a value, with a tick at the peer median.

    A bar with a reference tick keeps both numbers on one axis and
    tells them apart by shape as well as colour, so the chart still
    reads in greyscale.

    Args:
        frame: One row per bar with ``label``, ``share``,
            ``peer_median`` and any ``extra_tooltip`` columns, already
            in display order.
        label: Column naming each bar.
        value_name: Legend entry for the bars.
        extra_tooltip: Further columns to show on hover.
    """
    dark = is_dark()
    renamed = frame.rename(
        columns={"share": value_name, "peer_median": "Peer median"}
    )
    long = renamed.melt(
        id_vars=[label, *extra_tooltip],
        value_vars=[value_name, "Peer median"],
        var_name="Series",
        value_name="Share of risk text",
    )
    base = alt.Chart(long).encode(
        y=alt.Y(
            f"{label}:N",
            sort=frame[label].tolist(),
            title=None,
            axis=alt.Axis(labelLimit=320, ticks=False, domain=False),
        ),
        x=alt.X(
            "Share of risk text:Q",
            axis=alt.Axis(format="%", tickCount=5, domain=False),
        ),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(
                domain=[value_name, "Peer median"],
                range=[COMPANY_COLOR[dark], PEER_COLOR[dark]],
            ),
            legend=alt.Legend(orient="top", title=None),
        ),
        tooltip=[
            label,
            "Series",
            alt.Tooltip("Share of risk text", format=".1%"),
            *extra_tooltip,
        ],
    )
    bars = base.transform_filter(alt.datum.Series == value_name).mark_bar(
        size=14, cornerRadiusEnd=4
    )
    ticks = base.transform_filter(alt.datum.Series == "Peer median").mark_tick(
        thickness=3, size=26
    )
    return (bars + ticks).properties(
        height=ROW_HEIGHT * len(frame) + CHART_MARGIN, background="transparent"
    )


def sector_heatmap(frame: pd.DataFrame) -> alt.Chart:
    """Median topic share by sector as a grid of shaded cells.

    One hue from light to dark, because the cells show an amount and
    not a category.

    Args:
        frame: Long table with ``Sector``, ``Topic``, ``Median share``;
            topics already in display order.
    """
    dark = is_dark()
    topics = list(dict.fromkeys(frame["Topic"]))
    return (
        alt.Chart(frame)
        .mark_rect(cornerRadius=3, stroke=None)
        .encode(
            x=alt.X(
                "Sector:N",
                title=None,
                axis=alt.Axis(
                    orient="top",
                    labelAngle=0,
                    labelLimit=150,
                    labelOverlap=False,
                    ticks=False,
                    domain=False,
                ),
            ),
            y=alt.Y(
                "Topic:N",
                sort=topics,
                title=None,
                axis=alt.Axis(labelLimit=320, ticks=False, domain=False),
            ),
            color=alt.Color(
                "Median share:Q",
                scale=alt.Scale(range=SEQUENTIAL[dark]),
                legend=alt.Legend(format="%", title="Median share"),
            ),
            tooltip=[
                "Sector",
                "Topic",
                alt.Tooltip("Median share", format=".1%"),
            ],
        )
        .properties(
            height=24 * len(topics) + 90,
            width="container",
            background="transparent",
        )
    )

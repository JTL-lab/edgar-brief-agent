"""Advisory topic catalog.

I.e. framing info extracted from content in terms of what a seller
could offer a prospect.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path

import pandas as pd

from edgar_brief.embeddings import Embedder
from edgar_brief.index import VectorIndex


@dataclass(frozen=True)
class Topic:
    """One advisory topic.

    Attributes:
        id: Stable slug, used by the LLM to reference the topic.
        name: Display name.
        category: Broad practice area.
        description: Two sentences on what the topic covers.
        buyer_role: The executive who usually owns the topic, used to
            address an outreach email. Optional in a custom catalog.
    """

    id: str
    name: str
    category: str
    description: str
    buyer_role: str = ""


def load_catalog(path: Path | None = None) -> list[Topic]:
    """Load topics from JSON.

    Args:
        path: A custom catalog file. Defaults to the catalog bundled
            with the package, so swapping in a different product
            catalog needs no code change.

    Returns:
        The topics, in file order.

    Raises:
        ValueError: If two topics share an id.
    """
    if path is None:
        source = resources.files("edgar_brief").joinpath(
            "data/topic_catalog.json"
        )
        raw = json.loads(source.read_text(encoding="utf-8"))
    else:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    topics = [Topic(**item) for item in raw]
    ids = [topic.id for topic in topics]
    if len(ids) != len(set(ids)):
        raise ValueError("Topic catalog contains duplicate ids.")
    return topics


def build_topic_index(topics: list[Topic], embedder: Embedder) -> VectorIndex:
    """Embed the catalog so topics can be matched semantically.

    The name and description are embedded together: the name carries
    the keywords and the description carries the meaning.
    """
    records = pd.DataFrame([asdict(topic) for topic in topics])
    records["text"] = records["name"] + ". " + records["description"]
    return VectorIndex.build(records, embedder)

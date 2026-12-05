"""FAISS vector index with metadata filtering and persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd

from edgar_brief.embeddings import Embedder

_INDEX_FILE = "index.faiss"
_RECORDS_FILE = "records.parquet"
_META_FILE = "meta.json"


@dataclass(frozen=True)
class SearchHit:
    """One retrieved record and its cosine similarity to the query."""

    score: float
    record: dict[str, Any]


class VectorIndex:
    """Exact cosine-similarity search over embedded records.

    Vectors are L2-normalised, so the inner product computed by
    ``IndexFlatIP`` equals cosine similarity. Each row of ``records`` is
    the metadata for the vector at the same position.

    Args:
        records: One row per indexed text, including a ``text`` column.
        index: FAISS index whose i-th vector belongs to ``records`` row i.
        embedder: Model used to embed queries (must match the one that
            embedded the records).
    """

    def __init__(
        self, records: pd.DataFrame, index: faiss.Index, embedder: Embedder
    ) -> None:
        if index.ntotal != len(records):
            raise ValueError(
                f"Index holds {index.ntotal} vectors but there are "
                f"{len(records)} records."
            )
        self.records = records.reset_index(drop=True)
        self._index = index
        self.embedder = embedder

    def __len__(self) -> int:
        """Number of indexed records."""
        return len(self.records)

    @classmethod
    def build(
        cls,
        records: pd.DataFrame,
        embedder: Embedder,
        *,
        text_column: str = "text",
    ) -> VectorIndex:
        """Embed ``records[text_column]`` and build an index over it."""
        if records.empty:
            raise ValueError("Cannot build an index from zero records.")
        vectors = embedder.embed_documents(records[text_column].tolist())
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
        return cls(records, index, embedder)

    def search(
        self,
        query: str,
        k: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Return the ``k`` records most similar to ``query``.

        Args:
            query: Natural-language search text.
            k: Maximum number of hits.
            filters: Column -> required value. Only matching records are
                searched, for example ``{"cik": 789019, "section":
                "risk_factors"}``. ``None`` values are ignored.

        Returns:
            Hits ordered from most to least similar.
        """
        mask = np.ones(len(self.records), dtype=bool)
        for column, value in (filters or {}).items():
            if value is not None:
                mask &= (self.records[column] == value).to_numpy()
        candidate_ids = np.flatnonzero(mask).astype("int64")
        if candidate_ids.size == 0:
            return []

        params = None
        if candidate_ids.size < len(self.records):
            selector = faiss.IDSelectorBatch(candidate_ids)
            params = faiss.SearchParameters(sel=selector)
        query_vector = self.embedder.embed_query(query).reshape(1, -1)
        scores, ids = self._index.search(
            np.ascontiguousarray(query_vector, dtype="float32"),
            min(k, int(candidate_ids.size)),
            params=params,
        )
        return [
            SearchHit(float(score), self.records.iloc[int(i)].to_dict())
            for score, i in zip(scores[0], ids[0], strict=True)
            if i >= 0
        ]

    def save(self, directory: Path) -> None:
        """Write the index, its records, and build metadata to disk."""
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / _INDEX_FILE))
        self.records.to_parquet(directory / _RECORDS_FILE, index=False)
        meta = {
            "embedding_model": self.embedder.name,
            "dimension": self._index.d,
            "n_records": len(self.records),
            "built_at": datetime.now(timezone.utc).isoformat(),
        }
        (directory / _META_FILE).write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> VectorIndex:
        """Load a saved index.

        Raises:
            FileNotFoundError: If no index has been built yet.
            ValueError: If ``embedder`` differs from the model that built
                the index, which would make similarity scores
                meaningless.
        """
        meta_path = directory / _META_FILE
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No index found in '{directory}'. Run `edgar-brief index` "
                "first."
            )
        meta = json.loads(meta_path.read_text())
        if meta["embedding_model"] != embedder.name:
            raise ValueError(
                f"Index was built with '{meta['embedding_model']}' but the "
                f"current embedding model is '{embedder.name}'. Rebuild "
                "the index."
            )
        index = faiss.read_index(str(directory / _INDEX_FILE))
        records = pd.read_parquet(directory / _RECORDS_FILE)
        return cls(records, index, embedder)

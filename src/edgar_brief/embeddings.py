"""Text embedding behind a small interface.

The rest of the code depends only on the :class:`Embedder` protocol.
This is more efficient for testing since we can swap the model without
touching the index or the agent.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

import numpy as np

# BGE v1.5 retrieval models expect this instruction on queries only.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Generalized embedding class to turns text into unit-length vectors."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages; returns shape ``(len(texts), dim)``."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Embed one search query; returns shape ``(dim,)``."""
        ...


class SentenceTransformerEmbedder:
    """Local Hugging Face embedding model via ``sentence-transformers``.

    Args:
        model_name: Hugging Face model id.
        query_prefix: Text prepended to queries. Defaults to the BGE
            instruction for BGE models and to nothing otherwise.
        batch_size: Passages encoded per forward pass.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        query_prefix: str | None = None,
        batch_size: int = 32,
    ) -> None:
        # Imported here so that importing this module stays fast and
        # tests that use a fake embedder never load PyTorch.
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, device="cpu")
        if query_prefix is None:
            is_bge = "bge-" in model_name.lower()
            query_prefix = BGE_QUERY_PREFIX if is_bge else ""
        self.query_prefix = query_prefix

    @property
    def tokenizer(self) -> Any:
        """The model's tokenizer, used to size chunks in real tokens."""
        return self._model.tokenizer

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages as L2-normalised ``float32`` vectors."""
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 200,
        )
        return np.asarray(vectors, dtype="float32")

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a query, adding the retrieval instruction if needed."""
        vector = self._model.encode(
            self.query_prefix + text,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vector, dtype="float32")


class CachedEmbedder:
    """Wrap an embedder so each distinct text is embedded only once.

    Embedding is the slowest step on a CPU, and most filing text repeats
    from one year to the next. Vectors are stored on disk keyed by a
    hash of the text, so rebuilding the index after adding a company
    embeds only the new text.

    Args:
        inner: The embedder that does the real work.
        cache_dir: Directory for the cache; one file per model.
        block_size: Texts embedded between saves, so an interrupted run
            keeps most of its progress.
    """

    def __init__(
        self, inner: Embedder, cache_dir: Path, *, block_size: int = 2000
    ) -> None:
        self.inner = inner
        self.name = inner.name
        self.block_size = block_size
        safe_name = self.name.replace("/", "__")
        self._path = Path(cache_dir) / f"{safe_name}.npz"
        self._rows: dict[str, int] = {}
        self._vectors: list[np.ndarray] = []
        if self._path.exists():
            stored = np.load(self._path)
            self._rows = {key: i for i, key in enumerate(stored["keys"])}
            self._vectors = list(stored["vectors"])

    @property
    def tokenizer(self) -> Any:
        """The wrapped model's tokenizer, if it has one."""
        return getattr(self.inner, "tokenizer", None)

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self._path,
            keys=np.array(list(self._rows)),
            vectors=np.vstack(self._vectors),
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Embed passages, reusing stored vectors where possible."""
        keys = [self._key(text) for text in texts]
        missing = {
            key: text
            for key, text in zip(keys, texts, strict=True)
            if key not in self._rows
        }
        pending = list(missing.items())
        for start in range(0, len(pending), self.block_size):
            block = pending[start : start + self.block_size]
            vectors = self.inner.embed_documents([text for _, text in block])
            for (key, _), vector in zip(block, vectors, strict=True):
                self._rows[key] = len(self._vectors)
                self._vectors.append(vector)
            self._save()
        return np.vstack([self._vectors[self._rows[key]] for key in keys])

    def embed_query(self, text: str) -> np.ndarray:
        """Embed a query (not cached: queries rarely repeat)."""
        return self.inner.embed_query(text)

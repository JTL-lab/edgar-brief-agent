"""Text embedding behind a small interface.

The rest of the code depends only on the :class:`Embedder` protocol. 
This is more efficient for testing since we can swap the model without
touching the index or the agent.
"""

from __future__ import annotations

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

"""Shared fixtures i.e. mocks to keep tests fast and offline.

Every test follows the same three steps: set up a small, made-up
situation, run one piece of the project on it, and then ``assert``
that the outcome is what we expect.

The real project talks to three outside services: the SEC website, an
embedding model (which turns text into numbers), and a language model
(the "AI"). None of them is used here. Instead this file provides
stand-ins. Advantages: the whole suite runs in a few seconds, costs nothing,
needs no internet, and gives the same answer every time:

* Two invented companies, "Acme Robotics" and "Globex Bank", with a few
  sentences of invented annual-report text each.
* ``HashingEmbedder``: a simple replacement for the embedding model.
* ``ScriptedChatModel``: a replacement for the AI that reads its lines
  from a script we give it.

A "fixture" (marked ``@pytest.fixture``) is a piece of ready-made test
data. A test asks for one simply by listing its name as an argument.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from edgar_brief.chunking import build_splitter, chunk_filings
from edgar_brief.config import Settings
from edgar_brief.index import VectorIndex
from edgar_brief.ingestion import FILING_COLUMNS, SECTIONS


class HashingEmbedder:
    """Stand-in for the embedding model: a deterministic word counter.

    The real model turns a piece of text into a list of numbers so that
    texts with similar meaning get similar numbers. Downloading it
    would make the tests slow, so this version just counts words: two
    texts that share words get similar numbers. That is a much cruder
    idea of "similar", but it is enough to test that search, filtering
    and ranking work.

    Assumption: tests that use it must phrase their search queries with
    words that actually appear in the target text.
    """

    name = "hashing-test-embedder"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed(self, text: str) -> np.ndarray:
        """Turn one text into a fixed-length list of word counts."""
        vector = np.zeros(self.dim, dtype="float32")
        for word in re.findall(r"[a-z]+", text.lower()):
            # Each word is always sent to the same slot, so the same
            # text always produces the same numbers.
            digest = hashlib.md5(word.encode()).hexdigest()
            vector[int(digest, 16) % self.dim] += 1.0
        # Scale to length 1 so long and short texts are comparable.
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Convert many passages at once (used when building an index)."""
        return np.vstack([self._embed(text) for text in texts])

    def embed_query(self, text: str) -> np.ndarray:
        """Convert one search query."""
        return self._embed(text)


class ScriptedChatModel(BaseChatModel):
    """Stand-in for the AI: replays a fixed list of responses in order.

    ``calls`` counts how many times it has been asked. Once the list
    is used up it keeps giving its last reply, which is how the tests
    imitate an AI that is asked to improve an email and hands back
    the same text.
    """

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        """Accept the list of tools and carry on unchanged."""
        return self

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Return the next scripted reply, whatever was asked."""
        message = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


# Invented annual-report text for "Acme Robotics", one entry for each of
# the three report sections the project reads. Tests refer to specific
# phrases in here (for example "lidar sensors" or "Cloud computing
# costs"), so NOTE that changing this text can change test results.
ACME_TEXT = {
    "business": (
        "Acme Robotics designs and manufactures warehouse automation "
        "robots for logistics customers worldwide.\n\n"
        "We are investing heavily in artificial intelligence to make "
        "our robots more autonomous and expect AI software to become "
        "our largest source of revenue growth."
    ),
    "risk_factors": (
        "Our supply chain depends on a single supplier of lidar "
        "sensors, and any disruption could halt production.\n\n"
        "Cybersecurity incidents could compromise customer data and "
        "damage our reputation."
    ),
    "mdna": (
        "Revenue increased 18 percent driven by demand for warehouse "
        "automation.\n\n"
        "Cloud computing costs rose sharply as we trained larger "
        "models, reducing gross margin by two points."
    ),
}
# A second invented company in a different industry. It exists so tests
# can prove that a search about Acme never returns Globex's text.
GLOBEX_TEXT = (
    "Globex Bank provides retail banking and wealth management. Rising "
    "interest rates and credit losses are our most significant risks."
)


def make_row(
    cik: int,
    ticker: str,
    company: str,
    fiscal_year: int,
    section: str,
    text: str,
) -> dict[str, Any]:
    """Build one row of the filings table, as ingestion would store it.

    One row is one section of one company's annual report for one year.
    ``cik`` is the SEC's id number for a company. Dates, document
    number, and web address are filled in with mock values.
    """
    return {
        "cik": cik,
        "ticker": ticker,
        "company": company,
        "industry": "Testing",
        "fiscal_year": fiscal_year,
        "filing_date": f"{fiscal_year + 1}-02-01",
        "accession_number": f"{cik:010d}-{fiscal_year % 100}-000001",
        "filing_url": f"https://www.sec.gov/Archives/{cik}/{fiscal_year}",
        "section": section,
        "section_title": SECTIONS[section][1],
        "text": text,
        "n_chars": len(text),
    }


@pytest.fixture
def filings() -> pd.DataFrame:
    """The small table of invented filings that most tests start from.

    Contents (five rows):

    * Acme Robotics, 2025: all three sections.
    * Acme Robotics, 2024: the risk section only (so there is an
      earlier year to filter and compare against).
    * Globex Bank, 2025: the risk section only.
    """
    rows = [
        make_row(1, "ACME", "Acme Robotics Inc", 2025, key, text)
        for key, text in ACME_TEXT.items()
    ]
    rows.append(
        make_row(
            1,
            "ACME",
            "Acme Robotics Inc",
            2024,
            "risk_factors",
            "Competition in warehouse automation is intense and prices "
            "may decline.",
        )
    )
    rows.append(
        make_row(
            2, "GBX", "Globex Bank Corp", 2025, "risk_factors", GLOBEX_TEXT
        )
    )
    return pd.DataFrame(rows, columns=FILING_COLUMNS)


@pytest.fixture
def embedder() -> HashingEmbedder:
    """The stand-in embedding model described above."""
    return HashingEmbedder()


@pytest.fixture
def chunks(filings: pd.DataFrame) -> pd.DataFrame:
    """The invented filings cut into short passages ("chunks").

    The size limit is deliberately tiny (about 40 tokens, roughly 30
    words) so that even our few sentences are split into several
    passages. Real project uses about 350.
    """
    splitter = build_splitter(chunk_size_tokens=40, chunk_overlap_tokens=0)
    return chunk_filings(filings, splitter)


@pytest.fixture
def filing_index(
    chunks: pd.DataFrame, embedder: HashingEmbedder
) -> VectorIndex:
    """A searchable index of scraped passages, i.e. project's "library".

    This is what the AI agent searches when it researches a company.
    """
    return VectorIndex.build(chunks, embedder)


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Project settings that point at a throwaway folder.

    ``tmp_path`` is a fresh, empty folder that pytest creates for each
    test and deletes afterwards, so tests never touch real data or real
    outputs.
    """
    return Settings(
        data_dir=tmp_path / "data",
        output_dir=tmp_path / "outputs",
        edgar_identity="Test User test@example.com",
        hf_token="hf_test",
    )

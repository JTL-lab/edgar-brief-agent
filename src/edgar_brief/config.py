"""Central agent configuration, read from the environment and ``.env``."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_LLM_PROVIDER = "groq"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

# NOTE: currently, tool-calling chat models are all ones available on
# Groq's free tier. Since each has its own daily token allowance, users
# may need to switch between models if they run out of daily usage. In
# the future, could consider swapping this with a better pay-per-usage
# model, or adding more flexibility to the model selection. For now,
# this is a simple tuple of models that are known to work with the agent.
GROQ_MODELS = (
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
)


@dataclass(frozen=True)
class Settings:
    """Every tunable value in the pipeline.

    Keeping these in one immutable object means an experiment (a different
    chunk size, retrieval depth, or model) is a one-argument change, and a
    saved brief can record exactly which settings produced it.
    """

    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")

    # SEC EDGAR
    edgar_identity: str | None = None
    filings_per_company: int = 2
    min_section_chars: int = 500

    # Chunking and retrieval
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size_tokens: int = 350
    chunk_overlap_tokens: int = 50
    retrieval_k: int = 3
    topic_k: int = 4

    # LLM
    llm_provider: str = DEFAULT_LLM_PROVIDER
    llm_model: str = DEFAULT_LLM_MODEL
    llm_temperature: float = 0.2
    # Groq's free tier allows 8,000 tokens per request and per minute
    # for the default model, counting the reply allowance. The two
    # values below split that budget between the reply and the
    # conversation; the system prompt and tool schemas take about
    # 2,400 more (including the signals tool and its instructions).
    llm_max_tokens: int = 2600
    context_token_budget: int = 3000
    llm_reasoning_effort: str = "low"
    llm_max_retries: int = 8
    hf_token: str | None = field(default=None, repr=False)

    # Agent setup
    prompt_version: str = "v1"
    n_priorities: int = 3
    max_searches: int = 8
    max_agent_steps: int = 70
    # "drop" removes claims whose quote cannot be found in the filing;
    # "flag" keeps them and marks them as not verified.
    unverified_policy: str = "drop"

    # Corpus analytics (see edgar_brief.analytics). The two thresholds
    # were chosen from the corpus itself; EDGAR_PROJECT_EXPLAINED.md
    # section 15 shows the evidence.
    unit_min_chars: int = 250
    unit_max_chars: int = 1600
    # A unit belongs to a topic if its similarity to that topic is this
    # many standard deviations above the corpus average.
    topic_min_z: float = 2.0
    # Cosine similarity below which a unit has no counterpart in the
    # previous year's filing.
    change_match_threshold: float = 0.90
    # Word overlap at or above which a matched unit counts as unchanged.
    change_unchanged_threshold: float = 0.95
    min_peers: int = 4
    signals_top_n: int = 5

    # Outreach email: how many drafts to offer (each on a different
    # angle) and how many times a draft that fails the style checks is
    # sent back for a rewrite. Each draft or rewrite is one small call.
    email_variants: int = 2
    email_max_revisions: int = 2

    @property
    def analytics_dir(self) -> Path:
        """Directory holding the corpus analytics tables."""
        return self.data_dir / "analytics"

    @property
    def embedding_cache_dir(self) -> Path:
        """Directory holding cached embedding vectors."""
        return self.data_dir / "cache" / "embeddings"

    @property
    def filings_path(self) -> Path:
        """Parquet file holding one row per filing section."""
        return self.data_dir / "processed" / "filings.parquet"

    @property
    def index_dir(self) -> Path:
        """Directory holding the FAISS index and its chunk metadata."""
        return self.data_dir / "index"

    @property
    def briefs_dir(self) -> Path:
        """Directory where generated briefs are written."""
        return self.output_dir / "briefs"


def load_settings(**overrides: object) -> Settings:
    """Build :class:`Settings` from ``.env`` and the process environment.

    Args:
        **overrides: Field values that take precedence over the
            environment, for example ``retrieval_k=6``.

    Returns:
        A populated, immutable ``Settings`` instance.
    """
    load_dotenv()
    env = os.environ
    values: dict[str, object] = {
        "data_dir": Path(env.get("EDGAR_BRIEF_DATA_DIR", "data")),
        "output_dir": Path(env.get("EDGAR_BRIEF_OUTPUT_DIR", "outputs")),
        "edgar_identity": env.get("EDGAR_IDENTITY") or None,
        "embedding_model": env.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        "llm_provider": env.get("LLM_PROVIDER", DEFAULT_LLM_PROVIDER),
        "llm_model": env.get("LLM_MODEL", DEFAULT_LLM_MODEL),
        "llm_max_tokens": int(env.get("LLM_MAX_TOKENS", 2600)),
        "context_token_budget": int(env.get("CONTEXT_TOKEN_BUDGET", 3000)),
        "hf_token": env.get("HF_TOKEN")
        or env.get("HUGGINGFACEHUB_API_TOKEN")
        or None,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]

# EDGAR Brief Agent

**Type in a company name and get back a one-page sales brief built from its latest 10-K annual report!**


<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-agent-1C3C3C?logo=langchain&logoColor=white">
  <img alt="FAISS" src="https://img.shields.io/badge/FAISS-vector%20search-0467DF">
  <img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-embeddings-FFD21E?logo=huggingface&logoColor=black">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="Tests" src="https://img.shields.io/badge/tests-124%20passing-2EA44F">
</p>

<!-- DEMO VIDEO: see docs/RECORDING.md. Paste the GitHub video link on the
     line below (on its own line, with a blank line above and below), or
     uncomment the GIF line.

https://github.com/user-attachments/assets/REPLACE-WITH-YOUR-VIDEO-ID

![Demo: from company name to cited brief and email](docs/images/demo.gif)
-->

<!-- LIVE DEMO: uncomment once the app is deployed.
**[Open the live app](https://REPLACE-ME.streamlit.app)**
-->

![The brief for Microsoft: every claim has a numbered citation, a verified quote, and a link into the SEC filing](docs/images/brief.png)

| Compare a company with its peers | Rank every account for one topic |
|:---:|:---:|
| ![Insights tab: Microsoft's risk topics against sector peers](docs/images/insights.png) | ![Portfolio view: accounts ranked for cybersecurity](docs/images/portfolio.png) |

<details>
<summary><b>See the email tab</b></summary>

![Outreach email tab: an editable draft beside the reason for its angle and the evidence behind it](docs/images/email.png)

</details>

## Problem Statement

Before contacting a prospect, a seller has to answer three questions:

1. What does this company care about right now?
2. What can we offer that is relevant?
3. How do I open the conversation?

Assuming an individual has access to only publicly available data, many of these details can be identified from the company's Form 10-K, a highly uniformly-structured public annual report. 

However, 10-K forms often run past 100 pages in length. Furthermore, context matters when considering which topics are standout concerns / focus areas for a given company as opposed to an annual trend among all companies.  

EDGAR Brief Agent supports this workload by reading a given company's 10-K in minutes and pulling out insights such as its top business priorities, the risks it stresses more than its sector peers, what is new in this year's filing compared with last year's, and which advisory topics fit each of those concerns. Every insight comes with the quote it is based on and a link to that sentence in the filing.

### Key Functionalities / Tasks

- **Account research before a call:** reading a 100-page 10-K and summarizing what the company is focused on and worried about
- **Fact checking:** confirming that each claim is backed by a real quote, and opening the filing at that sentence to read it in context
- **Peer benchmarking:** working out whether a concern is specific to this company or one that its whole sector shares
- **Year-over-year comparison:** spotting what the company added or rewrote since last year's filing, which gives a natural reason to get in touch
- **Account prioritization:** deciding which companies in a portfolio to contact first about a given advisory topic
- **Matching needs to offerings:** linking each company priority to the advisory topics that address it
- **Targeted outreach email drafting:** writing a short first email to the right executive, built around one verified finding

## How it works

```mermaid
flowchart LR
    A(["Company<br/>name"]) --> B["<b>1. Download</b><br/>annual reports<br/>from the SEC"]
    B --> C["<b>2. Make it<br/>searchable</b><br/>split into passages<br/>and index them"]
    C --> D["<b>3. AI agent<br/>researches</b><br/>searches the report,<br/>saves exact quotes"]
    C --> S["<b>Statistics</b><br/>compare with peers<br/>and with last year"]
    S -- "what stands out" --> D
    D --> E{"<b>4. Check<br/>every quote</b><br/>is it really in<br/>the report?"}
    E -- "yes" --> F["<b>5. Write<br/>the email</b><br/>from verified<br/>claims only"]
    E -- "no" --> X["Claim removed,<br/>listed separately"]
    F --> G(["Brief with citations,<br/>peer comparison,<br/>email drafts"])

    classDef ai fill:#e8eefc,stroke:#2f6fde,color:#111
    classDef code fill:#eaf6ee,stroke:#2ea44f,color:#111
    class D,F ai
    class B,C,S,E,X code
```

## Key features

- **Every claim is cited and machine-verified.** Each statement carries a quote, and code confirms the quote appears word for word in the filing. Unsupported claims are removed from the brief.
- **One click from claim to source.** Each citation opens the filing on sec.gov. In browsers that support text-fragment links (current Chrome, Edge, and Safari), it scrolls to the quoted sentence and highlights it.
- **Priorities backed by statistics, not only by reading.** A separate analytics layer measures how much of each company's risk section covers each topic, how that compares with sector peers, how much of the wording is new or reworded this year, and how company-specific it is. For example, Microsoft gives 14.8% of its risk section to AI infrastructure against a peer median of 5.1%, and 72% of that wording is new or reworded.
- **A portfolio view across all accounts.** Pick an advisory topic and see which of the 51 companies in the corpus to contact first, with a sector heat map.
- **Emails built on one finding and checked by rule.** Code picks one verified finding and the reason it stands out, and the model writes around it. Each draft is checked for length, stacked quotations, and common marks of machine-written text (dashes, buzzwords, lists of three), and is sent back for a rewrite when it fails. Users can regenerate drafts with one click.
- **Recommendations are gathered from a fixed catalog** of 28 advisory topics, so the agent can only recommend topics that exist.

## Tech stack

| Layer | Tools | Usage |
|---|---|---|
| Language | Python 3.10+, Pydantic | Pydantic checks the shape of the agent's output, so a brief with a missing quote is rejected before anyone sees it |
| Data | SEC EDGAR via `edgartools`, pandas, Parquet | Downloading the 10-Ks and keeping a local copy to speed up repeated lookups |
| Search | Hugging Face `bge-small-en-v1.5`, `sentence-transformers`, FAISS | Finding the handful of passages in a filing that answer a question (model is small enough no GPU is needed) |
| Agent | LangChain `create_agent` (on LangGraph), open-weight `gpt-oss-120b` on Groq's free tier | Searches the filing, saves quotes, and writes the brief |
| Statistics | NumPy, pandas | Comparing each company with its sector peers in a 51-company corpus, to tell a standout concern from something every company says |
| App | Streamlit, Altair | A point-and-click interface to support non-technical users |
| Quality | pytest, ruff | 124 tests that run offline in a few seconds, with no API key |

### Architecture

```mermaid
flowchart LR
    subgraph SRC["Data source"]
        SEC[("SEC EDGAR<br/>10-K filings")]
    end

    subgraph STORE["Local storage"]
        direction TB
        PQ[("Parquet<br/>filing sections")]
        IDX[("FAISS index<br/>passage embeddings")]
        SIG[("Signal tables<br/>peer and year-over-year<br/>statistics")]
        CAT[("Topic catalog<br/>28 advisory topics")]
        PQ -- "embed" --> IDX
        PQ -- "measure" --> SIG
    end

    subgraph ORCH["Orchestration (LangChain on LangGraph)"]
        direction TB
        AGENT["Research agent<br/>tool-calling loop"]
        TOOLS["Tools<br/>search filing · save evidence<br/>get signals · search topics"]
        LLM["LLM<br/>gpt-oss-120b on Groq"]
        AGENT <--> TOOLS
        AGENT <--> LLM
    end

    subgraph GUARD["Guardrails (plain code)"]
        direction TB
        SCHEMA["Pydantic schema<br/>no claim without a quote"]
        CHECK["Quote check<br/>exact match against the filing"]
        REVIEW["Email review<br/>style rules, rewrite if needed"]
        SCHEMA --> CHECK --> REVIEW
    end

    subgraph OUT["Interfaces"]
        direction TB
        APP["Streamlit app"]
        CLI["Command line"]
        FILES["Markdown and JSON briefs"]
    end

    SRC -- "download" --> STORE
    STORE -- "read by tools" --> ORCH
    ORCH -- "draft brief" --> GUARD
    GUARD -- "verified brief" --> OUT
    STORE -. "statistics, no LLM" .-> OUT
```

## Engineering decisions and trade-offs

1. **All quotes are verified directly.** EDGAR Brief Agent is meant to support a seller's judgement, not replace it. Quotes are verified by exact string matching against the retrieved passages and shown in the Streamlit interface for review. This confirms that a quote exists, but users should still judge whether conclusions drawn from it (e.g. in the email draft) are correct. Each citation links directly to the filing to make that easy.

2. **All numerical values and summary statistics are isolated from the underlying LLM.** Peer comparisons are computed with embeddings and statistics. They are also stored in exportable tables to facilitate manual downstream analysis, and attached to the brief by code. The model is told what stands out but is never responsible for computing a statistic, and the figures shown beside each priority come straight from the tables.

3. **Currently, EDGAR Brief Agent is designed with local usage in mind (e.g. local search model and FAISS).** For scalable deployment / enterprise use, we could opt for a hosted vector database and non-free tier models (see below), but the current design is a prototype that favors quick, lightweight data exploration and processing. The search index holds about 27,000 passages, small enough to keep in memory on a laptop. Embeddings are cached on disk, so recomputing the peer statistics takes about 10 seconds on my laptop once the cache exists (the first run has to embed everything and takes much longer).

4. **Designed for a free tier.** The free Groq hosted models allow 8,000 tokens per minute. The agent keeps each request inside a token budget and saves evidence as short notes, which lets a full brief fit in about 45,000 tokens. Changing the model is a setting and agent related functionalities have been built with platform agnosticism in mind to make it easy to potentially swap out the free-tier models for something more substantial in the future.

## Interesting Findings

From the risk sections of 51 large US companies in six sectors, over the past three years of filings (152 filings, about 15,000 paragraphs).

A note on units: the **27,000 passages** mentioned above are the overlapping search chunks the agent retrieves from, cut from three sections of every filing. The **15,000 paragraphs** here are whole paragraphs of the risk section only, which is what the statistics are computed on.

- **AI is climbing fast as a concern across industries.** Among the 50 companies with three filings, the median share of risk text about AI rose from 0.8% to 2.6% to 4.3%. Software companies now give 13.5% of their risk section to it, against 0.3% in energy.
- **AI is also the text being rewritten most.** About 42% of the wording on AI governance and on AI infrastructure is new or reworded since last year. For cybersecurity it is 18%, and for vendor risk 10%. 
- **Cybersecurity is the one concern everyone shares.** All 51 companies write about it in their latest filing, and it takes the largest share of risk text of any topic (median 5.9%). It is the number one topic for 9 companies, more than any other.
- **Some companies stand far apart from their peers.** Chevron gives 44% of its risk section to sustainability and climate, against 13% for the typical energy peer. Adobe gives 9.6% to generative AI strategy, eight times its peers' 1.2%. Microsoft gives 14.8% to AI infrastructure against 5.1%.
- **Most risk text is carried over from year to year.** In the median filing, 18% of the wording is new or reworded compared with the year before. Banks rewrite the most (25%), energy companies the least (12%).
- **New text is where the company-specific detail is.** Paragraphs added this year score 0.58 on company-specific wording, against 0.45 for paragraphs carried over unchanged.

NOTE: Topics are assigned by an automated text match that has not been checked against hand labels, so these are patterns to investigate rather than exact measurements. Peer medians come from groups of 8 to 10 companies. Future work will focus on grounding these comparisons/analyses further. 

## Local setup

**Prerequisites:** Python 3.10 or newer.

```bash
git clone https://github.com/JTL-lab/edgar-brief-agent.git
cd edgar-brief-agent
python -m venv .venv && source .venv/bin/activate

# CPU-only PyTorch keeps the install small (skip if you have a GPU setup)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,app]"

cp .env.example .env
```

**Environment variables.** Fill in two values in `.env` (see example template [`.env.example`](.env.example)):

| Setting | Description |
|---|---|
| `EDGAR_IDENTITY` | Your name and email. The SEC asks automated clients to identify themselves. |
| `GROQ_API_KEY` | A free [Groq API key](https://console.groq.com/keys). No credit card needed. |

**Run it:**

```bash
edgar-brief run "Microsoft" "JPMorgan Chase" "Caterpillar"   # download, index, and brief
streamlit run app.py                                         # open the app at localhost:8501
```

NOTE: A brief takes several minutes to generate on the free tier (4 minutes 44 seconds in latest timed run). With the current models' daily token allowance, you can generate about four briefs per model per day.

**Test it:**

```bash
pytest          # 124 tests, a few seconds, no network or API key needed
ruff check .    # style and docstring checks
```

<details>
<summary><b>More commands</b></summary>

```bash
# Stage by stage
edgar-brief ingest "Microsoft" PFE WMT --years 2   # download and store filings
edgar-brief index                                  # split, embed, build the index
edgar-brief brief MSFT                             # brief an indexed company
edgar-brief email MSFT                             # write new email drafts for a saved brief

# Peer statistics
edgar-brief corpus                        # download the peer universe (50 companies over past 3 years)
edgar-brief analyze                       # compute peer statistics
edgar-brief signals MSFT                  # one account: which topics stand out
edgar-brief accounts ai-infrastructure    # one topic: which accounts to contact

# A different model, with its own free daily allowance
LLM_MODEL=openai/gpt-oss-20b edgar-brief brief MSFT
```

Each run writes `outputs/briefs/<TICKER>_brief.md` for people and a matching `.json` that records every tool call, retrieved passage, and removed claim.

</details>

<details>
<summary><b>Project layout</b></summary>

```text
app.py               Streamlit app (page shell)
src/edgar_brief/
├── companies.py     name or ticker -> SEC registrant
├── ingestion.py     download 10-Ks, extract sections, store as Parquet
├── chunking.py      split sections into overlapping passages
├── embeddings.py    embedding model with an on-disk cache
├── index.py         FAISS vector index with metadata filters
├── catalog.py       advisory topic catalog
├── analytics/       peer statistics
├── tools.py         the agent's tools: signals, search, save evidence, topics
├── context.py       keeps each model request inside a token budget
├── agent.py         LangChain agent with structured output
├── grounding.py     quote verification and links into the filing
├── outreach.py      email: choose an angle, write, review
├── report.py        Markdown and JSON output
├── pipeline.py      orchestration
├── cli.py           command-line interface
└── ui/              Streamlit views (brief, insights, email, portfolio)
tests/               124 offline tests, each described in plain language
```

</details>

## Limitations

- Briefs are drafts for human review. The check confirms a quote exists in the filing, not that the reading of it is right.
- The statistics use thresholds chosen without hand-labelled data, and peer groups have 8 to 10 companies. They show where to look, but they should be taken with a grain of salt. 
- Email style is currently checked by rule. The rules catch what makes an email stilted, not whether it persuades. Future development could consider A/B testing with real emails to improve response rate or finetuning on human-written targeted emails. 
- Only US companies that file a 10-K are covered. Given that a 10-K does not reflect news since its filing date, some topics may not be fully personalized to a company's latest concerns / breaking developments that influence their operations. 

## Future Work Roadmap (evolving)

1. **Evaluation set.** Hand-label a sample of paragraphs and briefs to measure retrieval hit rate and topic accuracy, and compare prompt and retrieval variants.
2. **Backtest the priority score.** Check whether topics flagged one year can predict what companies announce the next by training a secondary predictive model. 
3. **Blind reading test for emails.** Ask readers to tell the drafts from human-written ones to improve authenticity / hand-rules currently shared with the agent for drafting messages. 
4. **Improve groundedness of peer statistics by increasing dataset size and robustness of methods**. It would be interesting to look across all Fortune 500 companies for larger trends. 


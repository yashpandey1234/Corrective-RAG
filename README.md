# GenAI RAG Agent Pipeline

An experimental **Corrective Retrieval-Augmented Generation (CRAG)** pipeline built with LangChain, LangGraph, FAISS, Hugging Face embeddings, Groq, and Tavily.

The project explores how a RAG system can evaluate retrieved documents, keep relevant context, fall back to web search when local retrieval is insufficient, and generate answers grounded in refined context. The implementation is developed incrementally across Jupyter notebooks.

## Table of Contents

- [Overview](#overview)
- [How It Works](#how-it-works)
- [Notebook Roadmap](#notebook-roadmap)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Environment Variables](#environment-variables)
- [Running the Notebooks](#running-the-notebooks)
- [Retrieval Evaluation Logic](#retrieval-evaluation-logic)
- [Important Notes](#important-notes)
- [Future Improvements](#future-improvements)

## Overview

Traditional RAG systems retrieve the most similar document chunks and pass them directly to an LLM. However, retrieved results may be irrelevant, incomplete, or insufficient for a particular question.

This project experiments with a corrective workflow:

1. Load PDF documents and split them into smaller chunks.
2. Generate vector embeddings and store the chunks in FAISS.
3. Retrieve the most relevant chunks for a user question.
4. Ask an LLM to evaluate the relevance of each retrieved chunk.
5. Route the question based on the evaluation result.
6. Refine the context at sentence level.
7. Use web search as a fallback or additional source when required.
8. Generate a response using the refined context.

The notebooks represent successive stages of this implementation rather than a packaged production application.

## CRAG Architecture and Flow Diagram

The pipeline has two stages: **knowledge-base preparation** (run before asking questions) and the **question-answering graph** (executed for each user question). The diagram below reflects the routing implemented in `6_ambiguous.ipynb`.

```mermaid
flowchart TD
    subgraph PREP[Knowledge Base Preparation]
        A[PDF Documents: book1.pdf, book2.pdf, book3.pdf] --> B[PyPDFLoader]
        B --> C[RecursiveCharacterTextSplitter\nchunk_size=900, overlap=150]
        C --> D[Hugging Face Embeddings\nall-MiniLM-L6-v2]
        D --> E[FAISS Vector Store]
    end

    subgraph RAG[CRAG Question Answering - LangGraph]
        Q[User Question] --> R[Retrieve Top 4 Chunks from FAISS]
        E -. indexed knowledge .-> R
        R --> V[LLM Retrieval Evaluator\nscore each chunk 0.0 to 1.0]
        V --> DEC{Retrieval Verdict}

        DEC -->|CORRECT| LOCAL[Select Relevant Local Documents]
        DEC -->|INCORRECT| REWRITE[Rewrite Question as Search Query]
        DEC -->|AMBIGUOUS| REWRITE

        REWRITE --> WEB[Tavily Web Search\nup to 5 results]
        WEB --> WEBDOCS[Convert Results to Documents]

        LOCAL --> REFINE[Sentence-Level Context Refinement]
        WEBDOCS --> REFINE
        REFINE --> SPLIT[Split Context into Sentences]
        SPLIT --> FILTER[LLM Relevance Filter\nYES / NO for each sentence]
        FILTER --> CONTEXT[Recompose Refined Context]
        CONTEXT --> ANSWER[Groq LLM Answer Generation\nuse provided context only]
        ANSWER --> OUT[Final Answer]
    end

    LOCAL -. CORRECT uses local docs only .-> REFINE
    WEB -. INCORRECT uses web docs only; AMBIGUOUS combines local + web docs .-> REFINE
```

### Retrieval routing

The evaluator uses `UPPER_TH = 0.7` and `LOWER_TH = 0.3`:

| Verdict | Condition | Documents used by refinement |
|---|---|---|
| `CORRECT` | At least one retrieved chunk scores above `0.7` | Relevant local documents (`good_docs`) only |
| `INCORRECT` | Every retrieved chunk scores below `0.3` | Tavily web-search documents only |
| `AMBIGUOUS` | No chunk scores above `0.7`, and not all scores are below `0.3` | Relevant local documents plus Tavily web-search documents |

For `INCORRECT` and `AMBIGUOUS`, the graph rewrites the question, performs Tavily search, and then calls the same refinement node. The refinement node chooses the document source according to the verdict. It splits the selected context into sentences, keeps sentences for which the LLM responds `YES`, and sends the recomposed context to answer generation. The answer prompt instructs the model to use only the refined context and return `I don't know based on the provided context.` when that context is insufficient.

> **Note:** `6_ambiguous.ipynb` routes both `INCORRECT` and `AMBIGUOUS` through query rewriting and web search. `CORRECT` goes directly to refinement. The `AMBIGUOUS` refinement path combines the local `good_docs` with the web-search documents.

## Notebook Roadmap

| Notebook | Main objective |
|---|---|
| `2_retrieval_refinement_crag_start.ipynb` | Initial retrieval and sentence-level context refinement |
| `3_retrieval_evaluator_correct_incorr_anb.ipynb` | Add LLM-based document scoring and `CORRECT`, `INCORRECT`, and `AMBIGUOUS` verdicts |
| `4_web_search_refinement.ipynb` | Add Tavily web search as a fallback when local retrieval is insufficient |
| `5_query_rewrite.ipynb` | Rewrite the user's question into a concise web-search query before searching |
| `6_ambiguous.ipynb` | Experiment with combining local and web evidence for ambiguous retrieval results |

### 1. Initial Retrieval and Refinement

The initial notebook builds the basic retrieval workflow:

- Loads PDF files using `PyPDFLoader`.
- Splits documents using `RecursiveCharacterTextSplitter`.
- Creates embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Stores document vectors in FAISS.
- Retrieves the top matching chunks.
- Splits retrieved context into sentences and filters sentences for relevance to the question.

### 2. Retrieval Evaluation

The evaluator asks the LLM to assign each retrieved chunk a relevance score between `0.0` and `1.0`, with a short reason.

The notebook uses two thresholds:

- `UPPER_TH = 0.7`
- `LOWER_TH = 0.3`

The scores are used to classify retrieval as `CORRECT`, `INCORRECT`, or `AMBIGUOUS`. See [Retrieval Evaluation Logic](#retrieval-evaluation-logic).

### 3. Web Search Fallback

The web-search notebook integrates `TavilySearchResults` to collect external search results. Search results are converted into LangChain `Document` objects, including title and URL metadata, so they can pass through the context-refinement step.

### 4. Query Rewriting

Before web search, the query-rewriting notebook uses the Groq chat model to turn the original question into a concise search query. The prompt requests a query of approximately 6–14 words and preserves recency intent for questions about recent information.

### 5. Ambiguous Retrieval

The final notebook explores three evidence-selection paths:

- `CORRECT`: refine relevant local documents.
- `INCORRECT`: use web-search documents.
- `AMBIGUOUS`: combine relevant local documents and web-search documents before sentence-level filtering.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Step-by-step experimentation |
| LangChain | Document loading, prompts, model and retriever integration |
| LangGraph | Workflow graph and conditional routing |
| FAISS | Local vector similarity search |
| Hugging Face Sentence Transformers | Text embedding generation |
| `all-MiniLM-L6-v2` | Embedding model |
| Groq | LLM inference through `ChatGroq` |
| Tavily | Web-search fallback |
| PyPDF | PDF document loading |
| python-dotenv | Loading API keys from environment variables |

## Project Structure

```text
genai-rag-agent-pipeline/
│
├── 2_retrieval_refinement_crag_start.ipynb
├── 3_retrieval_evaluator_correct_incorr_anb.ipynb
├── 4_web_search_refinement.ipynb
├── 5_query_rewrite.ipynb
├── 6_ambiguous.ipynb
│
├── book1.pdf                         # Local knowledge-base document
├── book2.pdf                         # Local knowledge-base document
├── book3.pdf                         # Local knowledge-base document
│
├── .env                              # Local API keys (not committed)
├── .gitignore
└── README.md
```

Keep the PDF files in the location expected by the notebooks, or update the `PyPDFLoader` paths if you store them in a separate data directory.

## Getting Started

### Prerequisites

- Python 3.10 or later
- Jupyter Notebook or JupyterLab
- A Groq API key
- A Tavily API key for notebooks that use web search
- Internet access to download the embedding model and call the configured services

### 1. Clone the repository

```bash
git clone https://github.com/yashpandey1234/genai-rag-agent-pipeline.git
cd genai-rag-agent-pipeline
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

Install the packages used by the notebooks:

```bash
pip install jupyter ipykernel python-dotenv pypdf faiss-cpu \
  langchain langchain-community langchain-core langchain-text-splitters \
  langchain-huggingface langchain-groq langgraph \
  sentence-transformers tavily-python
```

If your environment reports a missing integration package, install the package named in the relevant import and restart the notebook kernel.

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Never commit the real `.env` file or share API keys publicly.

### 5. Add PDF documents

Place the PDF files expected by the notebooks in the project root:

```text
book1.pdf
book2.pdf
book3.pdf
```

The notebooks currently load these filenames directly. Change the paths in the PDF-loading cell if your files have different names or locations.

### 6. Start Jupyter

```bash
jupyter notebook
```

Open the notebooks and run their cells in order, starting with the setup and document-ingestion cells.

## Environment Variables

| Variable | Used for | Required |
|---|---|---|
| `GROQ_API_KEY` | Authentication for `ChatGroq` | Yes |
| `TAVILY_API_KEY` | Authentication for Tavily web search | Required for web-search notebooks |

The notebooks call `load_dotenv()` to load values from the root `.env` file. Do not place actual credentials directly in notebook cells.

## Running the Notebooks

Run the notebooks in the numbered order:

1. `2_retrieval_refinement_crag_start.ipynb`
2. `3_retrieval_evaluator_correct_incorr_anb.ipynb`
3. `4_web_search_refinement.ipynb`
4. `5_query_rewrite.ipynb`
5. `6_ambiguous.ipynb`

Each notebook builds on the previous experiment. Run the document loading, chunking, embedding, vector-store, and model initialization cells before invoking the LangGraph application.

Example question types used in the notebooks include:

- Questions about concepts covered by the local PDF knowledge base.
- Questions about topics that may not be covered by the PDFs.
- Questions asking for recent AI news.
- Questions that may receive partially relevant retrieved chunks.

## Retrieval Evaluation Logic

The evaluator scores each retrieved chunk independently. The notebook then applies the following routing logic:

| Condition | Verdict | Intended handling |
|---|---|---|
| At least one score is greater than `0.7` | `CORRECT` | Use relevant local documents |
| All scores are less than `0.3` | `INCORRECT` | Use the web-search path |
| No score is greater than `0.7`, and not all scores are less than `0.3` | `AMBIGUOUS` | Combine local and web evidence in the final notebook |

A chunk is also added to `good_docs` when its score is greater than `0.3`. The final answer-generation prompt instructs the LLM to answer only from the refined context and to say when the supplied context is insufficient.

## Important Notes

- This repository is a notebook-based learning and experimentation project.
- FAISS vectors are built from the supplied PDFs when the relevant notebook cells run.
- The embedding model may need to be downloaded the first time it is used.
- Groq and Tavily usage is subject to their API availability, rate limits, and account settings.
- Web search output can change over time.
- The notebooks show experimental implementations; they should be reviewed and tested before being used in a production system.
- In the current notebook logic, a malformed evaluator response is treated as a score of `0.0`. This can affect the final verdict.
- The notebooks use strict score comparisons (`>` and `<`), so a score exactly equal to a threshold falls into the intermediate/ambiguous case unless another chunk determines the verdict.

## Future Improvements

- Add a `requirements.txt` with tested, pinned dependency versions.
- Move reusable notebook code into Python modules.
- Add automated tests for evaluator thresholds and graph routing.
- Add structured logging and error handling for model and web-search calls.
- Preserve source citations in the final generated answer.
- Add configurable PDF paths and a dedicated data directory.
- Evaluate retrieval quality and answer faithfulness with a repeatable test dataset.

## Contributing

Suggestions, bug reports, and improvements are welcome. For significant changes, consider opening an issue before submitting a pull request.

---

**Project:** GenAI RAG Agent Pipeline  
**Focus:** Corrective retrieval, context refinement, query rewriting, and web-search fallback

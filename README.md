# QQQ

Our model processes a user’s question and uses a database API to retrieve documents and provide
a response grounded in the retrieved documents with citations.
MVP limitations:
Our model handles singular questions asked by the user and requests the user to reformat their
prompt if that format is not used. If a user asks follow-up questions, the documents retrieved from the
previous question are preserved in the vector store, and new documents are also retrieved using the same
cycle. The previous answer, however, is not used as context.
When the user asks a question:

- The model queries the selected database API and reads returned documents into a vector store
- The model queries the vector store to select sentences to form an answer
- The model outputs the answer to the UI where the user can review the answer, which has citations
  for every claim and select the citation to view the sentence in the referenced document PDF
  If the model can’t find sufficient evidence, it responds with a clear abstention statement, i.e.
  “Unable to find an answer in desired database documents.”

## Setup and run

Install `uv` and Docker, then open a terminal in the `QQQ` project folder.

```powershell
# Install project dependencies (creates .venv automatically)
uv sync

# Start PostgreSQL + pgvector (see the vector store guide below for details)
$env:POSTGRES_PASSWORD = 'replace-with-your-password'
docker compose -p qqq-citations -f app/vector_store/compose.yaml up -d

# Key for the language model (router, search planner, and answer model)
$env:ANTHROPIC_API_KEY = 'your-key'

# Start the backend in the same terminal, so it sees both variables
uv run uvicorn app.api:app --reload
```

On macOS or Linux, set the variables with `export POSTGRES_PASSWORD=...` and
`export ANTHROPIC_API_KEY=...` instead.

The model defaults to `anthropic:claude-haiku-5-5`. Set `QQQ_LLM_MODEL` to any
LangChain `init_chat_model` string (and that provider's API key) to use a different
model, such as a post-trained answer model served behind an OpenAI-compatible API.

Open a second terminal in the same folder and start the UI:

```powershell
uv run streamlit run main.py
```

Open http://localhost:8501 and ask one research question. The backend searches arXiv,
downloads and indexes the papers, retrieves the closest passages, and returns an answer
whose claims cite those passages as `[S1]`, `[S2]`, .... Click a citation to see the
PDF page with the cited passage highlighted, open the full highlighted PDF at that
page, or show the whole document in the app. The first question about new papers
takes a few minutes while they are downloaded and indexed; papers already in the
database are reused.

Keep both terminals running. Searches and PDF downloads require internet access.

```powershell
# Run tests (includes live arXiv requests)
uv run pytest

# Run only offline tests
uv run pytest -m "not integration"
```

## Run the frontend

The Streamlit UI needs the database, a language model, and the backend running first.
From the `QQQ` project folder (macOS/Linux shown; on Windows set variables with
`$env:NAME = 'value'` instead of `export`):

1. **Database:** open Docker Desktop, then run
   `docker compose -p qqq-citations -f app/vector_store/compose.yaml up -d`
   with `POSTGRES_PASSWORD` set.
2. **Model:** either set `ANTHROPIC_API_KEY` (Claude, the default), or use a local Qwen
   model with [Ollama](https://ollama.com): run `ollama serve`, then
   `ollama pull qwen3:8b` once, and set `QQQ_LLM_MODEL=ollama:qwen3:8b`.
3. **Backend:** in a terminal where those variables are set, run
   `uv run uvicorn app.api:app --reload`. If you keep them in a `.env` file, load it
   first with `set -a; source .env; set +a`.
4. **Frontend:** in a second terminal, run `uv run streamlit run main.py` and open
   http://localhost:8501.

If the backend runs somewhere other than `http://127.0.0.1:8000`, set `API_BASE_URL`
before starting the frontend.

## PostgreSQL vector store

We use PostgreSQL with the pgvector extension to store documents and find passages
that are relevant to a question. The database has three tables:

- `documents` stores each paper's source information and full Markdown text.
- `chunks` stores sentence groups, their exact text, embeddings, and Markdown line ranges.
- `page_lines` optionally maps Markdown line ranges to PDF pages for citations.

The main helpers live in [vec_func.py](app/vector_store/vec_func.py):

| Function | What it does |
| --- | --- |
| `parse_and_save(markdown, external_id, ...)` | Takes a Markdown string, normalizes line endings, parses paragraphs, and groups whole sentences using spaCy (three per chunk by default). It generates embeddings, then saves the document, chunks, and any supplied page mappings in one transaction. Returns the new document ID. |
| `search_chunks(conn, embedding, limit=6, document_id=None)` | Takes an embedded question and returns the closest chunks by cosine distance. Results include the exact chunk text, similarity scores, source information, Markdown line ranges, and any matching PDF page numbers. Searches all documents unless a document ID is supplied. |

The embedding model is
[sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
which maps sentences and short paragraphs to 384-dimensional vectors. We normalize
the embeddings and use the same model for document chunks and questions. The model
truncates inputs longer than 256 word pieces, so very long chunks may lose some
context in their embeddings even though their full text is stored.

### Database Set Up

See the [vector store guide](app/vector_store/README.md) for the full schema,
helper functions, and Docker setup. 

# Repo File Structure:

```text
QQQ/
|-- main.py                      # Streamlit UI: ask, cited answer, highlighted PDF viewer
|-- app/
|   |-- __init__.py
|   |-- schemas.py               # Request/response and model output models
|   |-- api.py                   # HTTP endpoints
|   |-- pipeline.py              # Question -> search -> index -> retrieve -> answer
|   |-- answer.py                # Answer provider model prompt and citation checks
|   |-- distill.py               # Single-question router and search planner
|   |-- llm.py                   # Structured LLM wrapper (QQQ_LLM_MODEL)
|   |-- search/
|   |   |-- __init__.py
|   |   |-- arxiv_client.py      # arXiv search and result normalization
|   |   |-- prompts/             # Model prompts
|   |-- documents/
|   |   |-- download.py          # Safe arXiv PDF download and cache
|   |   |-- convert.py           # PDF to Markdown with page mappings
|   |   |-- highlight.py         # Locate cited passages in PDFs and highlight them
|   |-- vector_store/            # PostgreSQL + pgvector storage and search
|-- tests/
|   |-- fixtures/
|-- scripts/                    # Utility scripts
|-- docs/
|   |-- sys-arch.pdf
|-- data/                       # Local generated data (ignored by Git)
|   |-- raw/
|   |-- processed/
|-- .gitignore
|-- pyproject.toml
|-- uv.lock
```



# Dataset format

Every line of the `.jsonl` files is one training example. Each example has five parts:

```json
{
  "example_id": "v1_0001",
  "question": "How much does GaLore reduce optimizer state memory?",
  "evidence": [ ... ],
  "target": { ... },
  "metadata": { ... }
}
```

The model sees the **question** and the **evidence** and learns to produce the **target**. The **metadata** is only for us. The model never sees it.

### Top-level fields

| Field | What it means |
|---|---|
| `example_id` | A unique name for the example, like `v1_0001`. |
| `question` | The question a user asked. |
| `evidence` | The sentences the retriever found for this question. There are always 6. |
| `target` | The answer we want the model to give. |
| `metadata` | Notes about how the example was made. Not shown to the model. |

### `evidence`: the sentences the model gets

```json
{
  "source_id": "S6",
  "document_id": "arxiv:2403.03507",
  "sentence_id": "sentence_004",
  "text": "Our approach reduces memory usage by up to 65.5% in optimizer states ..."
}
```

| Field | What it means |
|---|---|
| `source_id` | A short label (`S1` to `S6`) that the answer uses to cite this sentence. `S1` is the closest match to the question and `S6` is the furthest. |
| `document_id` | Which paper the sentence comes from (its arXiv ID). |
| `sentence_id` | Where the sentence is in that paper. `sentence_004` is the paper's 5th sentence, counting from 0. |
| `text` | The sentence itself. |

`document_id` + `sentence_id` together tell the UI exactly where to jump in the PDF when someone clicks a citation.

### `target`: the answer the model should give

| Field | What it means |
|---|---|
| `status` | `"answered"` if the evidence answers the question, or `"abstained"` if it doesn't. |
| `claims` | The answer, broken into short statements. Empty when abstaining. |
| `claims[].text` | One statement. It must only say what the cited sentences say. |
| `claims[].citations` | Which evidence sentences back up the statement, like `["S1"]`. Every claim needs at least one. |
| `abstention_message` | When abstaining, always exactly `"Unable to find an answer in desired database documents."`. When answering, `null`. |

Example of an answered target:

```json
"target": {
  "status": "answered",
  "claims": [
    { "text": "GaLore reduces memory usage in optimizer states by up to 65.5%.", "citations": ["S6", "S3"] }
  ],
  "abstention_message": null
}
```

### `metadata`: notes for us, not the model

| Field | What it means |
|---|---|
| `split` | `train`, `val`, or `test`. Each paper is in only one split. |
| `example_type` | What kind of example this is (see the table below). |
| `gold_source_ids` | The evidence sentences that actually answer the question. Empty for abstain examples. |
| `gold_injected` | Answer sentences the retriever missed, which we added back in by hand. |
| `derived_from` | For an abstain example made from an answerable one, the ID of that original example. |
| `excluded_sentences` | Sentences we deliberately keep **out** of the evidence (explained below). |
| `retriever` | How the evidence sentences were ranked (MiniLM, or TF-IDF as a fallback). |
| `k` | How many evidence sentences there are (6). |
| `evidence_order` | How the evidence is sorted. `retrieval_score_desc` means best match first. |
| `judge_verdict` | Where the LLM-judge result will go once that check runs. Empty for now. |

### `example_type` values

| Value | What it means |
|---|---|
| `answerable_single` | One sentence answers the question. |
| `answerable_multi_sentence` | It takes several sentences from one paper. |
| `answerable_multi_doc` | It takes sentences from two different papers. |
| `unanswerable_gold_removed` | Same question as an answerable example, but with the answer sentences taken out. |
| `unanswerable_not_in_text` | The answer is somewhere we didn't extract, like a table. |
| `unanswerable_near_miss` | The evidence talks about the topic but doesn't actually answer. |
| `unanswerable_out_of_scope` | The question is about something the papers don't cover. |

### What `excluded_sentences` is:

The model has to learn when to say "I can't answer this." To teach that, we need examples where the evidence doesn't contain the answer. The easy way to make one is to take a question the model can answer but then remove the sentences that answer it.



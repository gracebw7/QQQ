## Run App

```text
Start backend: uv run uvicorn app.api:app --reload
Run frontend: uv run streamlit run main.py
```

## API Documentation

Start the FastAPI backend:

```bash
uv run uvicorn app.api:app --reload
```

API documentation: http://127.0.0.1:8000/docs

### Endpoints

| Endpoint                               | Description                    |
| -------------------------------------- | ------------------------------ |
| `GET /health`                          | Check backend status           |
| `POST /api/ask`                        | Full pipeline: distill → arXiv → download → ingest → top-k evidence (used by the UI) |
| `POST /api/search`                     | Search arXiv and download PDFs (raw query, no distillation) |
| `GET /api/documents/{document_id}/pdf` | Retrieve a cached PDF          |

### `POST /api/ask` pipeline

Implemented in [pipeline.py](pipeline.py); each stage reuses an existing component:

1. `distill_question` routes the input. A compound, vague, empty or over-long question
   returns `status: "needs_reframe"` with a `reframe_message`, and nothing is searched.
2. `plan_searches` turns the distilled question into 1–3 arXiv queries, each with its own paper count.
3. `search_papers` runs each query. Results are deduplicated by arXiv ID and capped at `max_papers`.
4. `download_paper` caches each PDF, then `ingest_paper` ([documents/ingest.py](documents/ingest.py))
   converts it with `pdf_to_markdown` and stores it with `parse_and_save`. Papers already in
   the store (`external_id = "arxiv:<id>"`) are not converted again.
5. The distilled question is embedded and `search_chunks` returns the `top_k` closest chunks
   from **this search's papers only**, labelled `S1..Sk` and carrying their PDF page numbers.

A failed download or ingest is reported on that paper and does not stop the rest of the batch.

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query":"How does LoRA reduce training memory?","max_papers":3,"top_k":6}'
```

`max_papers` defaults to 5 (1–20) and `top_k` to 6 (1–20). Errors: 502 if distillation (LLM)
or arXiv is unavailable, and 503 if Postgres is unreachable.

### Example Requests

**Health check**

```bash
curl http://127.0.0.1:8000/health
```

**Search arXiv**

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query":"machine learning","max_results":5}'
```

`query` is required. `max_results` defaults to 5 (allowed: 1–20).

**Retrieve PDF**

```bash
curl http://127.0.0.1:8000/api/documents/1706.03762v7/pdf -o paper.pdf
```

Replace the ID with a `document_id` returned by the search endpoint.

Downloaded PDFs are stored in `data/raw/`. Each search result includes a download status: `downloaded`, `cached`, or `failed`.

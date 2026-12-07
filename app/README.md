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

| Endpoint | Description |
| --- | --- |
| `GET /health` | Check backend status |
| `POST /api/ask` | Answer one research question with cited claims |
| `POST /api/search` | Search arXiv and download PDFs |
| `GET /api/documents/{document_id}/pdf` | Retrieve a cached PDF; add `?chunk_id=` to highlight a cited passage |
| `GET /api/documents/{document_id}/pages/{page_num}` | Render one page as PNG; add `?chunk_id=` to highlight a cited passage |

`/api/ask` needs PostgreSQL running and a language model key (`ANTHROPIC_API_KEY` by
default). It returns `502` if the language model or arXiv is unavailable and `503` if
the database is unavailable.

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

**Ask a question**

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How much does GaLore reduce optimizer state memory?"}'
```

The response has a `status` of `answered`, `abstained`, or `needs_reframe`:

```json
{
  "status": "answered",
  "question": "How much does GaLore reduce optimizer state memory?",
  "distilled_question": "How much does GaLore reduce optimizer state memory?",
  "message": null,
  "claims": [
    {"text": "GaLore reduces optimizer state memory by up to 65.5%.", "citations": ["S1"]}
  ],
  "sources": [
    {"source_id": "S1", "chunk_id": 42, "document_id": "2403.03507v2", "title": "GaLore: ...",
     "text": "Our approach reduces memory usage by up to 65.5% in optimizer states ...",
     "similarity": 0.83, "page_num": 1, "highlighted": true}
  ],
  "papers": []
}
```

`sources` lists every retrieved passage in retrieval order (`S1` is the closest), and
each claim cites some of them. `message` holds the abstention statement ("Unable to
find an answer in desired database documents.") or the request to reframe the question.
`highlighted` is false when the passage could not be found in the PDF's text, for
example an equation that was converted badly.

**View a citation**

```bash
# The cited page as an image, with the passage highlighted
curl "http://127.0.0.1:8000/api/documents/2403.03507v2/pages/1?chunk_id=42" -o page.png

# The whole PDF, with the passage highlighted
curl "http://127.0.0.1:8000/api/documents/2403.03507v2/pdf?chunk_id=42" -o cited.pdf
```

**Retrieve PDF**

```bash
curl http://127.0.0.1:8000/api/documents/1706.03762v7/pdf -o paper.pdf
```

Replace the ID with a `document_id` returned by the search endpoint.

Downloaded PDFs are stored in `data/raw/`. Each search result includes a download status: `downloaded`, `cached`, or `failed`.

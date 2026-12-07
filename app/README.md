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
| `GET /api/documents/{document_id}/pdf` | Retrieve a cached PDF; add `?chunk_id=` to highlight a cited passage |
| `GET /api/documents/{document_id}/pages/{page_num}` | Render one page as PNG; add `?chunk_id=` to highlight a cited passage |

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
   Each chunk is also located in its PDF ([documents/highlight.py](documents/highlight.py)):
   `page_num` is the page it was found on and `highlighted` says whether the viewer can
   highlight it there. `chunk_id` identifies it for the viewer endpoints below.
6. `answer_from_evidence` ([answer.py](answer.py)) writes the cited answer with the trained
   checkpoint when `TINKER_ANSWER_CHECKPOINT` is set, and otherwise with the same LLM
   used for routing. Every citation must be one of the `S1..Sk` labels; claims without a
   valid citation are dropped, and an answer with no supported claims becomes an abstention.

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

**View a citation**

Use an evidence item's `document_id`, `page_num`, and `chunk_id`:

```bash
# The cited page as an image, with the passage highlighted
curl "http://127.0.0.1:8000/api/documents/2403.03507v2/pages/1?chunk_id=42" -o page.png

# The whole PDF, with the passage highlighted
curl "http://127.0.0.1:8000/api/documents/2403.03507v2/pdf?chunk_id=42" -o cited.pdf
```

Both return 404 if the chunk does not belong to that document or the page does not exist,
and 503 if Postgres is unreachable.

**Retrieve PDF**

```bash
curl http://127.0.0.1:8000/api/documents/1706.03762v7/pdf -o paper.pdf
```

Replace the ID with a `document_id` returned by the search endpoint.

Downloaded PDFs are stored in `data/raw/`. Each search result includes a download status: `downloaded`, `cached`, or `failed`.
## Serve answers from a Tinker checkpoint

In the backend's `.env`, set `TINKER_API_KEY` to a key with access to the checkpoint and set `TINKER_ANSWER_CHECKPOINT` to the `tinker://.../sampler_weights/...` identifier. The completed QASPER run saved this sampler:

```dotenv
TINKER_ANSWER_CHECKPOINT=tinker://25533995-0bbd-55c5-85ea-24af12df6e1a:train:0/sampler_weights/final
```

Start the backend from the repository root with the Tinker dependency enabled:

```powershell
uv run --extra post-training --with uvicorn uvicorn app.api:app --reload
```

`POST /api/ask` retrieves evidence and sends it to the checkpoint for one answer. The response includes cited claims using the same `S1`, `S2`, etc. labels as the evidence, or an abstention. Streamlit displays the result above the evidence. Leave `TINKER_ANSWER_CHECKPOINT` empty to have the routing LLM (`QQQ_LLM_MODEL`) write the cited answer instead. The existing question-routing, search, and vector-store configuration is still required. Serving uses live evidence and the backend's key. Benchmark inputs, Qwen grading, and local training runs are only used by the offline evaluation workflow.

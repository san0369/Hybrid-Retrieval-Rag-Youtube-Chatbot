# Multi-Video Knowledge Assistant

A portfolio-ready Retrieval-Augmented Generation (RAG) application that lets you index YouTube transcripts and ask questions across one or more videos. Answers include source excerpts and links that jump to the relevant video timestamps.

## Features

- YouTube transcript ingestion with language selection.
- Timestamp-aware chunks and source metadata.
- Qdrant vector database with native hybrid search: dense + sparse (BM25) vectors fused with RRF inside the database, so any number of API workers can share one index.
- Hybrid retrieval: dense vector similarity + BM25 keyword retrieval.
- Optional cross-encoder reranking.
- Grounded answer generation with `[S1]`, `[S2]` source labels.
- FastAPI backend with interactive `/docs`.
- Streamlit chat UI.
- Chunk-level retrieval evaluation (Hit@k, Recall@k, MRR, nDCG, latency) with an ablation harness over retrieval configs, chunk sizes, overlaps and embedding models.
- Docker Compose deployment.

## Architecture

`YouTube captions -> timestamp-aware chunks -> Qdrant (dense + sparse vectors) -> server-side hybrid search (RRF) -> cross-encoder reranker -> Gemini -> cited answer`

`Streamlit UI -> FastAPI -> RAG service`

## Requirements

- Python 3.11 recommended.
- A Google AI Studio API key for Gemini generation: https://aistudio.google.com/apikey
- Internet access for transcript retrieval, model downloads, and API calls.
- YouTube videos must have an accessible transcript in the selected language.

The embedding and reranker models run locally. On a machine with 8 GB RAM, the first model download and reranker initialization may be slow. To reduce resource usage, set `ENABLE_RERANKER=false` in `.env`.

## Run locally on Windows (PowerShell)

1. Extract this project and open its folder in VS Code.
2. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements-dev.txt   # app + pytest
   ```

4. Create your `.env` file:

   ```powershell
   Copy-Item .env.example .env
   ```

   Open `.env` and replace `GOOGLE_API_KEY=replace_me` with your actual key. Never commit `.env` or share your key.

5. Start Qdrant (needs Docker; data persists in the container volume):

   ```powershell
   docker run -d -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
   ```

   No Docker? Set `QDRANT_URL=` (empty) in `.env` to use embedded local storage instead.

   Moving from an older Chroma-based version? Your cached transcripts are enough to rebuild the index: `python -m app.reindex`.

6. Start the API in terminal 1:

   ```powershell
   uvicorn app.api:app --reload
   ```

7. Start the UI in terminal 2:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   streamlit run app/ui.py
   ```

8. Open:
   - Streamlit UI: http://localhost:8501
   - API docs: http://localhost:8000/docs
   - Health check: http://localhost:8000/health

## First use

1. Open the Streamlit UI.
2. Paste a YouTube URL whose captions are available.
3. Select the transcript language (default `en`) and click **Index video**.
4. Repeat for more videos.
5. Ask a question in the chat box. Leave the video filter empty to search across all indexed videos.

## API examples

### Index a video

```bash
curl -X POST http://localhost:8000/ingest ^
  -H "Content-Type: application/json" ^
  -d "{\"url\":\"https://www.youtube.com/watch?v=VIDEO_ID\",\"language\":\"en\"}"
```

### Ask a question

```bash
curl -X POST http://localhost:8000/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"Summarize the main argument\",\"top_k\":5}"
```

### List indexed videos

```bash
curl http://localhost:8000/videos
```

## Evaluation

**Results** ([full tables](evaluation/RESULTS.md)), on 13 videos and 91 questions labelled with answer timestamps:

| Config | MRR@5 | nDCG@5 | p50 latency |
|---|---:|---:|---:|
| Dense only | 0.716 | 0.697 | 12 ms |
| Hybrid (dense + BM25, RRF) | 0.858 | 0.796 | 13 ms |
| **Hybrid + cross-encoder reranker** | **0.937** | **0.857** | 449 ms |
| + LLM query expansion | 0.942 | 0.862 | 1458 ms |

Hybrid retrieval plus reranking raises MRR@5 by 31% over dense-only retrieval. Query expansion adds about 1 s per query for almost no gain.

Retrieval is evaluated at the **chunk level**. Each question is labelled with the timestamp span that answers it, and a retrieved chunk counts as relevant when it comes from that video and overlaps the span. Because the labels are timestamps rather than chunk IDs, one question set works for every chunk size and overlap setting.

Metrics: Hit@k, Recall@k, MRR@k, nDCG@k, plus p50/p95 retrieval latency.

### 1. Build a question set

Draft questions with the LLM from random chunks of your indexed videos. Each question gets an answer and an evidence quote, and its label is narrowed to the caption lines that contain the quote:

```powershell
python -m app.evaluation generate --per-video 5 --out evaluation/questions.generated.json
```

**Review the file by hand.** Delete vague or wrong questions, fix the spans, and set `"reviewed": true`. Then save it as `evaluation/questions.json`. The schema is in `evaluation/questions.example.json`. The older `relevant_video_ids` format still works, but it only measures video-level relevance.

Use 20+ videos, including unrelated ones as distractors, and 100+ questions. With only a few videos almost every config scores close to 1.0 and the comparison tells you nothing.

### 2. Run ablations

```powershell
python -m app.evaluation run evaluation/questions.json --k 5 `
  --chunk-sizes 500,1000,1500 --overlaps 0,0.15,0.3 `
  --embedding-models sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5
```

For each (embedding model, chunk size, overlap) setting, the harness builds a temporary in-memory index from cached transcripts in `data/transcripts/`. Your real index is never modified. It then scores these retrieval configs:

| Config | What it does |
|---|---|
| `dense` | embedding similarity only |
| `bm25` | keyword search only |
| `hybrid` | dense + BM25 fused with Reciprocal Rank Fusion |
| `dense+rerank` | dense, then cross-encoder rerank (opt-in via `--configs`) |
| `hybrid+rerank` | hybrid, then cross-encoder rerank |
| `hybrid+rerank+expand` | adds 2 LLM rephrasings of the question before fusion |

Query rephrasings are generated once per question and cached in `evaluation/results/expansions_cache.json`, so every config sees identical queries and reruns cost no API calls. A Markdown table and per-question JSON details are written to `evaluation/results/`.

This harness measures retrieval only. It does not judge whether the generated answers are correct or faithful.

## Docker

1. Create `.env` as described above.
2. Build and start:

   ```bash
   docker compose up --build
   ```

3. Open http://localhost:8501 and http://localhost:8000/docs.

The first build can take several minutes because of Python dependencies and model downloads. Data persists in `./data`.

## Important limitations

- Transcript access depends on YouTube caption availability, language, and rate limits.
- This starter does not download video/audio; it uses transcript text only.
- The reranker is optional and may require extra RAM. If it fails to initialize, the retrieval code falls back to the hybrid candidate scores.
- Conversation messages are displayed in the Streamlit session, but this starter does not implement durable per-user conversation memory. The `session_id` is a request/session identifier, not a database-backed conversation store.
- CORS is permissive for local development. Restrict allowed origins and add authentication before public deployment.
- Vectors live in Qdrant (server mode via Docker Compose). Setting `QDRANT_URL=` (empty) falls back to embedded single-process storage, which is for quick local dev only and cannot be shared by several API workers.
- Treat retrieved transcript content as untrusted input. Do not let retrieved text execute tools or override system instructions.

## Suggested next improvements

- Add per-user authentication and document isolation.
- Add a background task queue for ingestion.
- Store sessions and chat history in SQLite/PostgreSQL.
- Add streaming answers and ingestion progress.
- Evaluate answer correctness, faithfulness and citation accuracy (retrieval is already covered by `app.evaluation`).
- Add OCR/document ingestion if you want to support slides and PDFs alongside transcripts.

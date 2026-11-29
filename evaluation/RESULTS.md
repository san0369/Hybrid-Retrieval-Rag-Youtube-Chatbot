# Retrieval evaluation results

**Corpus:** 13 YouTube videos on unrelated topics (finance, geopolitics, science, sport, gaming), 253 chunks at the default settings.
**Question set:** 91 questions (101 LLM-generated, 10 removed in review), each labelled with the timestamp span of its answer. See [`questions.json`](questions.json).
**Relevance:** a retrieved chunk is relevant if it comes from the labelled video and overlaps the answer span. All metrics are @5.
**Latency:** CPU retrieval time per query (p50). It does not include answer generation.

Reproduce with `python -m app.evaluation run evaluation/questions.json` and the flags listed under each table.

## 1. Retrieval pipeline (1000-char chunks, 15% overlap, all-MiniLM-L6-v2)

| Config | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | p50 latency |
|---|---:|---:|---:|---:|---:|
| Dense only | 0.912 | 0.811 | 0.716 | 0.697 | 12 ms |
| BM25 only | 0.967 | 0.833 | 0.904 | 0.820 | 1 ms |
| Hybrid (dense + BM25, RRF) | 0.967 | 0.857 | 0.858 | 0.796 | 13 ms |
| Dense + reranker | 0.956 | 0.833 | 0.906 | 0.824 | 288 ms |
| **Hybrid + reranker** | **0.978** | **0.861** | **0.937** | **0.857** | 449 ms |
| Hybrid + reranker + query expansion | 0.978 | 0.866 | 0.942 | 0.862 | 1458 ms |

`--chunk-sizes 1000 --overlaps 0.15 --configs dense,bm25,hybrid,dense+rerank,hybrid+rerank,hybrid+rerank+expand`

## 2. Chunk size (15% overlap, all-MiniLM-L6-v2)

| Chunk chars | Chunks | Config | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | p50 latency |
|---:|---:|---|---:|---:|---:|---:|---:|
| 500 | 498 | Hybrid | 0.956 | 0.783 | 0.858 | 0.737 | 13 ms |
| 500 | 498 | Hybrid + reranker | 0.956 | 0.763 | 0.893 | 0.754 | 242 ms |
| 1000 | 253 | Hybrid | 0.967 | 0.857 | 0.858 | 0.796 | 13 ms |
| 1000 | 253 | Hybrid + reranker | 0.978 | 0.861 | **0.937** | 0.857 | 449 ms |
| 1500 | 171 | Hybrid | 0.967 | 0.907 | 0.868 | 0.842 | 13 ms |
| 1500 | 171 | Hybrid + reranker | 0.978 | 0.929 | 0.897 | **0.874** | 659 ms |

## 3. Chunk overlap (1000-char chunks, all-MiniLM-L6-v2)

| Overlap | Chunks | Config | Hit@5 | Recall@5 | MRR@5 | nDCG@5 |
|---:|---:|---|---:|---:|---:|---:|
| 0% | 221 | Hybrid + reranker | 0.978 | 0.890 | 0.910 | **0.862** |
| 15% | 253 | Hybrid + reranker | 0.978 | 0.861 | **0.937** | 0.857 |
| 30% | 302 | Hybrid + reranker | 0.967 | 0.819 | 0.913 | 0.810 |

## 4. Embedding model (1000-char chunks, 15% overlap)

| Embedding | Config | Hit@5 | Recall@5 | MRR@5 | nDCG@5 | p50 latency |
|---|---|---:|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | Dense only | 0.912 | 0.811 | 0.716 | 0.697 | 11 ms |
| bge-small-en-v1.5 | Dense only | 0.956 | 0.835 | 0.835 | 0.770 | 20 ms |
| all-MiniLM-L6-v2 | Hybrid + reranker | 0.978 | 0.861 | 0.937 | 0.857 | 439 ms |
| bge-small-en-v1.5 | Hybrid + reranker | 0.978 | 0.877 | 0.937 | **0.866** | 438 ms |

## 5. Vector database migration: Chroma + in-process BM25 → Qdrant

The same 91 questions, same chunking (1000 chars, 15% overlap) and same embedding model, run against the original
implementation (embedded Chroma, BM25 rebuilt in Python, fusion in Python) and the Qdrant implementation
(dense + sparse vectors, hybrid search and RRF (k = 60) executed inside Qdrant).

| Config | Store | MRR@5 | nDCG@5 | p50 latency |
|---|---|---:|---:|---:|
| Hybrid | Chroma + Python BM25 | 0.858 | 0.796 | 13 ms |
| Hybrid | Qdrant (in-memory client) | 0.841 | 0.782 | 36 ms |
| Hybrid + reranker (default) | Chroma + Python BM25 | 0.937 | 0.857 | 449 ms |
| Hybrid + reranker (default) | Qdrant (in-memory client) | 0.942 | 0.858 | 530 ms |

Retrieval quality is unchanged for the default pipeline (the reranker absorbs the small difference in first-stage ranking;
Qdrant's BM25 weights use server-side IDF without the exact smoothing of `rank_bm25`). Hybrid without the reranker
is about 0.014 nDCG lower, which is inside this test set's noise level. Latency rises slightly
because retrieval is now a database call instead of an in-process lookup.

What changed operationally: the API now runs with several workers sharing one Qdrant index (verified with
`uvicorn --workers 2` and parallel `/ask` requests), ingesting a video is no longer followed by an
O(N) rebuild of an in-memory BM25 index, and the index survives API restarts and redeploys independently of the application.

`python -m app.reindex` rebuilds the index from the cached transcripts.

## Findings

1. **Hybrid retrieval plus a cross-encoder reranker is the best pipeline.** Compared with dense-only retrieval it raises MRR@5 from 0.716 to 0.937 (+31%) and nDCG@5 from 0.697 to 0.857 (+23%), at a cost of about 440 ms of CPU time per query.
2. **Query expansion is not worth what it costs.** It adds about 1 s of latency and one extra LLM call per question for +0.005 nDCG@5. It should be turned off by default.
3. **The embedding model matters on its own, but much less inside the full pipeline.** Switching from MiniLM to bge-small raises dense-only MRR@5 from 0.716 to 0.835. Inside hybrid + reranker the gain shrinks to +0.009 nDCG@5, because BM25 and the reranker make up for a weaker embedder.
4. **1000-char chunks with 0–15% overlap are a good default.** 1500-char chunks score higher on nDCG and recall, but they put the correct chunk first less often (MRR@5 0.897 vs 0.937) and send about 50% more text to the LLM. 30% overlap is worse on every metric because near-duplicate chunks crowd the top 5.

## Caveats

- **The questions favour BM25.** They were generated by an LLM from the chunk text, so they reuse the transcript's words. That probably explains why BM25 alone beats dense-only retrieval here. Real users paraphrase more, which would favour dense retrieval and the reranker. Hand-written questions would be a fairer test.
- **Larger chunks get an easier test.** A bigger chunk covers more seconds, so it overlaps an answer span more easily. That inflates hit rate and recall for 1500-char chunks.
- **The corpus is small.** With 13 videos, a single question moves a metric by about 0.011. Differences smaller than about 0.02 are noise.
- **Only retrieval is measured.** Whether the generated answers are correct and faithful to the sources is not evaluated here.

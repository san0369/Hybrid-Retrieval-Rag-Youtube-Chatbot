"""Retrieval evaluation and ablation harness.

Two subcommands:

  # 1. Draft a labelled question set from your videos (LLM-generated, then review by hand)
  python -m app.evaluation generate --per-video 5 --out evaluation/questions.generated.json

  # 2. Run ablations over retrieval configs, chunk sizes, overlaps and embedding models
  python -m app.evaluation run evaluation/questions.json --k 5 \
      --chunk-sizes 500,1000,1500 --overlaps 0,0.15,0.3 \
      --embedding-models sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5

Relevance is judged at the *chunk* level: a retrieved chunk counts as relevant
when it comes from the labelled video and its time range overlaps the labelled
answer span. Because labels are timestamps (not chunk IDs), the same question
set stays valid when you change chunk size or overlap.

Every index setting is built in a throwaway in-memory Qdrant collection from
cached transcripts (data/transcripts/), so your real index is never modified.

This measures retrieval only, not whether the generated answers are faithful.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Optional

from app.config import CHUNK_CHARS, CHUNK_OVERLAP, EMBEDDING_MODEL, TRANSCRIPT_DIR
from app.rag import RAGService, _extract_text, _tokenize, build_chunks
from app.youtube import load_or_fetch_transcript

# name -> retrieve() flags. "expand" uses cached LLM rephrasings (see _load_expansions).
RETRIEVAL_CONFIGS: dict[str, dict] = {
    "dense":                dict(use_dense=True,  use_bm25=False, use_reranker=False, expand=False),
    "bm25":                 dict(use_dense=False, use_bm25=True,  use_reranker=False, expand=False),
    "hybrid":               dict(use_dense=True,  use_bm25=True,  use_reranker=False, expand=False),
    "dense+rerank":         dict(use_dense=True,  use_bm25=False, use_reranker=True,  expand=False),
    "hybrid+rerank":        dict(use_dense=True,  use_bm25=True,  use_reranker=True,  expand=False),
    "hybrid+rerank+expand": dict(use_dense=True,  use_bm25=True,  use_reranker=True,  expand=True),
}
DEFAULT_CONFIGS = ["dense", "bm25", "hybrid", "hybrid+rerank", "hybrid+rerank+expand"]


# ---------------------------------------------------------------------------
# Question set
# ---------------------------------------------------------------------------

@dataclass
class Span:
    video_id: str
    start: float
    end: float


@dataclass
class Case:
    question: str
    relevant: list[Span]
    video_ids: Optional[list[str]] = None  # optional search filter
    meta: dict = field(default_factory=dict)


def load_cases(path: Path) -> list[Case]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for item in raw:
        if "relevant" in item:
            spans = [Span(r["video_id"], float(r["start"]), float(r["end"])) for r in item["relevant"]]
        elif "relevant_video_ids" in item:  # legacy, video-level labels
            spans = [Span(v, 0.0, math.inf) for v in item["relevant_video_ids"]]
        else:
            raise ValueError(f"Case has no 'relevant' labels: {item.get('question')!r}")
        cases.append(Case(item["question"], spans, item.get("video_ids"),
                          {k: v for k, v in item.items() if k not in {"question", "relevant", "video_ids"}}))
    return cases


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def is_relevant(meta: dict, spans: list[Span]) -> bool:
    start = float(meta.get("start_seconds", 0))
    end = float(meta.get("end_seconds", start))
    return any(meta.get("video_id") == s.video_id and start < s.end and end > s.start for s in spans)


def score_ranking(flags: list[bool], n_relevant: int, k: int) -> dict[str, float]:
    """Binary-relevance metrics for one ranked list.

    hit    : 1 if any relevant chunk is in the top k
    recall : relevant chunks retrieved in top k / relevant chunks in the index
    mrr    : 1 / rank of the first relevant chunk (0 if none in top k)
    ndcg   : DCG@k / ideal DCG@k
    """
    flags = flags[:k]
    first = next((i for i, f in enumerate(flags, 1) if f), None)
    dcg = sum(1 / math.log2(i + 1) for i, f in enumerate(flags, 1) if f)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(n_relevant, k) + 1))
    return {
        "hit": float(first is not None),
        "recall": sum(flags) / n_relevant if n_relevant else 0.0,
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))
    return s[idx]


# ---------------------------------------------------------------------------
# Corpus helpers
# ---------------------------------------------------------------------------

def _corpus_video_ids(explicit: Optional[list[str]], cases: list[Case] = ()) -> list[str]:
    ids: list[str] = list(explicit or [])
    for c in cases:
        ids += [s.video_id for s in c.relevant]
    if not explicit:
        # Include every cached transcript so other videos act as distractors. This reads the
        # transcript cache, so evaluation needs no running vector database.
        ids += sorted(f.stem for f in TRANSCRIPT_DIR.glob("*.json"))
    return list(dict.fromkeys(ids))


def _load_transcripts(video_ids: list[str], language: str) -> dict[str, dict]:
    out = {}
    for vid in video_ids:
        try:
            out[vid] = load_or_fetch_transcript(vid, language=language)
        except Exception as exc:
            print(f"  ! skipping {vid}: could not load transcript ({exc})", file=sys.stderr)
    return out


def _build_index(transcripts: dict[str, dict], embedding_model: str, chunk_chars: int, overlap: float) -> RAGService:
    svc = RAGService(
        collection_name=f"eval_{uuid.uuid4().hex[:12]}",
        in_memory=True,
        embedding_model=embedding_model,
        chunk_chars=chunk_chars,
        chunk_overlap=overlap,
    )
    for vid, rec in transcripts.items():
        svc.index_transcript(vid, rec.get("title", vid), rec["snippets"])
    return svc


# ---------------------------------------------------------------------------
# Query-expansion cache (one LLM call per question, shared by every config)
# ---------------------------------------------------------------------------

def _load_expansions(cases: list[Case], svc: RAGService, cache_path: Path, sleep: float) -> dict[str, dict]:
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    missing = [c.question for c in cases if c.question not in cache]
    if missing:
        print(f"Generating query expansions for {len(missing)} questions (cached in {cache_path})...")
    for q in missing:
        t0 = time.perf_counter()
        try:
            exp = svc._expand_query(q)
        except Exception as exc:
            print(f"  ! expansion failed for {q[:60]!r}: {exc}", file=sys.stderr)
            continue
        cache[q] = {"expansions": exp, "latency_ms": (time.perf_counter() - t0) * 1000}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
        if sleep:
            time.sleep(sleep)
    return cache


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    cases = load_cases(Path(args.questions))
    if not cases:
        print("No evaluation cases found.")
        return
    configs = args.configs.split(",")
    unknown = [c for c in configs if c not in RETRIEVAL_CONFIGS]
    if unknown:
        raise SystemExit(f"Unknown config(s) {unknown}. Choose from: {', '.join(RETRIEVAL_CONFIGS)}")

    video_ids = _corpus_video_ids(args.videos.split(",") if args.videos else None, cases)
    transcripts = _load_transcripts(video_ids, args.language)
    print(f"Corpus: {len(transcripts)} videos, {len(cases)} questions, k={args.k}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    expansions: dict[str, dict] = {}

    rows, details = [], []
    grid = list(product(args.embedding_models.split(","),
                        [int(x) for x in args.chunk_sizes.split(",")],
                        [float(x) for x in args.overlaps.split(",")]))
    for emb, size, overlap in grid:
        print(f"\n== embedding={emb}  chunk_chars={size}  overlap={overlap}")
        svc = _build_index(transcripts, emb, size, overlap)
        chunks = svc.all_chunks
        mean_chunk = statistics.mean(len(d.page_content) for d in chunks) if chunks else 0
        print(f"   indexed {len(chunks)} chunks (mean {mean_chunk:.0f} chars)")

        if any(RETRIEVAL_CONFIGS[c]["expand"] for c in configs) and not expansions:
            expansions = _load_expansions(cases, svc, out_dir / "expansions_cache.json", args.sleep)

        # Number of relevant chunks per question depends on the chunking, so compute it per index.
        n_rel = [sum(is_relevant(d.metadata, c.relevant) for d in chunks) for c in cases]
        skipped = sum(1 for n in n_rel if n == 0)
        if skipped:
            print(f"   ! {skipped} question(s) have no relevant chunk in this index and are excluded")

        # Warm up models so the first query doesn't inflate latency numbers.
        svc.retrieve(cases[0].question, top_k=args.k, use_reranker=True, expand_query=False)

        for cfg_name in configs:
            cfg = RETRIEVAL_CONFIGS[cfg_name]
            per_q, latencies = [], []
            for case, n in zip(cases, n_rel):
                if n == 0:
                    continue
                exp = None
                extra_ms = 0.0
                if cfg["expand"]:
                    cached = expansions.get(case.question)
                    exp = cached["expansions"] if cached else []
                    extra_ms = cached["latency_ms"] if cached else 0.0
                t0 = time.perf_counter()
                results = svc.retrieve(
                    case.question, case.video_ids, args.k,
                    use_dense=cfg["use_dense"], use_bm25=cfg["use_bm25"],
                    use_reranker=cfg["use_reranker"], expand_query=False, expansions=exp,
                )
                latencies.append((time.perf_counter() - t0) * 1000 + extra_ms)
                flags = [is_relevant(d.metadata, case.relevant) for d, _ in results]
                m = score_ranking(flags, n, args.k)
                per_q.append(m)
                details.append({
                    "embedding_model": emb, "chunk_chars": size, "overlap": overlap, "config": cfg_name,
                    "question": case.question, **m, "n_relevant": n,
                    "retrieved": [
                        {"video_id": d.metadata.get("video_id"), "start": d.metadata.get("start_seconds"),
                         "end": d.metadata.get("end_seconds"), "relevant": f, "score": s}
                        for (d, s), f in zip(results, flags)
                    ],
                })
            if not per_q:
                continue
            row = {
                "embedding_model": emb, "chunk_chars": size, "overlap": overlap, "config": cfg_name,
                "n": len(per_q), "chunks": len(chunks), "mean_chunk_chars": round(mean_chunk),
                **{key: statistics.mean(m[key] for m in per_q) for key in ("hit", "recall", "mrr", "ndcg")},
                "p50_ms": _percentile(latencies, 0.5), "p95_ms": _percentile(latencies, 0.95),
            }
            rows.append(row)
            print(f"   {cfg_name:<22} hit={row['hit']:.3f} recall={row['recall']:.3f} "
                  f"mrr={row['mrr']:.3f} ndcg={row['ndcg']:.3f} p50={row['p50_ms']:.0f}ms")

        svc.drop_collection()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = _markdown_report(rows, args.k, len(transcripts), len(cases), "expand" in args.configs)
    (out_dir / f"results-{stamp}.md").write_text(report, encoding="utf-8")
    (out_dir / f"results-{stamp}.json").write_text(
        json.dumps({"args": vars(args), "summary": rows, "per_question": details}, indent=2, default=str),
        encoding="utf-8",
    )
    print("\n" + report)
    print(f"Saved {out_dir / f'results-{stamp}.md'} and .json")


def _markdown_report(rows: list[dict], k: int, n_videos: int, n_cases: int, has_expand: bool) -> str:
    lines = [
        f"# Retrieval ablation ({datetime.now():%Y-%m-%d %H:%M})",
        "",
        f"{n_videos} videos, {n_cases} questions, k = {k}. Chunk-level relevance (timestamp-span overlap).",
        "",
        f"| Embedding | Chunk chars | Overlap | Config | Hit@{k} | Recall@{k} | MRR@{k} | nDCG@{k} | p50 ms | p95 ms |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    best = max((r["ndcg"] for r in rows), default=None)
    for r in rows:
        name = r["embedding_model"].split("/")[-1]
        cells = [f"{r[m]:.3f}" for m in ("hit", "recall", "mrr", "ndcg")]
        if r["ndcg"] == best:
            cells[3] = f"**{cells[3]}**"
        lines.append(
            f"| {name} | {r['chunk_chars']} | {r['overlap']:g} | {r['config']} | "
            + " | ".join(cells) + f" | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} |"
        )
    lines += [
        "",
        "Notes:",
        "- Larger chunks cover more time, so they hit a timestamp span more easily. Compare chunk sizes "
        "using nDCG/MRR together with how much context you send to the LLM, not hit rate alone.",
        "- Latency is CPU retrieval time per query on this machine.",
    ]
    if has_expand:
        lines.append("- `+expand` latency includes the one-off LLM rephrasing call measured when it was cached.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------

_GEN_PROMPT = """You are building a test set for a search system over YouTube video transcripts.

Read the transcript excerpt below and write ONE question that:
- can be answered from this excerpt alone,
- is specific (a fact, definition, reason, step or number stated here, not a vague summary),
- is phrased the way a viewer would ask it without having seen the excerpt (do not copy long phrases),
- makes sense on its own without saying "in this excerpt".

Return only JSON: {{"question": "...", "answer": "...", "evidence": "<the exact sentence(s) from the excerpt that answer it>"}}
If the excerpt has no substantive content (intro, sponsor read, filler), return {{"skip": true}}.

Video title: {title}
Excerpt:
{text}"""


def _locate_span(snippets: list[dict], evidence: str, chunk_start: float, chunk_end: float) -> tuple[float, float]:
    """Narrow the label to the caption snippets that contain the evidence quote."""
    ev = set(_tokenize(evidence))
    inside = [s for s in snippets if s["start"] >= chunk_start and s["end"] <= chunk_end + 1e-6]
    hits = []
    for s in inside:
        toks = set(_tokenize(s["text"]))
        if toks and len(toks & ev) / len(toks) >= 0.5:
            hits.append(s)
    if not hits:
        return chunk_start, chunk_end
    return min(s["start"] for s in hits), max(s["end"] for s in hits)


def _parse_json(text: str) -> Optional[dict]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def generate(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    video_ids = _corpus_video_ids(args.videos.split(",") if args.videos else None)
    if not video_ids:
        raise SystemExit("No videos found. Index some videos first or pass --videos ID1,ID2.")
    transcripts = _load_transcripts(video_ids, args.language)
    llm = RAGService(collection_name=f"gen_{uuid.uuid4().hex[:8]}", in_memory=True)._get_llm()

    out_path = Path(args.out)
    cases: list[dict] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else []
    print(f"Generating up to {args.per_video} questions for each of {len(transcripts)} videos -> {out_path}")

    for vid, rec in transcripts.items():
        chunks = [c for c in build_chunks(rec["snippets"], vid, rec.get("title", vid), "", CHUNK_CHARS, CHUNK_OVERLAP)
                  if len(c.page_content) >= 300]
        rng.shuffle(chunks)
        made = 0
        for chunk in chunks:
            if made >= args.per_video:
                break
            m = chunk.metadata
            try:
                raw = _extract_text(llm.invoke(_GEN_PROMPT.format(title=m["title"], text=chunk.page_content)).content)
            except Exception as exc:
                print(f"  ! LLM call failed: {exc}", file=sys.stderr)
                time.sleep(max(args.sleep, 5))
                continue
            if args.sleep:
                time.sleep(args.sleep)
            data = _parse_json(raw)
            if not data or data.get("skip") or not data.get("question"):
                continue
            start, end = _locate_span(rec["snippets"], data.get("evidence", ""), m["start_seconds"], m["end_seconds"])
            cases.append({
                "question": data["question"].strip(),
                "answer": data.get("answer", "").strip(),
                "relevant": [{"video_id": vid, "start": round(start, 2), "end": round(end, 2)}],
                "evidence": data.get("evidence", "").strip(),
                "reviewed": False,
            })
            made += 1
        print(f"  {vid}: {made} questions")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nWrote {len(cases)} cases. Review them (fix or delete bad ones, set \"reviewed\": true) "
          "before reporting numbers.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Backwards compatible: `python -m app.evaluation questions.json`
    if argv and argv[0] not in {"run", "generate", "-h", "--help"}:
        argv = ["run", *argv]

    parser = argparse.ArgumentParser(prog="python -m app.evaluation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run retrieval ablations")
    p_run.add_argument("questions")
    p_run.add_argument("--k", type=int, default=5)
    p_run.add_argument("--configs", default=",".join(DEFAULT_CONFIGS),
                       help=f"comma-separated, from: {', '.join(RETRIEVAL_CONFIGS)}")
    p_run.add_argument("--chunk-sizes", default=str(CHUNK_CHARS))
    p_run.add_argument("--overlaps", default=str(CHUNK_OVERLAP))
    p_run.add_argument("--embedding-models", default=EMBEDDING_MODEL)
    p_run.add_argument("--videos", help="comma-separated corpus video IDs (default: question videos + every cached transcript)")
    p_run.add_argument("--language", default="en")
    p_run.add_argument("--out-dir", default="evaluation/results")
    p_run.add_argument("--sleep", type=float, default=0.0, help="seconds between LLM calls (rate limits)")
    p_run.set_defaults(func=run)

    p_gen = sub.add_parser("generate", help="draft a labelled question set with the LLM")
    p_gen.add_argument("--videos", help="comma-separated video IDs (default: every cached transcript)")
    p_gen.add_argument("--per-video", type=int, default=5)
    p_gen.add_argument("--out", default="evaluation/questions.generated.json")
    p_gen.add_argument("--language", default="en")
    p_gen.add_argument("--seed", type=int, default=0)
    p_gen.add_argument("--sleep", type=float, default=4.0, help="seconds between LLM calls (free-tier rate limits)")
    p_gen.set_defaults(func=generate)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

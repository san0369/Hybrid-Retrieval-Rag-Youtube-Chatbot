import math

import pytest
from langchain_core.documents import Document

from app.evaluation import Span, _locate_span, is_relevant, score_ranking
from app.rag import build_chunks, rrf_fuse


def _snippets(n, text_len=100, dur=5.0):
    return [{"text": "x" * text_len, "start": i * dur, "end": (i + 1) * dur} for i in range(n)]


def _doc(vid, start, end):
    return Document(page_content=f"{vid}-{start}", metadata={"video_id": vid, "start_seconds": start, "end_seconds": end})


# ----------------------------------------------------------------- chunking

def test_chunks_respect_size_and_keep_timestamps():
    chunks = build_chunks(_snippets(30), "v", "t", "u", chunk_chars=500, overlap=0.0)
    assert all(len(c.page_content) <= 500 for c in chunks)
    assert chunks[0].metadata["start_seconds"] == 0.0
    assert chunks[-1].metadata["end_seconds"] == 150.0
    # No overlap: chunks tile the timeline exactly
    for a, b in zip(chunks, chunks[1:]):
        assert a.metadata["end_seconds"] == b.metadata["start_seconds"]


def test_overlap_carries_snippets_forward():
    chunks = build_chunks(_snippets(30), "v", "t", "u", chunk_chars=500, overlap=0.4)
    for a, b in zip(chunks, chunks[1:]):
        assert b.metadata["start_seconds"] < a.metadata["end_seconds"]


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        build_chunks(_snippets(3), "v", "t", "u", overlap=1.0)


def test_empty_snippets():
    assert build_chunks([], "v", "t", "u") == []


# ---------------------------------------------------------------------- RRF

def test_rrf_rewards_agreement_across_lists():
    a, b, c = _doc("v", 0, 1), _doc("v", 1, 2), _doc("v", 2, 3)
    fused = rrf_fuse([[a, b, c], [b, c, a]])
    assert fused[0][0] is b or fused[0][0].metadata == b.metadata
    assert math.isclose(fused[0][1], 1 / 62 + 1 / 61)


def test_rrf_dedupes_by_chunk_identity():
    a1, a2 = _doc("v", 0, 1), _doc("v", 0, 1)
    assert len(rrf_fuse([[a1], [a2]])) == 1


# ------------------------------------------------------------------ metrics

def test_relevance_uses_span_overlap():
    spans = [Span("v", 10, 20)]
    assert is_relevant({"video_id": "v", "start_seconds": 15, "end_seconds": 30}, spans)
    assert not is_relevant({"video_id": "v", "start_seconds": 20, "end_seconds": 30}, spans)  # touching only
    assert not is_relevant({"video_id": "w", "start_seconds": 15, "end_seconds": 30}, spans)


def test_score_ranking():
    m = score_ranking([False, True, False, True], n_relevant=2, k=4)
    assert m["hit"] == 1.0
    assert m["recall"] == 1.0
    assert m["mrr"] == 0.5
    ideal = 1 + 1 / math.log2(3)
    assert math.isclose(m["ndcg"], (1 / math.log2(3) + 1 / math.log2(5)) / ideal)


def test_score_ranking_miss_and_cutoff():
    m = score_ranking([False, False, True], n_relevant=1, k=2)
    assert m == {"hit": 0.0, "recall": 0.0, "mrr": 0.0, "ndcg": 0.0}


def test_locate_span_narrows_to_evidence():
    snippets = [
        {"text": "welcome back to the channel", "start": 0, "end": 5},
        {"text": "the learning rate should be three e minus four", "start": 5, "end": 10},
        {"text": "now let's look at the code", "start": 10, "end": 15},
    ]
    assert _locate_span(snippets, "The learning rate should be three e minus four.", 0, 15) == (5, 10)
    assert _locate_span(snippets, "something unrelated", 0, 15) == (0, 15)

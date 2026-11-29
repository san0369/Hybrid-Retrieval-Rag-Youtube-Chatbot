import math

import pytest

from app.evaluation import Span, _locate_span, is_relevant, score_ranking
from app.rag import RAGService, build_chunks, chunk_point_id, sparse_query, sparse_vector


def _snippets(n, text_len=100, dur=5.0):
    return [{"text": "x" * text_len, "start": i * dur, "end": (i + 1) * dur} for i in range(n)]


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


# ------------------------------------------------------------ sparse vectors

def test_sparse_vector_term_weights_saturate_and_normalise_length():
    short = sparse_vector("apple apple banana")
    long = sparse_vector("apple apple banana " + "filler " * 300)
    assert len(short.indices) == len(short.values) == 2
    # Same term counts, but the long chunk is penalised by length normalisation.
    apple = sparse_query("apple").indices[0]
    weight = lambda sv: dict(zip(sv.indices, sv.values))[apple]
    assert weight(long) < weight(short)
    # Term-frequency saturation: 2 occurrences weigh less than 2x one occurrence.
    one, two = sparse_vector("apple").values[0], sparse_vector("apple apple").values[0]
    assert one < two < 2 * one


def test_sparse_query_dedupes_terms_and_is_stable():
    q = sparse_query("Apple apple BANANA")
    assert len(q.indices) == 2 and q.values == [1.0, 1.0]
    assert sparse_query("apple").indices[0] in sparse_vector("an apple a day").indices


def test_point_ids_are_deterministic():
    assert chunk_point_id("v", 3) == chunk_point_id("v", 3)
    assert chunk_point_id("v", 3) != chunk_point_id("v", 4)
    assert chunk_point_id("v", 3) != chunk_point_id("w", 3)


# ------------------------------------------------- Qdrant (in-memory) integration

@pytest.fixture(scope="module")
def svc():
    s = RAGService(collection_name="test_idx", in_memory=True, chunk_chars=200, chunk_overlap=0.0)
    topics = {
        "vid_space": "The Voyager probe left the solar system carrying a golden record of earth sounds.",
        "vid_cook": "Whisk the eggs with sugar then fold in flour to make a light sponge cake batter.",
        "vid_bank": "A bank run happens when depositors panic and withdraw their savings all at once.",
    }
    for vid, sentence in topics.items():
        snippets = [{"text": sentence, "start": float(i * 5), "end": float(i * 5 + 5)} for i in range(1)]
        s.index_transcript(vid, vid, snippets)
    yield s
    s.drop_collection()


def test_index_lists_and_deletes_videos(svc):
    assert {v["video_id"] for v in svc.list_videos()} == {"vid_space", "vid_cook", "vid_bank"}
    assert svc.index_transcript("vid_cook", "vid_cook", [{"text": "Whisk the eggs.", "start": 0.0, "end": 5.0}]) == 1
    assert sum(d.metadata["video_id"] == "vid_cook" for d in svc.all_chunks) == 1  # re-index replaced, not duplicated
    assert svc.delete_video("nope")["deleted_chunks"] == 0


@pytest.mark.parametrize("flags", [
    dict(use_dense=True, use_bm25=False),
    dict(use_dense=False, use_bm25=True),
    dict(use_dense=True, use_bm25=True),
])
def test_retrieval_finds_the_right_video(svc, flags):
    top = svc.retrieve("depositors panic and withdraw savings", top_k=1, use_reranker=False, expand_query=False, **flags)
    assert top[0][0].metadata["video_id"] == "vid_bank"
    assert top[0][0].metadata["end_seconds"] == 5.0


def test_video_filter_is_applied(svc):
    res = svc.retrieve("depositors panic", ["vid_space"], top_k=5, use_reranker=False, expand_query=False)
    assert res and all(d.metadata["video_id"] == "vid_space" for d, _ in res)


def test_expansions_are_fused_in_one_query(svc):
    res = svc.retrieve("farewell", top_k=3, use_reranker=False, expansions=["depositors panic withdraw savings"])
    assert res[0][0].metadata["video_id"] == "vid_bank"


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

import os
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.rag import get_rag_service
from app.youtube import extract_playlist_video_ids
from app.schemas import (
    IngestRequest,
    IngestResponse,
    AskRequest,
    AskResponse,
    DeleteVideoResponse,
    PlaylistIngestRequest,
    PlaylistIngestResponse,
    PlaylistItemResult,
)

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Multi-Video Knowledge Assistant API",
    description="Timestamp-aware RAG over YouTube transcripts with hybrid retrieval and reranking.",
    version="1.0.0",
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this list before public deployment.
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    chroma_status = "ok"
    video_count = 0
    try:
        videos = get_rag_service().list_videos()
        video_count = len(videos)
    except Exception as exc:
        chroma_status = f"error: {exc}"

    api_key_set = bool(os.getenv("GOOGLE_API_KEY", "").strip())
    status = "ok" if chroma_status == "ok" and api_key_set else "degraded"

    return {
        "status": status,
        "chroma": chroma_status,
        "api_key_set": api_key_set,
        "video_count": video_count,
    }

@app.get("/videos")
def list_videos():
    try:
        return {"videos": get_rag_service().list_videos()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.delete("/videos/{video_id}", response_model=DeleteVideoResponse)
def delete_video(video_id: str):
    try:
        result = get_rag_service().delete_video(video_id)
        return {**result, "message": f"Video '{video_id}' deleted successfully."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to delete video: {exc}")

@app.post("/ingest", response_model=IngestResponse)
@limiter.limit("15/minute")
def ingest(request: Request, body: IngestRequest):
    try:
        result = get_rag_service().ingest_youtube(
            str(body.url), language=body.language, force=body.force
        )
        already_indexed = result.get("already_indexed", False)
        message = (
            "Video already indexed. Use force=True to re-index."
            if already_indexed
            else "Transcript indexed successfully."
        )
        return {**result, "message": message, "already_indexed": already_indexed}
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")

@app.post("/ingest/playlist", response_model=PlaylistIngestResponse)
@limiter.limit("5/minute")
def ingest_playlist(request: Request, body: PlaylistIngestRequest):
    try:
        video_ids = extract_playlist_video_ids(body.url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to extract playlist: {exc}")

    if not video_ids:
        raise HTTPException(status_code=400, detail="No videos found in playlist.")

    rag = get_rag_service()
    item_results: list[PlaylistItemResult] = []
    indexed = 0
    skipped = 0
    failed = 0

    for vid in video_ids:
        vid_url = f"https://www.youtube.com/watch?v={vid}"
        try:
            res = rag.ingest_youtube(vid_url, language=body.language, force=body.force)
            if res.get("already_indexed"):
                skipped += 1
                item_results.append(
                    PlaylistItemResult(
                        video_id=vid,
                        title=res.get("title", vid),
                        chunks_added=0,
                        already_indexed=True,
                    )
                )
            else:
                indexed += 1
                item_results.append(
                    PlaylistItemResult(
                        video_id=vid,
                        title=res.get("title", vid),
                        chunks_added=res.get("chunks_added", 0),
                        already_indexed=False,
                    )
                )
        except Exception as exc:
            failed += 1
            item_results.append(
                PlaylistItemResult(
                    video_id=vid,
                    title=vid,
                    chunks_added=0,
                    error=str(exc),
                )
            )

    return PlaylistIngestResponse(
        total_videos=len(video_ids),
        indexed=indexed,
        skipped=skipped,
        failed=failed,
        results=item_results,
        message=f"Processed playlist: {indexed} indexed, {skipped} already indexed, {failed} failed.",
    )

@app.post("/ask", response_model=AskResponse)
@limiter.limit("20/minute")
def ask(request: Request, body: AskRequest):
    try:
        result = get_rag_service().ask(
            question=body.question,
            video_ids=body.video_ids,
            top_k=body.top_k,
        )
        if body.session_id:
            result["session_id"] = body.session_id
        return result
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Question answering failed: {exc}")

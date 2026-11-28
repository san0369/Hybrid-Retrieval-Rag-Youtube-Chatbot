from typing import Optional # Optional means that a value can also be None
from pydantic import BaseModel, Field, HttpUrl
# BaseModel is the central class provided by Pydantic.
# Field() allows us to add additional constraints and metadata to model fields.
# HttpUrl is a Pydantic URL type.

class IngestRequest(BaseModel):
    url: HttpUrl
    language: str = Field(default="en", min_length=2, max_length=10)
    force: bool = Field(default=False)

class IngestResponse(BaseModel):
    video_id: str
    title: str
    chunks_added: int
    message: str
    already_indexed: bool = False

class PlaylistIngestRequest(BaseModel):
    url: str
    language: str = Field(default="en", min_length=2, max_length=10)
    force: bool = Field(default=False)

class PlaylistItemResult(BaseModel):
    video_id: str
    title: str
    chunks_added: int
    already_indexed: bool = False
    error: Optional[str] = None

class PlaylistIngestResponse(BaseModel):
    total_videos: int
    indexed: int
    skipped: int
    failed: int
    results: list[PlaylistItemResult]
    message: str

class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    video_ids: Optional[list[str]] = None
    session_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=10)

class Source(BaseModel):
    video_id: str
    title: str
    url: str
    start_seconds: float
    end_seconds: float
    text: str
    score: Optional[float] = None

class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    session_id: str

class DeleteVideoResponse(BaseModel):
    video_id: str
    deleted_chunks: int
    message: str


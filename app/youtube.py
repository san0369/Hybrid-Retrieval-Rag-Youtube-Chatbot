import json
import re  # built-in regular expression module
import warnings
from pathlib import Path
from typing import Optional
import requests  # used to communicate with external APIs
from youtube_transcript_api import YouTubeTranscriptApi  # retrieve available YouTube transcripts

# ---------------------------------------------------------------------------
# Video-ID patterns
# ---------------------------------------------------------------------------

YOUTUBE_ID_PATTERNS = [
    r"(?:youtube\.com/watch\?(?:[^&]*&)*v=)([A-Za-z0-9_-]{11})",
    r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
    r"(?:youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
    r"(?:youtube\.com/embed/)([A-Za-z0-9_-]{11})",
]

# ---------------------------------------------------------------------------
# Playlist patterns (for detection / extraction of playlist IDs)
# ---------------------------------------------------------------------------

YOUTUBE_PLAYLIST_PATTERNS = [
    r"(?:youtube\.com/playlist\?(?:[^&]*&)*list=)([A-Za-z0-9_-]+)",
    r"(?:youtube\.com/watch\?(?:[^&]*&)*list=)([A-Za-z0-9_-]+)",
    r"[?&]list=([A-Za-z0-9_-]+)",
]

# Module-level variable so callers can inspect the language that was actually used.
_last_language_used: Optional[str] = None


# ---------------------------------------------------------------------------
# Video ID helpers
# ---------------------------------------------------------------------------

def extract_video_id(url: str) -> str:
    for pattern in YOUTUBE_ID_PATTERNS:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    raise ValueError("Could not find a YouTube video ID in this URL.")


def get_video_title(video_id: str) -> str:
    try:
        response = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"},
            timeout=10,
        )
        response.raise_for_status()
        return response.json().get("title", f"YouTube video {video_id}")
    except Exception:
        return f"YouTube video {video_id}"


# ---------------------------------------------------------------------------
# Transcript fetching with multi-language fallback
# ---------------------------------------------------------------------------

def fetch_transcript(video_id: str, language: str = "en") -> list[dict]:
    """Fetch transcript snippets for *video_id*.

    Tries *language* first (manual + auto-generated), then any other
    auto-generated transcript, then any transcript at all.  Raises only when
    no transcript of any kind is available.

    Side-effect: sets the module-level ``_last_language_used`` so callers can
    discover which language was actually returned.

    Returns:
        list[dict] with keys ``text``, ``start``, ``end`` (seconds).
    """
    global _last_language_used

    api = YouTubeTranscriptApi()

    # ---- 1. Try the requested language directly (fastest path) -------------
    try:
        transcript = api.fetch(video_id, languages=[language])
        _last_language_used = language
        return _snippets_from_transcript(transcript)
    except Exception:
        pass  # fall through to the smart-fallback path

    # ---- 2. List available transcripts and choose the best alternative -----
    try:
        transcript_list = api.list(video_id)
    except Exception as exc:
        raise RuntimeError(
            "Could not list transcripts. The video may have captions disabled "
            "or YouTube may be blocking access. "
            f"Original error: {exc}"
        ) from exc

    # Collect all available transcripts for inspection.
    available = list(transcript_list)
    if not available:
        raise RuntimeError(
            f"No transcripts of any language are available for video '{video_id}'."
        )

    chosen = None

    # 2a. Try auto-generated variant of the requested language
    for t in available:
        if t.language_code == language and t.is_generated:
            chosen = t
            break

    # 2b. Try any manually-created transcript
    if chosen is None:
        for t in available:
            if not t.is_generated:
                chosen = t
                break

    # 2c. Fall back to whatever is first
    if chosen is None:
        chosen = available[0]

    lang_used = getattr(chosen, "language_code", "unknown")
    warnings.warn(
        f"Transcript in '{language}' not available for video '{video_id}'. "
        f"Falling back to '{lang_used}'.",
        stacklevel=2,
    )
    print(
        f"[youtube.py] WARNING: Requested language '{language}' unavailable "
        f"for video '{video_id}'. Using '{lang_used}' instead."
    )

    try:
        transcript = chosen.fetch()
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch fallback transcript (language='{lang_used}') "
            f"for video '{video_id}': {exc}"
        ) from exc

    _last_language_used = lang_used
    snippets = _snippets_from_transcript(transcript)
    if not snippets:
        raise RuntimeError("The transcript was empty.")
    return snippets


def _snippets_from_transcript(transcript) -> list[dict]:
    """Convert a raw transcript object to a list of snippet dicts."""
    snippets = []
    for item in transcript:
        text = getattr(item, "text", "")
        start = float(getattr(item, "start", 0.0))
        duration = float(getattr(item, "duration", 0.0))
        if text and text.strip():
            snippets.append({"text": text.strip(), "start": start, "end": start + duration})
    return snippets


# ---------------------------------------------------------------------------
# Transcript cache (raw snippets are kept so the evaluation harness can
# re-chunk videos with different settings without hitting YouTube again)
# ---------------------------------------------------------------------------

def load_or_fetch_transcript(
    video_id: str,
    language: str = "en",
    cache_dir: Optional[Path] = None,
    refresh: bool = False,
) -> dict:
    """Return ``{"video_id", "title", "language", "snippets"}``, using the on-disk cache when present."""
    from app.config import TRANSCRIPT_DIR

    cache_dir = Path(cache_dir or TRANSCRIPT_DIR)
    path = cache_dir / f"{video_id}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))

    snippets = fetch_transcript(video_id, language=language)
    record = {
        "video_id": video_id,
        "title": get_video_title(video_id),
        "language": _last_language_used or language,
        "snippets": snippets,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    return record


# ---------------------------------------------------------------------------
# Playlist helpers
# ---------------------------------------------------------------------------

def extract_playlist_id(url: str) -> Optional[str]:
    """Return the playlist ID embedded in *url*, or ``None`` if not a playlist URL."""
    for pattern in YOUTUBE_PLAYLIST_PATTERNS:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None


def extract_playlist_video_ids(url: str) -> list[str]:
    """Return an ordered, deduplicated list of video IDs found in a YouTube playlist.

    Strategy:
    1. If ``yt-dlp`` is installed, use it (most reliable).
    2. Otherwise, fetch the playlist HTML page and extract ``watch?v=`` IDs
       with regex (works for public playlists without JavaScript rendering).

    Raises:
        ValueError: if *url* does not appear to be a playlist URL.
        RuntimeError: if the playlist could not be fetched or parsed.
    """
    playlist_id = extract_playlist_id(url)
    if playlist_id is None:
        raise ValueError(
            f"URL does not appear to be a YouTube playlist URL: {url!r}"
        )

    # ---- Strategy 1: yt-dlp ------------------------------------------------
    try:
        import yt_dlp  # type: ignore[import]

        ydl_opts = {
            "quiet": True,
            "extract_flat": "in_playlist",
            "skip_download": True,
            "ignoreerrors": True,
        }
        playlist_url = f"https://www.youtube.com/playlist?list={playlist_id}"
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(playlist_url, download=False)

        entries = (info or {}).get("entries") or []
        seen: set[str] = set()
        video_ids: list[str] = []
        for entry in entries:
            vid = (entry or {}).get("id") or (entry or {}).get("url", "")
            # entry["url"] may be a full URL or just the ID
            if vid and re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
                if vid not in seen:
                    seen.add(vid)
                    video_ids.append(vid)
            else:
                # Try to extract from the URL field
                m = re.search(r"[?&]v=([A-Za-z0-9_-]{11})", vid)
                if m and m.group(1) not in seen:
                    seen.add(m.group(1))
                    video_ids.append(m.group(1))

        if video_ids:
            return video_ids
        # Fall through to scraping if yt-dlp returned nothing

    except ImportError:
        pass  # yt-dlp not installed; use scraping fallback
    except Exception as exc:
        print(f"[youtube.py] yt-dlp failed ({exc}); falling back to HTML scraping.")

    # ---- Strategy 2: requests + regex scraping -----------------------------
    playlist_url = f"https://www.youtube.com/playlist?list={playlist_id}"
    try:
        resp = requests.get(
            playlist_url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0.0.0 Safari/537.36"
                )
            },
            timeout=15,
        )
        resp.raise_for_status()
    except Exception as exc:
        raise RuntimeError(
            f"Could not fetch playlist page for list='{playlist_id}': {exc}"
        ) from exc

    # YouTube embeds video IDs in the HTML as "watch?v=XXXXXXXXXXX"
    raw_ids = re.findall(r'"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"', resp.text)
    if not raw_ids:
        # Broader fallback pattern
        raw_ids = re.findall(r"watch\?v=([A-Za-z0-9_-]{11})", resp.text)

    seen: set[str] = set()
    video_ids: list[str] = []
    for vid in raw_ids:
        if vid not in seen:
            seen.add(vid)
            video_ids.append(vid)

    if not video_ids:
        raise RuntimeError(
            f"Could not extract any video IDs from playlist '{playlist_id}'. "
            "The playlist may be private, empty, or the page structure may have changed."
        )

    return video_ids

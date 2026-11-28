import os
import sys
from pathlib import Path

# Ensure the root directory is on sys.path so 'app' can always be imported
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import requests
import json
import ast
import re
import time
import uuid
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from app.db import save_message, load_messages, list_sessions, delete_session

load_dotenv()
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(page_title="Multi-Video Knowledge Assistant", page_icon="🎬", layout="wide")
st.title("🎬 Multi-Video Knowledge Assistant")
st.caption("Ask questions across YouTube videos and jump directly to the transcript timestamp.")

def api_get(path):
    response = requests.get(f"{API_BASE_URL}{path}", timeout=30)
    response.raise_for_status()
    return response.json()

def api_post(path, payload):
    response = requests.post(
        f"{API_BASE_URL}{path}",
        json=payload,
        timeout=300,
    )
    if not response.ok:
        raise RuntimeError(
            f"API error {response.status_code}: {response.text}"
        )
    return response.json()

def api_delete(path):
    response = requests.delete(
        f"{API_BASE_URL}{path}",
        timeout=30,
    )
    if not response.ok:
        raise RuntimeError(
            f"API error {response.status_code}: {response.text}"
        )
    return response.json()

def extract_answer(answer):
    """Extract readable text from string, dict, or Gemini content blocks."""
    if not answer:
        return ""

    if isinstance(answer, list):
        text_parts = []
        for item in answer:
            if isinstance(item, dict):
                if item.get("type") == "text" and "text" in item:
                    text_parts.append(extract_answer(item["text"]))
                elif "text" in item:
                    text_parts.append(extract_answer(item["text"]))
                elif "content" in item:
                    text_parts.append(extract_answer(item["content"]))
                else:
                    text_parts.append(extract_answer(item))
            elif isinstance(item, str):
                text_parts.append(extract_answer(item))
            else:
                text_parts.append(str(item))
        return "\n\n".join(part for part in text_parts if part)

    if isinstance(answer, dict):
        for key in ("answer", "content", "response", "text"):
            if key in answer:
                return extract_answer(answer[key])
        return "\n\n".join(extract_answer(v) for v in answer.values() if v)

    if isinstance(answer, str):
        answer_str = answer.strip()
        try:
            parsed = json.loads(answer_str)
            if isinstance(parsed, (dict, list)):
                return extract_answer(parsed)
        except (json.JSONDecodeError, TypeError):
            pass

        if (answer_str.startswith("[") and answer_str.endswith("]")) or (
            answer_str.startswith("{") and answer_str.endswith("}")
        ):
            try:
                parsed = ast.literal_eval(answer_str)
                if isinstance(parsed, (dict, list)):
                    return extract_answer(parsed)
            except (ValueError, SyntaxError):
                pass

            matches = re.findall(
                r"['\"]text['\"]\s*:\s*['\"](.*?)['\"](?:\s*,\s*|\s*\}|\s*$)",
                answer_str,
                flags=re.DOTALL,
            )
            if matches:
                return "\n\n".join(
                    m.replace("\\n", "\n").replace('\\"', '"').replace("\\'", "'").strip()
                    for m in matches
                    if m.strip()
                )

        return answer_str

    return str(answer)

def format_score(score: float | None) -> str:
    if score is None:
        return ""
    # Reranker scores typically fall in roughly -10 to 10
    # RRF scores fall in 0 to 1
    if 0.0 <= score <= 1.0:
        pct = int(score * 100)
    else:
        pct = max(0, min(100, int((score + 10.0) / 20.0 * 100)))
    return f" · {pct}% match"

def render_source_item(idx: int, source: dict):
    vid = source.get("video_id", "")
    start = int(source.get("start_seconds", 0))
    score_str = format_score(source.get("score"))
    timestamp = (
        f"{start // 3600:02d}:{(start % 3600) // 60:02d}:{start % 60:02d}"
        if start >= 3600
        else f"{start // 60:02d}:{start % 60:02d}"
    )
    title = source.get("title", "Video")
    url = f"{source.get('url', '')}&t={start}s" if "?" in source.get("url", "") else f"{source.get('url', '')}?t={start}s"

    with st.expander(f"[S{idx}] {title} · {timestamp}{score_str}"):
        st.write(source.get("text", ""))
        st.markdown(f"🔗 [Open on YouTube at {timestamp}]({url})")
        if vid:
            iframe_html = (
                f'<iframe width="100%" height="220" '
                f'src="https://www.youtube.com/embed/{vid}?start={start}&autoplay=0" '
                f'frameborder="0" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" '
                f'allowfullscreen></iframe>'
            )
            components.html(iframe_html, height=230)

# ----------------- Session & State Initialization -----------------
if "session_id" not in st.session_state or not st.session_state.session_id:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []
    # Attempt to load persistent messages from DB for this session
    persisted = load_messages(st.session_state.session_id)
    if persisted:
        st.session_state.messages = persisted

# ----------------- Sidebar -----------------
with st.sidebar:
    st.header("Add Videos")

    tab_single, tab_playlist = st.tabs(["Single Video", "Playlist"])

    with tab_single:
        video_url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=...", key="single_url")
        language = st.text_input("Transcript language", value="en", help="Examples: en, hi, es", key="single_lang")
        force_reindex = st.checkbox("Force re-index (overwrite)", value=False, key="single_force")

        if st.button("Index video", type="primary", use_container_width=True, key="btn_single"):
            if not video_url.strip():
                st.warning("Enter a YouTube URL first.")
            else:
                try:
                    with st.spinner("Fetching transcript and indexing chunks..."):
                        result = api_post("/ingest", {
                            "url": video_url.strip(),
                            "language": language.strip() or "en",
                            "force": force_reindex,
                        })
                    if result.get("already_indexed"):
                        st.info(f"ℹ️ Video already indexed: **{result.get('title')}** (0 chunks added). Check 'Force re-index' to overwrite.")
                    else:
                        st.success(f"Indexed **{result.get('title')}** ({result.get('chunks_added')} chunks).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not index video: {exc}")

    with tab_playlist:
        playlist_url = st.text_input("Playlist URL", placeholder="https://www.youtube.com/playlist?list=...", key="pl_url")
        pl_language = st.text_input("Language", value="en", key="pl_lang")
        pl_force = st.checkbox("Force re-index existing", value=False, key="pl_force")

        if st.button("Index Playlist", type="primary", use_container_width=True, key="btn_pl"):
            if not playlist_url.strip():
                st.warning("Enter a playlist URL first.")
            else:
                try:
                    with st.spinner("Processing playlist videos... this may take a moment."):
                        res = api_post("/ingest/playlist", {
                            "url": playlist_url.strip(),
                            "language": pl_language.strip() or "en",
                            "force": pl_force,
                        })
                    st.success(res.get("message", "Playlist processed."))
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to ingest playlist: {exc}")

    st.divider()

    # Chat Sessions Management
    st.subheader("💬 Chat Sessions")
    all_sessions = list_sessions()
    if st.session_state.session_id not in all_sessions:
        all_sessions = [st.session_state.session_id] + all_sessions

    session_labels = {sid: f"Session {sid[:8]}..." for sid in all_sessions}
    selected_sess = st.selectbox(
        "Select Session",
        options=all_sessions,
        format_func=lambda s: session_labels.get(s, s),
        index=all_sessions.index(st.session_state.session_id) if st.session_state.session_id in all_sessions else 0,
    )
    if selected_sess != st.session_state.session_id:
        st.session_state.session_id = selected_sess
        st.session_state.messages = load_messages(selected_sess)
        st.rerun()

    col_new, col_clear = st.columns(2)
    with col_new:
        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.messages = []
            st.rerun()
    with col_clear:
        if st.button("🗑️ Clear", use_container_width=True, help="Clear current chat messages"):
            delete_session(st.session_state.session_id)
            st.session_state.messages = []
            st.rerun()

    st.divider()

    # Settings
    with st.expander("⚙️ Advanced Settings"):
        top_k = st.slider("Sources to retrieve (top_k)", min_value=1, max_value=10, value=5)

    st.divider()

    # Indexed Videos list
    st.subheader("🎬 Indexed Videos")
    try:
        videos = api_get("/videos").get("videos", [])
    except Exception as exc:
        videos = []
        st.warning(f"API unavailable at {API_BASE_URL}. Start the FastAPI server first. Details: {exc}")

    selected_ids = []
    if videos:
        options = {f"{v['title']} ({v['video_id']})": v["video_id"] for v in videos}
        selected_labels = st.multiselect(
            "Filter search by video (empty = all)",
            options=list(options.keys()),
        )
        selected_ids = [options[label] for label in selected_labels]

        st.caption("Manage Videos:")
        for video in videos:
            vid_id = video.get("video_id", "")
            if vid_id:
                thumb_url = f"https://img.youtube.com/vi/{vid_id}/mqdefault.jpg"
                st.image(thumb_url, use_container_width=True)

            c_info, c_del = st.columns([0.82, 0.18])
            with c_info:
                st.markdown(f"**[{video['title']}]({video['url']})**")
            with c_del:
                if st.button("🗑️", key=f"del_{vid_id}", help=f"Delete '{video['title']}'"):
                    try:
                        api_delete(f"/videos/{vid_id}")
                        st.success("Deleted")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Error: {exc}")

        if len(videos) > 1:
            with st.expander("Delete all videos"):
                st.write("Remove all indexed chunks from vector database.")
                if st.button("🗑️ Delete all videos", type="secondary", use_container_width=True):
                    try:
                        for v in videos:
                            api_delete(f"/videos/{v['video_id']}")
                        st.success("All videos deleted.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Failed: {exc}")
    else:
        st.info("No indexed videos yet.")

# ----------------- Chat Display -----------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(extract_answer(message["content"]))
        sources = message.get("sources", [])
        for i, source in enumerate(sources, start=1):
            render_source_item(i, source)

# ----------------- User Input & Generation -----------------
question = st.chat_input("Ask something about your indexed videos...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    save_message(st.session_state.session_id, "user", question, sources=[])

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching transcript excerpts and generating an answer..."):
                result = api_post("/ask", {
                    "question": question,
                    "video_ids": selected_ids or None,
                    "session_id": st.session_state.session_id,
                    "top_k": top_k,
                })

            raw_answer = extract_answer(result.get("answer", "No answer generated."))
            sources = result.get("sources", [])

            # Streaming word-by-word simulation
            def text_stream_generator(full_text: str):
                words = full_text.split(" ")
                for i, word in enumerate(words):
                    yield word + (" " if i < len(words) - 1 else "")
                    time.sleep(0.015)

            streamed_ans = st.write_stream(text_stream_generator(raw_answer))

            for i, source in enumerate(sources, start=1):
                render_source_item(i, source)

            # Persist assistant message in DB and session state
            st.session_state.messages.append({
                "role": "assistant",
                "content": streamed_ans or raw_answer,
                "sources": sources,
            })
            save_message(
                st.session_state.session_id,
                "assistant",
                streamed_ans or raw_answer,
                sources=sources,
            )

        except Exception as exc:
            st.error(f"Request failed: {exc}")
            st.info("Check that FastAPI is running and your .env file has GOOGLE_API_KEY set.")

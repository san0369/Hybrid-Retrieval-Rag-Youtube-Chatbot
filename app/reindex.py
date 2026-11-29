"""Rebuild the vector index from cached transcripts (data/transcripts/*.json).

Use this to migrate to a new vector database, or after changing CHUNK_CHARS,
CHUNK_OVERLAP or EMBEDDING_MODEL (changing the embedding model also requires a fresh
collection: set COLLECTION_NAME to a new name, or pass --recreate).

    python -m app.reindex            # (re)index every cached transcript
    python -m app.reindex --recreate # drop the collection first
"""
import argparse
import json

from app.config import COLLECTION_NAME, TRANSCRIPT_DIR
from app.rag import RAGService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recreate", action="store_true", help="drop the collection before indexing")
    args = parser.parse_args()

    files = sorted(TRANSCRIPT_DIR.glob("*.json"))
    if not files:
        raise SystemExit(f"No cached transcripts in {TRANSCRIPT_DIR}. Ingest some videos first.")

    if args.recreate:
        client = RAGService._connect(False)
        if client.collection_exists(COLLECTION_NAME):
            client.delete_collection(COLLECTION_NAME)
            print(f"Dropped collection '{COLLECTION_NAME}'")
        client.close()

    svc = RAGService()
    total = 0
    for path in files:
        rec = json.loads(path.read_text(encoding="utf-8"))
        n = svc.index_transcript(rec["video_id"], rec.get("title", rec["video_id"]), rec["snippets"])
        total += n
        print(f"  {rec['video_id']}: {n} chunks  {rec.get('title', '')[:60]}")
    print(f"Indexed {total} chunks from {len(files)} videos into '{svc.collection_name}'.")


if __name__ == "__main__":
    main()

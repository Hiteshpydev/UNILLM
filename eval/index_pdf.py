"""Index the ML evaluation PDF once into the dedicated Qdrant session."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_ROOT = PROJECT_ROOT / "app"
PDF_PATH = PROJECT_ROOT / "data" / "MACHINE LEARNING(R17A0534).pdf"
EVAL_SESSION_ID = "eval-ml-golden-v1"

sys.path.insert(0, str(APP_ROOT))

from ingestion.ingestion_manager import process_file
from embeddings import embedder
from retrieval.indexer import index_document
from retrieval.vector_store import COLLECTION_NAME, get_qdrant_client
from qdrant_client import models


def main() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Evaluation PDF not found: {PDF_PATH}")

    client = get_qdrant_client()
    try:
        if client.collection_exists(COLLECTION_NAME):
            existing = client.count(
                collection_name=COLLECTION_NAME,
                count_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="session_id",
                            match=models.MatchValue(value=EVAL_SESSION_ID),
                        )
                    ]
                ),
                exact=True,
            ).count
            if existing:
                print(
                    f"Evaluation index already contains {existing} chunks; "
                    "skipping indexing."
                )
                return
    finally:
        client.close()

    with TemporaryDirectory(prefix="unilm-eval-embeddings-") as cache_dir:
        embedder.EMBEDDING_CACHE_PATH = Path(cache_dir) / "embeddings.sqlite3"
        document = process_file(str(PDF_PATH))
        document_id = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
        document["metadata"]["document_id"] = document_id
        document["metadata"]["session_id"] = EVAL_SESSION_ID
        result = index_document(document)
    print(
        f"Indexed {result['indexed_count']} chunks for "
        f"{document['metadata']['source']} in session {EVAL_SESSION_ID}."
    )
    print("Temporary evaluation embedding cache removed.")


if __name__ == "__main__":
    main()
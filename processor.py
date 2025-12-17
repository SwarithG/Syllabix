import os
import hashlib
from pathlib import Path
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from qdrant_client.models import Distance, VectorParams

# ---------- CONFIG ----------
load_dotenv()

DOCUMENTS_DIR = Path("documents")
COLLECTION_NAME = "syllabus"
QDRANT_URL = "http://localhost:6333"

EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
# ----------------------------


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def already_indexed(client: QdrantClient, h: str) -> bool:
    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1,
        with_vectors=False,
        with_payload=False,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="file_hash",
                    match=MatchValue(value=h)
                )
            ]
        )
    )
    return len(points) > 0


def main():
    client = QdrantClient(url=QDRANT_URL)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL
    )

    if COLLECTION_NAME not in [c.name for c in client.get_collections().collections]:
        client.recreate_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE)
    )

    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings  
    )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    for file_path in DOCUMENTS_DIR.iterdir():
        if file_path.suffix.lower() != ".pdf":
            continue

        h = file_hash(file_path)

        if already_indexed(client, h):
            print(f"[SKIP] {file_path.name}")
            continue

        print(f"[PROCESS] {file_path.name}")

        loader = PyPDFLoader(str(file_path))
        docs = loader.load()

        chunks = splitter.split_documents(docs)

        for chunk in chunks:
            chunk.metadata.update({
                "source": file_path.name,
                "file_hash": h
            })

        vectorstore.add_documents(chunks)

        print(f"[DONE] {file_path.name} → {len(chunks)} chunks")

    print("✅ Processing complete")


if __name__ == "__main__":
    main()

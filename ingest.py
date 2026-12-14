import os
import chromadb
from pypdf import PdfReader

from settings import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    ChunkingConfigError,
    resolve_chunking_settings,
)

DATA_DIR = "data"
DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policies"


def chunk_text(
    text: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[str]:
    """
    Split text by policy paragraph first to avoid diluting topic embeddings.

    Chunk size and overlap are read from application settings (defaults: 900 / 120)
    whenever omitted, and strictly validated to prevent invalid bounds or infinite loops.
    """
    if not isinstance(text, str):
        raise ChunkingConfigError("Input text must be a string.")

    resolved_size, resolved_overlap, _ = resolve_chunking_settings(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        fallback_on_invalid=False,
    )

    if not text.strip():
        return []

    step = resolved_size - resolved_overlap
    chunks: list[str] = []
    paragraphs = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    for para in paragraphs:
        if len(para) <= resolved_size:
            chunks.append(para)
        else:
            start = 0
            para_len = len(para)
            while start < para_len:
                end = min(start + resolved_size, para_len)
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= para_len:
                    break
                start += step
    return chunks


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load all .pdf and .txt HR policy documents with filename and page metadata."""
    docs = []
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        return docs

    for filename in sorted(os.listdir(data_dir)):
        filepath = os.path.join(data_dir, filename)
        if not os.path.isfile(filepath):
            continue

        if filename.lower().endswith(".pdf"):
            reader = PdfReader(filepath)
            for page_num, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append({"text": text, "source": filename, "page": page_num})

        elif filename.lower().endswith(".txt"):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read().strip()
            if text:
                docs.append({"text": text, "source": filename, "page": 1})

    return docs


def ingest_documents(
    reset_db: bool = False,
    data_dir: str = DATA_DIR,
    db_dir: str = DB_DIR,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> int:
    """Parse, paragraph-chunk (using validated settings), and index HR policies into ChromaDB."""
    # Validate chunking settings BEFORE touching/resetting the vector store
    resolved_size, resolved_overlap, _ = resolve_chunking_settings(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        fallback_on_invalid=False,
    )

    client = chromadb.PersistentClient(path=db_dir)
    if reset_db:
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    raw_docs = load_documents(data_dir=data_dir)

    ids, documents, metadatas = [], [], []
    for doc in raw_docs:
        chunks = chunk_text(
            doc["text"],
            chunk_size=resolved_size,
            overlap=resolved_overlap,
        )
        for idx, chunk in enumerate(chunks):
            ids.append(f"{doc['source']}_p{doc['page']}_c{idx}")
            documents.append(chunk)
            metadatas.append({
                "source": doc["source"],
                "page": doc["page"],
                "chunk_size": resolved_size,
                "chunk_overlap": resolved_overlap,
            })

    if documents:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(documents)


if __name__ == "__main__":
    size, overlap, _ = resolve_chunking_settings(fallback_on_invalid=False)
    total = ingest_documents(reset_db=True, chunk_size=size, chunk_overlap=overlap)
    print(
        f"Successfully indexed {total} policy chunks into '{DB_DIR}' "
        f"(chunk_size={size}, chunk_overlap={overlap})."
    )

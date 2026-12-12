import os
import shutil
import chromadb
from pypdf import PdfReader

DATA_DIR = "data"
DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policies"


def chunk_text(text: str, chunk_size: int = 550, overlap: int = 80) -> list[str]:
    """Split text by paragraphs first so each HR policy stays focused and undiluted.

    Grouping multiple unrelated policies into one chunk weakens vector similarity
    scores. Paragraph-aware chunking keeps each rule intact while still falling
    back to a sliding window for unusually long paragraphs.
    """
    chunks = []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            start = 0
            while start < len(para):
                piece = para[start : start + chunk_size].strip()
                if piece:
                    chunks.append(piece)
                start += chunk_size - overlap

    return chunks


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Read all .pdf and .txt HR documents from data/ along with page numbers."""
    docs = []
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        return docs

    for filename in sorted(os.listdir(data_dir)):
        filepath = os.path.join(data_dir, filename)
        if not os.path.isfile(filepath):
            continue

        lower_name = filename.lower()

        if lower_name.endswith(".pdf"):
            reader = PdfReader(filepath)
            for page_num, page in enumerate(reader.pages, start=1):
                extracted = (page.extract_text() or "").strip()
                if extracted:
                    docs.append({
                        "text": extracted,
                        "source": filename,
                        "page": page_num,
                    })

        elif lower_name.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read().strip()
            if content:
                docs.append({
                    "text": content,
                    "source": filename,
                    "page": 1,
                })

    return docs


def ingest_documents(reset_db: bool = True) -> int:
    """Chunk HR documents and persist embeddings locally in ChromaDB."""
    if reset_db and os.path.exists(DB_DIR):
        try:
            client = chromadb.PersistentClient(path=DB_DIR)
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            shutil.rmtree(DB_DIR, ignore_errors=True)

    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    raw_docs = load_documents()
    ids, documents, metadatas = [], [], []

    for doc in raw_docs:
        chunks = chunk_text(doc["text"])
        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc['source']}_p{doc['page']}_c{idx}"
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append({"source": doc["source"], "page": doc["page"]})

    if documents:
        # Chroma uses its built-in all-MiniLM-L6-v2 model locally
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(documents)


if __name__ == "__main__":
    total = ingest_documents(reset_db=True)
    print(f"Indexed {total} policy chunks into '{DB_DIR}'.")

import os
import chromadb
from pypdf import PdfReader

DATA_DIR = "data"
DB_DIR = "chroma_db"
COLLECTION_NAME = "hr_policies"


def chunk_text(text: str, chunk_size: int = 550, overlap: int = 80) -> list[str]:
    """Split text by policy paragraph first to avoid diluting topic embeddings."""
    chunks = []
    paragraphs = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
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


def ingest_documents(reset_db: bool = False) -> int:
    """Parse, paragraph-chunk, and index HR policies into local ChromaDB."""
    client = chromadb.PersistentClient(path=DB_DIR)
    if reset_db:
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    raw_docs = load_documents()

    ids, documents, metadatas = [], [], []
    for doc in raw_docs:
        chunks = chunk_text(doc["text"])
        for idx, chunk in enumerate(chunks):
            ids.append(f"{doc['source']}_p{doc['page']}_c{idx}")
            documents.append(chunk)
            metadatas.append({"source": doc["source"], "page": doc["page"]})

    if documents:
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(documents)


if __name__ == "__main__":
    total = ingest_documents(reset_db=True)
    print(f"Successfully indexed {total} policy chunks into '{DB_DIR}'.")

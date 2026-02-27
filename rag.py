"""RAG: load PDFs, chunk, embed, and query using ChromaDB + sentence-transformers."""
from pathlib import Path
import hashlib
import uuid

from pypdf import PdfReader
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# Paths
ROOT = Path(__file__).resolve().parent
UPLOADS_DIR = ROOT / "data" / "uploads"
CHROMA_DIR = ROOT / "data" / "chroma_db"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

_embedding_model = None
_chroma_client = None
_collection_name = "finance_docs"


def _get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedding_model


def _get_chroma():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False))
    return _chroma_client


def _embed(texts: list[str]) -> list[list[float]]:
    model = _get_embedding_model()
    return model.encode(texts, show_progress_bar=False).tolist()


def _chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if not text or not text.strip():
        return []
    chunks = []
    start = 0
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    while start < len(text):
        end = start + chunk_size
        if end < len(text):
            for sep in ".!?\n":
                idx = text.rfind(sep, start, end + 1)
                if idx != -1:
                    end = idx + 1
                    break
            else:
                idx = text.rfind(" ", start, end + 1)
                if idx != -1:
                    end = idx + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start >= len(text):
            break
    return chunks


def extract_text_from_pdf(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n\n".join(parts)


def save_uploaded_pdf(file_bytes: bytes, filename: str) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe = hashlib.md5(filename.encode()).hexdigest()[:12] + "_" + (Path(filename).name or "doc.pdf")
    path = UPLOADS_DIR / safe
    path.write_bytes(file_bytes)
    return path


def index_pdf(file_path: Path, doc_id_prefix: str = "") -> int:
    """Index a single PDF into Chroma. Returns number of chunks added."""
    text = extract_text_from_pdf(file_path)
    chunks = _chunk_text(text)
    if not chunks:
        return 0
    prefix = doc_id_prefix or str(uuid.uuid4())[:8]
    ids = [f"{prefix}_{i}" for i in range(len(chunks))]
    embeddings = _embed(chunks)
    client = _get_chroma()
    coll = client.get_or_create_collection(
        _collection_name,
        metadata={"description": "Financial documents for RAG"},
    )
    coll.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=[{"source": file_path.name}] * len(chunks))
    return len(chunks)


def index_uploaded_file(file_bytes: bytes, filename: str) -> int:
    path = save_uploaded_pdf(file_bytes, filename)
    return index_pdf(path, doc_id_prefix=Path(filename).stem[:20])


def query_docs(query: str, top_k: int = 5) -> list[dict]:
    """Return top_k relevant chunks with content and metadata."""
    if not query or not query.strip():
        return []
    client = _get_chroma()
    try:
        coll = client.get_collection(_collection_name)
    except Exception:
        return []
    q_embedding = _embed([query])[0]
    results = coll.query(query_embeddings=[q_embedding], n_results=min(top_k, 100), include=["documents", "metadatas"])
    out = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            meta = (results["metadatas"][0] or [{}])[i] if results["metadatas"] else {}
            out.append({"content": doc, "metadata": meta})
    return out


def get_collection_count() -> int:
    try:
        coll = _get_chroma().get_collection(_collection_name)
        return coll.count()
    except Exception:
        return 0

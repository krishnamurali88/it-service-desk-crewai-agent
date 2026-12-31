"""Knowledge base: LangChain PDF loader -> splitter -> FastEmbed embeddings -> FAISS index."""

import logging
import threading
from pathlib import Path

from .config import Settings
from .observability import KB_INDEX_CHUNKS

log = logging.getLogger(__name__)


class KnowledgeBase:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._store = None
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self._store is not None

    def _embeddings(self):
        # langchain-community's FastEmbedEmbeddings compares versions as strings and rejects
        # fastembed 0.10 ("0.10.1" < "0.2.0"), so wrap fastembed in a LangChain Embeddings directly.
        from fastembed import TextEmbedding
        from langchain_core.embeddings import Embeddings

        model = TextEmbedding(model_name=self.settings.embedding_model)

        class _FastEmbed(Embeddings):
            def embed_documents(self, texts):
                return [v.tolist() for v in model.embed(texts)]

            def embed_query(self, text):
                return next(iter(model.query_embed(text))).tolist()

        return _FastEmbed()

    def _load_documents(self):
        from langchain_community.document_loaders import PyPDFLoader, TextLoader

        docs = []
        for path in sorted(Path(self.settings.kb_docs_dir).rglob("*")):
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                docs.extend(PyPDFLoader(str(path)).load())
            elif suffix in {".md", ".txt"}:
                docs.extend(TextLoader(str(path), encoding="utf-8").load())
        return docs

    def build(self) -> int:
        """Embed every document under KB_DOCS_DIR and persist the FAISS index."""
        from langchain_community.vectorstores import FAISS
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        docs = self._load_documents()
        if not docs:
            raise RuntimeError(f"No documents found in {self.settings.kb_docs_dir}")
        chunks = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=120).split_documents(docs)
        store = FAISS.from_documents(chunks, self._embeddings())
        self.settings.kb_index_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(self.settings.kb_index_dir))
        log.info("Built knowledge base index: %d chunks", len(chunks))
        return len(chunks)

    def load(self) -> None:
        """Load the persisted index, building it first if it is missing."""
        from langchain_community.vectorstores import FAISS

        with self._lock:
            if self._store is not None:
                return
            if not (Path(self.settings.kb_index_dir) / "index.faiss").exists():
                log.warning("No prebuilt index found; building one now")
                self.build()
            # The index is produced by this application, so pickle deserialization is safe.
            self._store = FAISS.load_local(
                str(self.settings.kb_index_dir), self._embeddings(), allow_dangerous_deserialization=True
            )
            KB_INDEX_CHUNKS.set(self._store.index.ntotal)
            log.info("Knowledge base loaded: %d chunks", self._store.index.ntotal)

    def search(self, query: str, k: int | None = None) -> list[dict]:
        if self._store is None:
            self.load()
        k = max(1, min(k or self.settings.kb_max_results, 10))
        hits = self._store.similarity_search_with_score(query, k=k)
        return [
            {
                "text": doc.page_content,
                "score": round(float(score), 4),  # L2 distance: lower is closer
                "source": f"{Path(doc.metadata.get('source', 'unknown')).name}"
                + (f"#page={doc.metadata['page'] + 1}" if "page" in doc.metadata else ""),
            }
            for doc, score in hits
        ]

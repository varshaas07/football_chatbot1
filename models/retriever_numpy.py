import numpy as np
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer


class NumpyRetriever:
    def __init__(self, vectors_path: str, metadata_path: str, model_name: str = "all-MiniLM-L6-v2"):
        self.vectors_path = Path(vectors_path)
        self.metadata_path = Path(metadata_path)
        self.model = SentenceTransformer(model_name)
        self.vectors = None
        self.metadata = []
        self._load()

    # ----------------------------------------------------
    # LOAD EXISTING INDEX (vectors + metadata)
    # ----------------------------------------------------
    def _load(self):
        if self.vectors_path.exists() and self.metadata_path.exists():
            try:
                self.vectors = np.load(str(self.vectors_path))
                with self.metadata_path.open("r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
            except Exception:
                self.vectors = None
                self.metadata = []

    # ----------------------------------------------------
    # SAVE INDEX TO DISK
    # ----------------------------------------------------
    def _save(self):
        self.vectors_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(self.vectors_path), self.vectors)

        with self.metadata_path.open("w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    # ----------------------------------------------------
    # BUILD NEW INDEX (CLEAR + REBUILD)
    # ----------------------------------------------------
    def build_index(self, docs, rebuild: bool = True):
        """
        docs: list of {"doc_id":..., "text":...}
        rebuild: True = replace index | False = append
        """
        if not docs:
            return

        texts = [d["text"] for d in docs]
        metas = [{"doc_id": d["doc_id"], "text": d["text"][:2000]} for d in docs]

        # Encode documents
        embs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

        # Normalize for cosine similarity
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        embs = embs / norms

        if rebuild or self.vectors is None:
            self.vectors = embs
            self.metadata = metas
        else:
            self.vectors = np.vstack([self.vectors, embs])
            self.metadata.extend(metas)

        self._save()

    # ----------------------------------------------------
    # APPEND NEW DOCS TO EXISTING INDEX
    # ----------------------------------------------------
    def add_documents(self, docs):
        if not docs:
            return 0

        if self.vectors is None:
            self.build_index(docs, rebuild=True)
        else:
            self.build_index(docs, rebuild=False)

        return len(docs)

    # ----------------------------------------------------
    # SEARCH: cosine similarity
    # ----------------------------------------------------
    def search(self, query: str, top_k: int = 5):
        if self.vectors is None or not self.metadata:
            return []

        # Encode query
        qemb = self.model.encode([query], convert_to_numpy=True)
        qnorm = np.linalg.norm(qemb, axis=1, keepdims=True)
        qnorm[qnorm == 0] = 1e-9
        qemb = qemb / qnorm

        # Compute cosine similarity
        sims = (self.vectors @ qemb.T).squeeze()

        # Get top K
        top_k = min(top_k, len(sims))
        idxs = np.argsort(-sims)[:top_k]

        results = []
        for i in idxs:
            results.append({
                "score": float(sims[i]),
                "doc_id": self.metadata[i].get("doc_id"),
                "text": self.metadata[i].get("text")
            })

        return results

"""
reranker.py  (fastembed version, no PyTorch, can be disabled)
"""

import os
from dotenv import load_dotenv
from fastembed.rerank.cross_encoder import TextCrossEncoder

load_dotenv()

_MODEL_ALIASES = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
}
_raw_model = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_MODEL = _MODEL_ALIASES.get(_raw_model, _raw_model)
DEFAULT_TOP_K = int(os.getenv("RERANK_TOP_K", 5))


class Reranker:
    def __init__(self):
        self.enabled = os.getenv("RERANK_ENABLED", "1") == "1"
        if not self.enabled:
            print("[Reranker] Disabled (RERANK_ENABLED=0) — using cosine order")
            self.model = None
            return
        print(f"[Reranker] Loading model: {RERANK_MODEL}")
        self.model = TextCrossEncoder(RERANK_MODEL, threads=1)
        print("[Reranker] Model ready")

    def rerank(self, question: str, chunks: list[dict], top_k: int = DEFAULT_TOP_K) -> list[dict]:
        if not chunks:
            return []

        if not self.enabled:
            for c in chunks:
                c["rerank_score"] = c["score"]
            top = chunks[:top_k]
        else:
            scores = list(self.model.rerank(question, [c["text"] for c in chunks]))
            for chunk, score in zip(chunks, scores):
                chunk["rerank_score"] = round(float(score), 4)
            top = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)[:top_k]

        for i, chunk in enumerate(top):
            chunk["rank"] = i + 1
        return top

"""
reranker.py  (fastembed version, no PyTorch)
-------------------------------------------
Cross-encoder reranker using ms-marco-MiniLM-L-6-v2 via ONNX.
Reorders retrieved chunks by relevance to the question.
"""

import os
from dotenv import load_dotenv
from fastembed.rerank.cross_encoder import TextCrossEncoder

load_dotenv()

# fastembed names this model "Xenova/...", so map the old name automatically
_MODEL_ALIASES = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "Xenova/ms-marco-MiniLM-L-6-v2",
}
_raw_model = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
RERANK_MODEL = _MODEL_ALIASES.get(_raw_model, _raw_model)
DEFAULT_TOP_K = int(os.getenv("RERANK_TOP_K", 5))


class Reranker:
    def __init__(self):
        print(f"[Reranker] Loading model: {RERANK_MODEL}")
     self.model = TextEmbedding(EMBED_MODEL, threads=1)
        print("[Reranker] Model ready")

    def rerank(self, question: str, chunks: list[dict], top_k: int = DEFAULT_TOP_K) -> list[dict]:
        if not chunks:
            return []

        scores = list(self.model.rerank(question, [c["text"] for c in chunks]))

        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = round(float(score), 4)

        reranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)

        top = reranked[:top_k]
        for i, chunk in enumerate(top):
            chunk["rank"] = i + 1

        return top


if __name__ == "__main__":
    from retriever import Retriever

    retriever = Retriever()
    reranker = Reranker()

    query = "How do I set up free shipping on Shopify?"
    chunks = retriever.retrieve(query, top_k=10)
    for c in reranker.rerank(query, chunks, top_k=5):
        print(f"  [{c['rank']}] rerank={c['rerank_score']:.4f} | cosine={c['score']:.4f} | {c['title'][:50]}")

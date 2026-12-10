"""
retriever.py  (v5 — numpy cosine search + fastembed, no PyTorch)
"""

import os
import json
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

INDEX_DIR   = Path("data/np_index")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K       = int(os.getenv("TOP_K", 5))
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self):
        from fastembed import TextEmbedding

        print(f"[Retriever] Loading embedding model: {EMBED_MODEL}")
        self.model = TextEmbedding(EMBED_MODEL, threads=1, cache_dir="models_cache")

        print(f"[Retriever] Loading numpy index from: {INDEX_DIR}")
        self.embeddings = np.load(str(INDEX_DIR / "embeddings.npy"))

        with open(INDEX_DIR / "metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        print(f"[Retriever] ✓ Ready — {len(self.metadata)} chunks loaded")

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[dict]:
        # Use the BGE prefix only for BGE models
        text = BGE_QUERY_PREFIX + query if "bge" in EMBED_MODEL.lower() else query

        # Embed and normalize query
        query_emb = np.array(list(self.model.embed([text]))[0], dtype="float32")
        query_emb = query_emb / np.linalg.norm(query_emb)

        # Cosine similarity = dot product on normalized vectors
        scores = self.embeddings @ query_emb

        top_indices = np.argsort(scores)[::-1][:top_k]

        hits = []
        for rank, idx in enumerate(top_indices):
            meta = self.metadata[idx]
            hits.append({
                "rank":     rank + 1,
                "chunk_id": meta["chunk_id"],
                "text":     meta["text"],
                "title":    meta["title"],
                "url":      meta["url"],
                "section":  meta["section"],
                "heading":  meta.get("heading", ""),
                "score":    round(float(scores[idx]), 4),
            })

        return hits


if __name__ == "__main__":
    retriever = Retriever()
    for query in [
        "How do I set up shipping rates on Shopify?",
        "How can I process a refund for a customer order?",
    ]:
        print(f"\nQuery: {query}")
        for h in retriever.retrieve(query, top_k=3):
            print(f"  [{h['rank']}] score={h['score']:.4f} | {h['title'][:60]}")

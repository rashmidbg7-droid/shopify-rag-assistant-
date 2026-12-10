

"""
build_index.py — rebuilds data/np_index with fastembed.
Runs on Render during the build step, so the server uses a small model.
"""
import os
import json
import numpy as np
from pathlib import Path
from fastembed import TextEmbedding

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
INDEX_DIR = Path("data/np_index")
INDEX_DIR.mkdir(parents=True, exist_ok=True)

with open("data/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Embedding {len(chunks)} chunks with {EMBED_MODEL}...")
model = TextEmbedding(EMBED_MODEL, threads=1, cache_dir="models_cache")
embs = np.array(list(model.embed([c["text"] for c in chunks], batch_size=16)), dtype="float32")
embs = embs / np.linalg.norm(embs, axis=1, keepdims=True)

np.save(str(INDEX_DIR / "embeddings.npy"), embs)

metadata = [
    {
        "chunk_id": c["chunk_id"],
        "title": c["title"],
        "url": c["url"],
        "section": c["section"],
        "chunk_index": c["chunk_index"],
        "heading": c.get("heading", ""),
        "token_count": c["token_count"],
        "text": c["text"],
    }
    for c in chunks
]
with open(INDEX_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, ensure_ascii=False)

with open(INDEX_DIR / "config.json", "w") as f:
    json.dump({"dim": int(embs.shape[1]), "num_chunks": len(chunks), "model": EMBED_MODEL}, f)

print(f"Done: {embs.shape}")

"""
build_chroma_index.py
Loads per-chapter chunks.json files from extracted_images/<subject>/<chapter>/,
links images to text chunks (same page + same chapter), and indexes everything
into ChromaDB using a local sentence-transformer.
"""

import glob
import json
import os

import chromadb
from sentence_transformers import SentenceTransformer

EXTRACTED_DIR = "./extracted_images"
CHROMA_DIR    = "./chroma_db"
COLLECTION    = "text_chunks"
EMBED_MODEL   = "BAAI/bge-large-en-v1.5"

# bge-small-en-v1.5 is an asymmetric model: documents are embedded plain,
# but queries need this instruction prefix for good retrieval quality.
# Docs never get this prefix — only queries, at search time.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


# ─── LOAD all per-chapter chunks.json files ────────────────────────────────
all_chunks = []
pattern = os.path.join(EXTRACTED_DIR, "*", "*", "chunks.json")  # subject/chapter/chunks.json

for chunks_path in sorted(glob.glob(pattern)):
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    # Derive subject + chapter from the folder path if not already tagged
    parts = chunks_path.replace("\\", "/").split("/")
    subject = parts[-3]   # e.g. science1
    chapter = parts[-2]   # e.g. ch1
    for c in chunks:
        c.setdefault("subject", subject)
        c.setdefault("chapter", chapter)
    all_chunks.extend(chunks)
    print(f"Loaded {len(chunks)} chunks from {chunks_path}")

text_chunks  = [c for c in all_chunks if c["type"] == "text"]
image_chunks = [c for c in all_chunks if c["type"] == "image"]
print(f"\nTotal: {len(text_chunks)} text chunks, {len(image_chunks)} images")


# ─── LINK images to text chunks (same subject + chapter + page) ───────────
def image_id(img_chunk):
    # Unique id: subject/chapter/filename
    return f"{img_chunk['subject']}/{img_chunk['chapter']}/{os.path.basename(img_chunk['path'])}"

images_by_key = {}
for img in image_chunks:
    key = (img["subject"], img["chapter"], img["page"])
    images_by_key.setdefault(key, []).append(image_id(img))

for t in text_chunks:
    key = (t["subject"], t["chapter"], t["page"])
    t["linked_image_ids"] = images_by_key.get(key, [])


# ─── EMBED + INDEX ─────────────────────────────────────────────────────────
print(f"\nLoading embedding model: {EMBED_MODEL} ...")
model = SentenceTransformer(EMBED_MODEL)

client = chromadb.PersistentClient(path=CHROMA_DIR)
try:
    client.delete_collection(COLLECTION)
except Exception:
    pass
collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

ids       = [f"{t['subject']}_{t['chapter']}_chunk_{i}" for i, t in enumerate(text_chunks)]
documents = [t["content"] for t in text_chunks]
metadatas = [
    {
        "subject":          t["subject"],
        "chapter":          t["chapter"],
        "page":             t["page"],
        "linked_image_ids": ",".join(t["linked_image_ids"]) if t["linked_image_ids"] else "",
    }
    for t in text_chunks
]

print(f"Embedding {len(documents)} chunks...")
embeddings = model.encode(documents, show_progress_bar=True, normalize_embeddings=True).tolist()

collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)#type:ignore
print(f"\nIndexed {collection.count()} chunks into '{COLLECTION}' at {CHROMA_DIR}")


# ─── SANITY CHECK ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_query = "What is the definition of matter?"
    q_emb = model.encode([QUERY_INSTRUCTION + test_query], normalize_embeddings=True).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=10)

    print(f"\nTest query: {test_query!r}")
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]#type:ignore
    ):
        print(f"  [{dist:.3f}] {meta['subject']}/{meta['chapter']} p{meta['page']}")
        print(f"    linked_imgs: {meta['linked_image_ids']!r}")
        print(f"    {doc[:100]}")
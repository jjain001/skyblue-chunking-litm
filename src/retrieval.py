"""Dense retrieval: bge-small embeddings + FAISS inner-product search."""
import faiss
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
embedder = SentenceTransformer(EMBED_MODEL)

# bge expects this prefix on queries (not on passages)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def retrieve(query, chunks, k=10):
    if not chunks:
        return []
    vecs = embedder.encode([c.text for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vecs.shape[1])   # normalised -> inner product = cosine
    index.add(vecs)

    q = embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)
    scores, ids = index.search(q, min(k, len(chunks)))
    return [(chunks[i], float(s)) for i, s in zip(ids[0], scores[0])]

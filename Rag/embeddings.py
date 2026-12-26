from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

from chunking import create_chunks
from loaders import load_txt


# Load model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Load document
text = load_txt("Rag/documents/knowledge.txt")

# Create chunks
chunks = create_chunks(
    text,
    source="knowledge.txt"
)

# Extract text
texts = [chunk["text"] for chunk in chunks]

# Generate embeddings
vectors = model.encode(
    texts,
    convert_to_numpy=True
)

vectors = np.asarray(vectors, dtype="float32")

# Normalize vectors
faiss.normalize_L2(vectors)

# Create FAISS index
dimension = vectors.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(vectors)
print("Total vectors:", index.ntotal)
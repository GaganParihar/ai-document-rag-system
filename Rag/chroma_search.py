import chromadb

from sentence_transformers import SentenceTransformer
from loaders import load_txt
from chunking import create_chunks


# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Load document
text = load_txt("Rag/documents/knowledge.txt")

chunks = create_chunks(
    text,
    source="knowledge.txt"
)

texts = [chunk["text"] for chunk in chunks]

# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Create collection
collection = client.get_or_create_collection(
    name="ai_knowledge"
)

# Generate embeddings
vectors = model.encode(
    texts,
    convert_to_numpy=True
).tolist()

ids = [f"chunk_{i}" for i in range(len(texts))]

metadatas = [
    {
        "source": chunk["metadata"]["source"],
        "chunk_id": chunk["metadata"]["chunk_id"]
    }
    for chunk in chunks
]

# Add documents
if collection.count() == 0:

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas
    )

# Search
query = input("Ask a question: ")

query_vector = model.encode(
    [query],
    convert_to_numpy=True
).tolist()

results = collection.query(
    query_embeddings=query_vector,
    n_results=min(3, collection.count())
)

for document, metadata, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):

    print("\nDocument:", document)
    print("Metadata:", metadata)
    print("Distance:", distance)
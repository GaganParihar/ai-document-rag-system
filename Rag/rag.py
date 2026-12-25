from pathlib import Path

import faiss
import numpy as np

from sentence_transformers import SentenceTransformer
from transformers import pipeline

from loaders import load_document
from chunking import create_chunks

# 1. PROJECT CONFIGURATION
BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-small"

TOP_K = 3

# 2. LOAD EMBEDDING MODEL
print("\nLoading embedding model...")
embedding_model = SentenceTransformer(EMBEDDING_MODEL)
print("Embedding model loaded!")

# 3. LOAD DOCUMENTS
def load_all_documents():
    documents = []
    supported_extensions = [".txt", ".pdf", ".docx"]

    for file_path in DOCUMENTS_DIR.iterdir():
        if file_path.suffix.lower() in supported_extensions:
            print(f"Loading: {file_path.name}")
            try:
                loaded = load_document(file_path)
                documents.extend(loaded)
            except Exception as error:
                print(f"Could not load {file_path.name}: {error}")

    return documents

# 4. CREATE DOCUMENT CHUNKS
def prepare_chunks():
    documents = load_all_documents()

    if not documents:
        raise ValueError("No readable documents found in documents folder!")
    chunks = create_chunks(documents)
    if not chunks:
        raise ValueError("No text chunks were created!")
    print(f"\nTotal documents loaded: {len(documents)}")
    print(f"Total chunks created: {len(chunks)}")

    return chunks

# 5. CREATE FAISS VECTOR DATABASE
def create_vector_database(chunks):
    print("\nCreating embeddings...")
    texts = [chunk["text"] for chunk in chunks]
    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    print("FAISS vector database created!")

    return index

# 6. RETRIEVE RELEVANT CHUNKS
def retrieve(query, index, chunks, top_k=TOP_K):
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    top_k = min(top_k, len(chunks))
    scores, indices = index.search(query_embedding, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": float(score)
        })

    return results

# 7. LOAD FLAN-T5 MODEL
print("\nLoading FLAN-T5 model...")
llm = pipeline(
    "text2text-generation",
    model=LLM_MODEL
)
print("FLAN-T5 model loaded!")

# 8. GENERATE ANSWER
def generate_answer(query, retrieved_chunks):
    if not retrieved_chunks:
        return "I could not find relevant information in the documents."
    context = "\n\n".join(
        result["text"] for result in retrieved_chunks
    )

    prompt = f"""
Answer the question using only the information
provided in the context.

If the answer is not available in the context,
say that you don't know.

Context:
{context}

Question:
{query}

Answer:
"""

    response = llm(
        prompt,
        max_new_tokens=150,
        do_sample=False
    )

    return response[0]["generated_text"].strip()

# 9. DISPLAY SOURCE INFORMATION
def display_sources(retrieved_chunks):
    print("\nSources used:")
    for result in retrieved_chunks:
        metadata = result["metadata"]
        source = metadata.get("source", "Unknown")
        page = metadata.get("page")
        print(f"\nFile: {source}")
        if page is not None:
            print(f"Page: {page}")
        print(f"Similarity score: {result['score']:.4f}")

# 10. MAIN RAG APPLICATION
def main():
    # Load and chunk documents
    chunks = prepare_chunks()

    # Create vector database
    index = create_vector_database(chunks)
    print("\nRAG system is ready!")
    print("\nAsk questions about your documents.")
    print("Type 'exit' to stop.\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ["exit", "quit"]:
            print("Thank you for using the RAG system!")
            break
        if not query:
            continue

        # Retrieve relevant information
        retrieved_chunks = retrieve(
            query,
            index,
            chunks
        )

        # Generate answer
        answer = generate_answer(
            query,
            retrieved_chunks
        )

        print("\nAI:", answer)

        # Display sources
        display_sources(retrieved_chunks)
        print("\n" + "-" * 50)

# 11. RUN APPLICATION
if __name__ == "__main__":
    main()
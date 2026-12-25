from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# This model converts text into 384-dimensional vectors.
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

#Load and chunk documents
def load_documents():
    with open(
        "MiniProjects/Week4/Rag/documents/knowledge.txt",
        "r",
        encoding="utf-8"
    ) as file:
        text = file.read()
    return text

def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

documents = load_documents()
chunks = chunk_text(documents)

# Generate embeddings
embeddings = model.encode(chunks, convert_to_numpy=True)
print(embeddings.shape)

# Store embeddings in FAISS
embeddings = np.array(embeddings, dtype="float32")

faiss.normalize_L2(embeddings)

dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# Create the retrieval function
def retrieve(query, top_k=3):
    query_embedding = model.encode([query], convert_to_numpy=True)
    query_embedding = np.array(query_embedding, dtype="float32")

    faiss.normalize_L2(query_embedding)
    scores, indices = index.search(query_embedding, top_k)

    results = []
    for i in indices[0]:
        if i != -1:
            results.append(chunks[i])
    return results

# Connect retrieval with an LLM
generator = pipeline(
    "text-generation",
    model="google/flan-t5-small"
)

# Create the answer function
def generate_answer(question):
    context_chunks = retrieve(question)
    context = "\n".join(context_chunks)

    prompt = f"""
    Answer the question using only the context below.

    If the answer is not present in the context,
    say: I don't know based on the provided context.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    result = generator(prompt, max_new_tokens=100)
    return result[0]["generated_text"]



if __name__ == "__main__":
    question = input("Ask a question: ")
    answer = generate_answer(question)
    print("\nAnswer:")
    print(answer)
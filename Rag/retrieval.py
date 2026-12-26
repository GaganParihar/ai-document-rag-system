from embeddings import model, index, chunks
import numpy as np
import faiss

def search_documents(query, top_k=3, threshold=None):

    # Convert query into embedding
    query_vector = model.encode(
        [query],
        convert_to_numpy=True
    )
    query_vector = np.asarray(
        query_vector,
        dtype="float32"
    )

    faiss.normalize_L2(query_vector)

    # Search
    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        score = float(score)

        if threshold is not None and score < threshold:
            continue

        results.append({
            "text": chunks[idx]["text"],
            "metadata": chunks[idx]["metadata"],
            "score": score
        })

    return results


if __name__ == "__main__":
    query = input("Ask your question: ")
    results = search_documents(
        query,
        top_k=3
    )

    for result in results:
        print("\nSimilarity:", result["score"])
        print("Source:", result["metadata"])
        print("Text:", result["text"])
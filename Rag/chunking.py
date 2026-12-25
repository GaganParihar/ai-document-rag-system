from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    all_chunks = []

    for document in documents:

        chunks = splitter.split_text(document["text"])

        for index, chunk in enumerate(chunks):

            metadata = {
                "source": document["source"],
                "chunk_id": index
            }

            if "page" in document:
                metadata["page"] = document["page"]

            all_chunks.append({
                "text": chunk,
                "metadata": metadata
            })

    return all_chunks

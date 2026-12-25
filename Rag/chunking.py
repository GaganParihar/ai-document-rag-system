def token_chunking(text, tokenizer, chunk_size=100):
    tokens = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    chunks = []
    for i in range(0, len(tokens), chunk_size):
        chunk_tokens = tokens[i:i + chunk_size]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)
    return chunks
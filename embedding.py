import ollama
def get_embedding(text: str) -> list[float]:
    # Dùng model chuyên dụng nomic-embed-text
    response = ollama.embeddings(model='nomic-embed-text', prompt=text)
    return response['embedding']

def split_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunk = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk.append(text[start:end].replace('\n', ' '))
        start += chunk_size - overlap
    return chunk

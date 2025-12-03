import numpy as np
import tqdm
import pickle
import os
from embedding import get_embedding
from helper import cosine_similarity
from chunking import split_text

class VectorDB:
    def __init__(self, pdf_text: str = None, cache_path: str = "vector_db.pkl"):
        """
        Nếu pdf_text != None:
            - Nếu cache tồn tại -> load
            - Nếu không -> tạo vector DB rồi lưu
        Nếu pdf_text = None:
            - Tạo instance rỗng
        """
        self.data = []
        self.cache_path = cache_path

        if pdf_text:
            if os.path.exists(cache_path):
                print("📂 Đang load vector DB từ cache...")
                self.load(cache_path)
            else:
                print("🚀 Chưa có cache, đang tạo vector DB...")
                self.create_vector_db(pdf_text)
                self.save(cache_path)

    # ------------------------------
    #  Core RAG functions
    # ------------------------------

    def search(self, query: str, topk=1) -> list[tuple[float, str]]:
        query_vector = np.array(get_embedding(query))
        scores = []
        for entry in self.data:
            score = cosine_similarity(query_vector, entry["vector"])
            scores.append((score, entry["text"]))
        scores.sort(reverse=True, key=lambda x: x[0])
        return scores[:topk]

    def create_vector_db(self, text: str) -> list[dict]:
        chunks = split_text(text)
        for chunk in tqdm.tqdm(chunks, desc="Tạo vector database", unit="chunk"):
            vector = np.array(get_embedding(chunk))
            self.data.append({"text": chunk, "vector": vector})
        return self.data

    # ------------------------------
    #  Save / Load functions
    # ------------------------------

    def save(self, path: str = None):
        """Lưu self.data xuống file pickle."""
        path = path or self.cache_path
        with open(path, "wb") as f:
            pickle.dump(self.data, f)
        print(f"💾 Đã lưu vector DB vào: {path}")

    def load(self, path: str = None):
        """Load self.data từ file pickle."""
        path = path or self.cache_path
        with open(path, "rb") as f:
            self.data = pickle.load(f)
        print(f"📁 Đã load vector DB từ: {path}")

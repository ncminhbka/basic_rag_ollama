import numpy as np
import ollama
def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def generate_answer(question: str, context: str) -> str:
    prompt = f"""
    Dựa vào thông tin được cung cấp dưới đây:
    ---
    {context}
    ---
    Hãy trả lời câu hỏi: {question}
    Lưu ý: Chỉ trả lời dựa trên thông tin đã cho. Nếu không có thông tin, hãy nói "Tôi không biết".
    """
    response = ollama.chat(model="gemma3:1b", messages=[{"role": "user", "content": prompt}])
    return response['message']['content']
from extract_text import extract_text_from_pdf
from vector_db import VectorDB
from helper import generate_answer
import os
import pickle


CACHE_PATH = "vector_db.pkl"

# Load and extract text from the PDF
pdf_path = "pdf/Học phí HUST.pdf"  # Replace with your PDF file path
pdf_text = extract_text_from_pdf(pdf_path)
print("Độ dài văn bản:", len(pdf_text))



import time
start_time = time.time()
vector_db = VectorDB(pdf_text, cache_path=CACHE_PATH)
print(f"✅ Tạo xong vector db! Thời gian: {time.time() - start_time:.2f}s")



# Example search
query = '''Mức học phí đối với các học phần học quá thời gian thiết kế của chương trình đào tạo 
được tính bằng 1,5 lần mức học phí chương trình đào tạo chuẩn. Đối với học viên phải gia 
hạn thời gian học tập, mức học phí là'''

results = vector_db.search(query, topk=3)
print(f"🔎 Kết quả tìm kiếm cho truy vấn: '{query}'")
for score, text in results:
    print(f"Score: {score:.4f}\nText: {text}\n---")



# Generate answer based on top search results
top_context = "\n".join([text for _, text in results])
print("Model đang tạo câu trả lời...")
answer = generate_answer(query, top_context)
print("🤖 Câu trả lời:")
print(answer)



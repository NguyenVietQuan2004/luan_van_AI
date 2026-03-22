# API này nhận vào một markdown trả ra một json tóm tắt và deadline nếu có

from fastapi import FastAPI, UploadFile, File, HTTPException
from langchain_groq import ChatGroq
import json

# --- CONFIG ---
FINAL_LLM_MODEL = "llama-3.3-70b-versatile"

# =========================================================================
# 1. Khởi tạo LLM
# =========================================================================
llm = ChatGroq(
    model=FINAL_LLM_MODEL,
    temperature=0.0,
    groq_api_key=GROQ_API_KEY
)

# =========================================================================
# 2. Chunk text nếu quá dài
# =========================================================================
def chunk_text(text, chunk_size=5000, overlap=300):
    lines = text.split("\n")
    chunks = []
    curr_chunk = []
    curr_len = 0
    for line in lines:
        curr_chunk.append(line)
        curr_len += len(line)
        if curr_len >= chunk_size:
            chunks.append("\n".join(curr_chunk))
            # overlap
            curr_chunk = curr_chunk[-overlap//max(1,len(line)):]
            curr_len = sum(len(l) for l in curr_chunk)
    if curr_chunk:
        chunks.append("\n".join(curr_chunk))
    return chunks

# =========================================================================
# 3. Tạo prompt cho mỗi chunk
# =========================================================================
def build_chunk_prompt(chunk_text):
    return f"""
Bạn là trợ lý phân tích tài liệu tiếng Việt.

Nhiệm vụ:
1. Nếu trong đoạn này có nhắc đến deadline/hạn chót → trích ra chính xác.
   - Nếu tìm thấy deadline, **luôn format về dạng**: "xx giờ xx ngày xx tháng xx năm".
   - Nếu không có deadline, trả "null".
   - Không suy đoán, chỉ lấy thông tin có trong đoạn.
2. Tóm tắt nội dung đoạn này ngắn gọn.

Trả về JSON với format:
{{
    "deadline": "...",
    "summary": "..."
}}

Đoạn văn:
\"\"\"{chunk_text}\"\"\"
"""

# =========================================================================
# 4. Xử lý từng chunk
# =========================================================================
def process_chunks_with_groq(chunks):
    results = []
    for i, chunk in enumerate(chunks,1):
        prompt = build_chunk_prompt(chunk)
        try:
            resp = llm.invoke(prompt)
            content = resp.content.strip()
            try:
                data = json.loads(content)
            except:
                data = {"deadline": "null", "summary": content}
            results.append(data)
        except Exception as e:
            results.append({"deadline": "null", "summary": ""})
    return results

# =========================================================================
# 5. Merge kết quả từ các chunk
# =========================================================================
def merge_chunk_results(results):
    final_deadline = None
    summaries = []
    for r in results:
        if r.get("deadline") and r["deadline"].lower() != "null" and not final_deadline:
            final_deadline = r["deadline"]
        summaries.append(r.get("summary",""))
    final_summary = ". ".join(summaries)
    return {"deadline": final_deadline or "null", "summary": final_summary}

# =========================================================================
# 6. Khởi tạo FastAPI
# =========================================================================
app = FastAPI(title="Deadline & Summary Extractor API")

@app.post("/extract")
async def extract_file(file: UploadFile = File(...)):
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="Chỉ hỗ trợ file .txt hoặc .md")
    text = (await file.read()).decode("utf-8")
    chunks = chunk_text(text)
    chunk_results = process_chunks_with_groq(chunks)
    final_result = merge_chunk_results(chunk_results)
    return final_result
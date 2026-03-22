import os
import json
import tempfile
import shutil
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ────────────────────────────────────────────────
# Import phần PDF pipeline (giữ nguyên)
# ────────────────────────────────────────────────
from ocr.helpers.agent1 import VLMAnalyzer  
from ocr.helpers.crop import LayoutRegionCropper
from ocr.helpers.get_regions import PDFOCRProcessor
from pdf2image import convert_from_path
from ocr.helpers.layout_vm import PDFLayoutProcessor
from ocr.helpers.reading_order import LayoutReaderOrdering
from fastapi.middleware.cors import CORSMiddleware

# ────────────────────────────────────────────────
# Import phần LLM + python-docx
# ────────────────────────────────────────────────
from langchain_groq import ChatGroq
from docx import Document  # Thêm để xử lý .docx

# ────────────────────────────────────────────────
# CONFIG
# ────────────────────────────────────────────────
POPPLER_PATH = r"C:\Users\ADMIN\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin"
DPI = 200
MIN_CONFIDENCE = 0.40
DEFAULT_PADDING = 15
VLM_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
FINAL_LLM_MODEL = "llama-3.3-70b-versatile"

llm = ChatGroq(
    model=FINAL_LLM_MODEL,
    temperature=0.0,
    groq_api_key=GROQ_API_KEY
)

app = FastAPI(
    title="PDF / DOCX / Text → Markdown + Deadline + Summary API",
    description="Hỗ trợ PDF (OCR + layout), DOCX (text extract), TXT/MD → tóm tắt + deadline",
    version="0.3.0"
)
origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,  # Hoặc ["*"] để tạm cho tất cả origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
class ExtractionResult(BaseModel):
    markdown: Optional[str] = None
    deadline: str
    summary: str
    status: str
    pages_processed: Optional[int] = None
    tables_found: Optional[int] = None
    figures_found: Optional[int] = None
    error: Optional[str] = None

# ────────────────────────────────────────────────
# Hàm hỗ trợ (giữ nguyên)
# ────────────────────────────────────────────────

def format_ordered_text(ordered_text): 
    return "\n".join(item['text'].strip() for item in ordered_text if item['text'].strip())

def table_to_markdown(table_data):
    if not table_data or "column_headers" not in table_data:
        return "[Bảng không hợp lệ]\n"
    headers = table_data.get("column_headers", [])
    rows = table_data.get("rows", [])
    if not headers:
        return "[Không có header]\n"
    
    md = "| " + " | ".join(str(h) for h in headers) + " |\n"
    md += "| " + ("--- | " * len(headers)) + "\n"
    for row in rows:
        values = [str(row.get("row_label", ""))] if row.get("row_label") else []
        values += [str(v) if v is not None else "-" for v in row.get("values", [])]
        while len(values) < len(headers):
            values.append("-")
        md += "| " + " | ".join(values) + " |\n"
    return md

def overlaps(box1, box2):
    x1, y1, x2, y2 = box1
    bx1, by1, bx2, by2 = box2
    return not (x2 < bx1 or x1 > bx2 or y2 < by1 or y1 > by2)

def filter_non_table_text(ordered_text_all, regions_per_page, table_keys, figure_keys, page_num=None):
    filtered = []
    table_bboxes = []
    figure_bboxes = []

    # Thu thập bbox của table và figure cùng trang nếu page_num được truyền
    for p_num, regions in regions_per_page.items():
        if page_num is not None and p_num != page_num:
            continue
        for region in regions:
            key = f"page{p_num}_region{region.region_id}"
            if key in table_keys:
                x1, y1, x2, y2 = region.bbox
                table_bboxes.append((x1, y1, x2, y2))
            elif key in figure_keys:
                x1, y1, x2, y2 = region.bbox
                figure_bboxes.append((x1, y1, x2, y2))

    def overlaps(box1, box2):
        x1, y1, x2, y2 = box1
        bx1, by1, bx2, by2 = box2
        return not (x2 < bx1 or x1 > bx2 or y2 < by1 or y1 > by2)

    for item in ordered_text_all:
        if page_num is not None and item.get('page') != page_num:
            continue
        item_bbox = item['bbox']
        if not any(overlaps(item_bbox, b) for b in table_bboxes + figure_bboxes):
            filtered.append(item)

    print(f"Lọc bỏ {len(ordered_text_all) - len(filtered)} dòng text thuộc table/figure")
    return filtered



def chunk_text(text, chunk_size=5000, overlap=300):
    lines = text.split("\n")
    chunks, curr_chunk, curr_len = [], [], 0
    for line in lines:
        curr_chunk.append(line)
        curr_len += len(line)
        if curr_len >= chunk_size:
            chunks.append("\n".join(curr_chunk))
            curr_chunk = curr_chunk[- (overlap // max(1, len(line))):] if overlap > 0 else []
            curr_len = sum(len(l) for l in curr_chunk)
    if curr_chunk:
        chunks.append("\n".join(curr_chunk))
    return chunks

def build_chunk_prompt(chunk_text: str) -> str:
    return f"""
Bạn là trợ lý phân tích tài liệu tiếng Việt.

Nhiệm vụ:
1. Nếu trong đoạn này có nhắc đến deadline/hạn chót → trích ra chính xác.
   - Format về dạng: "ngày dd tháng mm năm yyyy"
   - Nếu không có → trả "null"
   - Không suy đoán, chỉ lấy thông tin có trong đoạn
2. Tóm tắt nội dung đoạn này ngắn gọn, mạch lạc.
    - Giữ lại các thông tin quan trọng: mục đích văn bản, hoạt động chính, thời gian, địa điểm, đối tượng tham gia (nếu có).
    - Không thêm thông tin ngoài văn bản.
Trả về JSON:
{{
    "deadline": "... hoặc null",
    "summary": "..."
}}

Đoạn văn:
\"\"\"{chunk_text}\"\"\"
"""

def process_chunks_with_llm(chunks):
    results = []
    for chunk in chunks:
        try:
            resp = llm.invoke(build_chunk_prompt(chunk))
            content = resp.content.strip()
            try:
                data = json.loads(content)
            except:
                data = {"deadline": "null", "summary": content}
            results.append(data)
        except:
            results.append({"deadline": "null", "summary": ""})
    return results

def merge_chunk_results(results):
    final_deadline = None
    summaries = []
    for r in results:
        dl = r.get("deadline")
        if dl and dl.lower() != "null" and not final_deadline:
            final_deadline = dl
        summaries.append(r.get("summary", "").strip())
    return {
        "deadline": final_deadline or "null",
        "summary": ". ".join(s for s in summaries if s).strip()
    }

# ────────────────────────────────────────────────
# Hàm xử lý PDF (giữ nguyên logic cũ)
# ────────────────────────────────────────────────

def process_pdf_to_markdown(pdf_path: str) -> dict:
    ocr_processor = PDFOCRProcessor(
        pdf_path=pdf_path,
        poppler_path=POPPLER_PATH,
        lang="en",  # đổi "vie" nếu cần OCR tiếng Việt
        use_angle_cls=False,
        show_log=False
    )
    ocr_results = ocr_processor.run()

    layout_reader = LayoutReaderOrdering()
    ordered_text_all = []
    pages = convert_from_path(pdf_path, dpi=DPI, poppler_path=POPPLER_PATH)

    for page_num, page_regions in enumerate(ocr_results["per_page"], 1):
        if not page_regions:
            continue
        reading_order = layout_reader.get_reading_order(page_regions)
        ordered_text = layout_reader.get_ordered_text(page_regions, reading_order)
        for item in ordered_text:
            item['page'] = page_num
        ordered_text_all.extend(ordered_text)

    layout_processor = PDFLayoutProcessor(
        pdf_path=pdf_path,
        poppler_path=POPPLER_PATH,
        model_name="PP-DocLayout-L",
        dpi=DPI,
        min_confidence=MIN_CONFIDENCE
    )
    layout_processor.run()
    regions_per_page = {page: data['regions'] for page, data in layout_processor.all_layout_results.items()}

    cropper = LayoutRegionCropper(
        pdf_path=pdf_path,
        poppler_path=POPPLER_PATH,
        layout_regions_per_page=regions_per_page,
        dpi=DPI,
        default_padding=DEFAULT_PADDING
    )

    analyzer = VLMAnalyzer(
        model_name=VLM_MODEL,
        temperature=0.0,
        groq_api_key=GROQ_API_KEY
    )

    all_cropped = {}
    global_offset = 0

    for page in sorted(regions_per_page.keys()):
        cropper.process_page(page, padding=DEFAULT_PADDING)
        page_cropped = cropper.get_cropped_dict(page)
        
        normalized = {}
        for k, v in page_cropped.items():
            try:
                rid_int = int(k)           # thử convert
                normalized[rid_int] = v
            except (ValueError, TypeError):
                print(f"[SKIP] Bỏ qua key không convert được sang int: {k!r} (trang {page})")
                # Không thêm vào normalized nếu không phải rid số
                # hoặc: normalized[k] = v   # nếu bạn muốn giữ key lạ

        for rid, data in normalized.items():
            try:
                rid_int = int(rid)         # đảm bảo rid là số
                global_rid = global_offset + rid_int
                all_cropped[global_rid] = data.copy()
                all_cropped[global_rid]['page'] = page
                all_cropped[global_rid]['original_type'] = data.get('type', 'unknown')
            except (ValueError, TypeError):
                print(f"[SKIP] Bỏ qua rid không phải số: {rid!r} (trang {page})")

        global_offset += 1000

    analyzer.set_cropped_regions(all_cropped)

    extracted_data = {"text": "", "tables": {}, "figures": {}, "pages": {}}
    global_offset = 0

    for page_num, regions in regions_per_page.items():
        page_info = {"tables": [], "figures": []}
        extracted_data["pages"][page_num] = page_info

        for region in regions:
            rid = region.region_id
            rtype = region.region_type.lower()
            if rtype not in ["table", "chart", "figure", "image", "text_block", "logo", "stamp"]:
                continue

            try:
                global_rid = global_offset + rid
                raw = analyzer.auto_analyze(global_rid)
                parsed = analyzer.parse_json_safe(raw)
                key = f"page{page_num}_region{rid}"

                if rtype == "table":
                    extracted_data["tables"][key] = {
                        "page": page_num, "type": rtype, "conf": round(region.confidence, 3), "data": parsed
                    }
                    page_info["tables"].append(rid)
                else:
                    extracted_data["figures"][key] = {
                        "page": page_num, "type": rtype, "conf": round(region.confidence, 3), "data": parsed
                    }
                    page_info["figures"].append(rid)
            except:
                pass
        global_offset += 1000

    table_keys = list(extracted_data["tables"].keys())
    figure_keys = list(extracted_data["figures"].keys())
    filtered_text_all = []
    for page_num in sorted(regions_per_page):
        page_filtered = filter_non_table_text(ordered_text_all, regions_per_page, table_keys, figure_keys,page_num)
        filtered_text_all.extend(page_filtered)

    clean_text = format_ordered_text(filtered_text_all)
    extracted_data["text"] = clean_text

    # Build Markdown (giữ nguyên format)
    md_lines = ["# Nội dung trích xuất từ PDF\n", "## Văn bản chính\n", "```\n" + clean_text + "\n```\n"]

    if extracted_data["tables"]:
        md_lines.append("## Các bảng\n")
        for k, tbl in extracted_data["tables"].items():
            md_lines.extend([
                f"### Bảng {k} (trang {tbl.get('page','?')}, conf {tbl.get('conf','?')})\n",
                table_to_markdown(tbl.get("data", {})),
                "\n"
            ])

    if extracted_data["figures"]:
        md_lines.append("## Hình ảnh / Logo / Dấu / Chữ ký\n")
        for k, fig in extracted_data["figures"].items():
            d = fig.get("data", {})
            line = f"- **{k}** (trang {fig.get('page','?')}, type: {fig.get('type','?')}, conf {fig.get('conf','?')}): "
            if "error" in d:
                line += f"[Lỗi] {d['error']}"
            else:
                line += f"**Mô tả**: {d.get('description', 'Không mô tả')}"
                txt = d.get("extracted_text", "")[:400]
                if txt.strip():
                    line += f"  **Văn bản**: {txt}{'...' if len(d.get('extracted_text','')) > 400 else ''}"
            md_lines.extend([line, ""])

    markdown = "\n".join(md_lines)

    return {
        "markdown": markdown,
        "clean_text_for_llm": clean_text,
        "pages_processed": len(regions_per_page),
        "tables_found": len(extracted_data["tables"]),
        "figures_found": len(extracted_data["figures"])
    }

# ────────────────────────────────────────────────
# Hàm mới: Xử lý DOCX → trích text sạch (giữ cấu trúc cơ bản)
# ────────────────────────────────────────────────

def extract_text_from_docx(docx_path: str) -> str:
    doc = Document(docx_path)
    full_text = []

    # Trích đoạn văn bản (paragraphs)
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text.strip())

    # Trích text từ bảng (nếu có)
    for table in doc.tables:
        for row in table.rows:
            row_text = []
            for cell in row.cells:
                cell_text = cell.text.strip().replace('\n', ' ').replace('\r', ' ')
                if cell_text:
                    row_text.append(cell_text)
            if row_text:
                full_text.append(" | ".join(row_text))

    return "\n\n".join(full_text)

# ────────────────────────────────────────────────
# Endpoint chính
# ────────────────────────────────────────────────

@app.post("/extract", response_model=ExtractionResult)
async def extract_document(file: UploadFile = File(...)):
    filename = file.filename.lower()
    supported = (".pdf", ".docx", ".txt", ".md")

    if not any(filename.endswith(ext) for ext in supported):
        raise HTTPException(400, detail="Chỉ hỗ trợ .pdf, .docx, .txt, .md")

    suffix = ".pdf" if filename.endswith(".pdf") else ".docx" if filename.endswith(".docx") else ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        if filename.endswith(".pdf"):
            pdf_result = process_pdf_to_markdown(temp_path)
            text_to_process = pdf_result["clean_text_for_llm"]
            md_content = pdf_result["markdown"]
            pages = pdf_result["pages_processed"]
            tables = pdf_result["tables_found"]
            figures = pdf_result["figures_found"]

        elif filename.endswith(".docx"):
            text_to_process = extract_text_from_docx(temp_path)
            md_content = f"# Nội dung trích xuất từ DOCX\n\n```\n{text_to_process}\n```"
            pages = tables = figures = None

        else:  # .txt hoặc .md
            with open(temp_path, encoding="utf-8") as f:
                text_to_process = f.read().strip()
            md_content = text_to_process
            pages = tables = figures = None

        # Phần chung: LLM xử lý deadline + summary
        chunks = chunk_text(text_to_process)
        chunk_results = process_chunks_with_llm(chunks)
        final = merge_chunk_results(chunk_results)

        return JSONResponse(content={
            "markdown": md_content,
            "deadline": final["deadline"],
            "summary": final["summary"],
            "status": "success",
            "pages_processed": pages,
            "tables_found": tables,
            "figures_found": figures,
        })

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "markdown": None,
                "deadline": "null",
                "summary": "",
                "status": "error",
                "error": str(e),
                "pages_processed": None,
                "tables_found": None,
                "figures_found": None,
            }
        )

    finally:
        try:
            os.unlink(temp_path)
        except:
            pass

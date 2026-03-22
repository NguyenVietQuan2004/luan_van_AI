import tempfile
import shutil
from typing import Optional
from groq import Groq
import os
import json
from datetime import datetime
from docx.enum.text import WD_LINE_SPACING
from collections import defaultdict
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ocr.helpers.agent1 import VLMAnalyzer  
from ocr.helpers.crop import LayoutRegionCropper
from ocr.helpers.get_regions import PDFOCRProcessor
from pdf2image import convert_from_path
from ocr.helpers.layout_vm import PDFLayoutProcessor
from ocr.helpers.reading_order import LayoutReaderOrdering
from fastapi.middleware.cors import CORSMiddleware
from langchain_groq import ChatGroq
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
from io import BytesIO
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
# ────────────────────────────────────────────────
# Import phần LLM + python-docx
# ────────────────────────────────────────────────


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

# def overlaps(box1, box2):
#     x1, y1, x2, y2 = box1
#     bx1, by1, bx2, by2 = box2
#     return not (x2 < bx1 or x1 > bx2 or y2 < by1 or y1 > by2)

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






# set API KEY

class RequestData(BaseModel):
    fullString: str
    structure: str 


@app.post("/classify-meeting")
def classify_meeting(data: RequestData):
    prompt = f"""
Bạn là hệ thống phân tích biên bản cuộc họp.

Nhiệm vụ:
1. Nhận danh sách các đoạn văn của cuộc họp.
2. Dựa vào cấu trúc heading.
3. Xác định mỗi đoạn văn thuộc heading nào.


QUY TẮC:
- Mỗi đoạn văn chỉ thuộc 1 heading.
- Không tạo heading mới.
- Kết quả trả về JSON.
- Giữ thứ tự các heading
- Giữ nguyên format của heading và các metadata của nó

CẤU TRÚC HEADING:
{data.structure}

DANH SÁCH ĐOẠN VĂN:
{data.fullString}

OUTPUT JSON FORMAT:

[
  {{
    "text": "...",
    "heading": {{
        "id": "...",
        "title": "...",
        "type": "...",
        "level": "..."
    }}
  }}
]

Chỉ trả JSON.
"""

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Bạn là chuyên gia xử lý văn bản hành chính."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    result = completion.choices[0].message.content

    try:
        return json.loads(result)
    except:
        return {"raw_output": result}
        # meta-llama/llama-4-scout-17b-16e-instruct




















class HeadingItem(BaseModel):
    id: str
    title: str
    type: str
    level: int

class ClassifiedItem(BaseModel):
    text: str
    heading: HeadingItem

class CreateDocRequest(BaseModel):
    coQuanChuQuan: str
    coQuanToChuc: str
    so: str
    tenCuocHop: str
    thoiGianBatDau: str
    diaDiem: str
    thanhPhanThamDu: str
    chuTri: str
    thuKy: str
    ketThucNgayGio: str
    classified: List[ClassifiedItem]

@app.post("/create-docx")
async def create_docx(data: CreateDocRequest):
    doc = Document()

    # Lề chuẩn hành chính
    section = doc.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(3)
    section.right_margin = Cm(1.5)

    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)
    doc.styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')

    # HEADER TABLE 2 CỘT
    # HEADER TABLE 2 CỘT - chỉ chứa tên cơ quan + quốc hiệu + gạch chân
    header_table = doc.add_table(rows=1, cols=2)
    header_table.autofit = False

    left_cell = header_table.cell(0, 0)
    right_cell = header_table.cell(0, 1)

    # Set chiều rộng cột (tổng ≈ 15 cm để vừa lề)
    left_cell.width = Cm(6)   # 4 phần
    right_cell.width = Cm(10)  # 6 phần

    # Bên trái: Tên cơ quan chủ quản + cơ quan tổ chức + gạch chân ngắn dưới cơ quan tổ chức
    p_left = left_cell.paragraphs[0]
    p_left.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run1 = p_left.add_run(f"{data.coQuanChuQuan.upper()}\n")
    # run1.bold = True

    run2 = p_left.add_run(data.coQuanToChuc.upper())
    run2.bold = True

    # Bên phải: Quốc hiệu + khẩu hiệu + gạch chân ngắn
    p_right = right_cell.paragraphs[0]
    p_right.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run_qh = p_right.add_run("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n")
    run_qh.bold = True

    run_kh = p_right.add_run("Độc lập – Tự do – Hạnh phúc")
    run_kh.bold = True

    # Tạo table 1 hàng 1 cột cho Số + Ngày
    header_table = doc.add_table(rows=1, cols=2)
    header_table.autofit = False

    left_cell = header_table.cell(0, 0)
    right_cell = header_table.cell(0, 1)

    # Set chiều rộng cột (tổng ≈ 15 cm để vừa lề)
    left_cell.width = Cm(6)   # 4 phần
    right_cell.width = Cm(10)  # 6 phần

    # Bên trái: Tên cơ quan chủ quản + cơ quan tổ chức + gạch chân ngắn dưới cơ quan tổ chức
    p_left = left_cell.paragraphs[0]
    p_left.alignment = WD_ALIGN_PARAGRAPH.LEFT

    p_left.add_run(f"Số: {data.so}")

    p_right = right_cell.paragraphs[0]
    p_right.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    # Lấy ngày hiện tại
    now = datetime.now()

    # Format kiểu "ngày 13 tháng 3 năm 2026"
    ngay_thang_nam = f"... ....... ,ngày {now.day} tháng {now.month} năm {now.year}"

    # Thêm vào doc
    run_ngay = p_right.add_run(f"{ngay_thang_nam}")
    run_ngay.italic = True
    doc.add_paragraph()

    # TIÊU ĐỀ BIÊN BẢN
    p_bb = doc.add_paragraph("BIÊN BẢN")
    p_bb.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bb.runs[0].bold = True
    p_bb.runs[0].font.size = Pt(14)

    p_ten = doc.add_paragraph(data.tenCuocHop.upper())
    p_ten.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ten.runs[0].bold = True


    # PHẦN THÔNG TIN (sát mẫu: label + giá trị, không chấm lửng dài)
    doc.add_paragraph(f"Thời gian bắt đầu: {data.thoiGianBatDau}")
    doc.add_paragraph(f"Địa điểm: {data.diaDiem}")
    doc.add_paragraph(f"Thành phần tham dự: {data.thanhPhanThamDu}")
    doc.add_paragraph(f"Chủ trì (chủ tọa): {data.chuTri}")
    doc.add_paragraph(f"Thư ký (người ghi biên bản): {data.thuKy}")

    doc.add_paragraph("Nội dung (theo diễn biến cuộc họp/hội nghị/hội thảo):")


    # Hàm parse id "2.9" -> [2,9] để sort đúng số học
    def parse_id(id_str):
        return [int(x) for x in id_str.split(".")]

    # Step 1: sắp xếp tất cả item theo id tăng dần
    sorted_items = sorted(data.classified, key=lambda x: parse_id(x.heading.id))

    # Step 2: gom text theo heading, vẫn giữ thứ tự id
    grouped = defaultdict(list)
    for item in sorted_items:
        key = (item.heading.level, item.heading.title)
        grouped[key].append(item.text.strip())

    # Step 3: khởi tạo counters cho số thứ tự phân cấp
    level_counters = {}

    # Step 4: duyệt sorted_items để in theo thứ tự id
    used_keys = set()  # để không lặp heading
    for item in sorted_items:
        level = item.heading.level
        title = item.heading.title
        key = (level, title)

        if key in used_keys:
            # chỉ in text tiếp theo, không in heading nữa
            t = item.text.strip()
            if t:
                t = t[0].upper() + t[1:]
            p_text = doc.add_paragraph(t)
            p_text.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_text.runs[0].font.size = Pt(12)
            continue

        used_keys.add(key)

        # cập nhật counters
        if level not in level_counters:
            level_counters[level] = 0
        level_counters[level] += 1
        # reset các level con
        for l in range(level + 1, max(level_counters.keys()) + 1):
            level_counters[l] = 0

        numbering = ".".join(str(level_counters[l]) for l in range(1, level + 1) if l in level_counters)

        # in heading
        p_h = doc.add_paragraph(f"{numbering}. {title}")
        p_h.runs[0].bold = True
        p_h.runs[0].font.size = Pt(13 if level == 1 else 12)
        p_h.alignment = WD_ALIGN_PARAGRAPH.LEFT

        # in tất cả text cùng heading
        for t in grouped[key]:
            if t:
                t = t[0].upper() + t[1:]
            p_text = doc.add_paragraph(t)
            p_text.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_text.runs[0].font.size = Pt(12)
    # KẾT THÚC
    doc.add_paragraph(f"Cuộc họp (hội nghị, hội thảo) kết thúc vào {data.ketThucNgayGio}.")

    doc.add_paragraph()

        # ===== Bảng ký tên =====
    sign_table = doc.add_table(rows=1, cols=2)
    sign_table.autofit = False

    # --- Bên trái: Thư ký ---
    left_sign = sign_table.cell(0, 0)
    p_left_sign = left_sign.paragraphs[0]
    p_left_sign.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run_left = p_left_sign.add_run("THƯ KÝ\n")   # viết hoa
    run_left.bold = True
    run_left.font.size = Pt(12)

    run_left2 = p_left_sign.add_run("(Chữ ký)\n\n")  # giữ chữ thường
    run_left2.font.size = Pt(12)
    run_left2.italic = True
    doc.add_paragraph()

    run_left3 = p_left_sign.add_run("HỌ VÀ TÊN\n")  # viết hoa
    run_left3.bold = True
    run_left3.font.size = Pt(12)

    # Tên người
    run_left_name = p_left_sign.add_run(data.thuKy.upper())
    run_left_name.font.size = Pt(12)
    run_left_name.bold = False  # tên người in thường đậm hay không tùy bạn

    # --- Bên phải: Chủ tọa ---
    right_sign = sign_table.cell(0, 1)
    p_right_sign = right_sign.paragraphs[0]
    p_right_sign.alignment = WD_ALIGN_PARAGRAPH.CENTER

    run_right = p_right_sign.add_run("CHỦ TỌA\n")   # viết hoa
    run_right.bold = True
    run_right.font.size = Pt(12)

    run_right2 = p_right_sign.add_run("(Chữ ký, dấu nếu có)\n\n")  # giữ chữ thường
    run_right2.font.size = Pt(12)
    run_right2.italic = True

    doc.add_paragraph()

    run_right3 = p_right_sign.add_run("HỌ VÀ TÊN\n")  # viết hoa
    run_right3.bold = True
    run_right3.font.size = Pt(12)

    # Tên người
    run_right_name = p_right_sign.add_run(data.chuTri.upper())
    run_right_name.font.size = Pt(12)
    run_right_name.bold = False

    # NƠI NHẬN
    p_nr = doc.add_paragraph("Nơi nhận:")
    p_nr.runs[0].bold = True
    doc.add_paragraph("...")


    for para in doc.paragraphs:
        para.paragraph_format.space_before = Pt(6)
        para.paragraph_format.space_after = Pt(6)
        para.paragraph_format.line_spacing = 1.2
        para.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    # Xuất file
    f = BytesIO()
    doc.save(f)
    f.seek(0)

    return StreamingResponse(
        f,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": "attachment; filename=BienBan.docx"}
    )

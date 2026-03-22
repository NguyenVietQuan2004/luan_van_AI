# pdf_to_markdown_api.py
import os
import json
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
import tempfile
import shutil

# Các import của bạn (giữ nguyên)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from ocr.helpers.agent1 import VLMAnalyzer  
from ocr.helpers.crop import LayoutRegionCropper
from ocr.helpers.get_regions import PDFOCRProcessor
from pdf2image import convert_from_path
from ocr.helpers.layout_vm import PDFLayoutProcessor
from ocr.helpers.reading_order import LayoutReaderOrdering

# ────────────────────────────────────────────────
# CONFIG (có thể đưa ra env hoặc config file sau này)
# ────────────────────────────────────────────────
POPPLER_PATH = r"C:\Users\ADMIN\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin"
DPI = 200
MIN_CONFIDENCE = 0.40
DEFAULT_PADDING = 15
VLM_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
FINAL_LLM_MODEL = "llama-3.3-70b-versatile"  # không dùng ở đây nhưng giữ lại cho tương lai

app = FastAPI(
    title="PDF → Markdown API",
    description="Trích xuất nội dung PDF → Markdown (text + table + figure description)",
    version="0.1.0"
)

class MarkdownResponse(BaseModel):
    markdown: str
    status: str
    pages_processed: int
    tables_found: int
    figures_found: int
    error: Optional[str] = None

def format_ordered_text(ordered_text): 
    return "\n".join([f"{item['text'].strip()}" for item in ordered_text if item['text'].strip()])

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
        values = []
        if row.get("row_label"):
            values.append(str(row.get("row_label", "")))
        for v in row.get("values", []):
            values.append(str(v) if v is not None else "-")
        
        while len(values) < len(headers):
            values.append("-")
        
        md += "| " + " | ".join(values) + " |\n"
    
    return md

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


def process_pdf_to_markdown(pdf_path: str) -> dict:
    # =========================================================================
    # OCR & Reading Order
    # =========================================================================
    ocr_processor = PDFOCRProcessor(
        pdf_path=pdf_path,
        poppler_path=POPPLER_PATH,
        lang="en",  # thay đổi thành "vi" nếu cần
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

    # =========================================================================
    # Layout Detection
    # =========================================================================
    layout_processor = PDFLayoutProcessor(
        pdf_path=pdf_path,
        poppler_path=POPPLER_PATH,
        model_name="PP-DocLayout-L",
        dpi=DPI,
        min_confidence=MIN_CONFIDENCE
    )
    layout_processor.run()
    regions_per_page = {page: data['regions'] for page, data in layout_processor.all_layout_results.items()}

    # =========================================================================
    # Crop regions
    # =========================================================================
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
                normalized[int(k)] = v
            except:
                normalized[k] = v

        for rid, data in normalized.items():
            global_rid = global_offset + int(rid)
            all_cropped[global_rid] = data.copy()
            all_cropped[global_rid]['page'] = page
            all_cropped[global_rid]['original_type'] = data.get('type')

        global_offset += 1000

    analyzer.set_cropped_regions(all_cropped)

    # =========================================================================
    # Pre-analyze regions
    # =========================================================================
    extracted_data = {
        "text": "",
        "tables": {},
        "figures": {},
        "pages": {}
    }

    global_offset = 0
    for page_num, regions in regions_per_page.items():
        page_info = {"tables": [], "figures": []}
        extracted_data["pages"][page_num] = page_info

        for region in regions:
            rid = region.region_id
            rtype = region.region_type.lower()
            conf = region.confidence

            if rtype not in ["table", "chart", "figure", "image", "text_block", "logo", "stamp"]:
                continue

            try:
                global_rid = global_offset + rid
                raw_result = analyzer.auto_analyze(global_rid)
                parsed = analyzer.parse_json_safe(raw_result)
                key = f"page{page_num}_region{rid}"

                if rtype == "table":
                    extracted_data["tables"][key] = {
                        "page": page_num,
                        "type": rtype,
                        "conf": round(conf, 3),
                        "data": parsed
                    }
                    page_info["tables"].append(rid)
                else:
                    extracted_data["figures"][key] = {
                        "page": page_num,
                        "type": rtype,
                        "conf": round(conf, 3),
                        "data": parsed
                    }
                    page_info["figures"].append(rid)
            except Exception:
                pass  # bỏ qua lỗi từng region

        global_offset += 1000

    # =========================================================================
    # Lọc text không thuộc bảng/hình
    # =========================================================================
    table_keys = list(extracted_data["tables"].keys())
    figure_keys = list(extracted_data["figures"].keys())
    # filtered_text_all = filter_non_table_text(ordered_text_all, regions_per_page, table_keys, figure_keys)
    filtered_text_all = []
    for page_num in sorted(regions_per_page.keys()):
        filtered_page = filter_non_table_text(
            ordered_text_all,
            regions_per_page,
            table_keys,
            figure_keys,
            page_num=page_num
        )
        filtered_text_all.extend(filtered_page)
    # print("aaaaa",filtered_text_all)
    ordered_text_str_clean = format_ordered_text(filtered_text_all)
    # print("bb",ordered_text_str_clean)

    extracted_data["text"] = ordered_text_str_clean

    # =========================================================================
    # Build Markdown
    # =========================================================================
    md_lines = ["# Nội dung trích xuất từ PDF\n"]

    md_lines.append("## Văn bản chính (theo thứ tự đọc)\n")
    md_lines.append("```\n" + ordered_text_str_clean + "\n```\n")

    if extracted_data["tables"]:
        md_lines.append("## Các bảng\n")
        for key, tbl in extracted_data["tables"].items():
            md_lines.append(f"### Bảng {key} (trang {tbl.get('page','?')}, conf {tbl.get('conf','?')})\n")
            md_lines.append(table_to_markdown(tbl.get("data", {})))
            md_lines.append("\n")

    if extracted_data["figures"]:
        md_lines.append("## Hình ảnh / Logo / Dấu / Chữ ký\n")
        for key, fig in extracted_data["figures"].items():
            data = fig.get("data", {})
            md_lines.append(f"- **{key}** (trang {fig.get('page','?')}, type: {fig.get('type','?')}, conf {fig.get('conf','?')}):")
            if "error" in data:
                md_lines.append(f"  [Lỗi] {data['error']}")
            else:
                md_lines.append(f"  **Mô tả**: {data.get('description', 'Không có mô tả')}")
                txt = data.get("extracted_text", "")[:400]
                if txt.strip():
                    md_lines.append(f"  **Văn bản**: {txt}{'...' if len(data.get('extracted_text','')) > 400 else ''}")
            md_lines.append("")

    markdown_content = "\n".join(md_lines)

    return {
        "markdown": markdown_content,
        "pages_processed": len(regions_per_page),
        "tables_found": len(extracted_data["tables"]),
        "figures_found": len(extracted_data["figures"]),
    }

@app.post("/pdf-to-markdown", response_model=MarkdownResponse)
async def pdf_to_markdown(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, detail="Chỉ chấp nhận file .pdf")

    # Lưu tạm file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        temp_path = tmp.name

    try:
        result = process_pdf_to_markdown(temp_path)
        return JSONResponse(content={
            "markdown": result["markdown"],
            "status": "success",
            "pages_processed": result["pages_processed"],
            "tables_found": result["tables_found"],
            "figures_found": result["figures_found"],
        })
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "markdown": "",
                "status": "error",
                "error": str(e),
                "pages_processed": 0,
                "tables_found": 0,
                "figures_found": 0
            }
        )
    finally:
        try:
            os.unlink(temp_path)
        except:
            pass

# Để chạy: 
# uvicorn pdf_to_markdown_api:app --reload
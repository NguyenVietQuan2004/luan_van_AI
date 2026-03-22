from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq
import os
import json
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Cho phép frontend localhost truy cập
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

















from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List
from io import BytesIO
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn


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
    from datetime import datetime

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

    from collections import defaultdict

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
    from docx.enum.text import WD_LINE_SPACING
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
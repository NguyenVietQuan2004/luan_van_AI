from typing import Dict, Optional
import json
import re
from langchain_groq import ChatGroq
from langchain.schema import HumanMessage

class VLMAnalyzer:
    """
    Class phân tích hình ảnh vùng layout (chart, table, figure) bằng Vision-Language Model qua Groq API.
    """

    def __init__(
        self,
        model_name="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature: float = 0.0,
        groq_api_key: str = None
    ):
        if not groq_api_key:
            raise ValueError("Groq API key is required. Get it from: https://console.groq.com/keys")

        print(f"Khởi tạo VLM qua Groq: {model_name}")
        try:
            self.vlm = ChatGroq(
                model=model_name,
                temperature=temperature,
                api_key=groq_api_key
            )
        except Exception as e:
            raise RuntimeError(f"Không kết nối được với Groq: {str(e)}")

        self.cropped_regions: Optional[Dict[int, Dict]] = None

        self.CHART_ANALYSIS_PROMPT = """You are a Chart Analysis specialist.
Analyze this chart/figure image carefully and extract:

1. Chart Type (line, bar, column, pie, scatter, area, etc.)
2. Title (if visible)
3. X-axis: label and main tick values
4. Y-axis: label and main tick values
5. Key data points (important values: peaks, troughs, start/end, notable points)
6. Trends / overall pattern
7. Legend entries (if present)

Return ONLY valid JSON, no markdown, no explanation:
{
  "chart_type": "...",
  "title": "... or null",
  "x_axis": {"label": "...", "ticks": [...]},
  "y_axis": {"label": "...", "ticks": [...]},
  "key_data_points": [...],
  "trends": "...",
  "legend": [...]
}"""

        self.TABLE_ANALYSIS_PROMPT = """You are a Table Extraction specialist.
Extract ALL data from this table image accurately.

Rules:
- Preserve exact values, numbers, text
- Handle merged cells: repeat the value in every spanned cell
- Empty cells → null
- Multi-line headers → join with space or \\n
- Escape internal " with \"
- Do NOT add extra rows/columns

Return ONLY valid JSON, no markdown:
{
  "table_title": "... or null",
  "column_headers": ["...", "...", ...],
  "rows": [
    {"row_label": "... or null", "values": [val1, val2, ...]},
    ...
  ],
  "notes": "footnotes or source if any"
}"""
        self.IMG_ANALYSIS_PROMPT = """
Bạn là chuyên gia phân tích hình ảnh tài liệu tiếng Việt.

Nhiệm vụ: Mô tả chính xác, ngắn gọn và có cấu trúc nội dung của hình ảnh này.
Hình ảnh được crop từ một trang tài liệu (thường là PDF scan hoặc in ấn).

Yêu cầu trả về JSON hợp lệ, không thêm bất kỳ văn bản nào ngoài JSON:

{
  "type": "loại hình ảnh chính (chọn 1 trong các giá trị sau: 'logo', 'signature', 'stamp', 'handwritten_note', 'diagram', 'chart', 'table', 'photo', 'illustration', 'text_block', 'other')",
  "description": "mô tả ngắn gọn nội dung hình ảnh bằng tiếng Việt (2-4 câu)",
  "text_content": "toàn bộ văn bản có thể đọc được trong hình (nếu có), giữ nguyên tiếng Việt, sắp xếp theo thứ tự đọc tự nhiên",
  "key_elements": ["danh sách các yếu tố nổi bật, ví dụ: 'dấu đỏ tròn', 'chữ ký tay', 'mũi tên chỉ', 'biểu tượng trường đại học', ...]",
  "confidence": số từ 0.0 đến 1.0 (độ tin cậy của việc nhận diện nội dung),
  "is_relevant": true/false (hình ảnh này có chứa thông tin quan trọng liên quan đến nội dung chính của tài liệu không?)
}

Hướng dẫn quan trọng:
- Giữ nguyên tiếng Việt, không dịch sang tiếng Anh.
- Nếu là bảng hoặc biểu đồ → ưu tiên trích xuất cấu trúc (nhưng không cần chi tiết như analyze_table).
- Nếu chỉ là text block → đưa hết text vào "text_content".
- Nếu là logo, dấu, chữ ký → mô tả rõ hình dạng, màu sắc, vị trí nếu có thể suy ra.
- Nếu hình ảnh mờ, méo, hoặc không đọc được → ghi rõ trong description và đặt confidence thấp (< 0.5).
- Không bịa thêm thông tin không có trong hình.
- Trả về JSON thuần túy, không có ```json hay bất kỳ text nào khác.
"""

    def set_cropped_regions(self, cropped_regions: Dict[int, Dict]):
        self.cropped_regions = cropped_regions
        print(f"Đã load {len(cropped_regions)} vùng cropped.")
        print("Region IDs:", sorted(cropped_regions.keys()))

    def analyze_image(self, base64_image: str, prompt: str) -> str:
        if not base64_image:
            return "Error: No base64 image"

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_image}"}}
            ]
        )

        try:
            response = self.vlm.invoke([message])
            return response.content.strip()
        except Exception as e:
            return f"Error Groq VLM: {str(e)}"

    def analyze_chart(self, region_id: int) -> str:
        if not self.cropped_regions or region_id not in self.cropped_regions:
            return f"Error: Region {region_id} not found. Available: {list(self.cropped_regions or {})}"

        data = self.cropped_regions[region_id]
        return self.analyze_image(data['base64'], self.CHART_ANALYSIS_PROMPT)

    def analyze_table(self, region_id: int) -> str:
        if not self.cropped_regions or region_id not in self.cropped_regions:
            return f"Error: Region {region_id} not found. Available: {list(self.cropped_regions or {})}"

        data = self.cropped_regions[region_id]
        return self.analyze_image(data['base64'], self.TABLE_ANALYSIS_PROMPT)
    def analyze_img(self, region_id: int) -> str:
        if not self.cropped_regions or region_id not in self.cropped_regions:
            return f"Error: Region {region_id} not found. Available: {list(self.cropped_regions or {})}"

        data = self.cropped_regions[region_id]
        return self.analyze_image(data['base64'], self.IMG_ANALYSIS_PROMPT)

    # thêm 1 hàm nếu nó là img
    def auto_analyze(self, region_id):
        if not self.cropped_regions or region_id not in self.cropped_regions:
            return f"Error: Region {region_id} not found"
        typ = self.cropped_regions[region_id].get('type', 'unknown').lower()
        if typ == 'table':
            return self.analyze_table(region_id)
        elif typ in ['chart']:
            return self.analyze_chart(region_id)
        elif typ in ['figure', 'image']:
            return self.analyze_img(region_id)
        else:
            return f"Error: Region {region_id} type '{typ}' not supported for analysis."

    def parse_json_safe(self, text: str) -> dict:
        original = text
        try:
            text = text.strip()
            text = re.sub(r'^\s*```(?:json)?\s*', '', text, flags=re.I | re.M)
            text = re.sub(r'\s*```$', '', text, flags=re.M)
            text = re.sub(r',\s*([}\]])', r'\1', text)  # xóa dấu phẩy thừa trước } hoặc ]
            parsed = json.loads(text)
            return parsed
        except json.JSONDecodeError as e:
            return {
                "error": "Invalid JSON",
                "raw": original,
                "cleaned": text,
                "parse_error": str(e)
            }

    def analyze_all_parsed(self) -> Dict[int, dict]:
        if not self.cropped_regions:
            return {}
        return {rid: self.parse_json_safe(self.auto_analyze(rid)) for rid in self.cropped_regions}
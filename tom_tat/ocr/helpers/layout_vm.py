import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps as mpl_colormaps
from paddlex import create_model
from dataclasses import dataclass
from typing import List, Dict, Optional
from pdf2image import convert_from_path


@dataclass
class LayoutRegion:
    region_id: int
    region_type: str
    bbox: List[float]       # [x1, y1, x2, y2]
    confidence: float


class PDFLayoutProcessor:
    """
    Class xử lý layout detection trên PDF sử dụng PaddleX (PP-DocLayout)
    - Chuyển PDF → ảnh
    - Detect layout từng trang
    - Lưu kết quả theo trang + flat list
    - Visualize khi cần
    """

    def __init__(
        self,
        pdf_path: str,
        poppler_path: str,
        model_name: str = "PP-DocLayout-L",
        dpi: int = 180,
        min_confidence: float = 0.40,
        layout_nms: bool = True
    ):
        self.pdf_path = pdf_path
        self.poppler_path = poppler_path
        self.dpi = dpi
        self.min_confidence = min_confidence
        self.layout_nms = layout_nms

        # Khởi tạo model
        print(f"Loading layout model: {model_name}")
        self.layout_engine = create_model(model_name=model_name)

        # Chuyển PDF sang ảnh
        self.pages: List[np.ndarray] = self._convert_pdf_to_images()

        # Lưu kết quả layout theo trang (giống all_ocr_regions)
        self.all_layout_regions: List[List[LayoutRegion]] = []  # List of lists: per page

        # Lưu thêm dict chi tiết (để visualize, debug)
        self.all_layout_results: Dict[int, Dict] = {}

    def _convert_pdf_to_images(self) -> List[np.ndarray]:
        """Chuyển PDF thành list ảnh OpenCV (BGR)"""
        print(f"Đang chuyển PDF sang ảnh (dpi={self.dpi}): {self.pdf_path}")
        pil_pages = convert_from_path(
            self.pdf_path,
            poppler_path=self.poppler_path,
            dpi=self.dpi,
            fmt="png"
        )
        print(f"Tổng số trang: {len(pil_pages)}")

        cv_pages = []
        for pil_img in pil_pages:
            cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            cv_pages.append(cv_img)
        return cv_pages

    def _parse_layout_output(self, output, page_idx: int) -> List[LayoutRegion]:
        """Parse output từ layout_engine.predict"""
        regions = []

        for res in output:
            boxes = None
            if isinstance(res, dict) and 'boxes' in res:
                boxes = res['boxes']
            elif hasattr(res, 'res') and isinstance(res.res, dict) and 'boxes' in res.res:
                boxes = res.res['boxes']

            if boxes:
                for box in boxes:
                    regions.append({
                        'label': box.get('label', 'unknown'),
                        'score': box.get('score', 0.0),
                        'bbox': box.get('coordinate', [0, 0, 0, 0]),
                    })
            else:
                print(f"Trang {page_idx+1} - Format output lạ:", res)

        # Sort theo score giảm dần
        regions.sort(key=lambda x: x['score'], reverse=True)

        # Chuyển thành dataclass + gán region_id theo thứ tự sort
        layout_regions = [
            LayoutRegion(
                region_id=i,
                region_type=r['label'],
                bbox=[float(x) for x in r['bbox']],
                confidence=float(r['score'])
            )
            for i, r in enumerate(regions)
        ]

        if layout_regions:
            min_score = min(r.confidence for r in layout_regions)
            print(f"  Trang {page_idx+1}: phát hiện {len(layout_regions)} vùng, score thấp nhất = {min_score:.3f}")

        return layout_regions

    def process_page(self, page_num: int):
        """Xử lý layout detection cho một trang cụ thể"""
        if page_num < 1 or page_num > len(self.pages):
            print(f"Trang {page_num} không tồn tại!")
            return

        print(f"\n===== Processing layout - Trang {page_num} =====")
        img = self.pages[page_num - 1]

        # Lưu tạm file để predict
        temp_path = f"_temp_layout_page_{page_num-1}.png"
        cv2.imwrite(temp_path, img)

        try:
            output = self.layout_engine.predict(
                temp_path,
                batch_size=1,
                layout_nms=self.layout_nms
            )

            regions = self._parse_layout_output(output, page_num - 1)

            # Lọc theo confidence
            filtered = [r for r in regions if r.confidence >= self.min_confidence]

            # Lưu vào list per-page (giống OCR)
            self.all_layout_regions.append(filtered)

            # Lưu thêm vào dict chi tiết (để visualize)
            self.all_layout_results[page_num] = {
                "regions": filtered,
                "total_detected": len(regions),
                "after_filter": len(filtered),
                "image": img.copy()
            }

            print(f"  Lưu kết quả: {len(regions)} vùng (sau lọc ≥ {self.min_confidence}: {len(filtered)})")

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def run(self):
        """Chạy layout detection cho toàn bộ PDF"""
        for page_num in range(1, len(self.pages) + 1):
            self.process_page(page_num)

        print("\nHoàn tất layout detection toàn bộ PDF!")

        # Tạo flat list giống code OCR
        flat_regions = [r for page_regions in self.all_layout_regions for r in page_regions]

        return {
            "per_page": self.all_layout_regions,
            "flat": flat_regions
        }

    def visualize_page(self, page_num: int, min_confidence: Optional[float] = None):
        """Hiển thị ảnh trang với bounding boxes layout"""
        if page_num not in self.all_layout_results:
            print(f"Trang {page_num} chưa được xử lý. Gọi process_page hoặc run trước!")
            return

        data = self.all_layout_results[page_num]
        img = data["image"]
        regions = data["regions"]

        if not regions:
            print(f"Trang {page_num} không có vùng layout nào đạt ngưỡng")
            return

        min_conf = min_confidence if min_confidence is not None else self.min_confidence
        img_plot = img.copy()

        labels = list(set(r.region_type for r in regions))
        cmap = mpl_colormaps['tab20']
        color_map = {}
        for i, label in enumerate(labels):
            rgba = cmap(i / max(len(labels), 1))
            color_map[label] = (int(rgba[2]*255), int(rgba[1]*255), int(rgba[0]*255))  # BGR

        for region in regions:
            if region.confidence < min_conf:
                continue

            color = color_map.get(region.region_type, (0, 255, 0))
            x1, y1, x2, y2 = map(int, region.bbox)

            pts = np.array([[x1,y1], [x2,y1], [x2,y2], [x1,y2]], dtype=np.int32)
            cv2.polylines(img_plot, [pts], isClosed=True, color=color, thickness=2)

            text = f"{region.region_id}: {region.region_type} ({region.confidence:.2f})"
            cv2.putText(img_plot, text, (x1, max(y1-10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        plt.figure(figsize=(14, 18))
        plt.imshow(cv2.cvtColor(img_plot, cv2.COLOR_BGR2RGB))
        plt.title(f"Layout Detection - Trang {page_num} (min_conf={min_conf})")
        plt.axis("off")
        plt.show()
    def format_layout_regions(layout_regions):
        """Format layout regions for the system prompt."""
        lines = []
        for region in layout_regions:
            lines.append(f"  - Region {region.region_id}: {region.region_type} (confidence: {region.confidence:.3f})")
        return "\n".join(lines)


# Ví dụ sử dụng (comment để dùng như module)
if __name__ == "__main__":
    processor = PDFLayoutProcessor(
        pdf_path="cv.pdf",
        poppler_path=r"C:\Users\ADMIN\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin",
        model_name="PP-DocLayout-L",
        dpi=180,
        min_confidence=0.40
    )

    # Chạy toàn bộ
    results = processor.run()

    # Kết quả trả về giống code OCR
    processor.visualize_page(2)
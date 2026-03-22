import os

os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import os
from dataclasses import dataclass
from typing import List
from paddleocr import PaddleOCR
from pdf2image import convert_from_path
import matplotlib.pyplot as plt
import numpy as np
import cv2


@dataclass
class OCRRegion:
    text: str
    bbox: list  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
    confidence: float
    
    @property
    def bbox_xyxy(self):
        """Return bbox as [x1, y1, x2, y2] format (min-max)."""
        x_coords = [p[0] for p in self.bbox]
        y_coords = [p[1] for p in self.bbox]
        return [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]


class PDFOCRProcessor:
    def __init__(
        self,
        pdf_path: str,
        poppler_path: str,
        lang: str = "en",
        use_angle_cls: bool = False,
        show_log: bool = False
    ):
        self.pdf_path = pdf_path
        self.poppler_path = poppler_path
        self.ocr = PaddleOCR(
            lang=lang,
            use_angle_cls=use_angle_cls,
            show_log=show_log,
              enable_mkldnn=False, 
            ocr_version="PP-OCRv4"
        )
        self.pages = self._convert_pdf_to_images()
        self.all_ocr_regions: List[List[OCRRegion]] = []  # List of lists: per page

    def _convert_pdf_to_images(self):
        print(f"Converting PDF: {self.pdf_path}")
        pages = convert_from_path(
            self.pdf_path,
            poppler_path=self.poppler_path
        )
        print(f"Total pages: {len(pages)}")
        return pages

    def process_page(self, page_id: int, page_img: np.ndarray):
        """Chỉ chạy OCR và lưu kết quả, không hiển thị hình ảnh"""
        print(f"\n===== PAGE {page_id} =====")

        # Chạy OCR
        result = self.ocr.ocr(page_img)

        if result is None or result[0] is None:
            print("No text found")
            self.all_ocr_regions.append([])
            return

        detections = result[0]
        print(f"Found {len(detections)} text boxes\n")

        # Extract regions
        ocr_regions: List[OCRRegion] = []
        for line in detections:
            box = line[0]
            text = line[1][0]
            score = line[1][1]
            ocr_regions.append(OCRRegion(
                text=text,
                bbox=box,
                confidence=score
            ))

        # In 10 regions đầu
        # for i, region in enumerate(ocr_regions[:10], 1):
            # print(f"{region.text:40} | {region.confidence:.3f} | {region.bbox}")

        print(f"Stored {len(ocr_regions)} OCR regions for this page")
        self.all_ocr_regions.append(ocr_regions)

    def show_original_image(self, page_id: int):
        """Hiển thị ảnh gốc của trang (gọi khi cần)"""
        if page_id < 1 or page_id > len(self.pages):
            print(f"Trang {page_id} không tồn tại!")
            return

        page_img = self.pages[page_id - 1]  # PIL Image
        img_array = np.array(page_img)

        plt.figure(figsize=(8, 10))
        plt.imshow(img_array)
        plt.axis("off")
        plt.title(f"Page {page_id} - Original")
        plt.show()

    def show_bbox_image(self, page_id: int, show_text: bool = False):
        """Hiển thị ảnh với bounding boxes (và text nếu bật)"""
        if page_id < 1 or page_id > len(self.pages):
            print(f"Trang {page_id} không tồn tại!")
            return

        if page_id > len(self.all_ocr_regions):
            print(f"Trang {page_id} chưa được OCR. Gọi process_page trước!")
            return

        page_img = np.array(self.pages[page_id - 1])
        ocr_regions = self.all_ocr_regions[page_id - 1]

        if not ocr_regions:
            print(f"Trang {page_id} không có vùng văn bản nào")
            return

        img_plot = page_img.copy()

        for region in ocr_regions:
            pts = np.array(region.bbox, dtype=np.int32)
            cv2.polylines(img_plot, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

            if show_text:
                x, y = pts[0]
                cv2.putText(img_plot, region.text, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        plt.figure(figsize=(8, 10))
        plt.imshow(cv2.cvtColor(img_plot, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.title(f"Page {page_id} - With Bounding Boxes (show_text={show_text})")
        plt.show()

    def run(self):
        """Chạy OCR toàn bộ PDF, không hiển thị hình ảnh"""
        for page_id, page in enumerate(self.pages, start=1):
            img = np.array(page)
            self.process_page(page_id, img)

        print("\nXong tất cả các trang!")
        
        flat_regions = [r for page in self.all_ocr_regions for r in page]
        
        return {
            "per_page": self.all_ocr_regions,
            "flat": flat_regions
        }


# Ví dụ sử dụng
# if __name__ == "__main__":
#     processor = PDFOCRProcessor(
#         pdf_path="cv.pdf",
#         poppler_path=r"C:\Users\ADMIN\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin",
#         lang="en",
#         use_angle_cls=False,
#         show_log=False
#     )
    
#     # Chạy OCR toàn bộ (không hiển thị gì)
#     regions = processor.run()
#     print(f"Tổng số vùng phẳng: {len(regions['flat'])}")

    # processor.show_original_image(1)
    # processor.show_bbox_image(1, show_text=True)    # box + text

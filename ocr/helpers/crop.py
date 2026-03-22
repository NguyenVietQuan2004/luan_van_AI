import base64
from io import BytesIO
from typing import List, Dict, Optional, Union
from PIL import Image
import matplotlib.pyplot as plt
from pdf2image import convert_from_path
from .layout_vm import LayoutRegion  # Import từ file layout_processor.py của bạn

class LayoutRegionCropper:
    def __init__(
        self,
        pdf_path: str,
        poppler_path: str,
        layout_regions_per_page: Dict[int, List[LayoutRegion]],  # từ processor.all_layout_results hoặc results['per_page']
        dpi: int = 180,
        default_padding: int = 10
    ):
        self.pdf_path = pdf_path
        self.poppler_path = poppler_path
        self.dpi = dpi
        self.default_padding = default_padding

        # Convert PDF sang list PIL Image (mỗi trang 1 ảnh)
        print(f"Đang convert PDF sang ảnh (dpi={dpi}): {pdf_path}")
        self.pil_pages: List[Image.Image] = convert_from_path(
            pdf_path,
            poppler_path=poppler_path,
            dpi=dpi,
            fmt="png"
        )
        print(f"Tổng số trang trong PDF: {len(self.pil_pages)}")

        # Lưu regions theo trang (copy để tránh thay đổi gốc)
        self.layout_regions_per_page = {k: list(v) for k, v in layout_regions_per_page.items()}

        # Kết quả cropped theo trang
        self.cropped_regions_per_page: Dict[int, Dict[int, Dict]] = {}  # page_num -> {region_id: {...}}
        self.full_image_base64_per_page: Dict[int, str] = {}  # page_num -> base64 full trang

    def crop_region(self, pil_img: Image.Image, bbox: List[float], padding: Optional[int] = None) -> Image.Image:
        """
        Crop một vùng từ ảnh PIL với padding.
        
        Returns:
            PIL.Image cropped
        """
        pad = padding if padding is not None else self.default_padding
        x1, y1, x2, y2 = map(int, bbox)

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(pil_img.width, x2 + pad)
        y2 = min(pil_img.height, y2 + pad)

        return pil_img.crop((x1, y1, x2, y2))

    def image_to_base64(self, img: Image.Image) -> str:
        """Chuyển PIL Image sang base64 (PNG)."""
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        return base64.b64encode(buffer.getvalue()).decode('utf-8')

    def process_page(self, page_num: int, padding: Optional[int] = None):
        """
        Crop và chuyển base64 cho tất cả vùng trên một trang cụ thể.
        
        Args:
            page_num: Số trang (bắt đầu từ 1)
            padding: Padding tùy chọn (nếu None thì dùng default)
        """
        if page_num < 1 or page_num > len(self.pil_pages):
            print(f"Trang {page_num} không tồn tại trong PDF!")
            return

        if page_num not in self.layout_regions_per_page or not self.layout_regions_per_page[page_num]:
            print(f"Trang {page_num} không có vùng layout nào để crop.")
            return

        pil_img = self.pil_pages[page_num - 1]
        regions = self.layout_regions_per_page[page_num]

        cropped_dict = {}
        for region in regions:
            cropped_img = self.crop_region(pil_img, region.bbox, padding=padding)

            cropped_dict[region.region_id] = {
                'image': cropped_img,
                'base64': self.image_to_base64(cropped_img),
                'type': region.region_type,
                'bbox': [float(x) for x in region.bbox],
                'confidence': region.confidence
            }

        self.cropped_regions_per_page[page_num] = cropped_dict
        self.full_image_base64_per_page[page_num] = self.image_to_base64(pil_img)

        print(f"Trang {page_num}: đã crop {len(cropped_dict)} vùng (padding={padding or self.default_padding})")

    def process_all_pages(self, padding: Optional[int] = None):
        """Crop tất cả các trang có vùng layout."""
        for page_num in self.layout_regions_per_page.keys():
            self.process_page(page_num, padding=padding)

    def get_cropped_dict(self, page_num: Optional[int] = None) -> Union[Dict[int, Dict], Dict[int, Dict[int, Dict]]]:
        """
        Trả về dict cropped.
        - Nếu page_num được chỉ định: trả về dict cho trang đó {region_id: {...}}
        - Nếu không: trả về toàn bộ {page_num: {region_id: {...}}}
        """
        if page_num is not None:
            return self.cropped_regions_per_page.get(page_num, {})
        return self.cropped_regions_per_page

    def get_full_base64(self, page_num: Optional[int] = None) -> Union[str, Dict[int, str]]:
        """Trả về base64 full ảnh trang (hoặc dict tất cả trang)."""
        if page_num is not None:
            return self.full_image_base64_per_page.get(page_num)
        return self.full_image_base64_per_page

    def show_cropped_grid(
        self,
        page_num: int,
        max_cols: int = 5,
        figsize: tuple = (15, 10),
        title: str = "Cropped Layout Regions - Trang {}"
    ):
        """Hiển thị grid cropped cho một trang cụ thể."""
        cropped_dict = self.get_cropped_dict(page_num)
        if not cropped_dict:
            print(f"Trang {page_num} chưa được crop hoặc không có vùng.")
            return

        num_regions = len(cropped_dict)
        num_rows = (num_regions + max_cols - 1) // max_cols

        fig, axes = plt.subplots(num_rows, max_cols, figsize=figsize)
        axes = axes.flatten() if num_rows > 1 else [axes]

        for i, (region_id, data) in enumerate(cropped_dict.items()):
            axes[i].imshow(data['image'])
            axes[i].set_title(f"ID {region_id}: {data['type']}\nconf={data['confidence']:.2f}")
            axes[i].axis('off')

        for j in range(i + 1, len(axes)):
            axes[j].axis('off')

        plt.suptitle(title.format(page_num))
        plt.tight_layout()
        plt.show()

    def export_page_to_json(self, page_num: int, output_path: Optional[str] = None):
        """Xuất JSON cho một trang (metadata + base64)."""
        import json

        cropped_dict = self.get_cropped_dict(page_num)
        if not cropped_dict:
            print(f"Không có dữ liệu cho trang {page_num}")
            return

        export_data = {
            "page_num": page_num,
            "full_image_base64": self.get_full_base64(page_num),
            "regions": {
                str(rid): {
                    "type": data['type'],
                    "confidence": data['confidence'],
                    "bbox": data['bbox'],
                    "base64": data['base64']
                }
                for rid, data in cropped_dict.items()
            }
        }

        if output_path is None:
            output_path = f"page_{page_num}_crops.json"

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, ensure_ascii=False, indent=2)

        print(f"Đã xuất JSON cho trang {page_num}: {output_path}")


# # Ví dụ sử dụng (comment khi dùng như module)
# if __name__ == "__main__":
#     from layout_vm import PDFLayoutProcessor

#     processor = PDFLayoutProcessor(
#         pdf_path="cv.pdf",
#         poppler_path=r"C:\Users\ADMIN\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin",
#         dpi=180,
#         min_confidence=0.40
#     )
#     results = processor.run()  # hoặc processor.all_layout_results

#     # Chuẩn bị dict regions per page (từ results['per_page'] hoặc all_layout_results)
#     regions_per_page = {page: data['regions'] for page, data in processor.all_layout_results.items()}

#     cropper = LayoutRegionCropper(
#         pdf_path="cv.pdf",
#         poppler_path=r"C:\Users\ADMIN\Downloads\Release-25.12.0-0\poppler-25.12.0\Library\bin",
#         layout_regions_per_page=regions_per_page,
#         dpi=180,
#         default_padding=15
#     )

#     # Crop tất cả trang
#     cropper.process_all_pages(padding=20)

#     # Hoặc chỉ crop trang 1
#     # cropper.process_page(1, padding=20)

#     # Xem grid trang 1
#     cropper.show_cropped_grid(page_num=1, max_cols=4)

#     # Xuất JSON cho trang 1
#     cropper.export_page_to_json(page_num=1)
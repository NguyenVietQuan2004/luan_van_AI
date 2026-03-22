import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch  
from typing import List, Dict, Any
from transformers import LayoutLMv3ForTokenClassification
from layoutreader.v3.helpers import prepare_inputs, boxes2inputs, parse_logits
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import cv2
from .get_regions import OCRRegion
class LayoutReaderOrdering:
    """
    Class tiện dụng để sắp xếp thứ tự đọc (reading order) của các vùng OCR
    bằng LayoutReader (dựa trên LayoutLMv3).
    
    Sử dụng:
    processor = LayoutReaderOrdering()
    reading_order = processor.get_reading_order(ocr_regions)
    ordered_text = processor.get_ordered_text(ocr_regions, reading_order)
    processor.visualize_reading_order(ocr_regions, image_array, reading_order)
    """

    def __init__(self, model_slug: str = "hantian/layoutreader"):
        print("Loading LayoutReader model...")
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(model_slug)
        print("Model loaded successfully!")

    def get_reading_order(self, ocr_regions: List[OCRRegion]) -> List[int]:
        """
        Xác định thứ tự đọc của các vùng OCR.
        Trả về: list[int] – thứ tự đọc (reading position) cho từng vùng (index gốc).
        """
        if not ocr_regions:
            return []

        # 1. Tính kích thước ảnh từ bounding boxes (có padding 10%)
        max_x = max_y = 0
        for region in ocr_regions:
            x1, y1, x2, y2 = region.bbox_xyxy
            max_x = max(max_x, x2)
            max_y = max(max_y, y2)

        image_width = max_x * 1.1
        image_height = max_y * 1.1

        # 2. Chuẩn hóa bbox về range 0-1000
        boxes = []
        for region in ocr_regions:
            x1, y1, x2, y2 = region.bbox_xyxy
            left   = int((x1 / image_width) * 1000)
            top    = int((y1 / image_height) * 1000)
            right  = int((x2 / image_width) * 1000)
            bottom = int((y2 / image_height) * 1000)
            boxes.append([left, top, right, bottom])

        # 3. Prepare inputs
        inputs = boxes2inputs(boxes)
        inputs = prepare_inputs(inputs, self.model)
        
        # 4. Inference
        with torch.no_grad():
            logits = self.model(**inputs).logits.cpu().squeeze(0)
        
        # 5. Parse
        reading_order = parse_logits(logits, len(boxes))

        print(f"Reading order determined for {len(reading_order)} regions")
        return reading_order

    def get_ordered_text(self, ocr_regions: List[OCRRegion], reading_order: List[int]) -> List[Dict[str, Any]]:
        """
        Sắp xếp các vùng OCR theo thứ tự đọc.
        Trả về: list[dict] chứa position, text, confidence, bbox_xyxy.
        """
        if len(ocr_regions) != len(reading_order):
            raise ValueError("Số lượng ocr_regions và reading_order không khớp")

        indexed = [(reading_order[i], i, ocr_regions[i]) for i in range(len(ocr_regions))]
        indexed.sort(key=lambda x: x[1])

        ordered = []
        for pos, orig_idx, region in indexed:
            ordered.append({
                "position": orig_idx,
                "text": region.text,
                "confidence": region.confidence,
                "bbox": region.bbox_xyxy
            })

        return ordered

    def visualize_reading_order(
        self,
        ocr_regions: List[OCRRegion],
        image_array: np.ndarray,
        reading_order: List[int],
        title: str = "Reading Order Visualization",
        figsize: tuple = (10, 14)
    ):
        """
        Vẽ visualization: ảnh + polygon vùng + số thứ tự đọc.
        """
        if len(ocr_regions) != len(reading_order):
            raise ValueError("Số lượng ocr_regions và reading_order không khớp")

        fig, ax = plt.subplots(1, figsize=figsize)
        display_img = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB) if len(image_array.shape) == 3 and image_array.shape[2] == 3 else image_array
        ax.imshow(display_img)

        order_map = {i: order for i, order in enumerate(reading_order)}

        for i, region in enumerate(ocr_regions):
            bbox = region.bbox
            if len(bbox) < 4:
                continue

            ax.add_patch(patches.Polygon(
                bbox,
                linewidth=2,
                edgecolor='blue',
                facecolor='none',
                alpha=0.7
            ))

            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            center_x = sum(xs) / len(xs)
            center_y = sum(ys) / len(ys)

            ax.text(
                center_x, center_y,
                str(order_map.get(i, i)),
                fontsize=13,
                color='red',
                ha='center',
                va='center',
                fontweight='bold'
            )

        ax.set_title(title, fontsize=14)
        ax.axis('off')
        plt.tight_layout()
        plt.show()
    #Prepare context for the agent
    def format_ordered_text(ordered_text, max_items=50):
        """Format ordered text for the system prompt."""
        lines = []
        for item in ordered_text[:max_items]:
            lines.append(f"[{item['position']}] {item['text']}")
        
        if len(ordered_text) > max_items:
            lines.append(f"... and {len(ordered_text) - max_items} more text regions")
        
        return "\n".join(lines)

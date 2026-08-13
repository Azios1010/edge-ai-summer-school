from __future__ import annotations

import json
import time
from typing import Sequence

from src.detection.fusion import depth_zone
from src.detection.yolo11 import Detection


VI_CLASS_NAMES = {
    "person": "một người",
    "chair": "một chiếc ghế",
    "couch": "một ghế sofa",
    "potted plant": "một chậu cây",
    "bed": "một chiếc giường",
    "dining table": "một chiếc bàn",
    "tv": "một chiếc ti vi",
    "laptop": "một máy tính xách tay",
    "cell phone": "một điện thoại",
    "bottle": "một chai",
    "cup": "một chiếc cốc",
    "book": "một quyển sách",
    "clock": "một chiếc đồng hồ",
    "vase": "một bình hoa",
    "refrigerator": "một tủ lạnh",
    "microwave": "một lò vi sóng",
    "oven": "một lò nướng",
    "sink": "một bồn rửa",
}

VI_BODY_BUILD = {
    "slender-estimate": "dáng mảnh theo ước lượng hình ảnh",
    "medium-estimate": "dáng trung bình theo ước lượng hình ảnh",
    "broad-estimate": "dáng rộng theo ước lượng hình ảnh",
}


def announcement_text(
    detections: Sequence[Detection], *, include_body_build: bool = False
) -> str:
    if not detections:
        return ""
    phrases: list[str] = []
    for detection in detections[:2]:
        subject = VI_CLASS_NAMES.get(detection.class_name, detection.class_name)
        if include_body_build and detection.class_name == "person":
            body_build_vi = VI_BODY_BUILD.get(detection.body_build or "")
            if body_build_vi:
                subject = f"một người {body_build_vi}"
        if detection.estimated_distance_m is not None:
            metres = f"{detection.estimated_distance_m:.1f}".replace(".", " phẩy ")
            phrase = f"Đã phát hiện {subject}, cách khoảng {metres} mét"
        else:
            phrase = f"Đã phát hiện {subject} ở vùng {depth_zone(detection.normalized_depth)}"
        phrases.append(phrase + ".")
    return " ".join(phrases)


def browser_speech_payload(text: str) -> str:
    if not text:
        return ""
    return json.dumps(
        {"id": time.time_ns(), "text": text, "lang": "vi-VN"},
        ensure_ascii=False,
    )

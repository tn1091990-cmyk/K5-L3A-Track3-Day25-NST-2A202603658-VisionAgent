"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    widths = (img_w, img_h, img_w, img_h)
    return [round(value * size / 1000) for value, size in zip(box, widths)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(3, round(min(image.size) / 200))
    font = ImageFont.load_default()
    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if box is None:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, *image.size)
        if label == "PRED" and gold_box is not None:
            # Leave a green border visible for overlapping boxes.
            inset = min(width, (x2 - x1) // 3, (y2 - y1) // 3)
            x1, y1, x2, y2 = x1 + inset, y1 + inset, x2 - inset, y2 - inset
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        label_y = y1 if label == "GOLD" else max(y1, y2 - 14)
        draw.text((x1 + width, label_y), label, fill=color, font=font, stroke_width=1, stroke_fill="black")
    if caption:
        bounds = draw.textbbox((6, 6), caption, font=font)
        draw.rectangle((0, 0, bounds[2] + 6, bounds[3] + 6), fill="black")
        draw.text((6, 6), caption, font=font, fill="white")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, format="PNG")
    return out_path

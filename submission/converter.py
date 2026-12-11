"""Convert Qwen3-VL boxes to the lab's xyxy coordinates on a 0–1000 scale."""

# Measured on the three probe images. See convention_probe.json.
INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    left, top, right, bottom = raw_box
    xmin, xmax = sorted((left, right))
    ymin, ymax = sorted((top, bottom))
    return [round(min(max(value, 0), 1000), 1) for value in (xmin, ymin, xmax, ymax)]

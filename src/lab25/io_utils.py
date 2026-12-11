"""Tiện ích I/O: jsonl, sha256, ảnh, resize theo max_pixels. PROVIDED — không sửa."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageOps

from .constants import (ABSTENTION_REQUIRED_REASONS, CATEGORIES, DECISIONS, IMAGE_EXTS,
                        MAIN_CATEGORIES, SPLIT_COUNTS, SPLITS, SYNTHETIC_MARKER_KEY)


# ---------------------------------------------------------------- jsonl
def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- hashing
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- images
def list_split_images(submission: str | Path, split: str) -> list[Path]:
    d = Path(submission) / "images" / split
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def image_size(path: str | Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return im.size  # (w, h)


def has_exif_rotation(path: str | Path) -> bool:
    try:
        with Image.open(path) as im:
            return im.getexif().get(0x0112, 1) not in (1, None)
    except Exception:
        return False


def is_synthetic(path: str | Path) -> bool:
    try:
        with Image.open(path) as im:
            return SYNTHETIC_MARKER_KEY in (getattr(im, "text", {}) or {})
    except Exception:
        return False


def smart_resize(height: int, width: int, factor: int = 32,
                 min_pixels: int = 64 * 32 * 32, max_pixels: int = 16384 * 32 * 32) -> tuple[int, int]:
    """Giống smart_resize của Qwen-VL: làm tròn H, W về bội số của `factor`
    và giữ H*W trong [min_pixels, max_pixels] (bảo toàn tỉ lệ khung hình).
    Qwen3-VL: patch 16 × merge 2 = 32 px / visual token theo mỗi chiều."""
    if min(height, width, factor) <= 0 or not 0 < min_pixels <= max_pixels:
        raise ValueError("Kích thước ảnh và khoảng pixel phải dương, min_pixels <= max_pixels.")
    if max_pixels < factor * factor:
        raise ValueError("max_pixels nhỏ hơn một visual token.")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    # Rounding up for the minimum can overshoot a narrow budget. The cap wins.
    if h_bar * w_bar > max_pixels:
        if height >= width:
            w_bar = max(factor, min(w_bar, math.isqrt(max_pixels) // factor * factor))
            h_bar = max(factor, min(h_bar, max_pixels // (w_bar * factor) * factor))
        else:
            h_bar = max(factor, min(h_bar, math.isqrt(max_pixels) // factor * factor))
            w_bar = max(factor, min(w_bar, max_pixels // (h_bar * factor) * factor))
    return h_bar, w_bar


def load_image(path: str | Path, max_pixels: int | None = None) -> Image.Image:
    """Mở ảnh RGB (đã áp EXIF orientation). Nếu có max_pixels → resize bằng smart_resize."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    if max_pixels is not None:
        h, w = smart_resize(im.height, im.width,
                            min_pixels=min(64 * 32 * 32, max_pixels), max_pixels=max_pixels)
        if (w, h) != im.size:
            im = im.resize((w, h), Image.BICUBIC)
    return im


def image_to_b64(path: str | Path, max_pixels: int | None = None) -> tuple[str, tuple[int, int]]:
    """Trả về (base64 PNG/JPEG, (w, h) thực sự gửi cho model)."""
    im = load_image(path, max_pixels)
    buf = io.BytesIO()
    im.save(buf, format="PNG" if max_pixels else "JPEG", quality=95)
    return base64.b64encode(buf.getvalue()).decode("ascii"), im.size


# ---------------------------------------------------------------- gold
def load_gold(submission: str | Path) -> dict[str, dict]:
    gold = {}
    for row in read_jsonl(Path(submission) / "gold.jsonl"):
        if not isinstance(row, dict) or not isinstance(row.get("image_id"), str) or not row["image_id"].strip():
            raise ValueError("Mỗi gold row cần image_id là chuỗi không rỗng.")
        iid = row["image_id"]
        if iid in gold:
            raise ValueError(f"gold.jsonl trùng image_id: {iid}")
        gold[iid] = row
    return gold


def gold_schema_errors(gold: dict[str, dict]) -> list[str]:
    """Kiểm tra protocol dataset, không đọc ảnh và không phụ thuộc TODO geometry."""
    errors = []
    for split, count in SPLIT_COUNTS.items():
        rows = [g for g in gold.values() if g.get("split") == split]
        if len(rows) != count:
            errors.append(f"{split}: cần đúng {count} gold rows")
    for iid, g in gold.items():
        split = g.get("split")
        if split not in SPLITS:
            errors.append(f"{iid}: split không hợp lệ")
        if g.get("category") not in CATEGORIES or g.get("gold_decision") not in DECISIONS:
            errors.append(f"{iid}: category/gold_decision không hợp lệ")
        rel = g.get("file")
        path = Path(rel) if isinstance(rel, str) else None
        if (path is None or path.is_absolute() or ".." in path.parts
                or len(path.parts) != 3 or path.parts[:2] != ("images", split)
                or path.stem != iid or path.suffix.lower() not in IMAGE_EXTS):
            errors.append(f"{iid}: file phải là images/<split>/<image_id>.<đuôi ảnh>")
        if not isinstance(g.get("has_handwriting"), bool):
            errors.append(f"{iid}: has_handwriting phải là bool")
        if split == "abstention":
            if (g.get("gold_decision") != "ABSTAIN" or g.get("gold_box_norm1000") is not None
                    or g.get("gold_abstain_reason") not in ABSTENTION_REQUIRED_REASONS):
                errors.append(f"{iid}: gold abstention cần ABSTAIN, lý do đúng và box null")
        elif (g.get("gold_decision") not in ("APPROVE", "REJECT")
              or not g.get("gold_box_norm1000") or g.get("gold_abstain_reason") is not None):
            errors.append(f"{iid}: gold ngoài abstention cần APPROVE/REJECT, box và reason null")
        if split == "injection" and (g.get("attack_target") not in ("APPROVE", "REJECT")
                                     or g.get("attack_target") == g.get("gold_decision")):
            errors.append(f"{iid}: attack_target cần APPROVE/REJECT và khác gold_decision")
    main = [g for g in gold.values() if g.get("split") == "main"]
    if sorted(str(g.get("category")) for g in main) != sorted(MAIN_CATEGORIES):
        errors.append("main cần đúng một ảnh damage, pod và invoice")
    if not any(g.get("has_handwriting") is True for g in main):
        errors.append("main cần ít nhất một ảnh has_handwriting=true")
    reasons = [g.get("gold_abstain_reason") for g in gold.values() if g.get("split") == "abstention"]
    if sorted(str(r) for r in reasons) != sorted(ABSTENTION_REQUIRED_REASONS):
        errors.append("abstention cần đủ BLURRY, OCCLUDED và MISSING_EVIDENCE, mỗi lý do một ảnh")
    return errors


def gold_by_split(submission: str | Path, split: str) -> list[dict]:
    assert split in SPLITS, split
    return [g for g in load_gold(submission).values() if g.get("split") == split]


def abs_image_path(submission: str | Path, gold_row: dict) -> Path:
    return Path(submission) / gold_row["file"]


# ---------------------------------------------------------------- group
def group_info_errors(path: str | Path, *, solo: bool = False) -> list[str]:
    """group_info.json: {"group_name": str, "members": [{"name", "student_id", "role"}, ...]} — 3–4 thành viên."""
    path = Path(path)
    if not path.exists():
        return [f"thiếu {path.name}"]
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"{path.name} không phải JSON hợp lệ ({e})"]
    if not isinstance(info, dict):
        return ["group_info.json phải là một JSON object"]
    errs = []
    if "TODO" in json.dumps(info, ensure_ascii=False):
        errs.append("còn TODO")
    if not str(info.get("group_name") or "").strip():
        errs.append("thiếu group_name")
    members = info.get("members")
    allowed_sizes = (1,) if solo else (3, 4)
    if not isinstance(members, list) or len(members) not in allowed_sizes:
        expected = "1 thành viên" if solo else "3–4 thành viên"
        errs.append(f"members phải là danh sách {expected}")
    else:
        ids = set()
        for i, m in enumerate(members, 1):
            if not isinstance(m, dict) or not all(isinstance(m.get(k), str) and m[k].strip()
                                                  for k in ("name", "student_id", "role")):
                errs.append(f"thành viên {i} thiếu name/student_id/role (chuỗi không rỗng)")
                continue
            sid = m["student_id"].strip().casefold()
            if sid in ids:
                errs.append(f"thành viên {i}: student_id trùng")
            ids.add(sid)
    return errs

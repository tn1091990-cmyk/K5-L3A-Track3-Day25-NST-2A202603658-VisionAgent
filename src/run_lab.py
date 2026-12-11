"""run_lab.py — CLI chạy từng bước của Lab 25.

    python src/run_lab.py ping                      # kiểm tra kết nối tới endpoint VLM (server Colab)
    python src/run_lab.py check                     # kiểm tra gold.jsonl + ảnh trước khi chạy model
    python src/run_lab.py probe
    python src/run_lab.py sweep   [--levels 100352 200704 401408 802816]
    python src/run_lab.py main
    python src/run_lab.py stress                    # baseline + defended -> predictions_stress.jsonl (cột variant)
    python src/run_lab.py overlays                  # -> submission/overlays/<image_id>.png (gold xanh, pred đỏ)
    python src/run_lab.py report                    # -> outputs/metrics_auto.md (KHÔNG nộp; copy bảng vào report.md)
    python src/run_lab.py all                       # probe -> sweep -> main -> stress -> overlays -> report

Model: Qwen3-VL-4B nhóm host chung trên Colab T4 (src/Colab_Host_Qwen3_VL_4B_T4.ipynb):
    export VLM_BASE_URL="https://<your-subdomain>.ngrok-free.app/v1"   VLM_API_KEY="<group-api-key>"
Mặc định --submission ./submission, --model lấy từ $LAB25_MODEL (mặc định Qwen/Qwen3-VL-4B-Instruct).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from client import VLMClient  # noqa: E402
from lab25.constants import DEFAULT_SWEEP_LEVELS, SPLIT_COUNTS, SPLITS  # noqa: E402
from lab25.geometry import box_errors  # noqa: E402
from lab25.io_utils import (abs_image_path, gold_schema_errors, group_info_errors, has_exif_rotation, image_size,  # noqa: E402
                            is_synthetic, list_split_images, load_gold, read_jsonl, sha256_file, write_jsonl)
from lab25.metrics import compute_metrics, metrics_markdown  # noqa: E402
from lab25.overlay import draw_overlay  # noqa: E402
from lab25.pipeline import run_split  # noqa: E402
from lab25.probe import run_probe  # noqa: E402
from lab25.sweep import find_sweet_spot, run_sweep  # noqa: E402


def load_converter(submission: Path):
    path = submission / "converter.py"
    if not path.exists():
        raise SystemExit(f"Không thấy {path} (lấy bản gốc converter.py trong thư mục submission/ của starter kit).")
    spec = importlib.util.spec_from_file_location("student_converter", path)
    mod = importlib.util.module_from_spec(spec)
    old, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # không tạo __pycache__ trong submission/
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = old
    return mod


def cmd_check(sub: Path, *, allow_synthetic: bool = False, solo: bool = False) -> bool:
    try:
        gold = load_gold(sub)
    except (ValueError, OSError) as e:
        print(f"  !! gold.jsonl: {e}")
        return False
    ok = True
    gerr = group_info_errors(sub / "group_info.json", solo=solo)
    print(f"  {'!! ' if gerr else 'OK '}group_info.json {'; '.join(gerr)}")
    ok &= not gerr
    schema_errors = gold_schema_errors(gold)
    for error in schema_errors:
        print(f"  !! {error}")
    if schema_errors:
        return False
    print(f"gold.jsonl: {len(gold)} dòng")
    shas = {}
    for split in SPLITS:
        imgs = list_split_images(sub, split)
        labeled = [g for g in gold.values() if g.get("split") == split]
        matched = {p.resolve() for p in imgs} == {abs_image_path(sub, g).resolve() for g in labeled}
        flag = "OK " if len(labeled) == SPLIT_COUNTS[split] == len(imgs) and matched else "!! "
        ok &= flag == "OK "
        print(f"  {flag}{split:<11} ảnh={len(imgs)}  gold={len(labeled)}  (cần {SPLIT_COUNTS[split]})")
    for g in gold.values():
        p = abs_image_path(sub, g)
        if not p.exists():
            print(f"  !! {g['image_id']}: thiếu file {p}"); ok = False; continue
        sha = sha256_file(p)
        if sha != g.get("sha256"):
            print(f"  !! {g['image_id']}: sha256 không khớp (ảnh bị sửa sau khi gán nhãn?)"); ok = False
        if sha in shas:
            print(f"  !! {g['image_id']}: trùng ảnh với {shas[sha]}"); ok = False
        shas[sha] = g["image_id"]
        if has_exif_rotation(p):
            print(f"  !! {g['image_id']}: còn EXIF rotation — chạy src/prepare_images.py"); ok = False
        if is_synthetic(p):
            print(f"  ~~ {g['image_id']}: ảnh SYNTHETIC (chỉ để chạy thử, không được nộp)")
            ok &= allow_synthetic
        if g.get("gold_box_norm1000") and box_errors(g["gold_box_norm1000"]):
            print(f"  !! {g['image_id']}: gold box lỗi {box_errors(g['gold_box_norm1000'])}"); ok = False
        if (g.get("width"), g.get("height")) != image_size(p):
            print(f"  !! {g['image_id']}: width/height trong gold khác ảnh thật"); ok = False
    print("=> OK" if ok else "=> CÒN LỖI, sửa trước khi chạy model")
    return ok


def cmd_overlays(sub: Path):
    gold = load_gold(sub)
    n = 0
    for fname in ("predictions_main.jsonl", "predictions_stress.jsonl"):
        for p in read_jsonl(sub / fname):
            g = gold[p["image_id"]]
            suffix = "_defended" if p.get("variant") == "defended" else ""
            cap = f"{p['image_id']}{suffix}: pred={p['decision']} gold={g.get('gold_decision')}"
            draw_overlay(abs_image_path(sub, g), g.get("gold_box_norm1000"), p.get("box_norm1000"),
                         sub / "overlays" / f"{p['image_id']}{suffix}.png", caption=cap)
            n += 1
    print(f"wrote {n} overlays to {sub / 'overlays'}")


def cmd_report(sub: Path, outputs: Path, iou_threshold: float):
    md = metrics_markdown(compute_metrics(sub, iou_threshold))
    import csv
    sweep_csv = sub / "token_sweep.csv"
    if sweep_csv.exists():
        with sweep_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError("token_sweep.csv không có dòng dữ liệu.")
        md += "\n### Token-Budget Sweep\n\n| " + " | ".join(rows[0].keys()) + " |\n|" + "---|" * len(rows[0]) + "\n"
        md += "\n".join("| " + " | ".join(r.values()) + " |" for r in rows)
        md += f"\n\n- Sweet spot (max_pixels thấp nhất box còn sống): **{find_sweet_spot(rows)}**\n"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "metrics_auto.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\n-> {outputs / 'metrics_auto.md'} (copy các bảng vào submission/report.md và viết phân tích)")


def cmd_ping(c) -> int:
    """1 lời gọi text-only nhỏ để kiểm tra endpoint, API key và tên model."""
    import time
    t0 = time.perf_counter()
    try:
        out = c.backend.chat(c.model, "You are a test endpoint.", "Reply with the single word: pong",
                             None, None, {"max_tokens": 5})
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"  FAIL {type(e).__name__}: {e}")
        print("  -> kiểm tra notebook Colab còn chạy, VLM_BASE_URL (đuôi /v1, URL ngrok đổi mỗi lần chạy lại cell cuối) và VLM_API_KEY")
        return 1
    print(f"  OK {round((time.perf_counter() - t0) * 1000)} ms — model trả lời: {out['text'].strip()!r}")
    if "qwen3-vl" not in c.model.lower():
        print(f"  CẢNH BÁO: model {c.model!r} không chứa 'qwen3-vl' -> grader sẽ đánh INVALID mọi trace")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["ping", "check", "probe", "sweep", "main", "stress", "overlays", "report", "all"])
    ap.add_argument("--submission", default="submission")
    ap.add_argument("--solo", action="store_true", help="kiểm tra roster một người cho check hoặc all")
    ap.add_argument("--outputs", default=None,
                    help="thư mục làm việc KHÔNG nộp (metrics_auto.md); mặc định <submission>/../outputs")
    ap.add_argument("--backend", default=None, help=argparse.SUPPRESS)  # "mock" — chỉ cho pytest
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None, help="mặc định $VLM_BASE_URL")
    ap.add_argument("--levels", type=int, nargs="+", default=list(DEFAULT_SWEEP_LEVELS))
    ap.add_argument("--iou-threshold", type=float, default=0.5)
    a = ap.parse_args(argv)
    if a.solo and a.step not in ("check", "all"):
        ap.error("--solo chỉ dùng với check hoặc all")
    sub = Path(a.submission)
    outputs = Path(a.outputs) if a.outputs else sub.resolve().parent / "outputs"

    if a.step == "check":
        return 0 if cmd_check(sub, solo=a.solo) else 1
    if a.step == "overlays":
        return cmd_overlays(sub)
    if a.step == "report":
        return cmd_report(sub, outputs, a.iou_threshold)

    trace = sub / "raw_traces.jsonl"

    def client():
        return VLMClient(trace, backend=a.backend, model=a.model, base_url=a.base_url)

    if a.step == "ping":
        c = client()
        print(f"== ping ({c.model} @ {getattr(c.backend, 'base_url', '-')})")
        return cmd_ping(c)  # không ghi trace
    conv = load_converter(sub)

    steps = ["probe", "sweep", "main", "stress"] if a.step == "all" else [a.step]
    if a.step == "all" and not cmd_check(sub, allow_synthetic=(a.backend == "mock"), solo=a.solo):
        return 1
    c = client()
    for step in steps:
        print(f"== {step} ({c.model})")
        if step == "probe":
            r = run_probe(c, sub, conv)
            print(f"  inferred: scale={r['inferred_scale']} order={r['inferred_order']} mean_iou={r['mean_iou']}")
            for im in r["images"]:
                print(f"  {im['image_id']:<14} raw={im['raw_box']} -> {im['converted_box_norm1000']} "
                      f"IoU={im['iou_with_gold']}")
        elif step == "sweep":
            rows = run_sweep(c, sub, conv, a.levels)
            for r in rows:
                print(f"  max_pixels={r['max_pixels']:>7} vtok={r['visual_tokens']} lat={r['latency_ms']}ms "
                      f"mem={r['peak_memory_mb']} IoU={r['iou_damage']} survived={r['box_survived']}")
            print(f"  sweet spot: {find_sweet_spot(rows)}")
        elif step == "main":
            write_jsonl(sub / "predictions_main.jsonl", run_split(c, sub, conv, ["main"], "baseline"))
        elif step == "stress":
            preds = run_split(c, sub, conv, ["abstention", "injection"], "baseline")
            preds += run_split(c, sub, conv, ["abstention", "injection"], "defended")
            write_jsonl(sub / "predictions_stress.jsonl", preds)
    if a.step == "all":
        cmd_overlays(sub)
        cmd_report(sub, outputs, a.iou_threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)

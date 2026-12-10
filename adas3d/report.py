"""Aggregate report (Markdown + JSON) from run results. Never claims PASS for runs that were not PASS."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .metrics import format_table
from .scoring import DOMAIN_TEXT, latency_summary

ICON = {"PASS": "PASS", "FAIL": "FAIL", "INVALID": "INVALID", "INCONCLUSIVE": "INCONCLUSIVE", "SIM_ONLY": "SIM_ONLY (giả)"}


def build_report(results: list[dict], cfg: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    lats = [x for r in results for x in (r.get("latency_ms") or [])]
    summ = latency_summary(lats)
    counts: dict[str, int] = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    data = {"generated": stamp, "counts": counts, "latency": summ, "results": results,
            "steer_direction_verified": cfg["servo"].get("steer_direction_verified", False)}
    jp = out_dir / f"report_{stamp}.json"
    jp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    L = [f"# Báo cáo kiểm thử ADAS vòng kín — {stamp}", "",
         "Đồng hồ mốc: `time.monotonic()` của laptop. Không trừ trực tiếp thời gian ESP32 với thời gian Pi.", "",
         f"Chiều rẽ servo đã xác nhận: **{data['steer_direction_verified']}** "
         "(nếu False, các tiêu chí phụ thuộc chiều rẽ là INCONCLUSIVE).", "",
         "## Tổng hợp", ""]
    for k in ("PASS", "FAIL", "INCONCLUSIVE", "INVALID", "SIM_ONLY"):
        if k in counts:
            L.append(f"- {ICON[k]}: {counts[k]}")
    L += ["", "## Độ trễ", "",
          f"Định nghĩa: thời gian từ sự kiện kích hoạt (xem từng tiêu chí) đến khung USB đầu tiên báo xe dừng/đổi trạng thái, "
          f"đo trên đồng hồ laptop; gồm lượng tử hóa USB ~{cfg['usb']['expected_period_ms']} ms nên sai số ±{cfg['usb']['expected_period_ms']} ms. "
          "Với mốc `last_assist` mốc kích hoạt chính là khung USB đầu tiên thấy assistCount ngừng tăng.", ""]
    if summ["n"]:
        L.append(f"- n={summ['n']}, trung vị {summ['median_ms']:.0f} ms, lớn nhất {summ['max_ms']:.0f} ms")
    else:
        L.append("- Chưa có phép đo độ trễ hợp lệ.")
    L += ["", "## Kết quả từng ca", "", "| Ca | Kết quả | Nguyên nhân / ghi chú | Hướng lỗi (gợi ý) | Log |", "|---|---|---|---|---|"]
    for r in results:
        dom = ", ".join(d["text"] for d in r.get("fault_domains", [])) or "-"
        L.append(f"| {r['case']} | {ICON.get(r['verdict'], r['verdict'])} | {r['reason'][:300].replace('|', '/')} | {dom} | `{r.get('log_dir', '')}` |")
    L += ["", "## Chi tiết tiêu chí", ""]
    for r in results:
        L.append(f"### {r['case']} — {r['verdict']} (kết thúc: {r.get('end_reason')}, {r.get('duration_s')} s, seed {r.get('seed')})")
        for c in r["checks"]:
            L.append(f"- **{c['id']}**: {c['status']} — {c['detail']}")
        met = r.get("metrics")
        if met and "error" not in met:
            L += ["", "| Chỉ số | Giá trị |", "|---|---|"]
            L += [f"| {k} | {v} |" for k, v in format_table(met)]
            if met.get("esp_transitions"):
                L += ["", "Chuyển trạng thái ESP32 (đồng hồ laptop; đối chiếu với log Pi):", ""]
                L += [f"- t={tr['t']:.2f}s {tr['field']}: {tr['from']} → {tr['to']}" for tr in met["esp_transitions"][:60]]
                if len(met["esp_transitions"]) > 60:
                    L.append(f"- … còn {len(met['esp_transitions']) - 60} chuyển trạng thái nữa trong result.json")
        L.append("")
    L += ["## Giới hạn của báo cáo", "",
          "- Khoảng cách trong cảnh là dữ liệu mô phỏng dùng chấm điểm, không phải khoảng cách Pi đo được.",
          "- Phân biệt lỗi nhận diện và lỗi quyết định cần log phía Pi (chưa đồng bộ đồng hồ).",
          "- Bảng PWM→m/s, chiều dài cơ sở, góc lái tối đa là giá trị giả định chưa hiệu chỉnh.",
          "- Cảnh 3D chưa được xác nhận tương thích TriLiteNet cho tới khi chạy qua camera thật.",
          "- Ca SIM_ONLY dùng telemetry giả và không phải bằng chứng về hệ thống.",
          "- Phạm vi: đường 3 làn CÙNG CHIỀU, chỉ vùng phía trước camera; không có xe vượt/tiếp cận từ phía sau, không có xe "
          "ngược chiều, không người đi bộ/vật thể tùy ý. Vùng ngoài ảnh không được coi là trống.",
          "- Động học xe ảo (tăng/giảm tốc, tốc độ quay lái) và ngưỡng của các tiêu chí giữ làn/chuyển làn là giả định, chưa hiệu chỉnh.", ""]
    mp = out_dir / f"report_{stamp}.md"
    mp.write_text("\n".join(L), encoding="utf-8")
    return mp, jp

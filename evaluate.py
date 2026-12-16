"""20장 일괄 평가: 같은 파라미터로 전부 처리해 결과를 저장하고, 조건별 성공률 표를 만든다.

실행: python evaluate.py [--blur 5 --low 50 --high 150]
- output/eval_b5_l50_h150/ 에 이미지별 윤곽선/스캔 결과와 한눈에 보는 sheet.jpg 저장
- 성공 판정은 사람이 결과를 보고 conditions.csv 의 success 열(O/X)에 적는다.
  판정이 적혀 있으면 조건별 성공률 표를 출력한다.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scanner import DEFAULT_BLUR, DEFAULT_HIGH, DEFAULT_LOW, OUTPUT_DIR, load_image, save_image, scan

ROOT = Path(__file__).parent
GROUPS = ["단순 배경+정면", "그림자", "45도 이상 기울어짐", "복잡한 배경"]


def tile(contours, result, no, size=(180, 240)):
    """윤곽선 이미지와 스캔 결과를 나란히 붙인 작은 칸 (sheet.jpg 용)."""
    if result is None:
        result = np.full((size[1], size[0]), 90, np.uint8)
        cv2.putText(result, "NOT FOUND", (20, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
    right = cv2.cvtColor(cv2.resize(result, size), cv2.COLOR_GRAY2BGR)
    t = np.hstack([cv2.resize(contours, size), right])
    cv2.putText(t, str(no), (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
    return t


def evaluate(blur, low, high):
    rows = list(csv.DictReader(open(ROOT / "conditions.csv", encoding="utf-8")))
    out_dir = OUTPUT_DIR / f"eval_b{blur}_l{low}_h{high}"
    out_dir.mkdir(parents=True, exist_ok=True)

    tiles = []
    for r in rows:
        out = scan(load_image(ROOT / "cv19_test_images" / r["file"]), blur, low, high)
        no = int(r["no"])
        save_image(out_dir / f"{no:02d}_contours.jpg", out["contours"])
        if out["result"] is not None:
            save_image(out_dir / f"{no:02d}_scanned.png", out["result"])
        tiles.append(tile(out["contours"], out["result"], no))
        print(f"{no:2d} {r['group']:<12} {'검출' if out['corners'] is not None else '미검출'}")

    cols = 4
    sheet_rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    save_image(out_dir / "sheet.jpg", np.vstack(sheet_rows))
    print(f"\n결과 저장: {out_dir.relative_to(ROOT)}/sheet.jpg")
    return rows


def summary(rows):
    """conditions.csv 의 success(O/X) 판정으로 조건별 성공률 마크다운 표를 만든다."""
    judged = [r for r in rows if r.get("success", "").strip() in ("O", "X")]
    if len(judged) < len(rows):
        return None
    lines = ["| 조건 | 테스트 수 | 성공 | 실패 | 성공률 |", "|---|---|---|---|---|"]
    for g in GROUPS + ["전체"]:
        part = rows if g == "전체" else [r for r in rows if r["group"] == g]
        ok = sum(r["success"].strip() == "O" for r in part)
        lines.append(f"| {g} | {len(part)} | {ok} | {len(part) - ok} | {ok / len(part):.0%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--blur", type=int, default=DEFAULT_BLUR)
    parser.add_argument("--low", type=int, default=DEFAULT_LOW)
    parser.add_argument("--high", type=int, default=DEFAULT_HIGH)
    args = parser.parse_args()
    table = summary(evaluate(args.blur, args.low, args.high))
    print(table if table else "\nconditions.csv 의 success 열에 O/X 판정을 채우면 성공률 표가 나옵니다.")

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scanner import DEFAULT_BLUR, DEFAULT_HIGH, DEFAULT_LOW, OUTPUT_DIR, load_image, save_image, scan

ROOT = Path(__file__).parent
GROUPS = ["단순 배경+정면", "그림자", "45도 이상 기울어짐", "복잡한 배경"]


def tile(contours, result, no, size=(180, 240)):
    if result is None:
        result = np.full((size[1], size[0]), 90, np.uint8)
        cv2.putText(result, "NOT FOUND", (20, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 255, 2)
    right = cv2.cvtColor(cv2.resize(result, size), cv2.COLOR_GRAY2BGR)
    t = np.hstack([cv2.resize(contours, size), right])
    cv2.putText(t, str(no), (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 0), 2)
    return t


def evaluate(blur, low, high):
    """20장을 같은 파라미터로 처리해 결과 이미지와 sheet.jpg를 저장한다."""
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
    """conditions.csv의 O/X 판정으로 조건별 성공률 표를 만든다."""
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

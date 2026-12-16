"""이미지 탐색적 분석(EDA): 밝기 히스토그램과 통계로 쉬운/어려운 케이스를 비교한다.

실행: python eda.py
- output/eda/histograms.png   : 20장 각각의 밝기 히스토그램
- output/eda/easy_vs_hard.png : 쉬운 케이스 vs 어려운 케이스 평균 히스토그램
- output/eda/darkness.png     : 같은 사진을 점점 어둡게 했을 때 히스토그램과 엣지 변화
- output/eda/stats.csv        : 이미지별 밝기 통계
"""
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np

from scanner import DEFAULT_BLUR, DEFAULT_HIGH, DEFAULT_LOW, OUTPUT_DIR, PROCESS_HEIGHT, detect_edges, load_image, preprocess, scan

ROOT = Path(__file__).parent
EASY = "단순 배경+정면"
DARK_DEMO_NO = 5  # 어둡게 만들기 실험에 쓸 쉬운 케이스
plt.rcParams["font.family"] = ["AppleGothic", "Malgun Gothic", "NanumGothic", "DejaVu Sans"]  # OS별 한글 글꼴
plt.rcParams["axes.unicode_minus"] = False


def load_small(file):
    img = load_image(ROOT / "cv19_test_images" / file)
    scale = PROCESS_HEIGHT / img.shape[0]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def histogram(gray):
    return np.bincount(gray.ravel(), minlength=256) / gray.size  # 밝기별 픽셀 비율


def plot_all(rows, grays, out_dir):
    fig, axes = plt.subplots(4, 5, figsize=(20, 13))
    for r, gray, ax in zip(rows, grays, axes.flat):
        color = "tab:blue" if r["group"] == EASY else "tab:red"
        ax.fill_between(range(256), histogram(gray), color=color, alpha=0.6)
        ax.set_title(f"{r['no']}. {r['group']} ({r['success']})\n평균 {gray.mean():.0f}, 표준편차 {gray.std():.0f}", fontsize=10)
        ax.set_xlim(0, 255)
        ax.set_yticks([])
    fig.suptitle("이미지별 밝기 히스토그램 (파랑: 쉬운 케이스, 빨강: 어려운 케이스, O/X: 검출 성공 여부)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "histograms.png", dpi=80)
    plt.close(fig)


def plot_easy_vs_hard(rows, grays, out_dir):
    hists = np.array([histogram(g) for g in grays])
    easy = np.array([r["group"] == EASY for r in rows])
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hists[easy].mean(axis=0), label=f"쉬운 케이스 평균 ({easy.sum()}장)", color="tab:blue")
    ax.plot(hists[~easy].mean(axis=0), label=f"어려운 케이스 평균 ({(~easy).sum()}장)", color="tab:red")
    ax.axvline(100, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("밝기 (0=검정, 255=흰색)")
    ax.set_ylabel("픽셀 비율")
    ax.set_title("쉬운 케이스 vs 어려운 케이스 밝기 분포 (점선: 어두운 영역 기준 100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "easy_vs_hard.png", dpi=100)
    plt.close(fig)


def darkness_experiment(small, out_dir):
    """그림자를 흉내 내어 밝기에 0.2~1.0을 곱하고, 같은 Canny 임계값으로 엣지가 얼마나 남는지 본다."""
    factors = [1.0, 0.7, 0.4, 0.2]
    fig, axes = plt.subplots(2, len(factors), figsize=(16, 7))
    results = []
    for f, ax_h, ax_e in zip(factors, axes[0], axes[1]):
        dark = (small.astype(np.float32) * f).astype(np.uint8)
        gray = cv2.cvtColor(dark, cv2.COLOR_BGR2GRAY)
        edges = detect_edges(preprocess(dark, DEFAULT_BLUR), DEFAULT_LOW, DEFAULT_HIGH)
        found = scan(dark)["corners"] is not None
        ratio = (edges > 0).mean()
        results.append((f, gray.mean(), gray.std(), ratio, found))
        ax_h.fill_between(range(256), histogram(gray), color="tab:purple", alpha=0.6)
        ax_h.set_xlim(0, 255)
        ax_h.set_yticks([])
        ax_h.set_title(f"밝기 x{f}: 평균 {gray.mean():.0f}, 표준편차 {gray.std():.0f}")
        ax_e.imshow(edges, cmap="gray")
        ax_e.axis("off")
        ax_e.set_title(f"엣지 픽셀 {ratio:.1%}, 문서 {'검출' if found else '미검출'}")
    fig.suptitle(f"같은 사진({DARK_DEMO_NO}번)을 어둡게 만들수록 분포가 왼쪽으로 좁아지고 엣지가 사라진다 (Canny {DEFAULT_LOW}/{DEFAULT_HIGH})")
    fig.tight_layout()
    fig.savefig(out_dir / "darkness.png", dpi=80)
    plt.close(fig)
    return results


def main():
    out_dir = OUTPUT_DIR / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "conditions.csv", encoding="utf-8")))
    smalls = [load_small(r["file"]) for r in rows]
    grays = [cv2.cvtColor(s, cv2.COLOR_BGR2GRAY) for s in smalls]

    plot_all(rows, grays, out_dir)
    plot_easy_vs_hard(rows, grays, out_dir)

    records = [{"no": r["no"], "group": r["group"], "success": r["success"], "mean": round(float(g.mean()), 1),
                "std": round(float(g.std()), 1), "dark_ratio": round(float((g < 100).mean()), 3)}
               for r, g in zip(rows, grays)]
    with open(out_dir / "stats.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)

    for label, part in (("쉬운", [x for x in records if x["group"] == EASY]),
                        ("어려운", [x for x in records if x["group"] != EASY])):
        print(f"{label} 케이스 {len(part)}장: 평균 밝기 {np.mean([p['mean'] for p in part]):.0f}, "
              f"표준편차 {np.mean([p['std'] for p in part]):.0f}, 어두운 픽셀(<100) 비율 {np.mean([p['dark_ratio'] for p in part]):.0%}")

    print("\n어둡게 만들기 실험 (밝기 배율 / 평균 / 표준편차 / 엣지 픽셀 비율 / 문서 검출)")
    for f, m, s, ratio, found in darkness_experiment(smalls[DARK_DEMO_NO - 1], out_dir):
        print(f"x{f:.1f}  {m:5.0f}  {s:5.0f}  {ratio:6.1%}  {'검출' if found else '미검출'}")
    print(f"\n그래프 저장: {out_dir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

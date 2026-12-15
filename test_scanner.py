"""좌표 정렬과 투시 변환 확인용 테스트. 실행: python test_scanner.py"""
import itertools

import cv2
import numpy as np

from scanner import order_points, scan

EXPECTED = [[10, 10], [110, 20], [100, 200], [5, 190]]  # 좌상, 우상, 우하, 좌하

# 입력 순서가 어떻게 섞여 있어도 같은 순서로 정렬돼야 한다.
for perm in itertools.permutations(EXPECTED):
    assert np.allclose(order_points(perm), EXPECTED), perm

# 정확히 45도 기운 마름모: x+y 방식이면 같은 값이 둘 나와 헷갈리는 경우
diamond = [[50, 0], [100, 50], [50, 100], [0, 50]]
ordered = order_points(diamond[::-1])
assert len({tuple(p) for p in ordered.tolist()}) == 4, "같은 점이 두 번 뽑혔습니다"

# 검은 배경 위 흰 사각형(기울어짐)을 찾아서 펴는지 확인
canvas = np.zeros((400, 400, 3), np.uint8)
quad = np.array([[80, 60], [320, 100], [300, 340], [60, 300]], np.int32)
cv2.fillPoly(canvas, [quad], (255, 255, 255))
out = scan(canvas)
assert out["corners"] is not None, "사각형을 찾지 못했습니다"
assert np.abs(order_points(out["corners"]) - quad).max() < 10, out["corners"]
print("모든 테스트 통과")

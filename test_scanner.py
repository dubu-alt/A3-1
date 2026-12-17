import itertools

import cv2
import numpy as np

from scanner import order_points, scan

EXPECTED = [[10, 10], [110, 20], [100, 200], [5, 190]]

for perm in itertools.permutations(EXPECTED):
    assert np.allclose(order_points(perm), EXPECTED), perm

diamond = [[50, 0], [100, 50], [50, 100], [0, 50]]
ordered = order_points(diamond[::-1])
assert len({tuple(p) for p in ordered.tolist()}) == 4, "같은 점이 두 번 뽑혔습니다"

canvas = np.zeros((400, 400, 3), np.uint8)
quad = np.array([[80, 60], [320, 100], [300, 340], [60, 300]], np.int32)
cv2.fillPoly(canvas, [quad], (255, 255, 255))
out = scan(canvas)
assert out["corners"] is not None, "사각형을 찾지 못했습니다"
assert np.abs(order_points(out["corners"]) - quad).max() < 10, out["corners"]
print("모든 테스트 통과")

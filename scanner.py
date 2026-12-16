"""문서 스캐너: 원본 → 전처리 → 엣지 → 윤곽선 → 변환 결과를 단계별 창으로 보여준다.

실행: python scanner.py <이미지 경로>
키: s = 결과 저장, q 또는 ESC = 종료
"""
import sys
from pathlib import Path

import cv2
import numpy as np

DEFAULT_BLUR = 5      # 가우시안 커널 크기 (홀수)
DEFAULT_LOW = 30      # Canny 낮은 임계값 (5가지 조합 실험 중 20장 성공이 가장 많았던 값)
DEFAULT_HIGH = 100    # Canny 높은 임계값
MIN_AREA_RATIO = 0.1  # 이미지 넓이의 10%보다 작은 윤곽선은 노이즈로 본다
PROCESS_HEIGHT = 500  # 검출은 이 높이로 줄여서 한다
OUTPUT_DIR = Path(__file__).parent / "output"


def load_image(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    # cv2.imread는 일부 환경에서 한글 경로를 못 읽어서, 바이트로 읽은 뒤 디코딩한다.
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {path}")
    return img


def save_image(path, img):
    # 저장도 한글 경로 문제를 피하려고 인코딩 후 바이트로 쓴다.
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise IOError(f"이미지를 저장할 수 없습니다: {path}")
    buf.tofile(str(path))


def preprocess(img, blur):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = blur if blur % 2 == 1 else blur + 1  # 가우시안 커널은 홀수만 허용된다
    return cv2.GaussianBlur(gray, (k, k), 0)


def detect_edges(blurred, low, high):
    edges = cv2.Canny(blurred, low, high)
    # 문서 테두리가 군데군데 끊기면 닫힌 윤곽선이 안 생기므로, 닫힘 연산으로 작은 틈을 메운다.
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def find_document(edges):
    """가장 큰 '꼭짓점 4개짜리' 윤곽선을 찾는다. 없으면 None."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = edges.shape[0] * edges.shape[1] * MIN_AREA_RATIO
    # 볼록 껍질(convex hull): 고무줄로 감싼 모양. 테두리가 안쪽으로 패이거나 끊겨도 바깥 윤곽을 살린다.
    hulls = [cv2.convexHull(c) for c in contours]
    for c in sorted(hulls, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area:
            break  # 넓이순으로 정렬했으니 이후는 전부 더 작다
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def order_points(pts):
    """4개 점을 좌상, 우상, 우하, 좌하 순서로 정렬한다.

    무게중심에서 본 각도로 정렬하면 시계 방향 순서가 된다(이미지는 y축이 아래로 향하므로).
    그다음 x+y가 가장 작은 점(좌상)이 맨 앞에 오도록 돌린다.
    x+y, y-x만 쓰는 방식은 정확히 45도 기울면 같은 점이 두 번 뽑힐 수 있어서 각도 방식을 썼다.
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    start = np.argmin(clockwise.sum(axis=1))
    return np.roll(clockwise, -start, axis=0)


def warp(img, pts):
    tl, tr, br, bl = order_points(pts)
    # 마주 보는 두 변 중 긴 쪽을 결과 크기로 써야 글씨가 눌리지 않는다.
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), dst)
    return cv2.warpPerspective(img, matrix, (width, height))


def binarize(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 전체에 한 임계값을 쓰면 그림자 쪽이 통째로 검게 된다. 주변 21x21 평균과 비교해 지역별로 판단한다.
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)


def scan(img, blur=DEFAULT_BLUR, low=DEFAULT_LOW, high=DEFAULT_HIGH):
    """전체 파이프라인. 각 단계 이미지와 찾은 꼭짓점을 돌려준다(못 찾으면 corners, result는 None)."""
    # 원본 해상도에서는 종이 결이나 글씨까지 엣지로 잡혀서, 줄인 이미지로 검출하고 좌표만 원본 크기로 되돌린다.
    scale = min(1.0, PROCESS_HEIGHT / img.shape[0])
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blurred = preprocess(small, blur)
    edges = detect_edges(blurred, low, high)
    corners = find_document(edges)
    if corners is not None:
        corners = corners / scale
    contour_view = img.copy()
    result = None
    if corners is not None:
        cv2.polylines(contour_view, [order_points(corners).astype(np.int32)], True, (0, 0, 255), 8)
        result = binarize(warp(img, corners))
    return {"preprocessed": blurred, "edges": edges, "contours": contour_view,
            "corners": corners, "result": result}


def fit(img, max_h=600):
    """화면에 맞게 줄인 복사본 (처리는 원본 크기로 한다)."""
    scale = max_h / img.shape[0]
    return cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img


def run_gui(path):
    img = load_image(path)
    cv2.namedWindow("Controls")
    cv2.createTrackbar("Blur Kernel", "Controls", DEFAULT_BLUR, 31, lambda v: None)
    cv2.createTrackbar("Canny Low", "Controls", DEFAULT_LOW, 255, lambda v: None)
    cv2.createTrackbar("Canny High", "Controls", DEFAULT_HIGH, 255, lambda v: None)
    not_found = np.full((300, 400), 255, np.uint8)
    cv2.putText(not_found, "Document not found", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)

    while True:
        blur = max(1, cv2.getTrackbarPos("Blur Kernel", "Controls"))
        low = cv2.getTrackbarPos("Canny Low", "Controls")
        high = cv2.getTrackbarPos("Canny High", "Controls")
        out = scan(img, blur, low, high)

        cv2.imshow("1 Original", fit(img))
        cv2.imshow("2 Preprocessed", fit(out["preprocessed"]))
        cv2.imshow("3 Edges", fit(out["edges"]))
        cv2.imshow("4 Contours", fit(out["contours"]))
        cv2.imshow("5 Result", fit(out["result"]) if out["result"] is not None else not_found)

        key = cv2.waitKey(50) & 0xFF
        if key == ord("s") and out["result"] is not None:
            OUTPUT_DIR.mkdir(exist_ok=True)
            save_path = OUTPUT_DIR / f"scanned_{Path(path).stem}.png"
            save_image(save_path, out["result"])
            print(f"저장했습니다: {save_path.name} (blur={blur}, low={low}, high={high})")
        elif key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    image_path = sys.argv[1] if len(sys.argv) > 1 else input("이미지 경로를 입력하세요: ").strip()
    try:
        run_gui(image_path)
    except FileNotFoundError as e:
        # 없는 경로나 이미지가 아닌 파일이면 긴 에러 대신 원인만 알려 주고 종료한다.
        sys.exit(f"오류: {e}")

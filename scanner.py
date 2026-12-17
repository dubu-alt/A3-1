import sys
from pathlib import Path

import cv2
import numpy as np

DEFAULT_BLUR = 5
DEFAULT_LOW = 30
DEFAULT_HIGH = 100
MIN_AREA_RATIO = 0.1
PROCESS_HEIGHT = 500
OUTPUT_DIR = Path(__file__).parent / "output"


def load_image(path):
    if not Path(path).is_file():
        raise FileNotFoundError(f"파일이 없습니다: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"이미지를 열 수 없습니다: {path}")
    return img


def save_image(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise IOError(f"이미지를 저장할 수 없습니다: {path}")
    buf.tofile(str(path))


def preprocess(img, blur):
    """흑백 변환 후 가우시안 블러로 노이즈를 줄인다."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = blur if blur % 2 == 1 else blur + 1
    return cv2.GaussianBlur(gray, (k, k), 0)


def detect_edges(blurred, low, high):
    """Canny로 엣지를 찾고, 닫힘 연산으로 끊긴 테두리를 메운다."""
    edges = cv2.Canny(blurred, low, high)
    return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))


def find_document(edges):
    """가장 큰 꼭짓점 4개짜리 윤곽선을 문서로 보고 좌표를 돌려준다. 없으면 None."""
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = edges.shape[0] * edges.shape[1] * MIN_AREA_RATIO
    hulls = [cv2.convexHull(c) for c in contours]
    for c in sorted(hulls, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) < min_area:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def order_points(pts):
    """4개 점을 좌상, 우상, 우하, 좌하 순서로 정렬한다 (중심 기준 각도 정렬, 직접 구현)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    clockwise = pts[np.argsort(angles)]
    start = np.argmin(clockwise.sum(axis=1))
    return np.roll(clockwise, -start, axis=0)


def warp(img, pts):
    """꼭짓점 4개를 반듯한 직사각형으로 펴는 투시 변환."""
    tl, tr, br, bl = order_points(pts)
    width = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    height = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), dst)
    return cv2.warpPerspective(img, matrix, (width, height))


def binarize(img):
    """적응형 이진화로 그림자가 있어도 글씨를 선명하게 만든다."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10)


def scan(img, blur=DEFAULT_BLUR, low=DEFAULT_LOW, high=DEFAULT_HIGH):
    """전체 파이프라인. 단계별 이미지와 꼭짓점을 돌려준다 (못 찾으면 corners, result는 None)."""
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
        sys.exit(f"오류: {e}")

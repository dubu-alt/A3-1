# A3-1 문서 스캐너

OpenCV와 NumPy로 비스듬히 찍힌 문서를 찾아 반듯하게 펴 주는 스캐너입니다.

## 준비

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 실행

```bash
python scanner.py "cv19_test_images/깔끔한 서비스 이용 신청서-1.png"
```

- 창 5개(Original, Preprocessed, Edges, Contours, Result)와 Controls 트랙바 창이 열립니다.
- 트랙바로 Blur Kernel, Canny Low, Canny High를 바꾸면 결과가 바로 바뀝니다.
- `s`: 결과를 `output/scanned_<파일명>.png`로 저장, `q` 또는 `ESC`: 종료

## 테스트

```bash
python test_scanner.py
```

## 평가와 분석

```bash
python evaluate.py                              # 20장 일괄 처리 (기본: 블러 5, Canny 30/100)
python evaluate.py --blur 9 --low 30 --high 100 # 다른 파라미터로 비교 (GUI 없는 환경에서도 동작)
python eda.py                                   # 히스토그램 분석 → output/eda/
```

- 성공 판정은 결과 이미지를 보고 `conditions.csv`의 `success` 열(O/X)에 적습니다. 판정이 다 채워져 있으면 `evaluate.py`가 조건별 성공률 표를 출력합니다.
- 분석 결과는 [REPORT.md](REPORT.md)에 있습니다.

## 처리 과정

1. 검출용으로 높이 500px로 축소
2. Grayscale 변환 + 가우시안 블러
3. Canny 엣지 검출 + 닫힘 연산으로 끊긴 테두리 메우기
4. 윤곽선 → 볼록 껍질 → 면적 필터(10% 이상) → approxPolyDP로 꼭짓점 4개 찾기
5. 좌표 정렬(좌상, 우상, 우하, 좌하), 각도 기반으로 직접 구현
6. getPerspectiveTransform + warpPerspective로 원본 해상도에서 펴기
7. 적응형 이진화(Adaptive Threshold)

테스트 이미지: 표준 테스트셋 `cv19_test_images/` 20장. 조건별 그룹은 `conditions.csv`에 있습니다.

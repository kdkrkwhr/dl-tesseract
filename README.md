# OpenCV와 Tesseract로 번호판 문자 읽기

자동차 사진에서 번호판 후보를 찾아 문자를 읽는 2019년 OCR 실험입니다. [원본 샘플](./testData/success/0511.png) 한 장으로 검출부터 인식까지 따라갈 수 있습니다.

![번호판 검출 및 문자 인식 예시](https://i.postimg.cc/sgJLT1qm/tesseract.png)

## 샘플 실행

1. 기존 실험 환경은 Python 3.7.3, OpenCV 3.4.1, Tesseract 4.0.0입니다. Python 환경에는 NumPy, Pillow, pytesseract가 필요합니다. `tesseract --list-langs`에서 영어 데이터 `eng`가 보이는지 확인하세요.
2. 저장소 루트에서 `python main.py`를 실행합니다. 다른 사진을 시험하려면 [main.py](./main.py) 마지막 부분의 `cv2.imread(...)` 경로를 바꾸세요.
3. 후보가 조건을 통과하면 콘솔의 `TEXT :` 뒤에 인식 문자열이 출력되고, 이미지 창에는 후보 영역과 문자열이 표시됩니다. 키를 누르면 창이 종료됩니다.

## 검출 과정

흐림 처리한 흑백 이미지에서 경계선을 찾고, 가까운 선들을 연결한 뒤 윤곽선의 기울기와 가로세로 비율로 번호판 후보를 좁힙니다. 후보를 잘라 이진화한 뒤 Tesseract의 영어 모델로 읽습니다. 코드가 `findContours`의 반환값 세 개를 받으므로 원본을 실행할 때는 OpenCV 3.x를 사용하세요.

[당시 참고한 JTessBoxEditor 영상](https://www.youtube.com/watch?v=HgeksbqH0ng)

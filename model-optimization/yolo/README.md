# YOLO 모델 최적화

## 실습 환경 · PyTorch 2.15.0+cpu · Ultralytics · PC CPU

COCO128에서 입력 크기 640으로 YOLOv5su와 YOLOv8s를 평가했습니다. 합성곱 가중치에 양자화와 가지치기를 적용하고, 예제 이미지로 탐지 결과와 CPU 추론 시간을 확인했습니다.

[실습 노트북 보기](yolo_optimization.ipynb)

## 양자화 결과

| 설정 | YOLOv5su mAP50–95 | YOLOv8s mAP50–95 | YOLOv8s 예상 크기 |
| --- | ---: | ---: | ---: |
| FP32 기준 | 55.8% | 59.0% | 42.6 MiB |
| 8비트 채널별 | 55.9% | 58.9% | 10.7 MiB |
| 8비트 층 전체 | 54.5% | 57.5% | 10.7 MiB |
| 6비트 채널별 | 54.6% | 58.8% | 8.0 MiB |
| 4비트 채널별 | 13.9% | 18.8% | 5.4 MiB |

양자화한 값을 실수 가중치에 되돌려 넣고 평가했습니다. 예상 크기는 대상 가중치를 해당 비트 수로 저장한다고 가정한 값이며, ONNX 파일 크기나 정수 추론 속도는 이 표에서 측정하지 않았습니다.

## 가지치기와 CPU 추론

| 가지치기 비율 | YOLOv5su mAP50–95 | YOLOv8s mAP50–95 |
| --- | ---: | ---: |
| 10% | 55.9% | 59.0% |
| 30% | 53.4% | 54.3% |
| 50% | 33.5% | 29.7% |

YOLOv8s는 기준 평가에서 이미지당 65.3 ms, 구조가 더 작은 YOLOv8n은 28.1 ms였습니다. YOLOv8n의 mAP50–95는 44.7%였습니다. COCO128에서 얻은 실습 결과입니다.

## 모델별 탐지 결과

### 정확도와 추론 시간

COCO128에서 입력 크기 640으로 YOLOv5·YOLOv8·YOLO26의 n·s 모델 6개를 비교했습니다. 이 그래프는 앞의 양자화·가지치기 실험과 별도로 측정한 결과입니다. 그래프에서 왼쪽일수록 이미지 한 장을 빠르게 처리하고, 위쪽일수록 mAP50–95가 높습니다.

![COCO128에서 YOLOv5·YOLOv8·YOLO26의 n·s 모델 6개의 mAP50–95와 이미지당 추론 시간 비교](assets/map_vs_speed.png)

### 같은 이미지의 탐지 결과

| YOLOv5n | YOLOv8n | YOLO26n |
| --- | --- | --- |
| ![YOLOv5n의 버스와 사람 탐지 결과](assets/compare_v5n.jpg) | ![YOLOv8n의 버스와 사람 탐지 결과](assets/compare_v8n.jpg) | ![YOLO26n의 버스와 사람 탐지 결과](assets/compare_26n.jpg) |

다른 모델의 탐지 결과도 볼 수 있습니다. [YOLOv5s](assets/compare_v5s.jpg) · [YOLOv8s](assets/compare_v8s.jpg) · [YOLO26s](assets/compare_26s.jpg)

## 실행

Jupyter에서 ultralytics, torch, matplotlib, opencv-python을 사용할 수 있는 환경을 선택합니다. 모델 가중치와 COCO128은 첫 실행 시 내려받을 수 있습니다. ONNX 내보내기에는 onnx가 필요합니다. OpenCV 창 실습은 로컬 GUI에서 선택 실행하며, 기본 입력은 Ultralytics 예제 이미지입니다.

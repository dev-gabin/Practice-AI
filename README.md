# Practice-AI

PC에서 컴퓨터 비전 모델을 경량화하고, TOPST AI-G 보드에서 객체 탐지 결과를 확인한 실습 기록입니다. PC 최적화 실험과 보드 데모는 서로 다른 모델을 사용했습니다.

## 엣지 AI 관제 시스템

[시스템 구조와 실시간 관찰 결과](./board-inference/edge-monitoring/)에서 Raspberry Pi 5의 탐지 결과가 D3-G를 거쳐 AI-G의 재검증으로 이어지는 과정을 정리했습니다. [오프라인 예제](./board-inference/edge-monitoring/replay.py)로 짧은 가림과 중복 메시지가 사건 수에 미치는 영향을 확인할 수 있습니다.

## 실습 코드

[YOLO 학습부터 ONNX 출력 검증까지](./vision-lab/)에서 데이터 준비, 모델 학습, 그래프 분리와 보드 로그 분석 코드를 확인할 수 있습니다. `python smoke.py`로 합성 이미지 생성부터 ONNX 출력 비교까지 CPU에서 실행할 수 있습니다.

## 로컬 GPU 학습

[RTX 4060 학습 결과와 12월 8일 수업 노트](./model-optimization/gpu-training/)에서 행렬 곱 비교와 YOLOv8n 검증 결과를 확인할 수 있습니다. 4,000 × 4,000 행렬 곱은 CPU 256 ms, GPU 13.8 ms로 측정됐습니다. COCO8 3에폭 학습과 최종 검증에는 36초가 걸렸습니다.

## PC에서 모델 최적화

| 실습 | 환경 | 주요 결과 |
|---|---|---|
| [Fashion-MNIST 분류](./model-optimization/fashion-mnist/) | TensorFlow · TFLite | INT8 변환으로 파일 크기가 812 KiB에서 211 KiB로 줄고 정확도는 87.85%에서 87.83%로 변했습니다. |
| [Fashion-MNIST 분류](./model-optimization/fashion-mnist-pytorch/) | PyTorch | 동적 INT8 적용 후 정확도는 89.64%로 원본보다 0.01%p 낮았고, 직렬화 크기는 약 811 KiB에서 221 KiB로 줄었습니다. |
| [YOLO 객체 탐지](./model-optimization/yolo/) | PyTorch · Ultralytics | COCO128에서 YOLOv8s의 mAP50–95는 원본 59.0%, 채널별 8비트 모의 양자화 58.9%, 4비트 18.8%였습니다. |

[웹캠 입력 비교](./model-optimization/yolo/#웹캠-입력으로-비교한-cpu-처리-속도)에서는 같은 프레임을 처리할 때 YOLOv8s 원본과 8비트 모의 양자화 모델이 모두 4.4 FPS, YOLOv8n이 10.3 FPS를 기록했습니다.

[양자화·가지치기 결과 비교 및 실습 노트북](./model-optimization/)

## TOPST AI-G에서 객체 탐지

사람과 강아지 정지 이미지를 각각 입력하고 검출 점수, 네트워크별 실행 시간, NPU 사용률을 기록했습니다. 두 입력 모두 보드 화면에 Network 0은 17 ms, Network 1은 1 ms로 표시됐습니다. 각 값은 개별 실행 화면에서 확인한 수치이며 전체 처리 시간과 반복 측정 평균은 따로 측정하지 않았습니다.

[입력별 검출 점수, NPU 사용률과 MB2-SSD-Lite 로그 보기](./board-inference/object-detection/)

## 온디바이스 AI 수업 노트

[Raspberry Pi 5 모델 비교와 TOPST AI-G 배포 과정](./board-inference/)에서 보드 초기 설정, YOLO 모델 변환, D3-G 연동과 로컬 GPU 학습 순서를 정리했습니다. 수업에서 다룬 과정과 직접 측정한 결과를 구분해 표시했습니다.

## 기록 방식

실습별 폴더의 README에 실행 환경, 실험 조건과 결과를 정리하고 확인된 실습 날짜를 함께 기록합니다. PC 실습은 각 폴더의 Jupyter 노트북에서 코드와 실행 흐름을 확인할 수 있습니다.

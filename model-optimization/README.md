# 모델 최적화

PC CPU에서 이미지 분류와 객체 탐지 모델에 양자화와 가지치기를 적용했습니다. 같은 모델에서 설정을 바꿨을 때 정확도와 저장 크기가 어떻게 달라지는지 비교했습니다.

## 양자화 전후 비교

| 실습 | 비교 조건 | 평가 지표 | 원본 → 적용 후 | 크기 변화 | 크기 기준 |
|---|---|---|---:|---:|---|
| [Fashion-MNIST · TensorFlow Lite](./fashion-mnist/) | FP32 → INT8 | 테스트 정확도 | 87.85% → 87.83% | 812 → 211 KiB | 변환 파일 실측 |
| [Fashion-MNIST · PyTorch](./fashion-mnist-pytorch/) | FP32 → 동적 INT8 | 테스트 정확도 | 89.65% → 89.64% | 약 811 → 221 KiB | 직렬화 실측 |
| [YOLOv8s · COCO128](./yolo/) | FP32 → 채널별 8비트 | mAP50–95 | 59.0% → 58.9% | 42.6 → 10.7 MiB | 가중치 저장량 추정 |

두 분류 실습은 각각 학습한 모델을 사용했습니다. 각 행에서 원본 대비 변화를 비교합니다. YOLO는 양자화한 값을 다시 실수 가중치로 복원해 평가했으므로 이 결과만으로 정수 추론의 속도나 배포 파일 크기를 판단할 수 없습니다.

## 실험에서 확인한 점

- **가지치기와 파일 크기** · TensorFlow 모델의 가중치를 90% 가지치기해도 NPZ 파일은 810 KiB로 같았습니다. gzip으로 압축하면 원본은 750 KiB, 가지치기 모델은 140 KiB였습니다.
- **재학습과 정확도** · PyTorch 모델을 90% 가지치기한 직후 정확도는 76.10%였고, 2에폭 재학습 후 89.56%까지 회복됐습니다. 이 수치에는 추가 학습의 효과도 포함됩니다.
- **양자화 단위와 탐지 성능** · YOLOv8s의 8비트 양자화에서 채널별로 범위를 정하면 mAP50–95가 58.9%, 층 전체에 같은 범위를 쓰면 57.5%였습니다.

## 실습 노트북

1. [TensorFlow · 수동 양자화와 TFLite 변환](./fashion-mnist/fashion_mnist_optimization.ipynb)
2. [PyTorch · 동적 양자화와 가지치기 후 재학습](./fashion-mnist-pytorch/fashion_mnist_pytorch_optimization.ipynb)
3. [YOLO · 탐지 성능과 CPU 추론 시간 비교](./yolo/yolo_optimization.ipynb)

[전체 실습 목록](../README.md) · [TOPST AI-G 보드 추론 기록](../board-inference/object-detection/)

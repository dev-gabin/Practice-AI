# Practice-AI


컴퓨터 비전 모델의 정확도와 크기를 비교하고, 실제 보드에서 AI 추론 결과를 확인하는 실습 기록입니다.


## 실습 분야


| 분야 | 실습 환경 | 확인하는 내용 |
|---|---|---|
| [모델 최적화](./model-optimization/) | PC CPU · TensorFlow / TFLite | 양자화·가지치기 전후의 분류 정확도와 모델 크기 |
| [Fashion-MNIST 모델 최적화](./model-optimization/fashion-mnist-pytorch/) | PC CPU · PyTorch | CNN 양자화·가지치기 전후의 정확도와 크기 |
| [YOLO 모델 최적화](./model-optimization/yolo/) | PC CPU · PyTorch / Ultralytics | 양자화·가지치기 전후의 mAP와 CPU 추론 시간 |
| [객체 탐지](./board-inference/object-detection/) | TOPST AI-G · NPU | 이미지에서 검출한 객체와 보드 화면에 표시되는 실행 지표 |


## 기록 방식


각 분야 아래에 실습 주제별 폴더를 두고, 실습 날짜·환경·결과는 해당 폴더의 README에 기록합니다. Jupyter 노트북이 있는 실습은 같은 폴더에서 코드와 실행 흐름을 볼 수 있습니다.


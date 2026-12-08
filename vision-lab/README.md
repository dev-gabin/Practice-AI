# YOLO 학습부터 ONNX 출력 검증까지

모델을 다른 환경으로 옮길 때 검출 결과가 달라지면 어느 단계에서 달라졌는지 확인하기 위한 실습입니다. 같은 입력으로 **PyTorch와 ONNX 출력**을 먼저 비교한 뒤, **ONNX 그래프를 둘로 나누고 다시 연결한 결과**를 원본과 비교합니다. 마지막으로 TOPST AI-G의 실행 로그에서 검출과 종료 상태를 따로 확인합니다.

온디바이스 AI 과정의 TOPST 실습 주제를 바탕으로 AI 코딩 도구와 함께 새로 작성했습니다. 수업용 원본 코드, 외부 SDK, 가중치와 실습 이미지는 포함하지 않습니다.

## 1. 합성 데이터로 실행 확인

저장소 루트에서 별도 Python 환경을 활성화한 후 실행합니다. GPU 없이 진행할 수 있습니다.

```bash
cd vision-lab
python -m pip install -r requirements.txt
python -m unittest -v test_lab
python smoke.py
```

[smoke.py](smoke.py)는 임시 폴더에서 사각형 이미지 8장을 생성합니다. 4장으로 YOLOv8n을 1에폭 학습하고 나머지 4장으로 내보낸 모델의 출력을 확인합니다. 실행이 끝나면 임시 결과가 정리됩니다. 작은 합성 데이터로 학습한 모델의 정확도는 실제 탐지 성능을 의미하지 않습니다.

| 검증 항목 | 확인한 결과 |
|---|---|
| [단위 테스트](test_lab.py) | 9개 통과. 지수 표기 점수, 잘못된 숫자, 기존 출력 보호, 패딩, 로그 중단 상태 등 |
| 합성 이미지 4장 · PyTorch와 ONNX | 최대 절대 오차 약 0.000061 |
| YOLOv5su와 YOLOv8s · 각 모델에 동일한 정지 이미지 1장 입력 | 두 모델 모두 그래프 분리 전후 최대 절대 오차 0 |
| AI-G 로그 판독 | 검출 0건과 불완전한 로그를 구분하고 SIGINT를 별도로 표시 |

검증 환경은 Windows CPU, PyTorch 2.15.0+cpu, Ultralytics 8.4.225, ONNX 1.23.2, ONNX Runtime 1.32.0입니다. 결과는 해당 입력의 실행 기록입니다. CUDA 학습, 보드용 컴파일과 실기기 실행은 이번 검증 범위에 포함하지 않았습니다.

## 2. 영상과 학습 데이터 준비

[prepare.py](prepare.py)는 원본 영상과 정답 파일을 유지하고 새 경로에 결과를 만듭니다. 각 출력 경로는 실행 전에 존재하지 않아야 합니다.

```bash
python prepare.py frames sample.mp4 out/frames --step 30 --limit 100
python prepare.py label out/frames out/draft teacher.pt --confidence 0.5
python prepare.py calib out/frames out/calib --size 640 --limit 50
```

- 영상에서 30프레임 간격으로 최대 100장을 저장합니다.
- 자동 라벨은 정규화된 YOLO 형식입니다. `out/draft/preview`에서 누락과 오검출을 확인하고 클래스 순서를 검토한 후 사용합니다.
- 보정 이미지에는 입력 비율을 유지한 채 여백을 채웁니다. 실제 배포 도구의 전처리 조건도 함께 확인합니다.

## 3. 학습과 내보내기

[train.py](train.py)는 행렬 곱 측정, 객체 탐지 모델 학습, ONNX 내보내기를 지원합니다. 신뢰할 수 있는 로컬 가중치와 데이터 YAML을 사용합니다. YAML에는 train, val, names를 지정하고 데이터 루트는 절대 경로로 두는 것을 권장합니다.

```bash
python train.py matmul --device cpu --size 1024
python train.py fit yolov8n.yaml data.yaml out/run1 --size 640 --epochs 3
python train.py export out/run1/fit/weights/best.pt out/export --size 640
```

CUDA용 PyTorch 환경에서는 첫 두 명령에 `--device cuda:0`을 지정할 수 있습니다. 행렬 곱은 준비 실행 2회를 제외한 중앙값을 기록합니다. 학습 결과의 `metrics.json`에는 경과 시간, 검증 mAP50–95, CUDA 사용 시 PyTorch가 할당한 최대 메모리가 포함됩니다. 전체 GPU 메모리 사용량과는 측정 범위가 다릅니다. 데이터 로더가 라벨 캐시를 만들 수 있으므로 쓰기 가능한 실습용 데이터 사본을 사용합니다.

## 4. 변환 단계별로 출력 확인

```bash
python compare.py out/run1/fit/weights/best.pt out/export/detector.onnx images/val
python onnx_lab.py out/export/detector.onnx images/val/example.png out/parts
```

[compare.py](compare.py)는 같은 전처리 결과를 두 모델에 넣고 NMS 전 출력을 비교합니다. 전처리와 파일 읽기를 제외한 CPU 호출 시간의 중앙값도 표시합니다. 모델별 준비 실행 1회는 제외합니다.

[onnx_lab.py](onnx_lab.py)는 세 해상도에서 박스와 클래스에 해당하는 출력 6개를 찾아 `features.onnx`와 `decode.onnx`로 분리합니다. 두 그래프를 순서대로 실행해 원본과 비교하고 검증에 성공하면 `check.json`을 남깁니다. 두 비교 모두 절대 허용 오차 0.001, 상대 허용 오차 0.00001을 사용합니다.

지원 범위는 배치 1, 정사각형 고정 입력, 단일 출력, 세 해상도의 분리된 탐지 헤드를 가진 모델입니다. 그래프 구조가 다르면 경계를 임의로 선택하지 않고 중단합니다. 분리한 파일을 AI-G에서 사용하려면 보드용 변환과 검증이 추가로 필요합니다.

## 5. 보드 실행 기록 읽기

```bash
python board.py run.log
python board.py logs --bundle model_folder
```

[board.py](board.py)는 파일마다 검출 요약이 한 번 있는 tc-nn-app 로그를 읽습니다. 선택한 폴더의 `net.so`, `npu_cmd.bin`, `quantized_network.bin` 유무와 크기도 확인합니다. `with_boxes`는 박스가 나온 로그 수이며 정확도가 아닙니다. `flagged`는 오류, 인터럽트 또는 정상 종료 문구 누락이 있는 로그 수입니다. 두 집계는 겹칠 수 있습니다.

[기존 보드 실습 결과](../board-inference/object-detection/) · [YOLO 최적화 실험](../model-optimization/yolo/) · [전체 목록](../README.md)

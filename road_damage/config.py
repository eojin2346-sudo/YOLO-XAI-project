"""경로, 클래스, 학습 하이퍼파라미터 등 공통 설정."""

from pathlib import Path

# 기본 경로 (Colab 기준). CLI에서는 --raw-dir, --yolo-dir, --runs-dir, --cam-repo로 바꿀 수 있다.
RAW_DIR = Path("/content/RoadDamageDataset")
YOLO_DIR = Path("/content/RDD_yolo")
RUNS_DIR = Path("/content/drive/MyDrive/yolo_runs")
CAM_REPO = Path("/content/YOLO-V8-CAM")

# 클래스 목록 (RDD2018 기준). 리스트의 순서가 YOLO class id가 된다.
#   D00, D01, D10, D11: 선형 균열 / D20: 거북등 균열
#   D40: 바퀴자국패임, 솟아오름, 포트홀, 분리 / D43: 횡단보도 흐림 / D44: 백색선 흐림
CLASSES = ["D00", "D01", "D10", "D11", "D20", "D40", "D43", "D44"]

# 지자체 폴더 이름
MUNICIPALITIES = ["Adachi", "Chiba", "Ichihara", "Muroran", "Nagakute", "Numazu", "Sumida"]

SEED = 42
TRAIN_RATIO = 0.8

# 오버샘플링 배수 {class id: 배수}. D10 3배, D11 3배, D40 5배
OVERSAMPLE_FACTORS = {2: 3, 3: 3, 5: 5}

BASE_WEIGHTS = "yolov8s.pt"
RUN_NAME = "RDD_Train_Run1"
EPOCHS = 20
IMG_SIZE = 640
BATCH = 16
CONF = 0.25

# YOLOv8 내장 augmentation 설정
AUGMENTATION = dict(
    # 색 기반 증강
    hsv_h=0.015,
    hsv_s=0.30,
    hsv_v=0.30,
    # 기하 변형
    degrees=5.0,
    translate=0.1,
    scale=0.5,
    shear=2.0,
    # 플립
    fliplr=0.5,
    flipud=0.0,
    # 이미지 합성
    mosaic=1.0,
    mixup=0.1,
)

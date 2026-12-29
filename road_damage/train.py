"""YOLOv8 학습."""

from pathlib import Path

from .config import AUGMENTATION, BASE_WEIGHTS, BATCH, EPOCHS, IMG_SIZE, RUN_NAME


def train(yolo_dir, runs_dir, weights=BASE_WEIGHTS, name=RUN_NAME,
          epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH, **overrides):
    """학습 결과를 runs_dir/name에 저장하고 실제 저장 폴더를 돌려준다.

    이어서 학습하려면 weights에 이전 실행의 last.pt를 넘긴다. 가중치만 이어받고
    optimizer와 learning rate 스케줄은 처음부터 다시 시작한다.
    """
    from ultralytics import YOLO

    model = YOLO(str(weights))
    args = {**AUGMENTATION, **overrides}
    model.train(
        data=str(Path(yolo_dir) / "data.yaml"),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(Path(runs_dir).resolve()),
        name=name,
        **args,
    )
    # 같은 이름의 폴더가 있으면 ultralytics가 이름 뒤에 번호를 붙이므로 실제 경로를 돌려준다.
    return Path(model.trainer.save_dir)

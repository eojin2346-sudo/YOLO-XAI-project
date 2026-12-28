"""EigenCAM으로 모델이 주목한 영역을 시각화한다."""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .config import CAM_REPO, CONF, IMG_SIZE
from .plotting import finish


def _import_yolo_cam(cam_repo):
    cam_repo = Path(cam_repo)
    if not (cam_repo / "yolo_cam").is_dir():
        raise FileNotFoundError(
            f"YOLO-V8-CAM 저장소가 없습니다: {cam_repo}\n"
            f"git clone https://github.com/rigvedrs/YOLO-V8-CAM.git {cam_repo}"
        )
    if str(cam_repo) not in sys.path:
        sys.path.append(str(cam_repo))
    from yolo_cam.eigen_cam import EigenCAM
    from yolo_cam.utils.image import show_cam_on_image

    return EigenCAM, show_cam_on_image


class CamVisualizer:
    """모델을 한 번만 불러와 여러 이미지의 CAM을 만든다."""

    def __init__(self, weights, cam_repo=CAM_REPO, layer=-4):
        from ultralytics import YOLO

        EigenCAM, self._show_cam_on_image = _import_yolo_cam(cam_repo)
        self.model = YOLO(str(weights)).cpu()
        self.cam = EigenCAM(self.model, [self.model.model.model[layer]], task="od")

    def overlay(self, image_path):
        """CAM을 겹친 RGB 이미지 (IMG_SIZE x IMG_SIZE)."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {image_path}")
        rgb = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)
        grayscale_cam = self.cam(rgb)[0]
        return self._show_cam_on_image(np.float32(rgb) / 255.0, grayscale_cam, use_rgb=True)

    def show(self, image_path, save_path=None, conf=CONF):
        """왼쪽은 탐지 결과, 오른쪽은 EigenCAM인 2분할 그림."""
        overlay = self.overlay(image_path)
        # plot()은 BGR 이미지를 돌려주므로 matplotlib에 맞게 RGB로 바꾼다.
        detection = self.model(str(image_path), conf=conf)[0].plot()[..., ::-1]

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, img, title in zip(axes, (detection, overlay),
                                  ("YOLO Detection", "EigenCAM Overlay")):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        finish(fig, save_path, dpi=300)

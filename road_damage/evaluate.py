"""학습 곡선과 예측 결과."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .config import CONF
from .plotting import finish

CURVES = [
    ("train/box_loss", "train/box_loss"),
    ("train/cls_loss", "train/cls_loss"),
    ("val/box_loss", "val/box_loss"),
    ("val/cls_loss", "val/cls_loss"),
    ("metrics/precision(B)", "precision"),
    ("metrics/recall(B)", "recall"),
    ("metrics/mAP50(B)", "mAP50"),
    ("metrics/mAP50-95(B)", "mAP50-95"),
]


def load_results(run_dir):
    """학습 폴더의 results.csv."""
    df = pd.read_csv(Path(run_dir) / "results.csv")
    df.columns = df.columns.str.strip()
    return df


def smooth_curve(values, weight=0.85):
    smoothed, last = [], values[0]
    for v in values:
        last = last * weight + (1 - weight) * v
        smoothed.append(last)
    return smoothed


def plot_map(df, title="mAP per Epoch", save_path=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP@0.5", color="green")
    ax.plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP@0.5:0.95", color="red")
    ax.set(xlabel="Epoch", ylabel="mAP", title=title)
    ax.grid(True)
    ax.legend()
    finish(fig, save_path)


def plot_training_curves(df, save_path=None):
    """loss, precision, recall, mAP를 원본 값과 smoothing 값으로 함께 그린다."""
    fig, axs = plt.subplots(4, 2, figsize=(10, 14))
    for ax, (col, title) in zip(axs.ravel(), CURVES):
        y = df[col].to_numpy()
        ax.plot(df["epoch"], y, label="results", color="blue")
        ax.plot(df["epoch"], smooth_curve(y), label="smooth", color="orange", linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    finish(fig, save_path)


def predict(weights, source, runs_dir, name, conf=CONF, visualize=False):
    """bbox를 그린 결과를 runs_dir/name에 저장하고 실제 저장 폴더를 돌려준다.

    source는 폴더, 이미지 하나, 이미지 경로 목록 모두 가능하다.
    visualize=True면 레이어별 feature map도 저장한다.
    """
    from ultralytics import YOLO

    if isinstance(source, (list, tuple)):
        source = [str(s) for s in source]
    else:
        source = str(source)

    # stream=True: 이미지가 많아도 결과가 메모리에 쌓이지 않는다.
    save_dir = None
    for result in YOLO(str(weights)).predict(
        source=source,
        conf=conf,
        save=True,
        visualize=visualize,
        stream=True,
        project=str(Path(runs_dir).resolve()),
        name=name,
    ):
        save_dir = Path(result.save_dir)
    return save_dir

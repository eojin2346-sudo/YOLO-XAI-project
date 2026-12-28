"""부족한 클래스(D10, D11, D40)가 들어 있는 train 이미지를 복제한다."""

import random
import shutil
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt

from .config import CLASSES, OVERSAMPLE_FACTORS, SEED
from .plotting import finish

DUP_TAG = "_dupX_"
IMAGE_EXTS = (".jpg", ".png", ".jpeg")


def remove_duplicates(yolo_dir):
    """이전 오버샘플링에서 만든 복제본을 지운다."""
    removed = 0
    for kind in ("images", "labels"):
        for path in (Path(yolo_dir) / kind / "train").glob(f"*{DUP_TAG}*"):
            path.unlink()
            removed += 1
    return removed


def read_class_ids(yolo_dir, split="train"):
    """{라벨 파일 이름(확장자 제외): [class id, ...]}"""
    label_dir = Path(yolo_dir) / "labels" / split
    return {
        p.stem: [int(line.split()[0]) for line in p.read_text().splitlines()]
        for p in sorted(label_dir.glob("*.txt"))
    }


def count_instances(yolo_dir, split="train"):
    """클래스별 객체 수."""
    return Counter(cid for ids in read_class_ids(yolo_dir, split).values() for cid in ids)


def oversample(yolo_dir, factors=OVERSAMPLE_FACTORS, seed=SEED):
    """클래스마다 (객체 수 × (배수 - 1))장의 이미지를 무작위로 골라 복제한다.

    복제 수는 객체 수를 기준으로 정한다. 한 이미지에 객체가 여러 개 있을 수 있어서
    최종 객체 수는 '객체 수 × 배수'보다 많아진다.
    다시 실행해도 복제본이 쌓이지 않도록 이전 복제본을 먼저 지운다.
    """
    img_dir = Path(yolo_dir) / "images" / "train"
    label_dir = Path(yolo_dir) / "labels" / "train"
    removed = remove_duplicates(yolo_dir)
    if removed:
        print(f"이전 복제 파일 {removed}개 삭제")

    class_ids = read_class_ids(yolo_dir)
    counts = Counter(cid for ids in class_ids.values() for cid in ids)
    rng = random.Random(seed)

    for cid, factor in factors.items():
        sources = []
        for stem, ids in class_ids.items():
            if cid in ids:
                candidates = (img_dir / (stem + ext) for ext in IMAGE_EXTS)
                img = next((p for p in candidates if p.exists()), None)
                if img is not None:
                    sources.append(img)
        need = counts[cid] * (factor - 1)
        print(f"{CLASSES[cid]}({cid}): 객체 {counts[cid]}개, 이미지 {need}장 추가")
        if not sources:
            continue

        for i in range(need):
            src = rng.choice(sources)
            new_stem = f"{src.stem}{DUP_TAG}{cid}_{i}"
            shutil.copy(src, img_dir / (new_stem + src.suffix))
            shutil.copy(label_dir / f"{src.stem}.txt", label_dir / f"{new_stem}.txt")


def plot_class_counts(counts, save_path=None, title="Train Dataset oversampling"):
    """class id 기준 Counter를 막대그래프로 그린다."""
    values = [counts[i] for i in range(len(CLASSES))]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(CLASSES, values, color="#4C72B0")
    ax.bar_label(bars, padding=3, fontsize=12)
    ax.set_title(title, fontsize=18)
    # Colab 기본 폰트에는 한글이 없어 축 이름은 영어로 쓴다.
    ax.set_xlabel("Class", fontsize=14)
    ax.set_ylabel("Instances", fontsize=14)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    finish(fig, save_path)

"""원본 데이터셋 탐색: 클래스 분포, 클래스별 예시 이미지."""

import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import seaborn as sns

from .config import CLASSES, MUNICIPALITIES
from .plotting import finish
from .voc import annotation_files, read_annotation


def count_labels(raw_dir, municipalities=MUNICIPALITIES):
    """지자체별 (이미지 수, 클래스별 라벨 수 Counter)."""
    stats = {}
    for gov in municipalities:
        files = annotation_files(raw_dir, gov)
        counts = Counter(obj.name for f in files for obj in read_annotation(f)[2])
        stats[gov] = (len(files), counts)
    return stats


def print_label_stats(stats):
    """전체 합계와 지자체별 이미지/라벨 수를 출력하고, 전체 Counter를 돌려준다."""
    total = sum((counts for _, counts in stats.values()), Counter())
    rows = [("total", (sum(n for n, _ in stats.values()), total)), *stats.items()]
    for name, (n_images, counts) in rows:
        print(name)
        print("# of images:", n_images)
        print("# of labels:", sum(counts.values()))
        for cls in CLASSES:
            print(f"{cls} : {counts[cls]}")
        print("*" * 50)
    return total


def plot_class_distribution(counts, save_path=None):
    fig, ax = plt.subplots()
    sns.barplot(
        x=CLASSES,
        y=[counts[c] for c in CLASSES],
        hue=CLASSES,
        palette=sns.color_palette("winter", len(CLASSES)),
        legend=False,
        ax=ax,
    )
    finish(fig, save_path)


def draw_annotation(raw_dir, image_id):
    """정답 박스를 그린 BGR 이미지. image_id 예: 'Adachi_20170906093922'"""
    gov_dir = Path(raw_dir) / image_id.split("_")[0]
    img_path = gov_dir / "JPEGImages" / f"{image_id}.jpg"
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {img_path}")

    _, _, objects = read_annotation(gov_dir / "Annotations" / f"{image_id}.xml")
    for obj in objects:
        x1, y1, x2, y2 = (int(v) for v in obj[1:])
        cv2.putText(img, obj.name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
    return img


def images_with_class(raw_dir, cls, municipalities=MUNICIPALITIES):
    """ImageSets/Main/<cls>_trainval.txt에서 해당 클래스가 있는 이미지 id 목록."""
    ids = []
    for gov in municipalities:
        list_file = Path(raw_dir) / gov / "ImageSets" / "Main" / f"{cls}_trainval.txt"
        for line in list_file.read_text().splitlines():
            parts = line.split("/")[-1].split()
            if len(parts) == 2 and parts[1] == "1":
                ids.append(parts[0])
    return ids


def show_class_samples(raw_dir, save_dir=None, municipalities=MUNICIPALITIES):
    """클래스마다 무작위 이미지 1장을 정답 박스와 함께 보여준다."""
    for cls in CLASSES:
        ids = images_with_class(raw_dir, cls, municipalities)
        if not ids:
            print(f"[WARN] {cls}: 해당 이미지 없음")
            continue
        img = draw_annotation(raw_dir, random.choice(ids))
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title("The image including " + cls)
        ax.axis("off")
        finish(fig, Path(save_dir) / f"sample_{cls}.png" if save_dir else None)

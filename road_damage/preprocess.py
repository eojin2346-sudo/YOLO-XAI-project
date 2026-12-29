"""VOC XML을 YOLO 포맷으로 변환하고 train/val로 나눈다."""

import random
import shutil
from pathlib import Path

from .config import CLASSES, MUNICIPALITIES, SEED, TRAIN_RATIO
from .voc import read_annotation

SPLITS = ("train", "val")


def to_yolo_lines(xml_path):
    """XML 하나를 YOLO 라벨 줄 목록으로 변환한다."""
    w, h, objects = read_annotation(xml_path)
    lines = []
    for obj in objects:
        if obj.name not in CLASSES:
            print("[WARN] unknown class:", obj.name, "in", xml_path)
            continue

        # VOC → YOLO 좌표 변환 (정규화)
        xc = (obj.xmin + obj.xmax) / 2.0 / w
        yc = (obj.ymin + obj.ymax) / 2.0 / h
        bw = (obj.xmax - obj.xmin) / w
        bh = (obj.ymax - obj.ymin) / h
        if bw <= 0 or bh <= 0:
            print("[WARN] invalid bbox in:", xml_path)
            continue

        lines.append(f"{CLASSES.index(obj.name)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
    return lines


def convert_one(xml_path, img_path, yolo_dir, split):
    """라벨 저장 + 이미지 복사. 쓸 수 있는 라벨이 없으면 건너뛰고 False."""
    if not img_path.exists():
        print("[WARN] image not found:", img_path)
        return False

    lines = to_yolo_lines(xml_path)
    if not lines:
        print("[INFO] no valid objects, skip:", xml_path)
        return False

    (yolo_dir / "labels" / split / f"{xml_path.stem}.txt").write_text("".join(lines))
    shutil.copy(img_path, yolo_dir / "images" / split / img_path.name)
    return True


def split_annotations(raw_dir, municipalities=MUNICIPALITIES, seed=SEED):
    """지자체마다 80:20으로 나눠 (지자체, split, XML 이름 목록)을 차례로 돌려준다.

    원본 압축파일에는 XML마다 macOS용 '._*' 파일이 하나씩 딸려 있고, 원래 노트북은 이것까지
    섞은 뒤에 나눴다. 기존 학습 결과와 같은 train/val 구성을 유지하려고 섞기 전이 아니라
    나눈 다음에 '._*' 파일을 뺀다.
    """
    rng = random.Random(seed)
    for gov in municipalities:
        ann_dir = Path(raw_dir) / gov / "Annotations"
        names = sorted(p.name for p in ann_dir.iterdir() if p.name.endswith(".xml"))
        rng.shuffle(names)
        cut = int(len(names) * TRAIN_RATIO)
        for split, part in zip(SPLITS, (names[:cut], names[cut:])):
            yield gov, split, [n for n in part if not n.startswith(".")]


def build_yolo_dataset(raw_dir, yolo_dir, municipalities=MUNICIPALITIES, seed=SEED):
    """전체 변환을 실행하고 {"train": 이미지 수, "val": 이미지 수}를 돌려준다."""
    raw_dir, yolo_dir = Path(raw_dir), Path(yolo_dir)
    for kind in ("images", "labels"):
        for split in SPLITS:
            (yolo_dir / kind / split).mkdir(parents=True, exist_ok=True)

    totals = dict.fromkeys(SPLITS, 0)
    for gov, split, names in split_annotations(raw_dir, municipalities, seed):
        print(f"{gov} {split}: XML {len(names)}개")
        for name in names:
            xml_path = raw_dir / gov / "Annotations" / name
            img_path = raw_dir / gov / "JPEGImages" / f"{xml_path.stem}.jpg"
            totals[split] += convert_one(xml_path, img_path, yolo_dir, split)

    write_data_yaml(yolo_dir)
    return totals


def write_data_yaml(yolo_dir):
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    path = Path(yolo_dir) / "data.yaml"
    path.write_text(
        f"path: {Path(yolo_dir).resolve()}\n\n"
        f"train: images/train\nval: images/val\n\nnames:\n{names}\n"
    )
    print("data.yaml 생성 완료:", path)
    return path


def check_counts(yolo_dir):
    """split마다 이미지 수와 라벨 수가 같은지 확인한다."""
    ok = True
    for split in SPLITS:
        n_img, n_lbl = (
            sum(1 for _ in (Path(yolo_dir) / kind / split).iterdir())
            for kind in ("images", "labels")
        )
        print(f"{split}: images {n_img} / labels {n_lbl}")
        ok &= n_img == n_lbl
    print("✅ 개수 일치" if ok else "❌ 개수 불일치")
    return ok

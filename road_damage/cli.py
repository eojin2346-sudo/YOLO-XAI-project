"""명령줄 실행: python -m road_damage <단계> [옵션]"""

import argparse
from pathlib import Path

from . import config


def cmd_eda(args):
    from . import eda

    total = eda.print_label_stats(eda.count_labels(args.raw_dir))
    eda.plot_class_distribution(total, args.out / "class_distribution.png")
    eda.show_class_samples(args.raw_dir, args.out)


def cmd_prepare(args):
    from . import preprocess, voc

    broken = voc.find_broken_xml(args.raw_dir, config.MUNICIPALITIES)
    for path, error in broken:
        print("❌ XML ERROR:", path, "|", error)
    if broken:
        raise SystemExit(f"깨진 XML {len(broken)}개를 고치거나 지운 뒤 다시 실행하세요.")

    totals = preprocess.build_yolo_dataset(args.raw_dir, args.yolo_dir)
    print("최종 train 이미지 수 :", totals["train"])
    print("최종 val 이미지 수   :", totals["val"])
    preprocess.check_counts(args.yolo_dir)


def cmd_oversample(args):
    from . import oversample, preprocess

    oversample.oversample(args.yolo_dir)
    counts = oversample.count_instances(args.yolo_dir)
    print("=== 클래스별 객체 수 ===")
    for cid, cls in enumerate(config.CLASSES):
        print(f"{cls} (id={cid}) : {counts[cid]}")
    preprocess.check_counts(args.yolo_dir)
    oversample.plot_class_counts(counts, args.out / "oversampled_distribution.png")


def cmd_train(args):
    from .train import train

    save_dir = train(args.yolo_dir, args.runs_dir, weights=args.weights, name=args.name,
                     epochs=args.epochs, batch=args.batch)
    print("학습 결과:", save_dir)


def cmd_curves(args):
    from . import evaluate

    df = evaluate.load_results(args.runs_dir / args.name)
    print(df.tail())
    evaluate.plot_map(df, f"mAP per Epoch ({args.name})", args.out / f"{args.name}_map.png")
    evaluate.plot_training_curves(df, args.out / f"{args.name}_curves.png")


def _weights(args):
    return args.weights or args.runs_dir / args.name / "weights" / "best.pt"


def _val_images(args, limit):
    images = sorted((args.yolo_dir / "images" / "val").glob("*.jpg"))
    if not images:
        raise SystemExit(f"val 이미지가 없습니다: {args.yolo_dir / 'images' / 'val'}")
    return images[:limit]


def cmd_predict(args):
    from .evaluate import predict

    source = args.source or args.yolo_dir / "images" / "val"
    print("저장 위치:", predict(_weights(args), source, args.runs_dir, f"{args.name}_infer"))


def cmd_features(args):
    from .evaluate import predict

    images = [args.source] if args.source else _val_images(args, args.limit)
    print("저장 위치:", predict(_weights(args), images, args.runs_dir, "XAI_viz", visualize=True))


def cmd_cam(args):
    from .xai import CamVisualizer

    images = [args.source] if args.source else _val_images(args, args.limit)
    viz = CamVisualizer(_weights(args), args.cam_repo)
    for path in images:
        viz.show(path, args.out / "cam" / f"cam2_{path.stem}.png")


def build_parser():
    def group(*options):
        parser = argparse.ArgumentParser(add_help=False)
        for flag, kwargs in options:
            parser.add_argument(flag, **kwargs)
        return parser

    def path(default, help):
        return dict(type=Path, default=default, help=f"{help} (기본: {default})")

    raw = group(("--raw-dir", path(config.RAW_DIR, "RoadDamageDataset 폴더")))
    yolo = group(("--yolo-dir", path(config.YOLO_DIR, "YOLO 포맷 데이터셋 폴더")))
    out = group(("--out", path(Path("outputs"), "그림 저장 폴더")))
    run = group(
        ("--runs-dir", path(config.RUNS_DIR, "학습 결과 상위 폴더")),
        ("--name", dict(default=config.RUN_NAME, help=f"학습 실행 이름 (기본: {config.RUN_NAME})")),
    )
    infer = group(
        ("--weights", dict(type=Path, help="가중치 파일 (기본: <runs-dir>/<name>/weights/best.pt)")),
        ("--source", dict(type=Path, help="이미지 경로 (기본: val 이미지)")),
    )

    parser = argparse.ArgumentParser(prog="python -m road_damage", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, func, help, *parents):
        p = sub.add_parser(name, help=help, parents=parents)
        p.set_defaults(func=func)
        return p

    add("eda", cmd_eda, "클래스 분포와 예시 이미지", raw, out)
    add("prepare", cmd_prepare, "XML → YOLO 변환, train/val 분할", raw, yolo)
    add("oversample", cmd_oversample, "부족한 클래스 오버샘플링", yolo, out)

    p = add("train", cmd_train, "YOLOv8 학습", yolo, run)
    p.add_argument("--weights", default=config.BASE_WEIGHTS,
                   help="시작 가중치. 이어서 학습하려면 이전 실행의 last.pt")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch", type=int, default=config.BATCH)

    add("curves", cmd_curves, "학습 곡선", run, out)
    add("predict", cmd_predict, "bbox 예측 결과 저장", yolo, run, infer)
    p = add("features", cmd_features, "레이어별 feature map 저장", yolo, run, infer)
    p.add_argument("--limit", type=int, default=5, help="사용할 val 이미지 수 (기본: 5)")
    p = add("cam", cmd_cam, "탐지 결과 + EigenCAM 2분할 그림", yolo, run, infer, out)
    p.add_argument("--limit", type=int, default=10, help="사용할 val 이미지 수 (기본: 10)")
    p.add_argument("--cam-repo", **path(config.CAM_REPO, "YOLO-V8-CAM 저장소"))
    return parser


def main(argv=None):
    import matplotlib

    args = build_parser().parse_args(argv)
    matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
    args.func(args)

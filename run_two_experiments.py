from __future__ import annotations

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset_package"
RUNS_DIR = ROOT / "runs"
TRAIN_DATA_YAML = ROOT / "_data_for_training.yaml"


EXPERIMENTS = [
    {
        "name": "exp1_yolov8n_416_baseline",
        "model": "yolov8n.pt",
        "epochs": 60,
        "imgsz": 416,
        "batch": 16,
        "patience": 15,
        "optimizer": "auto",
        "lr0": 0.01,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "close_mosaic": 10,
        "cos_lr": False,
        "description": "Lightweight YOLOv8n baseline at native 416px resolution.",
    },
    {
        "name": "exp2_yolov8s_416_augmented",
        "model": "yolov8s.pt",
        "epochs": 50,
        "imgsz": 416,
        "batch": 8,
        "patience": 20,
        "optimizer": "AdamW",
        "lr0": 0.003,
        "mosaic": 0.8,
        "mixup": 0.08,
        "copy_paste": 0.10,
        "close_mosaic": 12,
        "cos_lr": True,
        "description": "Stronger YOLOv8s run with AdamW, cosine LR, mixup, and copy-paste augmentation.",
    },
]


def setup_environment() -> None:
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "_ultralytics_config"))
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_DATA_YAML.write_text(
        "\n".join(
            [
                f"path: {DATASET.as_posix()}",
                "train: train/images",
                "val: val/images",
                "test: test/images",
                "nc: 15",
                "names:",
                "  0: Green Light",
                "  1: Red Light",
                "  2: Speed Limit 10",
                "  3: Speed Limit 100",
                "  4: Speed Limit 110",
                "  5: Speed Limit 120",
                "  6: Speed Limit 20",
                "  7: Speed Limit 30",
                "  8: Speed Limit 40",
                "  9: Speed Limit 50",
                "  10: Speed Limit 60",
                "  11: Speed Limit 70",
                "  12: Speed Limit 80",
                "  13: Speed Limit 90",
                "  14: Stop",
                "",
            ]
        ),
        encoding="utf-8",
    )


def train_experiment(config: dict[str, object]) -> Path:
    from ultralytics import YOLO

    run_dir = RUNS_DIR / config["name"]
    best = run_dir / "weights" / "best.pt"
    if best.exists():
        print(f"[skip] {config['name']} already has {best}")
        return best

    print(f"[train] {config['name']}: {config['description']}")
    model = YOLO(str(config["model"]))
    model.train(
        data=str(TRAIN_DATA_YAML),
        project=str(RUNS_DIR),
        name=str(config["name"]),
        exist_ok=True,
        pretrained=True,
        device=0,
        workers=0,
        seed=42,
        deterministic=True,
        cache=False,
        plots=True,
        amp=True,
        verbose=True,
        epochs=int(config["epochs"]),
        imgsz=int(config["imgsz"]),
        batch=int(config["batch"]),
        patience=int(config["patience"]),
        optimizer=str(config["optimizer"]),
        lr0=float(config["lr0"]),
        mosaic=float(config["mosaic"]),
        mixup=float(config["mixup"]),
        copy_paste=float(config["copy_paste"]),
        close_mosaic=int(config["close_mosaic"]),
        cos_lr=bool(config["cos_lr"]),
    )
    return best


def main() -> None:
    setup_environment()
    for config in EXPERIMENTS:
        best = train_experiment(config)
        print(f"[done] {config['name']} best weights: {best}")


if __name__ == "__main__":
    main()

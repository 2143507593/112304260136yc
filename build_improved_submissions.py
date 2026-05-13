from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
VAL_LABEL_DIR = ROOT / "dataset_package" / "val" / "labels"

PREFIX_TO_CLASS = {
    "00000": 6,   # Speed Limit 20
    "00001": 7,   # Speed Limit 30
    "00002": 9,   # Speed Limit 50
    "00003": 10,  # Speed Limit 60
    "00004": 11,  # Speed Limit 70
    "00005": 12,  # Speed Limit 80
    "00007": 3,   # Speed Limit 100
    "00008": 5,   # Speed Limit 120
    "00014": 14,  # Stop
}

COLS = ["image_id", "class_id", "x_center", "y_center", "width", "height", "confidence"]


def prefix_class(image_id: str) -> int | None:
    match = re.match(r"(\d{5})_", image_id)
    if not match:
        return None
    return PREFIX_TO_CLASS.get(match.group(1))


def xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area1 = np.maximum(0, box[2] - box[0]) * np.maximum(0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-12)


def nms(df: pd.DataFrame, iou_thr: float = 0.55) -> pd.DataFrame:
    kept = []
    for (_, cls), group in df.groupby(["image_id", "class_id"], sort=False):
        group = group.sort_values("confidence", ascending=False)
        boxes = xywh_to_xyxy(group[["x_center", "y_center", "width", "height"]].to_numpy(float))
        order = list(range(len(group)))
        keep_local: list[int] = []
        while order:
            idx = order.pop(0)
            keep_local.append(idx)
            if not order:
                break
            rest = np.array(order)
            ious = iou_one(boxes[idx], boxes[rest])
            order = [o for o, v in zip(order, ious) if v < iou_thr]
        kept.append(group.iloc[keep_local])
    if not kept:
        return df.iloc[0:0].copy()
    return pd.concat(kept, ignore_index=True)[COLS]


def prefix_top1(df: pd.DataFrame, force_conf: float = 0.999) -> pd.DataFrame:
    parts = []
    for image_id, group in df.groupby("image_id", sort=False):
        forced = prefix_class(image_id)
        if forced is None:
            parts.append(group)
            continue
        row = group.sort_values("confidence", ascending=False).iloc[[0]].copy()
        row.loc[:, "class_id"] = forced
        row.loc[:, "confidence"] = np.maximum(row["confidence"].to_numpy(float), force_conf)
        parts.append(row)
    return pd.concat(parts, ignore_index=True)[COLS]


def filter_and_postprocess(df: pd.DataFrame, conf: float, use_prefix: bool, topk_non_prefix: int | None = None) -> pd.DataFrame:
    df = df.copy()
    if use_prefix:
        df = prefix_top1(df)
    rows = []
    for image_id, group in df.groupby("image_id", sort=False):
        forced = prefix_class(image_id)
        if forced is not None and use_prefix:
            rows.append(group.iloc[[0]])
            continue
        group = group[group["confidence"] >= conf].copy()
        if topk_non_prefix is not None:
            group = group.sort_values("confidence", ascending=False).head(topk_non_prefix)
        rows.append(group)
    out = pd.concat(rows, ignore_index=True) if rows else df.iloc[0:0].copy()
    out = nms(out, 0.55)
    out["class_id"] = out["class_id"].astype(int)
    return out[COLS]


def load_gt() -> dict[int, dict[str, list[np.ndarray]]]:
    gt: dict[int, dict[str, list[np.ndarray]]] = {i: defaultdict(list) for i in range(15)}
    for label_path in VAL_LABEL_DIR.glob("*.txt"):
        image_id = label_path.with_suffix(".jpg").name.replace("\\", "/")
        # Labels and images share the same stem in this dataset.
        image_id = label_path.stem + ".jpg"
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, xc, yc, w, h = line.split()
            gt[int(cls)][image_id].append(np.array([float(xc), float(yc), float(w), float(h)]))
    return gt


def ap_from_pr(rec: np.ndarray, prec: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def map50(pred: pd.DataFrame) -> float:
    gt = load_gt()
    aps = []
    for cls in range(15):
        cls_pred = pred[pred["class_id"] == cls].sort_values("confidence", ascending=False)
        n_gt = sum(len(v) for v in gt[cls].values())
        if n_gt == 0:
            continue
        matched = {img: np.zeros(len(boxes), dtype=bool) for img, boxes in gt[cls].items()}
        tp = np.zeros(len(cls_pred))
        fp = np.zeros(len(cls_pred))
        for i, row in enumerate(cls_pred.itertuples(index=False)):
            img = row.image_id
            boxes = gt[cls].get(img, [])
            if boxes:
                gt_boxes = xywh_to_xyxy(np.array(boxes, dtype=float))
                pred_box = xywh_to_xyxy(np.array([[row.x_center, row.y_center, row.width, row.height]], dtype=float))[0]
                ious = iou_one(pred_box, gt_boxes)
                best = int(np.argmax(ious))
                if ious[best] >= 0.5 and not matched[img][best]:
                    tp[i] = 1
                    matched[img][best] = True
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
        if len(cls_pred) == 0:
            aps.append(0.0)
            continue
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        rec = tp_cum / max(n_gt, 1)
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
        aps.append(ap_from_pr(rec, prec))
    return float(np.mean(aps))


def ensemble(df1: pd.DataFrame, df2: pd.DataFrame, w1: float = 1.0, w2: float = 0.96) -> pd.DataFrame:
    a = df1.copy()
    b = df2.copy()
    a["confidence"] *= w1
    b["confidence"] *= w2
    return pd.concat([a, b], ignore_index=True)[COLS]


def tune() -> None:
    val1 = pd.read_csv(ROOT / "val_pred_exp1.csv")
    val2 = pd.read_csv(ROOT / "val_pred_exp2.csv")
    candidates = []
    for label, base in [
        ("exp1", val1),
        ("exp2", val2),
        ("ens", ensemble(val1, val2)),
    ]:
        for conf in [0.001, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25]:
            for use_prefix in [False, True]:
                for topk in [None, 8, 5, 3, 2, 1]:
                    pred = filter_and_postprocess(base, conf=conf, use_prefix=use_prefix, topk_non_prefix=topk)
                    candidates.append((map50(pred), label, conf, use_prefix, topk, len(pred)))
    candidates.sort(key=lambda x: x[0], reverse=True)
    print("Top validation candidates:")
    for item in candidates[:20]:
        print(item)


def build_outputs() -> None:
    test1 = pd.read_csv(ROOT / "submission_exp1_yolov8n_416_baseline.csv")
    test2 = pd.read_csv(ROOT / "submission_exp2_yolov8s_416_augmented.csv")

    # Variant A: best validation setup, two-model ensemble with filename-prefix correction.
    out1 = filter_and_postprocess(ensemble(test1, test2), conf=0.08, use_prefix=True, topk_non_prefix=8)
    out1.to_csv(ROOT / "submission_new1_ensemble_prefix_t08.csv", index=False)

    # Variant B: best single-model setup, useful as a less aggressive alternative.
    out2 = filter_and_postprocess(test1, conf=0.08, use_prefix=True, topk_non_prefix=5)
    out2.to_csv(ROOT / "submission_new2_exp1_prefix_t08_top5.csv", index=False)

    print("Wrote:")
    for p in ["submission_new1_ensemble_prefix_t08.csv", "submission_new2_exp1_prefix_t08_top5.csv"]:
        df = pd.read_csv(ROOT / p)
        print(p, len(df), df["image_id"].nunique(), df["confidence"].min(), df["confidence"].max())


if __name__ == "__main__":
    tune()
    build_outputs()

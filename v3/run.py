"""Command-line training and evaluation for lumbar vertebra keypoints."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from dataset import (
    LEVELS,
    Dataset,
    crop_labels,
    load_dataset,
    make_crop,
    prepare_auto_split,
    prepare_zoom_dataset,
    summarize,
)
from evaluation import Detection, LevelMetrics, format_scores, overall_metrics, score

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
BASELINE = {
    "degrees": 0.0,
    "translate": 0.0,
    "scale": 0.0,
    "hsv_v": 0.0,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "mosaic": 0.0,
    "mixup": 0.0,
    "cutmix": 0.0,
    "fliplr": 0.0,
    "flipud": 0.0,
}
PROFILES = {
    "normal": BASELINE,
    "augment": {
        **BASELINE,
        "degrees": 5.0,
        "translate": 0.05,
        "scale": 0.10,
        "hsv_v": 0.10,
    },
}


def load_model(weights: str) -> Any:
    """Load Ultralytics lazily so dataset checks work without initializing Torch."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(RUNS / "ultralytics_settings"))
    from ultralytics import YOLO, settings  # type: ignore[attr-defined]

    settings.update({"sync": False})  # type: ignore[no-untyped-call]
    model = YOLO(weights, task="pose")
    if model.task != "pose":
        raise ValueError("Bir YOLO Pose ağırlığı kullanın.")
    return model


def train(args: argparse.Namespace) -> None:
    """Run a data check and then train with the selected preset."""
    name = args.name or args.profile
    if Path(name).name != name or name in {".", ".."} or not name.strip():
        raise ValueError("Koşu adı tek bir klasör adı olmalı.")
    data = None if args.auto_split else load_dataset(args.data, args.groups)
    run_dir = RUNS / name
    run_dir.mkdir(parents=True, exist_ok=False)
    if data is None:
        split_config, duplicates = prepare_auto_split(
            args.data, run_dir / "split", args.seed, args.groups
        )
        split_manifest = split_config.with_name("split_manifest.csv")
        data = load_dataset(
            split_config, split_manifest if args.groups is not None else None
        )
        print(
            f"Bölme listesi: {split_manifest} · Atlanan birebir kopya: {duplicates}",
            flush=True,
        )
    print(json.dumps(summarize(data), indent=2, ensure_ascii=False), flush=True)
    if args.groups is None:
        print("Hasta CSV'si verilmedi. Hasta düzeyinde bölme doğrulanmadı.", flush=True)
    config = run_dir / "data.yaml"
    data.write_config(config)
    model = load_model(args.weights)
    model.train(
        data=str(config),
        project=str(RUNS),
        name=name,
        exist_ok=True,
        imgsz=args.imgsz,
        epochs=args.epochs,
        patience=25,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        warmup_epochs=3.0,
        augmentations=[],
        **PROFILES[args.profile],
    )
    weights = run_dir / "weights" / "best.pt"
    print(f"Ağırlık: {weights}")
    print("En iyi ağırlıkla doğrulama raporu hazırlanıyor…", flush=True)
    report_scores(data, args, str(weights), "val", [1.0], run_dir / "sonuc_val.json")


def detect(model: Any, image: Image.Image, args: argparse.Namespace) -> list[Detection]:
    """Read pose outputs in the input image's pixel coordinates."""
    result = model.predict(
        source=image.convert("RGB"),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        agnostic_nms=False,
        verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        return []
    if result.keypoints is None or result.keypoints.data.shape[1:] != (7, 3):
        raise ValueError(
            "Model çıktısında her omur için 7 adet (x, y, güven) bekleniyor."
        )
    detections = []
    levels = result.boxes.cls.cpu().tolist()
    boxes = result.boxes.xyxy.cpu().tolist()
    points = result.keypoints.data.cpu().tolist()
    for level, (x1, y1, x2, y2), keypoints in zip(levels, boxes, points, strict=True):
        detections.append(
            Detection(
                int(level),
                (x1, y1, x2, y2),
                tuple((x, y, conf) for x, y, conf in keypoints),
            )
        )
    return detections


def check_model_names(model: Any) -> dict[int, str]:
    """Require the three trained levels before drawing or evaluating points."""
    names: dict[int, str] = {int(key): str(value) for key, value in model.names.items()}
    if set(names.values()) != LEVELS:
        raise ValueError("L3, L4 ve L5 için eğitilmiş bir best.pt dosyası gerekli.")
    return names


def report_scores(
    data: Dataset,
    args: argparse.Namespace,
    weights: str,
    split: str,
    zooms: list[float],
    output: Path | None,
) -> None:
    """Evaluate a split and write a readable summary beside the JSON report."""
    model = load_model(weights)
    if check_model_names(model) != data.names:
        raise ValueError("Model ve data.yaml sınıf ID'leri farklı.")
    point_names = args.point_names or [f"P{index}" for index in range(1, 8)]
    report: dict[str, object] = {
        "split": split,
        "weights": Path(weights).name,
        "imgsz": args.imgsz,
        "box_conf": args.conf,
        "point_conf": args.point_conf,
        "point_names": point_names,
    }
    split_name = "Doğrulama (val)" if split == "val" else "Son test (test)"
    summaries = [f"{split_name} · {Path(weights).name} · giriş {args.imgsz} px"]
    for zoom in dict.fromkeys(zooms):
        totals = {key: LevelMetrics() for key in data.names}
        excluded = 0
        visible_frames = 0
        frames = data.samples[split]
        for sample in frames:
            with Image.open(sample.image) as original:
                crop = make_crop(*original.size, zoom)
                image = original if zoom == 1 else original.crop(crop)
                if zoom == 1:
                    truth = sample.objects
                else:
                    truth, partial = crop_labels(sample.objects, original.size, crop)
                    excluded += partial
                visible_frames += int(bool(truth))
                score(
                    totals,
                    truth,
                    detect(model, image, args),
                    image.size,
                    args.point_conf,
                )
        levels = {
            name: totals[key]
            for key, name in sorted(data.names.items(), key=lambda item: item[1])
        }
        overall = overall_metrics(list(levels.values()))
        report[f"zoom_{zoom:g}"] = {
            "frames": len(frames),
            "frames_with_reference_boxes": visible_frames,
            "partial_boxes_excluded": excluded,
            "levels": {name: metrics.result() for name, metrics in levels.items()},
            "overall": overall.result(),
        }
        scale = "Tam kare (1x)" if zoom == 1 else f"Yakın plan ({zoom:g}x)"
        summaries.append(
            f"{scale} · {len(frames)} kare · {visible_frames} referanslı kare · "
            f"{excluded} kısmi kutu ölçüm dışında\n\n{format_scores(levels, overall, point_names)}"
        )
    summary = "\n\n".join(summaries) + "\n"
    print(summary)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        summary_path = output.with_suffix(".txt")
        with output.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        with summary_path.open("x", encoding="utf-8") as handle:
            handle.write(summary)
        print(f"Sonuç dosyaları: {summary_path} ve {output}")


def evaluate(args: argparse.Namespace) -> None:
    """Compare full frames and center crops of a chosen validation or test split."""
    if args.out:
        if args.out.suffix.lower() != ".json":
            raise ValueError("--out için .json uzantılı bir yol verin.")
        if args.out.exists() or args.out.with_suffix(".txt").exists():
            raise ValueError("Sonuç dosyası zaten var. --out için yeni bir ad verin.")
    data = load_dataset(args.data, args.groups)
    report_scores(data, args, args.weights, args.split, args.zoom, args.out)


def preview(args: argparse.Namespace) -> None:
    """Draw predicted vertebra levels and numbered keypoints on a local image."""
    model = load_model(args.weights)
    names = check_model_names(model)
    colors = {"L3": "yellow", "L4": "violet", "L5": "cyan"}
    with Image.open(args.image) as original:
        image = original.crop(make_crop(*original.size, args.zoom)).convert("RGB")
    detections = detect(model, image, args)
    draw = ImageDraw.Draw(image)
    radius = max(3, round(min(image.size) / 200))
    for detection in detections:
        level = names[detection.level]
        color = colors[level]
        draw.rectangle(detection.box, outline=color, width=radius)
        draw.text(
            detection.box[:2], level, fill=color, stroke_width=1, stroke_fill="black"
        )
        for index, (x, y, conf) in enumerate(detection.points, 1):
            if conf >= args.point_conf:
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=color
                )
                draw.text(
                    (x + radius, y),
                    str(index),
                    fill=color,
                    stroke_width=1,
                    stroke_fill="black",
                )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as handle:
        image.save(handle, format="PNG")
    print(f"{len(detections)} tahmin · {args.out}")


def _data_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data", required=True, type=Path, help="Roboflow data.yaml dosyası"
    )
    parser.add_argument(
        "--groups", type=Path, help="İsteğe bağlı image,patient_id CSV dosyası"
    )


def _predict_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device")
    _threshold_args(parser)


def _threshold_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--point-conf", type=float, default=0.5)


def _point_name_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--point-names",
        nargs=7,
        metavar="AD",
        help="Dışa aktarım sırasıyla yedi nokta adı",
    )


def parser() -> argparse.ArgumentParser:
    """Define the commands and explicit paths used on different computers."""
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Veri ve etiket denetimi")
    _data_args(check)
    training = commands.add_parser("train", help="YOLO11 Pose eğitimi")
    _data_args(training)
    training.add_argument(
        "--auto-split",
        action="store_true",
        help="Önce veriyi %75 / %12,5 / %12,5 böl, sonra eğit",
    )
    training.add_argument("--profile", choices=PROFILES, default="normal")
    training.add_argument("--weights", default="yolo11n-pose.pt")
    training.add_argument("--name")
    training.add_argument("--epochs", type=int, default=100)
    training.add_argument("--imgsz", type=int, default=640)
    training.add_argument("--batch", type=int, default=8)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--workers", type=int, default=0)
    training.add_argument("--device")
    _threshold_args(training)
    _point_name_arg(training)
    zoom = commands.add_parser("prepare-zoom", help="Eğitim bölümüne yakın plan ekle")
    _data_args(zoom)
    zoom.add_argument("--out", required=True, type=Path)
    zoom.add_argument("--zoom", nargs="+", type=float, default=[1.25, 1.5])
    zoom.add_argument("--seed", type=int, default=42)
    validation = commands.add_parser("evaluate", help="Kutu recall ve nokta PCK")
    _data_args(validation)
    _predict_args(validation)
    _point_name_arg(validation)
    validation.add_argument("--split", choices=("val", "test"), default="val")
    validation.add_argument(
        "--zoom", nargs="+", type=float, default=[1.0, 1.25, 1.5, 2.0]
    )
    validation.add_argument("--out", type=Path)
    prediction = commands.add_parser(
        "preview", help="Tek görüntü üzerine tahminleri çiz"
    )
    _predict_args(prediction)
    prediction.add_argument("--image", required=True, type=Path)
    prediction.add_argument("--out", required=True, type=Path)
    prediction.add_argument("--zoom", type=float, default=1.0)
    return root


def main() -> int:
    """Dispatch an operation and return a useful exit status."""
    args = parser().parse_args()
    try:
        names = getattr(args, "point_names", None)
        if names is not None and (
            any(not name.strip() for name in names) or len(set(names)) != 7
        ):
            raise ValueError("Yedi farklı ve boş olmayan nokta adı verin.")
        if hasattr(args, "conf") and not (
            0 <= args.conf <= 1 and 0 <= args.point_conf <= 1
        ):
            raise ValueError("Güven eşikleri 0 ile 1 arasında olmalı.")
        if args.command == "check":
            print(json.dumps(summarize(load_dataset(args.data, args.groups)), indent=2))
            if args.groups is None:
                print(
                    "Hasta CSV'si verilmedi. Hasta düzeyinde bölme doğrulanmadı.",
                    file=sys.stderr,
                )
        elif args.command == "prepare-zoom":
            data = load_dataset(args.data, args.groups)
            count = prepare_zoom_dataset(data, args.out, args.zoom, args.seed)
            print(f"{count} eğitim kırpımı eklendi · {args.out / 'data.yaml'}")
        elif args.command == "train":
            if min(args.imgsz, args.batch, args.epochs) < 1 or args.workers < 0:
                raise ValueError("Boyut, batch ve epoch pozitif olmalı.")
            train(args)
        else:
            zooms = args.zoom if isinstance(args.zoom, list) else [args.zoom]
            if any(not math.isfinite(zoom) or zoom < 1 for zoom in zooms):
                raise ValueError(
                    "Yakınlaştırma 1 veya daha büyük, sonlu bir sayı olmalı."
                )
            if args.imgsz < 1:
                raise ValueError("Giriş boyutu pozitif olmalı.")
            (evaluate if args.command == "evaluate" else preview)(args)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

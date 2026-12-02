"""Preview lumbar pose predictions on external X-rays."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from run import check_model_names, load_model

POINT_NAMES = ("ULC", "URC", "LLC", "LRC", "LPC", "RPC", "SPC")
COLORS = {"L3": "yellow", "L4": "violet", "L5": "cyan"}
POINT_THRESHOLD = 0.50


def preview_image(
    model, names: dict[int, str], source: Path, target: Path, device: str, all_points: bool
) -> None:
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")

    result = model.predict(
        source=image, imgsz=640, conf=0.25, device=device, save=False, verbose=False
    )[0]
    print(f"\n{source.name}")
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        print("Kutu güven eşiğini (0,25) geçen omur bulunmadı.")
    else:
        keypoints = result.keypoints
        if keypoints is None or keypoints.data.shape[1:] != (7, 3):
            raise ValueError("Her omur için 7 adet (x, y, güven) değeri bekleniyor.")

        draw = ImageDraw.Draw(image)
        size = min(image.size)
        radius = max(3, round(size / 200))
        font = ImageFont.load_default(size=max(14, round(size / 40)))
        for level, box, box_confidence, points in zip(
            boxes.cls.cpu().tolist(),
            boxes.xyxy.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            keypoints.data.cpu().tolist(),
            strict=True,
        ):
            name = names[int(level)]
            color = COLORS[name]
            print(f"  {name} | Kutu güveni {box_confidence:.1%}")
            left, top, right, bottom = box
            label_width = font.getlength(name)
            label_x = right + 3 * radius
            if label_x + label_width + radius > image.width:
                label_x = max(radius, left - 3 * radius - label_width)
            draw.text(
                (label_x, (top + bottom) / 2),
                name,
                font=font,
                anchor="lm",
                fill=color,
                stroke_width=max(1, radius // 3),
                stroke_fill="black",
            )
            for index, (point_name, (x, y, confidence)) in enumerate(
                zip(POINT_NAMES, points, strict=True), start=1
            ):
                print(f"    P{index} {point_name} güveni {confidence:.1%}")
                if all_points or confidence >= POINT_THRESHOLD:
                    draw.ellipse(
                        (x - radius, y - radius, x + radius, y + radius), fill=color
                    )

    image.save(target, format="PNG")
    print(f"  Kaydedildi: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--all-points", action="store_true", help="Güven eşiği uygulamadan 7 noktayı çiz."
    )
    parser.add_argument("--images", required=True, nargs="+", type=Path)
    args = parser.parse_args()

    try:
        if not args.weights.is_file():
            raise FileNotFoundError(f"Ağırlık dosyası bulunamadı: {args.weights}")
        for source in args.images:
            if not source.is_file():
                raise FileNotFoundError(f"Görüntü bulunamadı: {source}")
        targets = [
            args.out.resolve() / f"{source.stem}_points.png" for source in args.images
        ]
        if len(set(targets)) != len(targets):
            raise ValueError("Girdi görüntülerinin dosya adları farklı olmalı.")
        if set(targets).intersection(source.resolve() for source in args.images):
            raise ValueError("Çıktı yolu bir girdi görüntüsüyle çakışıyor.")

        model = load_model(str(args.weights))
        names = check_model_names(model)
        args.out.mkdir(parents=True, exist_ok=True)
        for source, target in zip(args.images, targets, strict=True):
            preview_image(model, names, source, target, args.device, args.all_points)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

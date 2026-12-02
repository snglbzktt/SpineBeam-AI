"""Streamlit interface for V3 lumbar vertebra and seven-point predictions.

Start it from the ``v3`` folder:

    .venv\\Scripts\\python.exe -m streamlit run web_app.py
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from evaluation import iou
from run import ROOT, RUNS, check_model_names, load_model

POINT_NAMES = ("ULC", "URC", "LLC", "LRC", "LPC", "RPC", "SPC")
POINT_HELP = {
    "ULC": "Üst sol gövde köşesi",
    "URC": "Üst sağ gövde köşesi",
    "LLC": "Alt sol gövde köşesi",
    "LRC": "Alt sağ gövde köşesi",
    "LPC": "Sol pedikül",
    "RPC": "Sağ pedikül",
    "SPC": "Spinöz çıkıntı",
}
COLORS = {"L3": "#FFD60A", "L4": "#DA70D6", "L5": "#00E5FF"}
LABEL_MODES = ("Numara", "Ad", "Yok")


@dataclass(frozen=True)
class Vertebra:
    """One predicted vertebra in the pixel coordinates of the shown image."""

    level: str
    confidence: float
    box: tuple[float, float, float, float]
    points: tuple[tuple[float, float, float], ...]


MODELS = ROOT / "models"  # published weights that ship with the repository


def find_weights(*folders: Path) -> list[Path]:
    """List trained weights from local runs and published models, newest first."""
    found: list[Path] = []
    for folder in folders or (RUNS, MODELS):
        found += [*folder.glob("*/weights/best.pt"), *folder.glob("*/weights/last.pt")]
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)


def default_device() -> str:
    """Prefer the first GPU when Torch can use it."""
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except (ImportError, OSError):
        return "cpu"


@st.cache_resource(show_spinner="Model yükleniyor…")
def cached_model(weights: str, modified: float) -> tuple[Any, dict[int, str]]:
    """Keep one loaded model per weight file; ``modified`` refreshes retrained files."""
    model = load_model(weights)
    return model, check_model_names(model)


def predict(
    model: Any,
    names: dict[int, str],
    image: Image.Image,
    imgsz: int,
    conf: float,
    device: str,
) -> list[Vertebra]:
    """Run the pose model and return vertebrae ordered from L3 to L5."""
    result = model.predict(
        source=image, imgsz=imgsz, conf=conf, device=device, save=False, verbose=False
    )[0]
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    keypoints = result.keypoints
    if keypoints is None or keypoints.data.shape[1:] != (7, 3):
        raise ValueError("Model çıktısında her omur için 7 adet (x, y, güven) bekleniyor.")
    vertebrae = [
        Vertebra(
            names[int(level)],
            float(confidence),
            tuple(float(value) for value in box),  # type: ignore[arg-type]
            tuple((float(x), float(y), float(c)) for x, y, c in points),
        )
        for level, confidence, box, points in zip(
            boxes.cls.cpu().tolist(),
            boxes.conf.cpu().tolist(),
            boxes.xyxy.cpu().tolist(),
            keypoints.data.cpu().tolist(),
            strict=True,
        )
    ]
    return sorted(vertebrae, key=lambda item: (item.level, -item.confidence))


def draw(
    image: Image.Image,
    vertebrae: list[Vertebra],
    point_conf: float,
    show_boxes: bool,
    label_mode: str,
) -> Image.Image:
    """Return a copy with level labels and the points above the confidence threshold."""
    canvas = image.copy()
    pen = ImageDraw.Draw(canvas)
    size = min(canvas.size)
    radius = max(3, round(size / 200))
    stroke = max(1, radius // 3)
    level_font = ImageFont.load_default(size=max(14, round(size / 40)))
    point_font = ImageFont.load_default(size=max(10, round(size / 70)))
    for item in vertebrae:
        color = COLORS[item.level]
        left, top, right, bottom = item.box
        if show_boxes:
            pen.rectangle(item.box, outline=color, width=max(2, radius // 2))
        label_x = right + 3 * radius
        if label_x + level_font.getlength(item.level) + radius > canvas.width:
            label_x = max(radius, left - 3 * radius - level_font.getlength(item.level))
        pen.text(
            (label_x, (top + bottom) / 2),
            item.level,
            font=level_font,
            anchor="lm",
            fill=color,
            stroke_width=stroke,
            stroke_fill="black",
        )
        for index, (name, (x, y, confidence)) in enumerate(
            zip(POINT_NAMES, item.points, strict=True), start=1
        ):
            if confidence < point_conf:
                continue
            pen.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=color,
                outline="black",
            )
            if label_mode != "Yok":
                pen.text(
                    (x + 1.5 * radius, y),
                    str(index) if label_mode == "Numara" else name,
                    font=point_font,
                    anchor="lm",
                    fill=color,
                    stroke_width=stroke,
                    stroke_fill="black",
                )
    return canvas


def as_report(
    file_name: str, image: Image.Image, vertebrae: list[Vertebra], settings: dict[str, Any]
) -> dict[str, Any]:
    """Build the JSON download for one image."""
    return {
        "image": file_name,
        "width": image.width,
        "height": image.height,
        **settings,
        "vertebrae": [
            {
                "level": item.level,
                "box_confidence": round(item.confidence, 4),
                "box_xyxy": [round(value, 1) for value in item.box],
                "points": {
                    name: {
                        "x": round(x, 1),
                        "y": round(y, 1),
                        "confidence": round(confidence, 4),
                        "shown": confidence >= settings["point_conf"],
                    }
                    for name, (x, y, confidence) in zip(
                        POINT_NAMES, item.points, strict=True
                    )
                },
            }
            for item in vertebrae
        ],
    }


CAMERA_TAGS = (0x010F, 0x0110)  # EXIF Make and Model, written by phone and camera apps
CAMERA_EXIF_TAGS = (0x829A, 0x9003, 0xA434)  # ExposureTime, DateTimeOriginal, LensModel


def is_camera_photo(image: Image.Image) -> bool:
    """Tell a photo taken with a camera from an exported X-ray or a screenshot."""
    exif = image.getexif()
    if any(str(exif.get(tag) or "").strip() for tag in CAMERA_TAGS):
        return True
    details = exif.get_ifd(0x8769)
    return any(tag in details for tag in CAMERA_EXIF_TAGS)


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def show_prediction(
    upload: Any, model: Any, names: dict[int, str], settings: dict[str, Any], view: dict[str, Any]
) -> None:
    """Predict one uploaded image in memory and render its results."""
    try:
        with Image.open(upload) as original:
            if is_camera_photo(original):
                st.warning(
                    f"{upload.name}: Kamerayla çekilmiş fotoğraflar kabul edilmiyor. "
                    "Röntgenin özgün görüntü dosyasını veya ekran görüntüsünü yükleyin."
                )
                return
            image = ImageOps.exif_transpose(original).convert("RGB")
        vertebrae = predict(
            model, names, image, settings["imgsz"], settings["box_conf"], settings["device"]
        )
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"{upload.name}: {exc}")
        return

    annotated = draw(
        image, vertebrae, settings["point_conf"], view["show_boxes"], view["label_mode"]
    )
    st.subheader(upload.name)
    picture, details = st.columns([3, 2], gap="large")
    with picture:
        if view["side_by_side"]:
            before, after = st.columns(2)
            before.image(image, caption="Özgün", use_container_width=True)
            after.image(annotated, caption="Tahmin", use_container_width=True)
        else:
            st.image(annotated, use_container_width=True)
    with details:
        found = {item.level for item in vertebrae}
        missing = [level for level in sorted(COLORS) if level not in found]
        duplicated = len(vertebrae) != len(found)
        cells = st.columns(3)
        for cell, level in zip(cells, sorted(COLORS), strict=True):
            best = max(
                (item.confidence for item in vertebrae if item.level == level), default=None
            )
            value = "bulunamadı" if best is None else f"%{best * 100:.0f}"
            cell.markdown(f"**{level}**  \n{value}")
        st.caption("Omur kutusu güveni")
        if missing:
            st.warning(f"Bulunamayan seviye: {', '.join(missing)}")
        if duplicated:
            st.warning("Aynı seviye birden fazla kez bulundu. Sonucu görselden kontrol edin.")
        overlaps = [
            f"{first.level} / {second.level}"
            for position, first in enumerate(vertebrae)
            for second in vertebrae[position + 1 :]
            if iou(first.box, second.box) >= 0.5
        ]
        if overlaps:
            st.warning(
                f"Aynı omur üzerinde çakışan tahminler var ({', '.join(overlaps)}). "
                "Seviye ataması belirsiz olabilir."
            )
        if vertebrae:
            rows = [
                {"Nokta": f"P{index} · {name}"}
                | {
                    f"{item.level}" if not duplicated else f"{item.level} #{order}": round(
                        item.points[index - 1][2] * 100, 1
                    )
                    for order, item in enumerate(vertebrae, start=1)
                }
                for index, name in enumerate(POINT_NAMES, start=1)
            ]
            st.caption(
                f"Nokta güveni (%). Eşiğin (%{settings['point_conf'] * 100:.0f}) "
                "altındaki noktalar görüntüye çizilmez."
            )
            st.dataframe(rows, hide_index=True, use_container_width=True)
        stem = Path(upload.name).stem
        save_png, save_json = st.columns(2)
        save_png.download_button(
            "Görüntüyü indir (PNG)",
            png_bytes(annotated),
            f"{stem}_points.png",
            "image/png",
            key=f"png-{upload.file_id}",
            use_container_width=True,
        )
        save_json.download_button(
            "Koordinatları indir (JSON)",
            json.dumps(
                as_report(upload.name, image, vertebrae, settings), indent=2, ensure_ascii=False
            ),
            f"{stem}_points.json",
            "application/json",
            key=f"json-{upload.file_id}",
            use_container_width=True,
        )
    st.divider()


def show_run_report(weights: Path) -> None:
    """Show the saved validation report of the run that produced these weights."""
    run_dir = weights.parent.parent
    reports = sorted(run_dir.glob("sonuc_*.txt"))
    if not reports and not (run_dir / "results.png").is_file():
        st.info("Bu ağırlığın yanında kayıtlı bir eğitim raporu yok.")
        return
    st.caption(f"Koşu klasörü: {run_dir}")
    for report in reports:
        st.code(report.read_text(encoding="utf-8"), language=None)
    if (run_dir / "results.png").is_file():
        st.image(str(run_dir / "results.png"), caption="Eğitim eğrileri")


def main() -> None:
    st.set_page_config(page_title="V3 · Lomber nokta tahmini", page_icon="🦴", layout="wide")
    st.title("V3 · L3–L5 omur ve yedi nokta tahmini")
    st.caption(
        "Ön-arka bel grafisinde L3, L4 ve L5 omurlarını ve her omurun yedi anatomik "
        "noktasını tek YOLO Pose modeliyle bulur. Araştırma amaçlıdır, klinik karar "
        "için kullanılmaz. Yüklenen görüntüler diske kaydedilmez."
    )

    with st.sidebar:
        st.header("Model")
        options = find_weights()
        labels = [str(path.relative_to(ROOT)) for path in options] + ["Başka bir dosya…"]
        choice = st.selectbox("Ağırlık", labels)
        if choice == "Başka bir dosya…":
            typed = st.text_input("best.pt yolu", placeholder=r"C:\...\weights\best.pt")
            weights = Path(typed.strip().strip('"')) if typed.strip() else None
        else:
            weights = options[labels.index(choice)]
        devices = ["0", "cpu"] if default_device() == "0" else ["cpu"]
        device = st.selectbox(
            "Cihaz", devices, format_func=lambda value: "GPU" if value == "0" else "CPU"
        )
        imgsz = st.select_slider("Giriş boyutu (px)", [480, 640, 800, 960, 1280], value=640)

        st.header("Eşikler")
        box_conf = st.slider("Omur kutusu güveni", 0.05, 0.95, 0.25, 0.05)
        point_conf = st.slider(
            "Nokta güveni",
            0.0,
            0.95,
            0.50,
            0.05,
            help="Bu değerin altındaki noktalar çizilmez. 0 yapılırsa yedi noktanın tümü çizilir.",
        )

        st.header("Görünüm")
        view = {
            "show_boxes": st.toggle("Omur kutularını çiz", value=False),
            "label_mode": st.radio("Nokta etiketi", LABEL_MODES, horizontal=True),
            "side_by_side": st.toggle("Özgün görüntüyü yanında göster", value=False),
        }
        with st.expander("Nokta adları"):
            for index, name in enumerate(POINT_NAMES, start=1):
                st.markdown(f"**P{index} · {name}** — {POINT_HELP[name]}")

    if weights is None or not weights.is_file():
        st.info(
            "Bir ağırlık dosyası seçin. Eğitilmiş ağırlıklar `runs/<koşu>/weights/best.pt` "
            "altında otomatik listelenir."
        )
        return
    try:
        model, names = cached_model(str(weights), weights.stat().st_mtime)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Model açılamadı: {exc}")
        return

    settings = {
        "weights": weights.name,
        "imgsz": imgsz,
        "box_conf": box_conf,
        "point_conf": point_conf,
        "device": device,
    }
    predict_tab, report_tab = st.tabs(["Tahmin", "Model raporu"])
    with predict_tab:
        uploads = st.file_uploader(
            "Röntgen görüntüsü yükleyin",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
            accept_multiple_files=True,
            help="Yalnızca görüntü dosyası yükleyin. Kamerayla çekilmiş fotoğraflar "
            "kabul edilmez; model özgün röntgen görüntüleriyle eğitildi.",
        )
        if not uploads:
            st.info(
                "Bir veya birden fazla görüntü dosyası seçin. Tahmin otomatik başlar. "
                "Kamerayla çekilmiş fotoğraflar kabul edilmez."
            )
        for upload in uploads or []:
            with st.spinner(f"{upload.name} işleniyor…"):
                show_prediction(upload, model, names, settings, view)
    with report_tab:
        show_run_report(weights)


if __name__ == "__main__":
    main()

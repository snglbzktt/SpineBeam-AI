"""Read, audit, and optionally crop a local YOLO Pose dataset."""

from __future__ import annotations

import csv
import hashlib
import math
import random
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml  # type: ignore[import-untyped]
from PIL import Image

SPLITS = ("train", "val", "test")
LEVELS = {"L3", "L4", "L5"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLIT_WEIGHTS = {"train": 0.75, "val": 0.125, "test": 0.125}
Box = tuple[float, float, float, float]
Point = tuple[float, float, int]
Crop = tuple[int, int, int, int]


@dataclass(frozen=True)
class Vertebra:
    """Class, normalized corner-form box, and seven ordered points."""

    level: int
    box: Box
    points: tuple[Point, ...]

    def as_yolo(self) -> str:
        """Serialize the annotation as one YOLO Pose label row."""
        x1, y1, x2, y2 = self.box
        box = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        values = (*box, *(value for point in self.points for value in point))
        return f"{self.level} " + " ".join(f"{value:.9g}" for value in values)


@dataclass(frozen=True)
class Sample:
    """One image and its parsed labels."""

    image: Path
    label: Path
    objects: tuple[Vertebra, ...]


@dataclass(frozen=True)
class Dataset:
    """A validated export with explicit image directories and class IDs."""

    names: dict[int, str]
    folders: dict[str, Path]
    samples: dict[str, list[Sample]]

    def write_config(self, destination: Path) -> None:
        """Write a runtime YAML using absolute paths for this computer."""
        config = {key: path.as_posix() for key, path in self.folders.items()}
        destination.write_text(
            yaml.safe_dump({**config, "kpt_shape": [7, 3], "names": self.names}),
            encoding="utf-8",
        )


def read_labels(path: Path, names: dict[int, str]) -> tuple[Vertebra, ...]:
    """Parse rows and fail on wrong classes, missing fields, or invalid numbers."""
    objects = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        location = f"{path}:{number}"
        try:
            values = [float(value) for value in line.split()]
        except ValueError as exc:
            raise ValueError(f"{location} — sayısal olmayan alan.") from exc
        if len(values) != 26 or not all(map(math.isfinite, values)):
            raise ValueError(f"{location} — 26 sonlu sayı bekleniyor.")
        level, cx, cy, width, height, *points = values
        if not level.is_integer() or int(level) not in names:
            raise ValueError(f"{location} — geçersiz sınıf ID'si.")
        x1, y1, x2, y2 = (
            cx - width / 2,
            cy - height / 2,
            cx + width / 2,
            cy + height / 2,
        )
        if not (-1e-5 <= x1 < x2 <= 1 + 1e-5 and -1e-5 <= y1 < y2 <= 1 + 1e-5):
            raise ValueError(f"{location} — kutu boş veya görüntünün dışında.")
        keypoints = []
        for x, y, visibility in zip(
            points[::3], points[1::3], points[2::3], strict=True
        ):
            if not (0 <= x <= 1 and 0 <= y <= 1 and visibility in (0, 1, 2)):
                raise ValueError(f"{location} — geçersiz nokta veya görünürlük.")
            keypoints.append((x, y, int(visibility)))
        objects.append(
            Vertebra(
                int(level),
                (max(0, x1), max(0, y1), min(1, x2), min(1, y2)),
                tuple(keypoints),
            )
        )
    return tuple(objects)


def _image_folders(
    config: Path, raw: dict[str, object], *, require_splits: bool
) -> dict[str, Path]:
    """Resolve export directories, including Roboflow's legacy ../valid path."""
    root = config.parent
    base = (root / str(raw.get("path") or ".")).resolve()
    folders = {}
    for split in SPLITS:
        entry = raw.get(split)
        if not require_splits and (entry is None or entry == ""):
            if split == "train" and (base / "images").is_dir():
                entry = "images"
            else:
                continue
        if not isinstance(entry, str) or not entry.strip() or "://" in entry:
            raise ValueError(
                f"data.yaml içinde yerel '{split}' görüntü klasörü gerekli."
            )
        relative = Path(entry)
        candidates = [base / relative]
        if relative.parts[:1] == ("..",):
            candidates.insert(0, root.joinpath(*relative.parts[1:]))
        for candidate in candidates:
            if candidate.is_dir() and "images" in candidate.parts:
                folders[split] = candidate.resolve()
                break
        else:
            if (
                not require_splits
                and split in {"val", "test"}
                and relative.parts[-2:]
                in {("val", "images"), ("valid", "images"), ("test", "images")}
                and all(not candidate.parent.exists() for candidate in candidates)
            ):
                continue
            raise ValueError(f"'{split}' görüntü klasörü bulunamadı: {entry}")
    if not folders:
        raise ValueError("data.yaml yanında veya içinde bir görüntü klasörü gerekli.")
    if len(set(folders.values())) != len(folders):
        raise ValueError("Eğitim, doğrulama ve test klasörleri farklı olmalı.")
    if any(
        other.is_relative_to(path)
        for path in folders.values()
        for other in folders.values()
        if path != other
    ):
        raise ValueError("Veri bölümlerinin görüntü klasörleri iç içe olamaz.")
    return folders


def _patient_groups(manifest: Path | None) -> dict[str, str]:
    """Read an optional anonymized image,patient_id CSV."""
    if manifest is None:
        return {}
    groups: dict[str, str] = {}
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        if not {"image", "patient_id"}.issubset(rows.fieldnames or []):
            raise ValueError("Hasta CSV'sinde image ve patient_id sütunları gerekli.")
        for row in rows:
            name = (row.get("image") or "").strip().casefold()
            group = (row.get("patient_id") or "").strip()
            if not name or not group or (name in groups and groups[name] != group):
                raise ValueError("Hasta CSV'sinde boş veya çelişkili kayıt var.")
            groups[name] = group
    if not groups:
        raise ValueError("Hasta CSV'si boş.")
    return groups


def _read_config(
    config: Path, *, require_splits: bool
) -> tuple[dict[int, str], dict[str, Path]]:
    """Read class IDs and resolve paths from a YOLO configuration."""
    config = config.resolve()
    raw = yaml.safe_load(config.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or raw.get("kpt_shape") != [7, 3]:
        raise ValueError("data.yaml için kpt_shape: [7, 3] gerekli.")
    names_raw = raw.get("names")
    if isinstance(names_raw, list):
        names = dict(enumerate(map(str, names_raw)))
    elif isinstance(names_raw, dict):
        names = {int(key): str(name) for key, name in names_raw.items()}
    else:
        raise TypeError("data.yaml içinde sınıf adları liste veya eşleme olmalı.")
    if set(names) != {0, 1, 2} or set(names.values()) != LEVELS:
        raise ValueError("Sınıflar 0–2 ID'leriyle L3, L4, L5 olmalı.")

    return names, _image_folders(config, raw, require_splits=require_splits)


def _read_samples(folder: Path, names: dict[int, str]) -> list[tuple[Sample, str]]:
    """Validate the image and label, returning the byte hash for duplicate checks."""
    samples = []
    for image in sorted(folder.rglob("*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        parts = list(image.parts)
        image_dir = max(i for i, part in enumerate(parts[:-1]) if part == "images")
        parts[image_dir] = "labels"
        label = Path(*parts).with_suffix(".txt")
        if not label.is_file():
            raise ValueError(f"Etiket dosyası eksik: {label}")
        with Image.open(image) as raster:
            if raster.getexif().get(274, 1) != 1:
                raise ValueError(
                    f"EXIF yönü önce etiketiyle birlikte düzeltilmeli: {image}"
                )
            raster.load()
        with image.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        samples.append((Sample(image, label, read_labels(label, names)), digest))
    return samples


def _group_for(sample: Sample, groups: dict[str, str]) -> str:
    group = groups.get(sample.image.name.casefold())
    if group is None:
        raise ValueError(f"Hasta CSV'sinde eksik görüntü: {sample.image.name}")
    return group


def load_dataset(config: Path, manifest: Path | None = None) -> Dataset:
    """Validate folder/name/label structure and reject cross-split duplicates."""
    names, folders = _read_config(config, require_splits=True)
    groups = _patient_groups(manifest)
    group_splits: dict[str, str] = {}
    hashes: dict[str, Path] = {}
    samples: dict[str, list[Sample]] = {}
    for split, folder in folders.items():
        samples[split] = []
        for sample, digest in _read_samples(folder, names):
            image = sample.image
            previous = hashes.setdefault(digest, image)
            if previous != image and not previous.is_relative_to(folder):
                raise ValueError(
                    f"Aynı görüntü farklı bölümlerde: {previous} ve {image}"
                )
            if manifest is not None:
                group = _group_for(sample, groups)
                if group_splits.setdefault(group, split) != split:
                    raise ValueError(f"Aynı hasta birden çok bölümde: {image.name}")
            samples[split].append(sample)
        if not any(sample.objects for sample in samples[split]):
            raise ValueError(f"'{split}' bölümünde etiketli omur bulunamadı.")
    if {obj.level for sample in samples["train"] for obj in sample.objects} != set(
        names
    ):
        raise ValueError("Eğitim bölümünde üç omur sınıfı da bulunmalı.")
    return Dataset(names, folders, samples)


def _allocate_groups(
    groups: dict[str, list[Sample]], names: dict[int, str], seed: int
) -> dict[str, list[Sample]]:
    """Find a repeatable group assignment with similar size and class coverage."""
    total = sum(map(len, groups.values()))
    targets = {split: total * weight for split, weight in SPLIT_WEIGHTS.items()}
    rng = random.Random(seed)
    group_ids = sorted(groups)
    best: dict[str, list[Sample]] | None = None
    best_rank = (math.inf, math.inf)
    for _ in range(64):
        rng.shuffle(group_ids)
        order = sorted(group_ids, key=lambda key: len(groups[key]), reverse=True)
        candidate: dict[str, list[Sample]] = {split: [] for split in SPLITS}
        for key in order:
            split = max(
                SPLITS, key=lambda name: 1 - len(candidate[name]) / targets[name]
            )
            candidate[split].extend(groups[key])
        coverage = {
            split: {obj.level for sample in samples for obj in sample.objects}
            for split, samples in candidate.items()
        }
        if (
            coverage["train"] != set(names)
            or not coverage["val"]
            or not coverage["test"]
        ):
            continue
        missing = sum(len(set(names) - levels) for levels in coverage.values())
        size_error = sum(
            abs(len(candidate[split]) - targets[split]) for split in SPLITS
        )
        rank = (missing, size_error)
        if rank < best_rank:
            best, best_rank = candidate, rank
            if rank == (0, 0):
                break
    if best is None:
        raise ValueError(
            "Uygun bölme bulunamadı. Train'de üç sınıfın da, val ve test'te en az bir etiketli grubun kalması gerekli."
        )
    return best


def prepare_auto_split(
    config: Path, target: Path, seed: int, manifest: Path | None = None
) -> tuple[Path, int]:
    """Group a local export, remove exact duplicates, and write reproducible split copies."""
    config = config.resolve()
    target = target.resolve()
    names, folders = _read_config(config, require_splits=False)
    if target.exists() or any(
        target.is_relative_to(folder) for folder in folders.values()
    ):
        raise ValueError("Otomatik bölme için yeni ve ayrı bir çıktı klasörü gerekli.")

    patients = _patient_groups(manifest)
    groups: dict[str, list[Sample]] = {}
    unique: dict[str, tuple[Sample, str]] = {}
    duplicates = 0
    for folder in folders.values():
        for sample, digest in _read_samples(folder, names):
            group = _group_for(sample, patients) if manifest is not None else digest
            if digest in unique:
                previous, previous_group = unique[digest]
                if previous_group != group or Counter(previous.objects) != Counter(
                    sample.objects
                ):
                    raise ValueError(
                        f"Kopya görüntünün etiketi veya hasta kodu farklı: {sample.image.name}"
                    )
                duplicates += 1
                continue
            unique[digest] = sample, group
            groups.setdefault(group, []).append(sample)
    if len(groups) < 3:
        raise ValueError(
            "Otomatik bölme için en az üç bağımsız görüntü veya hasta grubu gerekli."
        )
    assignment = _allocate_groups(groups, names, seed)

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary) / "dataset"
        stage.mkdir()
        with (stage / "split_manifest.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            manifest_writer = csv.writer(handle)
            manifest_writer.writerow(["split", "source_image", "image", "patient_id"])
            index = 0
            for split, samples in assignment.items():
                images, labels = stage / split / "images", stage / split / "labels"
                images.mkdir(parents=True)
                labels.mkdir(parents=True)
                for sample in samples:
                    stem = f"{index:05d}_{sample.image.stem}"
                    index += 1
                    image_name = stem + sample.image.suffix.lower()
                    shutil.copyfile(sample.image, images / image_name)
                    shutil.copyfile(sample.label, labels / f"{stem}.txt")
                    source_name = (
                        sample.image.relative_to(config.parent).as_posix()
                        if sample.image.is_relative_to(config.parent)
                        else sample.image.name
                    )
                    manifest_writer.writerow(
                        [
                            split,
                            source_name,
                            image_name,
                            patients.get(sample.image.name.casefold(), ""),
                        ]
                    )
        paths = {split: f"{split}/images" for split in SPLITS}
        (stage / "data.yaml").write_text(
            yaml.safe_dump({**paths, "kpt_shape": [7, 3], "names": names}),
            encoding="utf-8",
        )
        stage.rename(target)
    return target / "data.yaml", duplicates


def summarize(data: Dataset) -> dict[str, object]:
    """Count images, boxes, and visibility values without listing filenames."""
    return {
        split: {
            "images": len(samples),
            "objects": dict(
                Counter(data.names[obj.level] for s in samples for obj in s.objects)
            ),
            "visibility": dict(
                Counter(p[2] for s in samples for obj in s.objects for p in obj.points)
            ),
            "images_with_repeated_level": sum(
                len({obj.level for obj in s.objects}) < len(s.objects) for s in samples
            ),
        }
        for split, samples in data.samples.items()
    }


def make_crop(
    width: int, height: int, zoom: float, dx: float = 0, dy: float = 0
) -> Crop:
    """Return a rectangular crop. Offsets span the available crop movement."""
    if not math.isfinite(zoom) or zoom < 1:
        raise ValueError("Yakınlaştırma 1 veya daha büyük, sonlu bir sayı olmalı.")
    crop_w, crop_h = max(1, round(width / zoom)), max(1, round(height / zoom))
    left = round((width - crop_w) * min(1, max(0, 0.5 + dx)))
    top = round((height - crop_h) * min(1, max(0, 0.5 + dy)))
    return left, top, left + crop_w, top + crop_h


def crop_labels(
    objects: tuple[Vertebra, ...], size: tuple[int, int], crop: Crop
) -> tuple[tuple[Vertebra, ...], int]:
    """Transform labels and count partially retained boxes with under 75% area."""
    width, height = size
    left, top, right, bottom = crop
    crop_w, crop_h = right - left, bottom - top
    cropped = []
    ambiguous = 0
    for obj in objects:
        x1, y1, x2, y2 = obj.box
        x1, y1, x2, y2 = x1 * width, y1 * height, x2 * width, y2 * height
        clipped = max(left, x1), max(top, y1), min(right, x2), min(bottom, y2)
        a, b, c, d = clipped
        if a >= c or b >= d:
            continue
        if (c - a) * (d - b) < 0.75 * (x2 - x1) * (y2 - y1):
            ambiguous += 1
            continue
        box = (
            (a - left) / crop_w,
            (b - top) / crop_h,
            (c - left) / crop_w,
            (d - top) / crop_h,
        )
        points = []
        for x, y, visible in obj.points:
            px, py = x * width, y * height
            if visible and left <= px < right and top <= py < bottom:
                points.append(((px - left) / crop_w, (py - top) / crop_h, visible))
            else:
                points.append((0.0, 0.0, 0))
        cropped.append(Vertebra(obj.level, box, tuple(points)))
    return tuple(cropped), ambiguous


def prepare_zoom_dataset(
    data: Dataset, target: Path, zooms: list[float], seed: int
) -> int:
    """Copy source splits and add deterministic crops to training only."""
    target = target.resolve()
    if target.exists() or any(
        target.is_relative_to(folder) for folder in data.folders.values()
    ):
        raise ValueError("Yakın plan çıktısı için yeni ve ayrı bir klasör seçin.")
    if not zooms or any(not math.isfinite(z) or z <= 1 for z in zooms):
        raise ValueError("Yakın plan ölçekleri 1'den büyük olmalı.")
    target.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    count = 0
    with TemporaryDirectory(dir=target.parent) as temporary:
        stage = Path(temporary) / "dataset"
        for split, samples in data.samples.items():
            images, labels = stage / split / "images", stage / split / "labels"
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for index, sample in enumerate(samples):
                stem = f"{index:05d}_{sample.image.stem}"
                shutil.copyfile(
                    sample.image, images / f"{stem}{sample.image.suffix.lower()}"
                )
                shutil.copyfile(sample.label, labels / f"{stem}.txt")
                if split != "train":
                    continue
                with Image.open(sample.image) as image:
                    for variant, zoom in enumerate(zooms, 1):
                        crop = make_crop(
                            *image.size,
                            zoom,
                            rng.uniform(-0.15, 0.15),
                            rng.uniform(-0.15, 0.15),
                        )
                        objects, ambiguous = crop_labels(
                            sample.objects, image.size, crop
                        )
                        if ambiguous or not any(
                            any(p[2] for p in obj.points) for obj in objects
                        ):
                            continue
                        crop_stem = f"zoom{variant}_{stem}"
                        image.crop(crop).convert("RGB").save(
                            images / f"{crop_stem}.png"
                        )
                        (labels / f"{crop_stem}.txt").write_text(
                            "\n".join(obj.as_yolo() for obj in objects) + "\n",
                            encoding="utf-8",
                        )
                        count += 1
        if count == 0:
            raise ValueError(
                "Kullanılabilir yakın plan oluşmadı. Daha küçük ölçekler deneyin."
            )
        config = {split: f"{split}/images" for split in SPLITS}
        (stage / "data.yaml").write_text(
            yaml.safe_dump({**config, "kpt_shape": [7, 3], "names": data.names}),
            encoding="utf-8",
        )
        stage.rename(target)
    return count

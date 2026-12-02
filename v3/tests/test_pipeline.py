"""Exercise export compatibility, split safety, crops, and point scoring."""

import csv
import shutil
import sys
from pathlib import Path

import pytest
from PIL import Image

import run
from dataset import (
    Vertebra,
    crop_labels,
    load_dataset,
    make_crop,
    prepare_auto_split,
    prepare_zoom_dataset,
    read_labels,
)
from evaluation import (
    Detection,
    LevelMetrics,
    PointMetrics,
    format_scores,
    iou,
    overall_metrics,
    score,
)

POINTS = ((0.5, 0.5, 2),) * 6 + ((0.65, 0.5, 0),)
NAMES = {0: "L3", 1: "L4", 2: "L5"}


@pytest.fixture
def export(tmp_path: Path) -> Path:
    """Create a small independent export without medical images."""
    root = tmp_path / "export"
    for index, split in enumerate(("train", "valid", "test")):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir()
        Image.new("RGB", (100, 100), (50 + index, 50, 50)).save(
            root / split / "images" / f"{split}.png"
        )
        objects = [Vertebra(level, (0.3, 0.3, 0.7, 0.7), POINTS) for level in NAMES]
        (root / split / "labels" / f"{split}.txt").write_text(
            "\n".join(obj.as_yolo() for obj in objects), encoding="utf-8"
        )
    config = root / "data.yaml"
    config.write_text(
        "train: ../train/images\nval: ../valid/images\ntest: ../test/images\n"
        "kpt_shape: [7, 3]\nnames: [L3, L4, L5]\n",
        encoding="utf-8",
    )
    return config


def test_roboflow_export_and_runtime_yaml(export: Path, tmp_path: Path) -> None:
    data = load_dataset(export)
    assert data.folders["val"] == export.parent / "valid" / "images"
    runtime = tmp_path / "data.yaml"
    data.write_config(runtime)
    assert load_dataset(runtime) == data


def test_cross_split_duplicate_is_rejected(export: Path) -> None:
    shutil.copyfile(
        export.parent / "train/images/train.png",
        export.parent / "valid/images/valid.png",
    )
    with pytest.raises(ValueError, match="farklı bölümlerde"):
        load_dataset(export)


def test_patient_overlap_is_rejected(export: Path, tmp_path: Path) -> None:
    manifest = tmp_path / "groups.csv"
    manifest.write_text(
        "image,patient_id\ntrain.png,1\nvalid.png,1\ntest.png,2\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Aynı hasta"):
        load_dataset(export, manifest)


def test_missing_label_is_rejected(export: Path) -> None:
    (export.parent / "train/labels/train.txt").unlink()
    with pytest.raises(ValueError, match="Etiket dosyası eksik"):
        load_dataset(export)


@pytest.mark.parametrize("token", ["nan", "3", "bad"])
def test_invalid_visibility_is_rejected(tmp_path: Path, token: str) -> None:
    path = tmp_path / "invalid.txt"
    row = Vertebra(0, (0.3, 0.3, 0.7, 0.7), POINTS).as_yolo().split()
    row[-1] = token
    path.write_text(" ".join(row), encoding="utf-8")
    with pytest.raises(ValueError):
        read_labels(path, NAMES)


def test_crop_shifts_points_and_marks_points_outside() -> None:
    original = Vertebra(0, (0.3, 0.3, 0.7, 0.7), ((0.8, 0.5, 2), *POINTS[1:]))
    cropped, excluded = crop_labels((original,), (100, 100), make_crop(100, 100, 2))
    assert excluded == 0
    assert cropped[0].box == pytest.approx((0.1, 0.1, 0.9, 0.9))
    assert cropped[0].points[0] == (0, 0, 0)
    assert cropped[0].points[1] == (0.5, 0.5, 2)
    cropped, excluded = crop_labels((original,), (100, 100), (10, 10, 50, 50))
    assert not cropped and excluded == 1


def test_zoom_only_changes_training(export: Path, tmp_path: Path) -> None:
    original = load_dataset(export)
    target = tmp_path / "new_export"
    assert prepare_zoom_dataset(original, target, [1.25, 1.5], 42) == 2
    result = load_dataset(target / "data.yaml")
    assert [len(result.samples[x]) for x in ("train", "val", "test")] == [3, 1, 1]
    assert (
        result.samples["test"][0].image.read_bytes()
        == original.samples["test"][0].image.read_bytes()
    )
    with pytest.raises(ValueError, match="yeni ve ayrı"):
        prepare_zoom_dataset(original, target, [1.25], 42)


def test_auto_split_accepts_unsplit_export_and_groups_patients(
    export: Path, tmp_path: Path
) -> None:
    source = export.parent / "unsplit"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    label = export.parent / "train/labels/train.txt"
    for index in range(8):
        Image.new("RGB", (20, 20), (index, 50, 50)).save(
            source / "images" / f"case{index}.png"
        )
        shutil.copyfile(label, source / "labels" / f"case{index}.txt")
    shutil.copyfile(source / "images/case0.png", source / "images/copied.png")
    shutil.copyfile(label, source / "labels/copied.txt")
    config = source / "data.yaml"
    config.write_text("kpt_shape: [7, 3]\nnames: [L3, L4, L5]\n", encoding="utf-8")
    patient_manifest = tmp_path / "patients.csv"
    patient_manifest.write_text(
        "image,patient_id\n"
        + "\n".join(f"case{i}.png,p{i // 2}" for i in range(8))
        + "\ncopied.png,p0\n",
        encoding="utf-8",
    )
    split, duplicates = prepare_auto_split(
        config, tmp_path / "first", 42, patient_manifest
    )
    manifest = split.with_name("split_manifest.csv")
    data = load_dataset(split, manifest)
    assert duplicates == 1
    assert sum(map(len, data.samples.values())) == 8
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    assert len({(row["patient_id"], row["split"]) for row in rows}) == 4
    again, _ = prepare_auto_split(config, tmp_path / "second", 42, patient_manifest)
    assert again.with_name("split_manifest.csv").read_bytes() == manifest.read_bytes()
    assert len(list((source / "images").glob("*.png"))) == 9


def test_auto_split_rejects_conflicting_exact_duplicate(
    export: Path, tmp_path: Path
) -> None:
    shutil.copyfile(
        export.parent / "train/images/train.png",
        export.parent / "valid/images/valid.png",
    )
    (export.parent / "valid/labels/valid.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Kopya görüntünün etiketi"):
        prepare_auto_split(export, tmp_path / "split", 42)


def test_pck_counts_wrong_level_as_miss_and_omits_unlabeled_points() -> None:
    truth = (Vertebra(0, (0.3, 0.3, 0.7, 0.7), POINTS),)
    correct = Detection(0, (30, 30, 70, 70), ((51, 50, 0.9),) * 7)
    wrong = Detection(1, correct.box, correct.points)
    assert iou(correct.box, wrong.box) == 1
    assert iou(correct.box, (0, 0, 10, 10)) == 0
    totals = {0: LevelMetrics()}
    score(totals, truth, [correct], (100, 100), 0.5)
    score(totals, truth, [wrong], (100, 100), 0.5)
    assert totals[0].result()["recall_at_iou_50"] == 0.5
    assert totals[0].points[0].result()["pck_05"] == 0.5
    assert totals[0].points[0].result()["mean_error_px_matched"] == 1.0
    assert totals[0].points[6].result()["denominator"] == 0


def test_summary_uses_counts_and_displays_points_before_vertebrae() -> None:
    l3 = LevelMetrics(objects=2, matched=2)
    l3.points[0] = PointMetrics(total=2, within_5=2, within_10=2, errors=[0.0, 0.5])
    l4 = LevelMetrics(objects=8, matched=2)
    l4.points[0] = PointMetrics(total=8, within_5=1, within_10=2, errors=[0.0, 5.0])
    l5 = LevelMetrics()
    levels = {"L3": l3, "L4": l4, "L5": l5}
    overall = overall_metrics(list(levels.values()))
    result = format_scores(levels, overall, [f"P{i}" for i in range(1, 8)])
    assert overall.points[0].result()["pck_05"] == pytest.approx(0.3)
    assert overall.result()["recall_at_iou_50"] == pytest.approx(0.4)
    assert "%30.0 (3/10)" in result
    assert "%40.0 (4/10)" in result
    assert "Veri yok (0)" in result
    assert result.index("P7") < result.index("2. Omurun")


def test_cpu_training_and_inference(
    export: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise one real CPU epoch and a scored preview without downloading weights."""
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "settings"))
    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    import torch

    torch.set_num_threads(2)

    def invoke(*arguments: str) -> None:
        monkeypatch.setattr(sys, "argv", ["run.py", *arguments])
        assert run.main() == 0

    invoke("check", "--data", str(export))
    invoke(
        "train",
        "--data",
        str(export),
        "--auto-split",
        "--weights",
        "yolo11n-pose.yaml",
        "--epochs",
        "1",
        "--batch",
        "1",
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--name",
        "synthetic",
    )
    run_dir = tmp_path / "runs/synthetic"
    split_config = run_dir / "split/data.yaml"
    assert split_config.is_file()
    weights = run_dir / "weights/best.pt"
    assert weights.is_file()
    assert '"split": "val"' in (run_dir / "sonuc_val.json").read_text(encoding="utf-8")
    summary = (run_dir / "sonuc_val.txt").read_text(encoding="utf-8")
    assert summary.index("P7") < summary.index("2. Omurun")
    report = tmp_path / "eval.json"
    invoke(
        "evaluate",
        "--data",
        str(split_config),
        "--weights",
        str(weights),
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--split",
        "test",
        "--point-names",
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
        "--zoom",
        "1",
        "1.5",
        "--out",
        str(report),
    )
    report_json = report.read_text(encoding="utf-8")
    assert '"zoom_1.5"' in report_json
    assert '"split": "test"' in report_json
    report_text = report.with_suffix(".txt").read_text(encoding="utf-8")
    assert "Yakın plan (1.5x)" in report_text
    assert "\nG " in report_text
    overlay = tmp_path / "preview.png"
    invoke(
        "preview",
        "--weights",
        str(weights),
        "--image",
        str(export.parent / "test/images/test.png"),
        "--imgsz",
        "64",
        "--device",
        "cpu",
        "--conf",
        "0.0001",
        "--point-conf",
        "0",
        "--out",
        str(overlay),
    )
    assert overlay.is_file()

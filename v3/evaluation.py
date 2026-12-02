"""Class-aware box matching and end-to-end landmark measurements."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot

from dataset import Box, Vertebra


@dataclass(frozen=True)
class Detection:
    """One predicted box and seven pixel coordinates with confidence."""

    level: int
    box: Box
    points: tuple[tuple[float, float, float], ...]


def iou(first: Box, second: Box) -> float:
    """Compute intersection over union for two xyxy boxes."""
    a, b, c, d = first
    x, y, u, v = second
    intersection = max(0.0, min(c, u) - max(a, x)) * max(0.0, min(d, v) - max(b, y))
    union = (c - a) * (d - b) + (u - x) * (v - y) - intersection
    return intersection / union if union > 0 else 0.0


def match(
    truth: tuple[Vertebra, ...], predictions: list[Detection], size: tuple[int, int]
) -> dict[int, Detection]:
    """Greedily match same-class boxes one to one by descending IoU."""
    width, height = size
    candidates = []
    for index, obj in enumerate(truth):
        x1, y1, x2, y2 = obj.box
        box = x1 * width, y1 * height, x2 * width, y2 * height
        for predicted_index, detection in enumerate(predictions):
            if detection.level == obj.level:
                overlap = iou(box, detection.box)
                if overlap >= 0.5:
                    candidates.append((overlap, index, predicted_index))
    matched: dict[int, Detection] = {}
    used: set[int] = set()
    for _, index, predicted_index in sorted(candidates, reverse=True):
        if index not in matched and predicted_index not in used:
            matched[index] = predictions[predicted_index]
            used.add(predicted_index)
    return matched


@dataclass
class PointMetrics:
    """Counts include missed detections and missing confident points."""

    total: int = 0
    within_5: int = 0
    within_10: int = 0
    errors: list[float] = field(default_factory=list)

    def result(self) -> dict[str, int | float | None]:
        """Return fractions and a pixel mean for matched, confident points."""
        return {
            "denominator": self.total,
            "correct_within_05": self.within_5,
            "correct_within_10": self.within_10,
            "pck_05": self.within_5 / self.total if self.total else None,
            "pck_10": self.within_10 / self.total if self.total else None,
            "matched_confident_points": len(self.errors),
            "mean_error_px_matched": (
                sum(self.errors) / len(self.errors) if self.errors else None
            ),
        }


@dataclass
class LevelMetrics:
    """One vertebral level's recall and scores for its seven point indices."""

    objects: int = 0
    matched: int = 0
    points: list[PointMetrics] = field(
        default_factory=lambda: [PointMetrics() for _ in range(7)]
    )

    def result(self) -> dict[str, object]:
        """Return JSON-compatible metrics for this level."""
        return {
            "objects": self.objects,
            "matched": self.matched,
            "recall_at_iou_50": self.matched / self.objects if self.objects else None,
            "points_in_export_order": [point.result() for point in self.points],
        }


def overall_metrics(levels: list[LevelMetrics]) -> LevelMetrics:
    """Pool counts across levels and keep each keypoint index separate."""
    return LevelMetrics(
        objects=sum(level.objects for level in levels),
        matched=sum(level.matched for level in levels),
        points=[
            PointMetrics(
                total=sum(point.total for point in group),
                within_5=sum(point.within_5 for point in group),
                within_10=sum(point.within_10 for point in group),
                errors=[error for point in group for error in point.errors],
            )
            for group in zip(*(level.points for level in levels), strict=True)
        ],
    )


def _rate(correct: int, count: int) -> str:
    if not count:
        return "Veri yok (0)"
    return f"%{100 * correct / count:.1f} ({correct}/{count})"


def format_scores(
    levels: dict[str, LevelMetrics], overall: LevelMetrics, point_names: list[str]
) -> str:
    """Format the seven point percentages first and vertebra recall second."""
    columns = {**levels, "Genel": overall}
    rows = [["Nokta", *columns]]
    for index, name in enumerate(point_names):
        rows.append(
            [
                name,
                *(
                    _rate(item.points[index].within_5, item.points[index].total)
                    for item in columns.values()
                ),
            ]
        )
    rows.append(
        [
            "7 nokta toplamı",
            *(
                _rate(
                    sum(p.within_5 for p in item.points),
                    sum(p.total for p in item.points),
                )
                for item in columns.values()
            ),
        ]
    )
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lines = [
        "1. Yedi noktanın doğruluğu (%5 kutu genişliği, yalnızca görünür referanslar)"
    ]
    lines.extend(
        "  ".join(
            value.ljust(width) for value, width in zip(row, widths, strict=True)
        ).rstrip()
        for row in rows
    )
    lines.extend(
        ["", "2. Omurun doğru bulunma oranı (doğru seviye ve kutu IoU ≥ 0.50)"]
    )
    lines.extend(
        f"{name:5} {_rate(item.matched, item.objects)}"
        for name, item in columns.items()
    )
    return "\n".join(lines)


def score(
    totals: dict[int, LevelMetrics],
    truth: tuple[Vertebra, ...],
    predictions: list[Detection],
    size: tuple[int, int],
    point_conf: float,
) -> None:
    """Accumulate recall and PCK on visible reference points, including misses."""
    width, height = size
    matched = match(truth, predictions, size)
    for index, obj in enumerate(truth):
        level = totals[obj.level]
        level.objects += 1
        detection = matched.get(index)
        level.matched += int(detection is not None)
        box_width = (obj.box[2] - obj.box[0]) * width
        for point_index, (x, y, visibility) in enumerate(obj.points):
            if visibility != 2:
                continue
            point = level.points[point_index]
            point.total += 1
            if detection is None:
                continue
            px, py, confidence = detection.points[point_index]
            if confidence < point_conf:
                continue
            error = hypot(px - x * width, py - y * height)
            point.errors.append(error)
            point.within_5 += int(error <= 0.05 * box_width)
            point.within_10 += int(error <= 0.10 * box_width)

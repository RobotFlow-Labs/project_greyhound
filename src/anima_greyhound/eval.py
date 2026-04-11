"""Benchmark runner for YOLO26 baseline vs YOLO26 + ZoomDet.

The numerical targets are defined in ASSETS.md (from paper Tables 1-3):

  - SeaDroneSee Faster R-CNN + ZoomDet:  43.3 AP  → our bar: >= 41 AP
  - SeaDroneSee YOLOv8 + ZoomDet:        46.2 AP  → YOLO26 baseline + 2 AP
  - VisDrone / UAVDT Faster R-CNN delta: ~+2 AP   → confirm on YOLO26

We do not ship a full COCO-style AP engine here. Instead we compute a
practical IoU-gated precision/recall at a single threshold that the paper
also uses for its box-transformation error analysis (Section 3.5). When
proper AP is needed we defer to Ultralytics' validator via the training
script.

The evaluator is fully dataset-agnostic: it consumes anything implementing
``BaseUAVDataset``.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch

from .datasets import BaseUAVDataset, build_dataset
from .geometry import boxes_iou_xyxy


@dataclass(slots=True)
class EvalMetrics:
    dataset: str
    samples: int
    matched: int
    predicted: int
    ground_truth: int
    precision: float
    recall: float
    mean_iou: float
    latency_ms: float

    def as_row(self) -> str:
        return (
            f"{self.dataset:<15} "
            f"P={self.precision:.3f} R={self.recall:.3f} "
            f"IoU={self.mean_iou:.3f} "
            f"GT={self.ground_truth} PRED={self.predicted} "
            f"lat={self.latency_ms:.1f}ms"
        )


@dataclass(slots=True)
class EvalReport:
    config: str
    detector: str
    dataset: str
    iou_threshold: float
    baseline: EvalMetrics | None = None
    zoomed: EvalMetrics | None = None
    notes: list[str] = field(default_factory=list)

    def delta_precision(self) -> float | None:
        if self.baseline is None or self.zoomed is None:
            return None
        return self.zoomed.precision - self.baseline.precision

    def delta_recall(self) -> float | None:
        if self.baseline is None or self.zoomed is None:
            return None
        return self.zoomed.recall - self.baseline.recall

    def to_dict(self) -> dict:
        payload = {
            "config": self.config,
            "detector": self.detector,
            "dataset": self.dataset,
            "iou_threshold": self.iou_threshold,
            "baseline": asdict(self.baseline) if self.baseline else None,
            "zoomed": asdict(self.zoomed) if self.zoomed else None,
            "delta_precision": self.delta_precision(),
            "delta_recall": self.delta_recall(),
            "notes": self.notes,
        }
        return payload


Predictor = Callable[[np.ndarray], np.ndarray]  # image -> (N, 4) xyxy


def _match_predictions(
    pred_boxes: np.ndarray, gt_boxes: np.ndarray, iou_threshold: float
) -> tuple[int, float]:
    """Greedy one-to-one matching between predictions and ground truth."""

    if pred_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return 0, 0.0

    pred_t = torch.from_numpy(pred_boxes).float()
    gt_t = torch.from_numpy(gt_boxes).float()
    iou = boxes_iou_xyxy(pred_t, gt_t)

    matched = 0
    iou_sum = 0.0
    available_gt = set(range(gt_t.shape[0]))
    # Sort predictions by their best IoU so the best candidate matches first.
    best_iou, best_gt = iou.max(dim=1)
    order = torch.argsort(best_iou, descending=True).tolist()
    for pred_idx in order:
        candidate = int(best_gt[pred_idx])
        if candidate not in available_gt:
            # fall back to the next best gt not yet taken
            ranked = torch.argsort(iou[pred_idx], descending=True).tolist()
            candidate = next((g for g in ranked if g in available_gt), -1)
            if candidate == -1:
                continue
        score = float(iou[pred_idx, candidate])
        if score < iou_threshold:
            continue
        matched += 1
        iou_sum += score
        available_gt.discard(candidate)

    return matched, iou_sum / max(matched, 1)


def evaluate(
    dataset: BaseUAVDataset,
    predictor: Predictor,
    image_loader: Callable[[Path], np.ndarray],
    *,
    iou_threshold: float = 0.5,
    max_samples: int | None = None,
    label: str = "baseline",
) -> EvalMetrics:
    samples = 0
    predicted = 0
    ground_truth = 0
    matched = 0
    iou_running = 0.0
    start = time.perf_counter()

    for sample in dataset:
        if max_samples is not None and samples >= max_samples:
            break
        image = image_loader(sample.image_path)
        pred_boxes = predictor(image)
        if pred_boxes is None:
            pred_boxes = np.zeros((0, 4), dtype=np.float32)

        samples += 1
        predicted += int(pred_boxes.shape[0])
        ground_truth += int(sample.boxes_xyxy.shape[0])
        m, mean_iou = _match_predictions(pred_boxes, sample.boxes_xyxy, iou_threshold)
        matched += m
        iou_running += mean_iou * m

    elapsed = (time.perf_counter() - start) * 1000.0
    latency_ms = elapsed / max(samples, 1)
    precision = matched / max(predicted, 1)
    recall = matched / max(ground_truth, 1)
    mean_iou = iou_running / max(matched, 1)

    return EvalMetrics(
        dataset=f"{dataset.name}:{label}",
        samples=samples,
        matched=matched,
        predicted=predicted,
        ground_truth=ground_truth,
        precision=precision,
        recall=recall,
        mean_iou=mean_iou,
        latency_ms=latency_ms,
    )


def run_full_report(
    dataset_name: str,
    dataset_root: str | Path,
    baseline_predictor: Predictor,
    zoomed_predictor: Predictor,
    image_loader: Callable[[Path], np.ndarray],
    *,
    iou_threshold: float = 0.5,
    detector: str = "yolo26m",
    max_samples: int | None = None,
) -> EvalReport:
    dataset = build_dataset(dataset_name, dataset_root)
    report = EvalReport(
        config=f"{dataset_name}-{detector}",
        detector=detector,
        dataset=dataset_name,
        iou_threshold=iou_threshold,
    )
    if len(dataset) == 0:
        report.notes.append("Dataset empty or not provisioned")
        return report

    report.baseline = evaluate(
        dataset,
        baseline_predictor,
        image_loader,
        iou_threshold=iou_threshold,
        max_samples=max_samples,
        label="baseline",
    )
    report.zoomed = evaluate(
        dataset,
        zoomed_predictor,
        image_loader,
        iou_threshold=iou_threshold,
        max_samples=max_samples,
        label="zoomed",
    )
    return report


def save_report(report: EvalReport, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report.to_dict(), indent=2))


def format_reports(reports: Iterable[EvalReport]) -> str:
    lines = ["dataset          metric   P      R      IoU    count"]
    for report in reports:
        for metrics in (report.baseline, report.zoomed):
            if metrics is None:
                continue
            lines.append(metrics.as_row())
    return "\n".join(lines)

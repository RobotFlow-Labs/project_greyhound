"""Dataset adapters for the paper's UAV benchmarks.

All adapters produce a uniform output: a list of ``DatasetSample`` records
with an image path, bounding boxes in xyxy pixel coordinates, and class ids.
This keeps the evaluator simple: one loop over records regardless of format.

Only format-level parsing lives here. We do NOT download or convert data;
that is handled by ``scripts/download_data.sh`` and belongs to the data
provisioning step gated in NEXT_STEPS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(slots=True)
class DatasetSample:
    image_path: Path
    boxes_xyxy: np.ndarray  # shape (N, 4) float32
    class_ids: np.ndarray  # shape (N,) int64
    extras: dict = field(default_factory=dict)


class BaseUAVDataset:
    """Common iteration / length contract for all adapters."""

    name: str = "base"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def __iter__(self) -> Iterator[DatasetSample]:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError


class VisDroneDataset(BaseUAVDataset):
    """VisDrone annotations use one .txt per image with comma-separated rows.

    Row format: ``x, y, w, h, score, class, trunc, occl``. Rows with
    ``score == 0`` are ignored regions and are filtered out.
    """

    name = "visdrone"

    def __init__(self, root: str | Path, split: str = "val") -> None:
        super().__init__(root)
        self.split = split
        self.image_dir = self.root / f"VisDrone2019-DET-{split}" / "images"
        self.ann_dir = self.root / f"VisDrone2019-DET-{split}" / "annotations"

    def __len__(self) -> int:
        if not self.image_dir.exists():
            return 0
        return len(list(self.image_dir.glob("*.jpg")))

    def __iter__(self) -> Iterator[DatasetSample]:
        if not self.image_dir.exists():
            return
        for image_path in sorted(self.image_dir.glob("*.jpg")):
            ann_path = self.ann_dir / f"{image_path.stem}.txt"
            if not ann_path.exists():
                continue
            boxes: list[list[float]] = []
            classes: list[int] = []
            for line in ann_path.read_text().splitlines():
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if len(parts) < 6:
                    continue
                x, y, w, h, score, cls, *_ = parts
                if int(score) == 0:
                    continue
                xf, yf, wf, hf = map(float, (x, y, w, h))
                boxes.append([xf, yf, xf + wf, yf + hf])
                classes.append(int(cls))
            yield DatasetSample(
                image_path=image_path,
                boxes_xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                class_ids=np.asarray(classes, dtype=np.int64),
            )


class UAVDTDataset(BaseUAVDataset):
    """UAVDT Benchmark-M folder layout with per-sequence GT txt files."""

    name = "uavdt"

    def __init__(self, root: str | Path) -> None:
        super().__init__(root)
        self.image_root = self.root / "UAV-benchmark-M"
        self.gt_root = self.root / "UAV-benchmark-MOTD_v1.0" / "GT"

    def __len__(self) -> int:
        if not self.image_root.exists():
            return 0
        return sum(len(list(seq.glob("*.jpg"))) for seq in self.image_root.iterdir())

    def __iter__(self) -> Iterator[DatasetSample]:
        if not self.image_root.exists() or not self.gt_root.exists():
            return
        for seq_dir in sorted(self.image_root.iterdir()):
            gt_path = self.gt_root / f"{seq_dir.name}_gt_whole.txt"
            if not gt_path.exists():
                continue
            per_frame: dict[int, list[list[float]]] = {}
            per_frame_cls: dict[int, list[int]] = {}
            for line in gt_path.read_text().splitlines():
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if len(parts) < 9:
                    continue
                frame, _track, x, y, w, h, _ignore, cls, _ = parts[:9]
                frame_i = int(frame)
                xf, yf, wf, hf = map(float, (x, y, w, h))
                per_frame.setdefault(frame_i, []).append([xf, yf, xf + wf, yf + hf])
                per_frame_cls.setdefault(frame_i, []).append(int(cls))

            for frame_idx in sorted(per_frame):
                image_path = seq_dir / f"img{frame_idx:06d}.jpg"
                if not image_path.exists():
                    continue
                yield DatasetSample(
                    image_path=image_path,
                    boxes_xyxy=np.asarray(per_frame[frame_idx], dtype=np.float32),
                    class_ids=np.asarray(per_frame_cls[frame_idx], dtype=np.int64),
                    extras={"sequence": seq_dir.name, "frame": frame_idx},
                )


class SeaDronesSeeDataset(BaseUAVDataset):
    """SeaDronesSee ships a COCO-style annotation file.

    We keep the parser dependency-free by reading JSON ourselves rather than
    pulling in pycocotools which conflicts with the ultralytics wheel we use.
    """

    name = "seadronessee"

    def __init__(self, root: str | Path, split: str = "val") -> None:
        super().__init__(root)
        self.split = split
        self.image_dir = self.root / "images" / split
        self.annotation_file = self.root / "annotations" / f"instances_{split}.json"

    def __len__(self) -> int:
        if not self.annotation_file.exists():
            return 0
        import json

        data = json.loads(self.annotation_file.read_text())
        return len(data.get("images", []))

    def __iter__(self) -> Iterator[DatasetSample]:
        if not self.annotation_file.exists():
            return
        import json

        data = json.loads(self.annotation_file.read_text())
        images = {img["id"]: img for img in data.get("images", [])}
        ann_by_image: dict[int, list] = {}
        for ann in data.get("annotations", []):
            ann_by_image.setdefault(ann["image_id"], []).append(ann)

        for image_id, meta in images.items():
            image_path = self.image_dir / meta["file_name"]
            if not image_path.exists():
                continue
            boxes = []
            classes = []
            for ann in ann_by_image.get(image_id, []):
                x, y, w, h = ann["bbox"]
                boxes.append([x, y, x + w, y + h])
                classes.append(ann["category_id"])
            yield DatasetSample(
                image_path=image_path,
                boxes_xyxy=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                class_ids=np.asarray(classes, dtype=np.int64),
            )


DATASET_REGISTRY: dict[str, type[BaseUAVDataset]] = {
    VisDroneDataset.name: VisDroneDataset,
    UAVDTDataset.name: UAVDTDataset,
    SeaDronesSeeDataset.name: SeaDronesSeeDataset,
}


def build_dataset(name: str, root: str | Path, **kwargs) -> BaseUAVDataset:
    if name not in DATASET_REGISTRY:
        raise KeyError(f"Unknown dataset {name}; known: {sorted(DATASET_REGISTRY)}")
    return DATASET_REGISTRY[name](root, **kwargs)

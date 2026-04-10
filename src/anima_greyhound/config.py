"""Project configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


Backend = Literal["auto", "mlx", "cuda", "cpu"]


class ProjectSection(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str
    stage: str = "phase1-scaffold"


class PaperSection(BaseModel):
    title: str
    arxiv_id: str
    github: str
    yolo_repo: str | None = None


class ComputeSection(BaseModel):
    backend: Backend = "auto"
    batch_size_mlx: int = 4
    batch_size_cuda: int = 16
    batch_size_cpu: int = 1


class Yolo26Section(BaseModel):
    model: str = "yolo26m.pt"
    finetuned: str = "yolo26m-uav.pt"
    imgsz: int = 640
    conf: float = 0.25
    iou: float = 0.50
    task: str = "detect"

    @field_validator("model", "finetuned")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        if not value.startswith("yolo26"):
            raise ValueError("YOLO backbone must be from the yolo26 family")
        return value


class TrainingSection(BaseModel):
    epochs: int = 24
    lr: float = 0.01
    optimizer: str = "sgd"
    momentum: float = 0.9
    weight_decay: float = 0.0001
    workers: int = 4


class ZoomSection(BaseModel):
    offset_backbone: str = "resnet18"
    offset_resolution_divisor: int = Field(default=8, ge=1)
    loss_alpha: float = 10.0
    loss_beta: float = 3.0
    loss_epsilon: float = 2.0
    reuse_detector_backbone: bool = False


class PathsSection(BaseModel):
    dataset_volume: str
    paper_pdf: str
    reference_repo: str


class GreyhoundConfig(BaseModel):
    project: ProjectSection
    paper: PaperSection
    compute: ComputeSection
    yolo26: Yolo26Section
    training: TrainingSection
    zoom: ZoomSection
    paths: PathsSection


def load_config(path: str | Path) -> GreyhoundConfig:
    with Path(path).open("rb") as handle:
        data = tomllib.load(handle)
    return GreyhoundConfig.model_validate(data)

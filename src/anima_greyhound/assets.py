"""Asset and dataset discovery helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DATASET_ALIASES = {
    "mega_uav": ("Mega-UAV-1.8M", "mega_uav", "uav"),
    "visdrone": ("VisDrone",),
    "uavdt": ("UAVDT",),
    "seadronesee": ("SeaDroneSee", "SeaDronesSee", "seadronesee"),
    "dronevehicle": ("DroneVehicle",),
}


@dataclass(slots=True)
class AssetStatus:
    name: str
    found: bool
    path: str | None


def _find_first(base_dir: Path, names: tuple[str, ...]) -> str | None:
    for name in names:
        matches = list(base_dir.glob(f"**/*{name}*"))
        if matches:
            return str(matches[0])
    return None


def audit_assets(dataset_volume: str) -> list[AssetStatus]:
    base_dir = Path(dataset_volume)
    results: list[AssetStatus] = []
    for key, aliases in DATASET_ALIASES.items():
        match = _find_first(base_dir, aliases) if base_dir.exists() else None
        results.append(AssetStatus(name=key, found=match is not None, path=match))
    return results

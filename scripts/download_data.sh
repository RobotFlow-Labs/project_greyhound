#!/bin/bash
set -euo pipefail

SHARED="/Volumes/AIFlowDev/RobotFlowLabs/datasets"
DATASETS=("VisDrone" "UAVDT" "SeaDronesSee" "DroneVehicle" "Mega-UAV-1.8M")

if [ ! -d "${SHARED}" ]; then
    echo "ERROR: shared dataset volume is not mounted: ${SHARED}"
    exit 1
fi

echo "GREYHOUND dataset audit"
echo "Shared volume: ${SHARED}"
echo

for dataset in "${DATASETS[@]}"; do
    match="$(find "${SHARED}" -maxdepth 3 -iname "*${dataset}*" -print -quit 2>/dev/null || true)"
    if [ -n "${match}" ]; then
        echo "[FOUND] ${dataset}: ${match}"
    else
        echo "[MISSING] ${dataset}"
    fi
done

echo
echo "Download gate remains CLOSED."
echo "This script currently audits availability only and does not pull external data."

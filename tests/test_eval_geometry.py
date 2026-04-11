import numpy as np

from anima_greyhound.datasets import DATASET_REGISTRY, build_dataset
from anima_greyhound.eval import _match_predictions


def test_perfect_match_returns_all_gt():
    preds = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
    gts = preds.copy()
    matched, mean_iou = _match_predictions(preds, gts, iou_threshold=0.5)
    assert matched == 2
    assert mean_iou > 0.99


def test_disjoint_predictions_never_match():
    preds = np.array([[0, 0, 10, 10]], dtype=np.float32)
    gts = np.array([[50, 50, 60, 60]], dtype=np.float32)
    matched, _ = _match_predictions(preds, gts, iou_threshold=0.5)
    assert matched == 0


def test_one_to_one_matching_prevents_double_count():
    preds = np.array(
        [[0, 0, 10, 10], [0, 0, 10, 10], [100, 100, 120, 120]],
        dtype=np.float32,
    )
    gts = np.array([[0, 0, 10, 10], [100, 100, 120, 120]], dtype=np.float32)
    matched, _ = _match_predictions(preds, gts, iou_threshold=0.5)
    assert matched == 2


def test_dataset_registry_exposes_expected_names():
    assert set(DATASET_REGISTRY) == {"visdrone", "uavdt", "seadronessee"}


def test_unknown_dataset_raises():
    try:
        build_dataset("imagenet", "/tmp")
    except KeyError:
        return
    raise AssertionError("build_dataset must reject unknown names")


def test_empty_dataset_root_returns_empty_iterator(tmp_path):
    dataset = build_dataset("visdrone", tmp_path)
    assert len(dataset) == 0
    assert list(dataset) == []

from core.models import BBox
from evaluation.detection_eval import ImageResult
from evaluation.detection_threshold_sweep import choose, point
from vision.detection.yolo_onnx import Detection

NAMES = ("open", "short")


def _rows():
    box = BBox(10, 10, 20, 20)
    hit = Detection(0, "open", 0.9, box)
    weak = Detection(0, "open", 0.3, box)
    return [
        ImageResult("a", [(0, box)], [hit]),
        ImageResult("b", [(0, box)], [weak]),
    ]


def test_point_counts_escapes_and_false_rejects_at_threshold():
    neg_max = [0.2, 0.5, 0.95]
    low = point(_rows(), neg_max, NAMES, 0.25)
    assert (low["escaped_images"], low["false_rejects"]) == (0, 2)
    high = point(_rows(), neg_max, NAMES, 0.6)
    assert (high["escaped_images"], high["false_rejects"]) == (1, 1)
    assert high["escape_rate"] == 0.5


def test_choose_respects_escape_limit_and_prefers_lower_conf_on_ties():
    sweep = [
        {"conf": 0.25, "escape_rate": 0.0, "false_reject_rate": 0.4},
        {"conf": 0.5, "escape_rate": 0.0, "false_reject_rate": 0.1},
        {"conf": 0.6, "escape_rate": 0.0, "false_reject_rate": 0.1},
        {"conf": 0.9, "escape_rate": 0.2, "false_reject_rate": 0.0},
    ]
    chosen = choose(sweep, 0.01)
    assert chosen is not None and chosen["conf"] == 0.5
    assert choose([{"conf": 0.9, "escape_rate": 0.2, "false_reject_rate": 0.0}], 0.01) is None

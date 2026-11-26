"""Draw inspection findings onto an image (used for saved result images and the GUI)."""

from __future__ import annotations

import cv2
import numpy as np

from core.models import DefectSource, InspectionResult, Verdict

VERDICT_BGR = {Verdict.PASS: (60, 170, 40), Verdict.FAIL: (40, 40, 220), Verdict.REVIEW: (0, 165, 255)}
SOURCE_BGR = {
    DefectSource.GOLDEN: (255, 160, 0),
    DefectSource.DETECTOR: (40, 40, 230),
    DefectSource.ANOMALY: (200, 0, 200),
    DefectSource.OCR: (200, 200, 0),
    DefectSource.SYSTEM: (0, 0, 255),
}


def heatmap_overlay(image: np.ndarray, anomaly_map: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a 0..1 float map (any size) over a BGR image with the JET colormap."""
    m = anomaly_map
    if m.shape[:2] != image.shape[:2]:
        m = cv2.resize(m, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    m8 = np.clip(np.nan_to_num(m) * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(m8, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 1.0 - alpha, color, alpha, 0)


def annotate(image: np.ndarray, result: InspectionResult, *, heatmap: bool = False) -> np.ndarray:
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if heatmap:
        for o in result.outputs:
            if o.anomaly_map is not None:
                out = heatmap_overlay(out, o.anomaly_map)
                break
    scale = max(1.0, out.shape[1] / 900.0)
    thick = max(1, int(round(2 * scale)))
    for d in result.defects:
        if d.source is DefectSource.SYSTEM or d.bbox.area == 0:
            continue
        color = SOURCE_BGR.get(d.source, (0, 255, 255))
        x1, y1, x2, y2 = d.bbox.xyxy
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        label = f"{d.defect_type} {d.confidence:.2f}"
        cv2.putText(out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * scale, color, thick)
    banner = f"{result.verdict.value}  {result.total_ms:.0f} ms"
    cv2.rectangle(out, (0, 0), (int(230 * scale), int(30 * scale)), VERDICT_BGR[result.verdict], -1)
    cv2.putText(
        out, banner, (6, int(21 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.65 * scale, (255, 255, 255), thick
    )
    return out

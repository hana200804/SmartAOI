"""Dataset-backed product stream and deterministic camera faults."""

from __future__ import annotations

import random
import re
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.errors import CameraError, CameraTimeout, ImageInvalidError
from core.models import Frame
from industrial.camera.base import CameraInfo
from industrial.camera.file_source import FileSource, _image_paths, _read_image


@dataclass(frozen=True)
class SimItem:
    image_path: str | Path
    fov_id: str
    golden_path: str | Path | None = None
    product_code: str = "FOLDER-DEMO"
    serial_number: str | None = None
    ground_truth: dict[str, Any] = field(default_factory=dict)


class DatasetConveyorSource(FileSource):
    """Replay a shuffled product list. A fault consumes its product."""

    def __init__(
        self,
        items: list[SimItem],
        *,
        seed: int = 0,
        loop: bool = False,
        p_timeout: float = 0,
        p_corrupt: float = 0,
        p_disconnect: float = 0,
    ) -> None:
        super().__init__("dataset-conveyor")
        self._info = CameraInfo("dataset-conveyor", "sim")
        rates = (p_timeout, p_corrupt, p_disconnect)
        if not all(0 <= rate <= 1 for rate in rates) or sum(rates) > 1:
            raise ValueError("Fault probabilities must be in [0, 1] and sum to at most 1")
        self._items = items.copy()
        random.Random(seed).shuffle(self._items)
        self._rng = random.Random(seed)
        self._loop = loop
        self._p_timeout = p_timeout
        self._p_corrupt = p_corrupt
        self._p_disconnect = p_disconnect

    def _scan(self) -> list[Path]:
        return [Path(item.image_path) for item in self._items]

    def _frame(self, path: Path, position: int, frame_id: int) -> Frame:
        fault = self._rng.random()
        if fault < self._p_timeout:
            raise CameraTimeout("SIMULATED dataset camera timeout")
        if fault < self._p_timeout + self._p_corrupt:
            raise ImageInvalidError("SIMULATED corrupt dataset image")
        if fault < self._p_timeout + self._p_corrupt + self._p_disconnect:
            raise CameraError("SIMULATED dataset camera disconnect")

        item = self._items[position]
        return Frame(
            _read_image(path),
            frame_id,
            self.info.source_id,
            path=str(path),
            metadata={
                "fov_id": item.fov_id,
                "golden_path": str(item.golden_path) if item.golden_path is not None else None,
                "product_code": item.product_code,
                "serial_number": item.serial_number,
                "ground_truth": deepcopy(item.ground_truth),
                "simulated": True,
            },
        )


def items_from_folder(dir: str | Path) -> list[SimItem]:
    return [SimItem(path, path.stem, serial_number=path.stem) for path in _image_paths(Path(dir))]


def items_from_deeppcb(pcbdata_dir: str | Path, split: str = "test") -> list[SimItem]:
    """Read the official split manifest and its matching image pairs and labels."""
    directory = Path(pcbdata_dir)
    manifest = directory / f"{split}.txt"
    items = []
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        image_reference, label_reference = line.split()
        image_path = directory / image_reference
        label_path = directory / label_reference
        fov_id = image_path.stem.removesuffix("_test")
        tested = image_path.with_name(f"{fov_id}_test.jpg")
        golden = image_path.with_name(f"{fov_id}_temp.jpg")
        for path in (tested, golden):
            if not path.is_file():
                raise FileNotFoundError(path)

        boxes = []
        for number, row in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
            if not row.strip():
                continue
            try:
                x1, y1, x2, y2, defect_type = map(int, re.split(r"[,\s]+", row.strip()))
                if not (0 <= x1 < x2 and 0 <= y1 < y2 and 1 <= defect_type <= 6):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid DeepPCB annotation at {label_path}:{number}") from exc
            boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "type": defect_type})

        group = Path(image_reference).parts[0].removeprefix("group")
        items.append(
            SimItem(tested, fov_id, golden, "DEEPPCB-DEMO", f"DPCB-{group}-{fov_id}", {"boxes": boxes})
        )
    return items

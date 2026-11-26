"""Profile the CPU Golden inspector on the simulated DeepPCB demo camera stream."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter, thread_time
from types import ModuleType
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np

from app.cli import ROOT, make_line_source
from core.models import InspectionContext, InspectorOutput
from core.recipe_manager import RecipeManager
from evaluation.common_metrics import distribution
from vision.alignment import registration
from vision.golden import inspector as golden


@contextmanager
def profile_stages(clock: Callable[[], float]) -> Iterator[dict[str, list[float]]]:
    """Measure exclusive spans so that nested alignment calls are counted once."""
    timings: dict[str, list[float]] = defaultdict(list)
    nested = [0.0]

    def wrap(name: str, function: Callable[..., Any], *, top_level: bool) -> Callable[..., Any]:
        def timed(*args: Any, **kwargs: Any) -> Any:
            if top_level and len(nested) != 1:
                return function(*args, **kwargs)
            started = clock()
            nested.append(0.0)
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = (clock() - started) * 1000
                timings[name].append(elapsed - nested.pop())
                nested[-1] += elapsed

        return timed

    targets: list[tuple[str, ModuleType | type, str]] = [
        ("alignment_other", golden, "align"),
        ("feature_matching", registration, "_feature_matches"),
        ("ecc_refinement", registration, "_ecc"),
        ("lk_structure", registration, "validate_structure"),
        ("warp_quality", registration, "_checked_warp"),
        ("difference_arithmetic", cv2, "subtract"),
        ("difference_arithmetic", cv2, "absdiff"),
        ("ssim", golden, "ssim"),
        ("defect_extraction", golden.GoldenSampleInspector, "_find_defects"),
    ]
    with ExitStack() as stack:
        for stage, owner, name in targets:
            timed = wrap(stage, getattr(owner, name), top_level=owner is cv2)
            stack.enter_context(patch.object(owner, name, timed))
        yield timings


def output_digest(output: InspectorOutput) -> str:
    """Hash inspection results without their timings or implementation version."""
    alignment = output.extra.get("alignment", {})
    values = {
        "ok": output.ok,
        "error": output.error,
        "error_code": output.error_code,
        "defects": [defect.to_dict() for defect in output.defects],
        "alignment": {key: value for key, value in alignment.items() if key != "elapsed_ms"},
        "coverage": output.extra["roi_coverage"],
        "ssim": output.extra.get("ssim"),
    }
    digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode())
    if output.anomaly_map is not None:
        digest.update(output.anomaly_map.tobytes())
    return digest.hexdigest()


def measure(samples: int, warmup: int, seed: int, clock: Callable[[], float]) -> dict[str, Any]:
    recipe_name, source = make_line_source("deeppcb", seed=seed, loop=False)
    recipe = RecipeManager(ROOT / "configs/recipes").load(recipe_name)
    inspector = golden.GoldenSampleInspector.from_recipe(recipe, ROOT)
    inspector.warmup()
    rows = []
    source.open()
    try:
        with profile_stages(clock) as timings:
            for index in range(samples + warmup):
                frame = source.grab()
                if frame is None or frame.image is None:
                    raise RuntimeError(f"SIMULATED demo stream stopped at row {index}")
                context = InspectionContext(
                    recipe_name,
                    fov_id=frame.metadata["fov_id"],
                    part_id=index + 1,
                    simulated=True,
                )
                timings.clear()
                started = clock()
                output = inspector.inspect(frame.image, context)
                total_ms = (clock() - started) * 1000
                if index >= warmup:
                    stages = {stage: sum(values) for stage, values in timings.items()}
                    stages["inspection_other"] = total_ms - sum(stages.values())
                    rows.append(
                        {
                            "part_id": context.part_id,
                            "fov_id": context.fov_id,
                            "total_ms": total_ms,
                            "wall_ms": output.elapsed_ms,
                            "stages_ms": stages,
                            "method": output.extra.get("alignment", {}).get("method"),
                            "error_code": output.error_code,
                            "defects": len(output.defects),
                            "output_sha256": output_digest(output),
                        }
                    )
    finally:
        source.close()
    stages = sorted({key for row in rows for key in row["stages_ms"]})
    return {
        "recipe": recipe_name,
        "inspector_version": inspector.version,
        "samples": samples,
        "warmup_units": warmup,
        "seed": seed,
        "total_ms": distribution([row["total_ms"] for row in rows]),
        "wall_ms": distribution([row["wall_ms"] for row in rows]),
        "stages_ms": {
            stage: {
                "frames_with_stage": sum(stage in row["stages_ms"] for row in rows),
                **distribution([row["stages_ms"].get(stage, 0.0) for row in rows]),
            }
            for stage in stages
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup-units", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clock", choices=("thread", "wall"), default="thread")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup_units < 0:
        parser.error("Samples must be positive and warmup units nonnegative")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    cv2.setRNGSeed(args.seed)
    report = {
        "command": [sys.executable, "-m", "evaluation.golden_profile_demo", *sys.argv[1:]],
        "simulated": True,
        "clock": args.clock,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "opencv_threads": cv2.getNumThreads(),
        },
        **measure(
            args.samples,
            args.warmup_units,
            args.seed,
            thread_time if args.clock == "thread" else perf_counter,
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()

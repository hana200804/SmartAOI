"""Kaggle kernel entry point: train + export + evaluate the SmartAOI detectors on a Kaggle GPU.

Inputs (attached as Kaggle datasets to the kernel):
  - the SmartAOI source code (a zip of `git archive HEAD`, uploaded as a private dataset);
  - optionally the SolDef_AI dataset (public Kaggle dataset).
DeepPCB is downloaded from its public GitHub repository (kernel needs internet).

Results are packed into /kaggle/working/SmartAOI_training_artifacts.zip after every
step, so a session that hits the time limit still keeps finished models.
Each step is isolated: one failure is recorded in status.json and the next step runs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

PROTOCOLS = os.environ.get("SMARTAOI_PROTOCOLS", "official,group_holdout").split(",")
MODELS = os.environ.get("SMARTAOI_MODELS", "deeppcb_yolo11n,deeppcb_yolov8n,deeppcb_yolo11s").split(",")
RUN_SOLDEF = os.environ.get("SMARTAOI_SOLDEF", "1") == "1"
# Pinned source of the code: a private dataset holding `git archive` output.
CODE_DATASET = os.environ.get("SMARTAOI_CODE_DATASET", "smartaoi-code")
CODE_ARCHIVE = "smartaoi_code.zip"
DEEPPCB_ZIP = "https://codeload.github.com/tangsanli5201/DeepPCB/zip/refs/heads/master"

# Path overrides and EXTRA_TRAIN_ARGS exist only for a cheap local dry run before pushing.
INPUT = Path(os.environ.get("SMARTAOI_KAGGLE_INPUT", "/kaggle/input"))
WORKING = Path(os.environ.get("SMARTAOI_KAGGLE_WORKING", "/kaggle/working"))
REPO = Path(os.environ.get("SMARTAOI_WORK_REPO", "/tmp/SmartAOI"))  # not saved as kernel output
SKIP_PIP = os.environ.get("SMARTAOI_SKIP_PIP") == "1"
EXTRA_TRAIN_ARGS = os.environ.get("SMARTAOI_EXTRA_TRAIN_ARGS", "").split()
BENCH_ARGS = os.environ.get("SMARTAOI_BENCH_ARGS", "").split()
ARTIFACT = WORKING / "SmartAOI_training_artifacts.zip"
STATUS: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(*args) -> None:
    log("$ " + " ".join(str(a) for a in args))
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    subprocess.run([str(a) for a in args], check=True, cwd=REPO, env=env)


def step(name: str, fn) -> bool:
    t0 = time.time()
    try:
        fn()
        ok, err = True, None
    except Exception as exc:  # recorded, never hidden
        ok, err = False, f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    STATUS["steps"].append({"step": name, "ok": ok, "seconds": round(time.time() - t0, 1), "error": err})
    log(f"{'OK ' if ok else 'FAIL'} {name} ({time.time() - t0:.0f}s)")
    pack()
    return ok


def _is_smartaoi(pyproject_text: str) -> bool:
    return 'name = "smartaoi"' in pyproject_text


def find_code() -> Path:
    """Return the pinned code source; never pick up code from other attached datasets.

    Only the dataset folder named CODE_DATASET is searched. Kaggle may keep the uploaded
    archive or extract it (to the dataset root or to a folder named after the archive).
    """
    roots = [
        d
        for depth in ("*", "*/*", "*/*/*")  # Kaggle mounts as <slug>/ or datasets/<owner>/<slug>/
        for d in INPUT.glob(depth)
        if d.is_dir() and d.name == CODE_DATASET
    ]
    if len(roots) != 1:
        raise FileNotFoundError(f"expected exactly one {CODE_DATASET}/ dataset under {INPUT}, got {roots}")
    root = roots[0]
    archive = root / CODE_ARCHIVE
    if archive.is_file():
        with zipfile.ZipFile(archive) as zf:
            if not _is_smartaoi(zf.read("pyproject.toml").decode(errors="ignore")):
                raise ValueError(f"{archive} is not the SmartAOI source archive")
        return archive
    for folder in (root, root / Path(CODE_ARCHIVE).stem):
        pyproject = folder / "pyproject.toml"
        if pyproject.is_file() and _is_smartaoi(pyproject.read_text(errors="ignore")):
            return folder
    raise FileNotFoundError(f"no SmartAOI source (archive or extracted) in {root}")


def setup() -> None:
    src = find_code()
    if REPO.exists():
        shutil.rmtree(REPO)
    if src.is_file():
        with zipfile.ZipFile(src) as zf:
            zf.extractall(REPO)  # zipfile drops absolute and ".." member paths
    else:
        shutil.copytree(src, REPO)
    subprocess.run(["nvidia-smi"], check=False)
    log(f"python {sys.version.split()[0]}")
    # Keep Kaggle's CUDA torch; install only what is missing, then the project without deps.
    if SKIP_PIP:
        log("SMARTAOI_SKIP_PIP=1: using the current interpreter's packages")
    else:
        _pip_install()
    _after_install()


def _pip_install() -> None:
    run(
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "ultralytics==8.4.218",
        "onnx",
        "onnxruntime",
        "onnxslim",
        "pydantic>=2.7",
    )
    # No editable install: Kaggle's Python may be newer than pyproject's requires-python;
    # modules run with cwd=REPO and PYTHONPATH=REPO instead.


def _after_install() -> None:
    run(
        sys.executable,
        "-c",
        "import torch;print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))",
    )
    # Pretrained weights are gitignored; fetch them where training/train_yolo.py looks (models/).
    (REPO / "models").mkdir(exist_ok=True)
    run(
        sys.executable,
        "-c",
        "from ultralytics.utils.downloads import attempt_download_asset as d;"
        "[d(f'models/{w}') for w in ('yolo11n.pt', 'yolov8n.pt', 'yolo11s.pt')]",
    )


def deeppcb() -> None:
    raw = REPO / "datasets/raw/deeppcb"
    raw.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        zp = Path(tmp) / "DeepPCB.zip"
        for attempt in range(5):
            try:
                urllib.request.urlretrieve(DEEPPCB_ZIP, zp)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(10 * (attempt + 1))
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(tmp)
        shutil.move(Path(tmp) / "DeepPCB-master/PCBData", raw / "PCBData")
    run(sys.executable, "-m", "scripts.prepare_deeppcb_yolo")


def train_eval(cfg: str, name: str, data: str) -> None:
    pt, onnx = f"models/{name}.pt", f"models/{name}.onnx"
    if not (REPO / pt).is_file():
        run(
            sys.executable,
            "-m",
            "training.train_yolo",
            f"training/configs/{cfg}.yaml",
            "--data",
            data,
            "--device",
            "0",
            "--name",
            name,
            *EXTRA_TRAIN_ARGS,
        )
    run(sys.executable, "-m", "training.train_yolo", "--weights", pt)
    run(
        sys.executable,
        "-m",
        "evaluation.detection_eval",
        "--data",
        data,
        "--pt",
        pt,
        "--pt-device",
        "0",
        "--onnx",
        onnx,
        "--output",
        f"evaluation/reports/detection_{name}.json",
    )
    run(
        sys.executable,
        "-m",
        "benchmarks.bench_detector",
        "--data",
        data,
        "--pt",
        pt,
        "--onnx",
        onnx,
        "--output",
        f"benchmarks/reports/{name}.json",
        *BENCH_ARGS,
    )


def find_soldef() -> Path | None:
    for p in INPUT.iterdir() if INPUT.is_dir() else []:
        if "soldef" in p.name.lower():
            return p
    hits = [p for p in INPUT.glob("*/*/*") if "soldef" in p.name.lower()]  # newer nested mount layout
    return hits[0] if hits else None


def pack() -> None:
    STATUS["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (WORKING / "status.json").write_text(json.dumps(STATUS, indent=2))
    if not REPO.is_dir():
        return
    tmp = ARTIFACT.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for pattern in (
            "runs/**/*",
            "models/*.pt",
            "models/*.onnx",
            "evaluation/reports/*.json",
            "benchmarks/reports/*.json",
            "datasets/processed/*/dataset_info.json",
            "datasets/processed/*/*/dataset_info.json",
        ):
            for path in sorted(REPO.glob(pattern)):
                if path.is_file() and path.stat().st_size < 300 * 1024**2:
                    zf.write(path, path.relative_to(REPO).as_posix())
        zf.writestr("status.json", json.dumps(STATUS, indent=2))
    tmp.replace(ARTIFACT)


def main() -> None:
    if not step("setup", setup):
        return
    if step("deeppcb_prepare", deeppcb):
        for protocol in PROTOCOLS:
            data = f"datasets/processed/deeppcb_yolo/{protocol}/data.yaml"
            for cfg in MODELS:
                step(f"{cfg}_{protocol}", lambda c=cfg, p=protocol, d=data: train_eval(c, f"{c}_{p}", d))
    soldef = find_soldef() if RUN_SOLDEF else None
    if RUN_SOLDEF and soldef is None:
        STATUS["steps"].append({"step": "soldef", "ok": False, "error": "SolDef_AI dataset not attached"})
    elif soldef is not None:
        data = "datasets/processed/soldef_yolo/data.yaml"
        if step(
            "soldef_prepare",
            lambda: run(sys.executable, "-m", "scripts.prepare_soldef_yolo", "--source", soldef),
        ):
            step("soldef_yolo11n", lambda: train_eval("deeppcb_yolo11n", "soldef_yolo11n", data))
    STATUS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    pack()
    log(json.dumps(STATUS, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage / Cách dùng: bash scripts/setup.sh [--cpu-only] [--skip-visa] [--fit-patchcore]' \
        '  --cpu-only       Install CPU PyTorch / Cài PyTorch bản CPU.' \
        '  --skip-visa      Skip downloading VisA / Bỏ qua bước tải VisA.' \
        '  --fit-patchcore  Build the missing VisA PCB1 model / Tạo model VisA PCB1 nếu còn thiếu.'
}

cpu_only=false
skip_visa=false
fit_patchcore=false
while (($#)); do
    case "$1" in
        --cpu-only) cpu_only=true ;;
        --skip-visa) skip_visa=true ;;
        --fit-patchcore) fit_patchcore=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; printf 'Unknown option / Tùy chọn không hợp lệ: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
venv_python="$PWD/.venv/bin/python"
python_ok() {
    "$1" -c 'import sys; sys.exit(sys.version_info[:2] not in {(3, 11), (3, 12)})'
}

if command -v uv >/dev/null; then
    installer=uv
else
    installer=pip
fi
if [[ ! -e .venv && ! -L .venv ]]; then
    printf '%s\n' 'Creating .venv / Đang tạo .venv.'
    if [[ "$installer" == uv ]]; then
        uv venv --no-python-downloads --python '>=3.11,<3.13' .venv || {
            printf '%s\n' 'Install Python 3.11 or 3.12 and rerun / Cài Python 3.11 hoặc 3.12 rồi chạy lại.' >&2
            exit 1
        }
    else
        system_python=""
        for candidate in python3.12 python3.11 python3; do
            if command -v "$candidate" >/dev/null && python_ok "$candidate"; then
                system_python="$candidate"
                break
            fi
        done
        if [[ -z "$system_python" ]]; then
            printf '%s\n' 'Python 3.11 or 3.12 is required / Cần Python 3.11 hoặc 3.12.' >&2
            exit 1
        fi
        "$system_python" -m venv .venv
    fi
fi
if [[ ! -x "$venv_python" ]] || ! python_ok "$venv_python"; then
    printf '%s\n' 'Existing .venv is unusable; move it aside and retry / .venv hiện tại không dùng được; hãy chuyển sang chỗ khác rồi chạy lại.' >&2
    exit 1
fi

printf 'Installing dependencies with %s / Đang cài thư viện bằng %s.\n' "$installer" "$installer"
if [[ "$installer" == uv ]]; then
    backend=()
    if "$cpu_only"; then
        backend=(--torch-backend cpu)
    fi
    uv pip install --python "$venv_python" "${backend[@]}" '.[gui,ml,ocr,dev]'
else
    if ! "$venv_python" -m pip --version >/dev/null 2>&1; then
        "$venv_python" -m ensurepip
    fi
    if "$cpu_only"; then
        "$venv_python" -m pip install --upgrade --index-url https://download.pytorch.org/whl/cpu \
            'torch>=2.4' 'torchvision>=0.19'
    fi
    "$venv_python" -m pip install '.[gui,ml,ocr,dev]'
fi
if "$cpu_only" && ! "$venv_python" -c 'import sys, torch; sys.exit(bool(torch.version.cuda or torch.version.hip))'; then
    printf '%s\n' 'CPU build required; rerun with a fresh .venv / Cần bản CPU; hãy dùng .venv mới rồi chạy lại.' >&2
    exit 1
fi

data_args=()
if "$skip_visa"; then
    data_args+=(--skip-visa)
fi
bash scripts/download_datasets.sh "${data_args[@]}"
printf '%s\n' 'Building demo assets / Đang tạo dữ liệu demo.'
"$venv_python" scripts/build_demo_assets.py

if "$fit_patchcore" && [[ ! -s models/patchcore_visa_pcb1.pt ]]; then
    if [[ ! -s datasets/raw/visa/split_csv/1cls.csv ]]; then
        printf '%s\n' 'VisA PCB1 is required to fit PatchCore / Cần VisA PCB1 để tạo model PatchCore.' >&2
        exit 1
    fi
    device=auto
    if "$cpu_only"; then
        device=cpu
    fi
    printf '%s\n' 'Fitting PatchCore on VisA PCB1 / Đang tạo model PatchCore từ VisA PCB1.'
    "$venv_python" - "$device" <<'PYTHON'
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import torch

from evaluation.anomaly_eval_visa import DEFAULT_ROOT, image_batches, prepare_split, read_image
from vision.anomaly.artifact import save_artifact
from vision.anomaly.backbone import FeatureBackbone, resolve_device
from vision.anomaly.calibration import normal_threshold
from vision.anomaly.patchcore import PatchCore

cv2.setNumThreads(1)
torch.set_num_threads(min(4, torch.get_num_threads()))
seed = 42
batch_size = 4
percentile = 95.0
fit, calibration, _ = prepare_split(Namespace(root=DEFAULT_ROOT, limit=None, seed=seed), "pcb1")
backbone = FeatureBackbone("resnet18", device=resolve_device(sys.argv[1]))
model = PatchCore(backbone, batch_size=batch_size, seed=seed, candidate_limit=8192, coreset_ratio=0.1)
model.fit(read_image(sample.image) for sample in fit)
scores = [
    score for _, images in image_batches(calibration, batch_size) for score, _ in model.predict_batch(images)
]
path = Path("models/patchcore_visa_pcb1.pt")
save_artifact(
    path,
    model,
    threshold=normal_threshold(scores, percentile),
    normalization_stats={"percentile": percentile},
    train_info={"dataset": "VisA", "class": "pcb1", "seed": seed, "purpose": "demo"},
)
print(f"Saved demo PatchCore artifact / Đã lưu model PatchCore demo: {path}")
PYTHON
fi

printf '%s\n' 'Running tests / Đang chạy kiểm thử.'
QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" "$venv_python" -m pytest -q
printf '%s\n' 'Setup complete / Đã cài đặt xong.'

#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage / Cách dùng: bash scripts/download_datasets.sh [--skip-visa]'
    printf '%s\n' 'Downloads DeepPCB and the VisA PCB subset / Tải DeepPCB và các nhóm PCB của VisA.'
}

skip_visa=false
while (($#)); do
    case "$1" in
        --skip-visa) skip_visa=true ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; printf 'Unknown option / Tùy chọn không hợp lệ: %s\n' "$1" >&2; exit 2 ;;
    esac
    shift
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
raw="$PWD/datasets/raw"
deep="$raw/deeppcb"
mkdir -p -- "$raw"

deep_ready() {
    [[ -s "$1/PCBData/trainval.txt" && -s "$1/PCBData/test.txt" ]]
}

if deep_ready "$deep"; then
    printf '%s\n' 'Reusing DeepPCB / Dùng lại DeepPCB.'
else
    if [[ -e "$deep" || -L "$deep" ]]; then
        printf 'Incomplete DeepPCB directory; move it aside and retry / Thư mục DeepPCB thiếu dữ liệu; hãy chuyển sang chỗ khác rồi chạy lại: %s\n' "$deep" >&2
        exit 1
    fi
    for tool in curl unzip; do
        if ! command -v "$tool" >/dev/null; then
            printf 'Required command missing / Thiếu lệnh bắt buộc: %s\n' "$tool" >&2
            exit 1
        fi
    done

    staging="$(mktemp -d "$raw/.deeppcb.XXXXXX")"
    trap 'rm -rf -- "$staging"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    printf '%s\n' 'Downloading DeepPCB / Đang tải DeepPCB.'
    curl --fail --location --silent --show-error --connect-timeout 20 --retry 3 --retry-all-errors \
        --output "$staging/DeepPCB.zip" \
        'https://codeload.github.com/tangsanli5201/DeepPCB/zip/refs/heads/master'
    unzip -q "$staging/DeepPCB.zip" -d "$staging"
    if ! deep_ready "$staging/DeepPCB-master"; then
        printf '%s\n' 'DeepPCB ZIP is missing split files / ZIP DeepPCB thiếu tệp phân tập.' >&2
        exit 1
    fi
    mv -T -- "$staging/DeepPCB-master" "$deep"
    rm -rf -- "$staging"
    trap - EXIT INT TERM
fi

if ! "$skip_visa"; then
    if [[ ! -x .venv/bin/python ]]; then
        printf '%s\n' 'Run scripts/setup.sh first to create .venv / Chạy scripts/setup.sh trước để tạo .venv.' >&2
        exit 1
    fi
    printf '%s\n' 'Checking or downloading the VisA PCB subset / Đang kiểm tra hoặc tải các nhóm PCB của VisA.'
    .venv/bin/python scripts/download_visa.py
fi

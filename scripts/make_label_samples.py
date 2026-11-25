"""Generate synthetic product labels for the SmartAOI demo."""

import argparse
from pathlib import Path

import cv2
import numpy as np

_L_CODES = (
    "0001101",
    "0011001",
    "0010011",
    "0111101",
    "0100011",
    "0110001",
    "0101111",
    "0111011",
    "0110111",
    "0001011",
)
_PARITY = (
    "LLLLLL",
    "LLGLGG",
    "LLGGLG",
    "LLGGGL",
    "LGLLGG",
    "LGGLLG",
    "LGGGLL",
    "LGLGLG",
    "LGLGGL",
    "LGGLGL",
)
_INVERT = str.maketrans("01", "10")
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def ean13_check_digit(payload: str) -> str:
    """Return the check digit of a 12-digit EAN-13 payload."""
    if len(payload) != 12 or not payload.isascii() or not payload.isdigit():
        raise ValueError("EAN-13 payload must contain exactly 12 ASCII digits")
    return str(-sum(int(char) * (1, 3)[i % 2] for i, char in enumerate(payload)) % 10)


def render_ean13(serial: str) -> np.ndarray:
    """Draw an EAN-13 barcode with its required quiet zones."""
    if len(serial) != 13 or ean13_check_digit(serial[:-1]) != serial[-1]:
        raise ValueError("Invalid EAN-13 serial or check digit")
    left = []
    for char, parity in zip(serial[1:7], _PARITY[int(serial[0])], strict=True):
        bits = _L_CODES[int(char)]
        left.append(bits if parity == "L" else bits.translate(_INVERT)[::-1])
    right = [_L_CODES[int(char)].translate(_INVERT) for char in serial[7:]]
    modules = "101" + "".join(left) + "01010" + "".join(right) + "101"
    stripe = np.repeat([0 if bit == "1" else 255 for bit in modules], 2)
    image = np.full((184, 365, 3), 255, dtype=np.uint8)
    image[20:164, 87:277] = stripe[None, :, None]
    return image


def make_label(serial: str, include_ean13: bool = False) -> np.ndarray:
    """Build a synthetic QR and human-readable label with an optional matching EAN-13."""
    label = np.full((156, 480, 3), 255, dtype=np.uint8)
    qr = cv2.QRCodeEncoder_create().encode(serial)
    qr = cv2.copyMakeBorder(qr, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=255)
    qr = cv2.resize(qr, (0, 0), fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    side = qr.shape[0]
    size, _ = cv2.getTextSize(serial, _FONT, 1.05, 2)
    if side > 144 or side + 24 + size[0] > label.shape[1]:
        raise ValueError("Serial is too long for the synthetic label")
    x = side + 20
    label[8 : 8 + side, 8 : 8 + side] = qr[:, :, None]
    cv2.putText(label, serial, (x, 77), _FONT, 1.05, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(label, "SYNTHETIC", (x, 118), _FONT, 0.55, (50, 50, 50), 1, cv2.LINE_AA)
    if include_ean13:
        barcode = cv2.copyMakeBorder(
            render_ean13(serial), 0, 0, 57, 58, cv2.BORDER_CONSTANT, value=(255,) * 3
        )
        label = np.vstack((label, barcode))
    return label


def paste_label(board: np.ndarray, label: np.ndarray, margin: int = 12) -> np.ndarray:
    """Return a copy of a BGR PCB image with a synthetic label in its top-right corner."""
    if board.ndim != 3 or label.ndim != 3 or board.shape[2] != 3 or label.shape[2] != 3:
        raise ValueError("Board and label must be BGR images")
    height, width = label.shape[:2]
    if margin < 0 or margin + height > board.shape[0] or margin + width > board.shape[1]:
        raise ValueError("Synthetic label does not fit in the PCB image")
    result = board.copy()
    x = result.shape[1] - width - margin
    result[margin : margin + height, x : x + width] = label
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("assets/labels"))
    parser.add_argument("--count", type=int, choices=range(1, 21), default=8)
    parser.add_argument("--ean13", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for number in range(1, args.count + 1):
        payload = f"590123{number:06d}"
        serial = payload + ean13_check_digit(payload) if args.ean13 else f"PCB-{number:06d}"
        ok, encoded = cv2.imencode(".png", make_label(serial, include_ean13=args.ean13))
        if not ok:
            raise OSError(f"Could not encode synthetic label {serial}")
        encoded.tofile(args.output / f"synthetic_{serial}.png")


if __name__ == "__main__":
    main()

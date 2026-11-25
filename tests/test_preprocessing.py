from pathlib import Path

import cv2
import numpy as np
import pytest

from core.errors import ErrorCode, ImageInvalidError
from vision.preprocessing.filters import to_gray
from vision.preprocessing.image_io import load_image, save_image, validate_image


def test_unicode_round_trip(tmp_path: Path, synthetic_board: np.ndarray) -> None:
    path = tmp_path / "ảnh mẫu.png"
    save_image(path, synthetic_board)
    assert np.array_equal(load_image(path), synthetic_board)

    gray = to_gray(synthetic_board)
    ok, encoded = cv2.imencode(".png", gray)
    assert ok
    encoded.tofile(path)
    assert np.array_equal(load_image(path), np.repeat(gray[:, :, None], 3, axis=2))


def test_invalid_files(tmp_path: Path) -> None:
    corrupt, empty = tmp_path / "corrupt.png", tmp_path / "empty.png"
    corrupt.write_bytes(b"broken")
    empty.touch()
    for path in (corrupt, empty, tmp_path / "missing.png"):
        with pytest.raises(ImageInvalidError) as error:
            load_image(path)
        assert error.value.code == ErrorCode.IMAGE_INVALID


@pytest.mark.parametrize(
    "image",
    [None, np.empty((0, 0, 3), np.uint8), np.ones((2, 2), np.uint8), np.ones((2, 2, 3), np.float32)],
)
def test_invalid_array(image: np.ndarray | None) -> None:
    with pytest.raises(ImageInvalidError) as error:
        validate_image(image)
    assert error.value.code == ErrorCode.IMAGE_INVALID


def test_size_mismatch(synthetic_board: np.ndarray) -> None:
    with pytest.raises(ImageInvalidError) as error:
        validate_image(synthetic_board, (640, 481))
    assert error.value.code == ErrorCode.IMAGE_SIZE_MISMATCH

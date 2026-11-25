"""Error codes and exceptions shared by all layers.

Error codes are also written to the PLC ``VIS_ERROR_CODE`` register, so they are
stable integers. Never renumber an existing code.
"""

from __future__ import annotations

from enum import IntEnum


class ErrorCode(IntEnum):
    NONE = 0
    CAMERA_DISCONNECTED = 10
    CAMERA_TIMEOUT = 11
    IMAGE_INVALID = 20  # corrupted / empty / unreadable image
    IMAGE_SIZE_MISMATCH = 21
    ALIGNMENT_FAILED = 30
    MODEL_NOT_FOUND = 40
    MODEL_INFERENCE_FAILED = 41
    RECIPE_INVALID = 50
    DATABASE_WRITE_FAILED = 60
    PLC_DISCONNECTED = 70
    PLC_TIMEOUT = 71
    DUPLICATE_TRIGGER = 72
    SERIAL_NOT_READ = 80
    INTERNAL = 99


class SmartAOIError(Exception):
    code: ErrorCode = ErrorCode.INTERNAL

    def __init__(self, message: str, code: ErrorCode | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code


class CameraError(SmartAOIError):
    code = ErrorCode.CAMERA_DISCONNECTED


class CameraTimeout(CameraError):
    code = ErrorCode.CAMERA_TIMEOUT


class ImageInvalidError(SmartAOIError):
    code = ErrorCode.IMAGE_INVALID


class AlignmentError(SmartAOIError):
    code = ErrorCode.ALIGNMENT_FAILED


class ModelNotFoundError(SmartAOIError):
    code = ErrorCode.MODEL_NOT_FOUND


class InferenceError(SmartAOIError):
    code = ErrorCode.MODEL_INFERENCE_FAILED


class RecipeError(SmartAOIError):
    code = ErrorCode.RECIPE_INVALID


class DatabaseError(SmartAOIError):
    code = ErrorCode.DATABASE_WRITE_FAILED


class PLCError(SmartAOIError):
    code = ErrorCode.PLC_DISCONNECTED

"""Abstract interfaces (ports). Concrete adapters live in vision/ and industrial/."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from core.models import InspectionContext, InspectorOutput


class Inspector(ABC):
    """A vision algorithm that turns one image into findings.

    Contract:
    * ``inspect`` must NEVER raise for data problems; it returns
      ``InspectorOutput(ok=False, error=..., error_code=...)`` instead, so the
      decision engine can fail safe (never PASS on error).
    * Coordinates in returned defects are in the ORIGINAL input image space.
    * Must be thread-safe for sequential calls from one worker thread
      (the pipeline never calls the same inspector concurrently).
    """

    name: str = "inspector"

    @property
    def version(self) -> str:
        """Model / algorithm version string persisted with each result."""
        return "0"

    def warmup(self) -> None:  # noqa: B027 - optional hook
        """Load weights / run a dummy inference. Called once at startup."""

    @abstractmethod
    def inspect(self, image: np.ndarray, context: InspectionContext) -> InspectorOutput:
        """Inspect a BGR uint8 image."""

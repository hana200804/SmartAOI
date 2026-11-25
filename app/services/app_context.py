"""Composition root: builds and owns every long-lived service of the application.

The GUI, the CLI and the tests all create one ``AppContext``; nothing else
instantiates databases, pipelines or the inspection worker.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from app.services.annotate import annotate
from app.services.inspection_service import InspectionService
from app.services.inspector_factory import InspectorStatus, build_inspectors
from core.config import AppConfig, load_config
from core.decision_engine import DecisionEngine
from core.inspection_pipeline import InspectionPipeline
from core.models import InspectionContext, InspectionResult
from core.recipe import Recipe
from core.recipe_manager import RecipeManager, config_hash
from database.image_store import ImageStore
from database.kpi import KpiCalculator
from database.repository import InspectionRepository
from database.session import Database, create_db

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]


class _RecipeBoundRepository:
    """Adapter so the pipeline's ``save_result(result)`` stores the recipe thresholds too."""

    def __init__(self, repo: InspectionRepository, recipe: Recipe):
        self._repo, self._recipe = repo, recipe

    def save_result(self, result: InspectionResult) -> int:
        return self._repo.save_result(result, recipe=self._recipe)


def _absolute_sqlite(url: str, root: Path) -> str:
    prefix = "sqlite:///"
    if url.startswith(prefix) and not url.startswith("sqlite:////") and url != "sqlite:///:memory:":
        path = root / url[len(prefix) :]
        path.parent.mkdir(parents=True, exist_ok=True)
        return prefix + str(path)
    return url


class AppContext:
    def __init__(
        self,
        root: Path = ROOT,
        config: AppConfig | None = None,
        config_path: Path | None = None,
        *,
        operator: str = "operator",
    ):
        self.root = root
        self.config_path = config_path or root / "configs" / "app.yaml"
        self.config = config or load_config(self.config_path if self.config_path.exists() else None)
        self.operator = operator
        self.data_dir = (
            self.config.data_dir if self.config.data_dir.is_absolute() else root / self.config.data_dir
        )
        self.db: Database = create_db(_absolute_sqlite(self.config.db_url, root))
        self.repository = InspectionRepository(self.db)
        self.kpi = KpiCalculator(self.db, config=self.config)
        self.image_store = ImageStore(self.data_dir)
        self.recipes = RecipeManager(root / "configs" / "recipes", audit=self._audit_recipe)
        self.engine = DecisionEngine()
        self.recipe: Recipe | None = None
        self.inspector_status: list[InspectorStatus] = []
        self._lock = threading.Lock()
        self.service: InspectionService | None = None

    # ------------------------------------------------------------------ recipes / pipeline
    def _audit_recipe(self, actor: str, action: str, details: dict[str, Any]) -> None:
        try:
            self.repository.audit(actor, action, "recipe", str(details.get("name")), details)
        except Exception:
            log.exception("audit write failed")

    def build_pipeline(self, recipe: Recipe) -> InspectionPipeline:
        inspectors, status = build_inspectors(recipe, self.root)
        self.inspector_status = status
        for s in status:
            if not s.available:
                self.log_event("ERROR", "model", "MODEL_UNAVAILABLE", f"{s.name}: {s.detail}")
        return InspectionPipeline(
            recipe,
            inspectors,
            self.engine,
            repository=_RecipeBoundRepository(self.repository, recipe),
            image_store=self.image_store
            if self.config.images.save_result or self.config.images.save_raw != "none"
            else None,
            annotate=(lambda img, res: annotate(img, res)) if self.config.images.save_result else None,
            save_raw=self.config.images.save_raw,
            config_hash=config_hash(recipe),
        )

    def load_recipe(self, name: str | None = None) -> Recipe:
        """Load a recipe and (re)build the pipeline; starts the worker on first call."""
        recipe = self.recipes.load(name or self.config.active_recipe)
        pipeline = self.build_pipeline(recipe)
        with self._lock:
            self.recipe = recipe
            if self.service is None:
                self.service = InspectionService(pipeline)
                self.service.start(warmup=True)
            else:
                pipeline.warmup()
                self.service.set_pipeline(pipeline)
        self.log_event("INFO", "app", "RECIPE_LOADED", f"{recipe.name} v{recipe.version}")
        return recipe

    # ------------------------------------------------------------------ helpers
    def make_context(
        self,
        *,
        serial_number: str | None = None,
        part_id: int | None = None,
        fov_id: str | None = None,
        product_code: str | None = None,
        simulated: bool = True,
        when: datetime | None = None,
    ) -> InspectionContext:
        return InspectionContext(
            product_code=product_code or (self.recipe.name if self.recipe else "UNKNOWN"),
            serial_number=serial_number,
            line_name=self.config.line_name,
            station_name=self.config.station_name,
            shift_code=self.config.shift_for(when or datetime.now()),
            operator=self.operator,
            part_id=part_id,
            fov_id=fov_id,
            simulated=simulated,
        )

    def log_event(self, level: str, component: str, code: str | int, message: str) -> None:
        getattr(log, level.lower(), log.info)("[%s] %s %s", component, code, message)
        try:
            self.repository.log_event(level, component, code, message)
        except Exception:
            log.exception("could not persist system event")

    def close(self) -> None:
        if self.service is not None:
            self.service.stop()
            self.service = None
        try:
            self.db.engine.dispose()
        except Exception:
            log.exception("db dispose failed")
